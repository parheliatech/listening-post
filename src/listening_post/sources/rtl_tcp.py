"""RTL-SDR via the rtl_tcp protocol. For the local dongle, the server manages its own rtl_tcp process."""
from __future__ import annotations

import shutil
import socket
import struct
import subprocess
import threading
import time

import numpy as np

from listening_post.errors import DeviceBusy, SourceUnsupported, UpstreamUnavailable
from listening_post.sources.base import Capabilities, SampleRing, Source
from listening_post.sources.sim import RTL_GAINS

_TUNERS = {1: "E4000", 2: "FC0012", 3: "FC0013", 4: "FC2580", 5: "R820T", 6: "R828D"}
# rtl_tcp command opcodes
CMD_FREQ, CMD_RATE, CMD_GAIN_MODE, CMD_GAIN, CMD_PPM, CMD_AGC, CMD_DIRECT = 0x01, 0x02, 0x03, 0x04, 0x05, 0x08, 0x09
_LUT = ((np.arange(256, dtype=np.float32) - 127.5) / 127.5)


V4_HF_MIN_HZ = 500_000  # RTL-SDR Blog V4: HF 0.5-28.8 MHz via its upconverter


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class RtlTcpSource(Source):
    def __init__(self, host: str = "127.0.0.1", port: int | None = None, managed: bool = True,
                 device_index: int = 0, sample_rate: int = 2_400_000, ppm: int = 0, gain_db: float | None = 2.7,
                 buffers: int = 4, rtl_tcp_bin: str = "rtl_tcp", hf: bool | None = None):
        super().__init__()
        self.host, self.port, self.managed = host, port, managed
        self.device_index, self.fs, self.ppm = device_index, int(sample_rate), int(ppm)
        self._initial_gain = gain_db
        self._buffers = buffers
        self._bin = rtl_tcp_bin
        self._hf = hf  # None: HF when the tuner is an R828D (RTL-SDR Blog V4); True/False forces it
        self._proc: subprocess.Popen | None = None
        self._sock: socket.socket | None = None
        self._ring = SampleRing(int(self.fs * 3))
        self._reader: threading.Thread | None = None
        self._running = False
        self._need_settle = True
        self.tuner = "unknown"
        self.dongle_key: str | None = None  # set by make_source
        self.ppm_from: str | None = None
        self.caps = Capabilities(kind="rtl_tcp", provides_iq=True, provides_audio=False, provides_wideband_fft=False,
                                 sample_rate=self.fs, min_hz=24_000_000, max_hz=1_766_000_000,
                                 gain_steps_db=RTL_GAINS, has_dc_spike=True,
                                 notes=["8-bit ADC; strong local stations can overload the front end"])

    # lifecycle -------------------------------------------------------------
    def open(self) -> None:
        if self.managed:
            if shutil.which(self._bin) is None:
                raise SourceUnsupported(f"{self._bin} not found", hint="install rtl-sdr (apt install rtl-sdr)")
            self.port = self.port or _free_port()
            self._proc = subprocess.Popen(
                [self._bin, "-a", self.host, "-p", str(self.port), "-d", str(self.device_index), "-s", str(self.fs),
                 "-b", str(self._buffers)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        deadline = time.monotonic() + 8
        last_err = None
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                out = self._proc.stdout.read() if self._proc.stdout else ""
                if "usb_claim_interface" in out or "busy" in out.lower():
                    raise DeviceBusy("RTL-SDR is in use by another program", hint="close other SDR software", log=out[-400:])
                raise UpstreamUnavailable("rtl_tcp exited", log=out[-400:])
            try:
                self._sock = socket.create_connection((self.host, int(self.port or 1234)), timeout=2)
                break
            except OSError as e:
                last_err = e
                time.sleep(0.2)
        if self._sock is None:
            self.close()
            raise UpstreamUnavailable(f"cannot connect to rtl_tcp at {self.host}:{self.port}: {last_err}")
        hdr = self._recv_exact(12)
        if hdr[:4] != b"RTL0":
            self.close()
            raise UpstreamUnavailable("not an rtl_tcp server (bad header)")
        tuner, ngains = struct.unpack(">II", hdr[4:])
        self.tuner = _TUNERS.get(tuner, f"type {tuner}")
        self.caps.notes.append(f"tuner {self.tuner}")
        hf = self.tuner == "R828D" if self._hf is None else self._hf
        if hf:
            # The RTL-SDR Blog V4 reaches HF through a built-in upconverter that its driver (the rtl-sdr-blog
            # fork of librtlsdr, on whichever host runs rtl_tcp) switches in below 28.8 MHz.
            self.caps.min_hz = V4_HF_MIN_HZ
            self.caps.notes.append("HF from 0.5 MHz through the RTL-SDR Blog V4 upconverter (needs the rtl-sdr-blog "
                                   "driver on the rtl_tcp host; other R828D dongles: open with hf=false)")
        self._sock.settimeout(2)
        self._running = True
        self._reader = threading.Thread(target=self._read_loop, name="rtl_tcp-reader", daemon=True)
        self._reader.start()
        self._cmd(CMD_RATE, self.fs)
        if self.ppm:
            self._cmd(CMD_PPM, self.ppm & 0xFFFFFFFF)
        self.set_gain(self._initial_gain)
        self.opened_at = time.time()

    def close(self) -> None:
        self._running = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._reader is not None:
            self._reader.join(timeout=2)
            self._reader = None
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

    # control ---------------------------------------------------------------
    def _cmd(self, op: int, value: int) -> None:
        if self._sock is None:
            raise UpstreamUnavailable("rtl_tcp not connected")
        self._sock.sendall(struct.pack(">BI", op, int(value) & 0xFFFFFFFF))

    def tune(self, center_hz: int) -> int:
        with self._lock:
            self._cmd(CMD_FREQ, int(center_hz))
            self.center_hz = int(center_hz)
            self._need_settle = True
            return self.center_hz

    def set_gain(self, gain_db: float | None) -> float | None:
        with self._lock:
            if gain_db is None:
                self._cmd(CMD_GAIN_MODE, 0)
                self.gain_db = None
            else:
                g = self.nearest_gain(gain_db)
                self._cmd(CMD_GAIN_MODE, 1)
                self._cmd(CMD_GAIN, int(round(g * 10)))
                self.gain_db = g
            self._need_settle = True
            return self.gain_db

    def set_ppm(self, ppm: int) -> int:
        """Crystal correction in whole ppm (librtlsdr corrects both the tuner and the sample rate)."""
        with self._lock:
            self._cmd(CMD_PPM, int(ppm) & 0xFFFFFFFF)
            self.ppm = int(ppm)
            self._need_settle = True
            return self.ppm

    def settle_samples(self) -> int:
        # rtl_tcp/libusb buffering (−b 4 × 256 KiB) plus PLL settle: ~0.25 s at 2.4 MS/s
        return int(self.fs * 0.25)

    # data ------------------------------------------------------------------
    def _recv_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise UpstreamUnavailable("rtl_tcp closed the connection")
            buf += chunk
        return buf

    def _read_loop(self) -> None:
        carry = b""
        while self._running and self._sock is not None:
            try:
                data = self._sock.recv(262_144)
            except socket.timeout:
                continue
            except OSError:
                break
            if not data:
                break
            data = carry + data
            if len(data) % 2:
                carry, data = data[-1:], data[:-1]
            else:
                carry = b""
            u = np.frombuffer(data, dtype=np.uint8)
            self._ring.write(_LUT[u[0::2]] + 1j * _LUT[u[1::2]])
        self._running = False
        self._ring.fail(UpstreamUnavailable("rtl_tcp stream ended", hint="close and reopen the station"))

    def capture_iq(self, n: int, timeout_s: float = 10.0) -> np.ndarray:
        """Next n samples; after a retune or gain change the first ~0.25 s still in flight are skipped."""
        if not self._running:
            raise UpstreamUnavailable("rtl_tcp reader is not running", hint="close and reopen the station")
        skip = self.settle_samples() if self._need_settle else 0
        self._need_settle = False
        x = self._ring.capture(n, timeout_s + (n + skip) / self.fs, skip=skip)
        self._on_samples(x)
        return x

    def _on_samples(self, x: np.ndarray) -> None:
        raw = x.view(np.float32) * 127.5 + 127.5
        self.last_clip_ratio = float(np.mean((raw <= 1) | (raw >= 254)))

    def status(self) -> dict:
        d = super().status()
        d.update(tuner=self.tuner, sample_rate=self.fs, dropped=self._ring.dropped, managed=self.managed, ppm=self.ppm,
                 ppm_from=self.ppm_from, dongle=self.dongle_key, reader_alive=bool(self._running))
        return d
