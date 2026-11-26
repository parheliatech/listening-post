"""SpyServer source (Airspy SpyServer protocol 2.0.1700, from spyserver_protocol.h).

Messages from the server: 20-byte header (protocol id, message type, stream type, sequence,
body size) + body. Commands from the client: (command type, body size) + body.

Good citizenship: a SpyServer shares one device among its clients. When the server says
CanControl = 0 we never touch the device (centre frequency, gain); we only move our own I/Q
window within the range the server allows. Decimation keeps our stream as narrow as the task needs.
"""
from __future__ import annotations

import socket
import struct
import threading
import time

import numpy as np

from listening_post.errors import BadParam, CapabilityMissing, UpstreamUnavailable
from listening_post.sources.base import Capabilities, SampleRing, Source

PROTOCOL_VERSION = (2 << 24) | (0 << 16) | 1700
CMD_HELLO, CMD_GET_SETTING, CMD_SET_SETTING, CMD_PING = 0, 1, 2, 3
SET_STREAMING_MODE, SET_STREAMING_ENABLED, SET_GAIN = 0, 1, 2
SET_IQ_FORMAT, SET_IQ_FREQUENCY, SET_IQ_DECIMATION, SET_IQ_DIGITAL_GAIN = 100, 101, 102, 103
STREAM_TYPE_IQ = 1
FMT_UINT8, FMT_INT16, FMT_INT24, FMT_FLOAT = 1, 2, 3, 4
MSG_DEVICE_INFO, MSG_CLIENT_SYNC, MSG_PONG, MSG_READ_SETTING = 0, 1, 2, 3
MSG_UINT8_IQ, MSG_INT16_IQ, MSG_INT24_IQ, MSG_FLOAT_IQ = 100, 101, 102, 103
DEVICE_NAMES = {0: "invalid", 1: "Airspy One", 2: "Airspy HF+", 3: "RTL-SDR"}
HEADER = struct.Struct("<5I")
DEVICE_INFO = struct.Struct("<12I")
CLIENT_SYNC = struct.Struct("<9I")


def command(cmd: int, body: bytes) -> bytes:
    return struct.pack("<2I", cmd, len(body)) + body


def set_setting(setting: int, *values: int) -> bytes:
    return command(CMD_SET_SETTING, struct.pack(f"<{1 + len(values)}I", setting, *values))


class SpyServerSource(Source):
    def __init__(self, host: str, port: int = 5555, client_name: str = "listening-post", min_rate: int = 240_000):
        super().__init__()
        self.host, self.port = host, int(port)
        self.ident = client_name
        self.min_rate = int(min_rate)
        self._sock: socket.socket | None = None
        self._reader: threading.Thread | None = None
        self._running = False
        self._ring: SampleRing | None = None
        self._send_lock = threading.Lock()
        self.device: dict = {}
        self.sync: dict = {}
        self.decimation = 0
        self._err: Exception | None = None
        self._info_evt = threading.Event()
        self._sync_evt = threading.Event()
        self.caps = Capabilities(kind="spyserver", provides_iq=True, provides_audio=False, provides_wideband_fft=False,
                                 sample_rate=0, min_hz=0, max_hz=0, public=True,
                                 notes=["shared device: tuning moves only this client's I/Q window unless the "
                                        "server grants control"])

    # ------------------------------------------------------------------ lifecycle
    def open(self) -> None:
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=8)
        except OSError as e:
            raise UpstreamUnavailable(f"cannot connect to SpyServer {self.host}:{self.port}: {e}") from None
        self._sock.settimeout(2.0)
        self._running = True
        self._reader = threading.Thread(target=self._read_loop, name=f"spyserver-{self.host}", daemon=True)
        self._reader.start()
        name = self.ident.encode()
        self._send(command(CMD_HELLO, struct.pack("<I", PROTOCOL_VERSION) + name))
        if not (self._info_evt.wait(8) and self._sync_evt.wait(8)):
            self.close()
            raise UpstreamUnavailable("SpyServer sent no device info / client sync",
                                      hint="the server may be full or speak another protocol version")
        d = self.device
        # narrowest decimation whose rate still covers min_rate
        dec = 0
        while dec + 1 < d["decimation_stages"] and d["max_sample_rate"] >> (dec + 1) >= self.min_rate:
            dec += 1
        dec = max(dec, d["min_iq_decimation"])
        self.decimation = dec
        rate = d["max_sample_rate"] >> dec
        self._ring = SampleRing(int(rate * 3))
        self.caps.sample_rate = rate
        self.caps.min_hz, self.caps.max_hz = self.sync["min_iq_center_hz"], self.sync["max_iq_center_hz"]
        self.caps.retunable = self.caps.max_hz > self.caps.min_hz
        self.caps.gain_steps_db = []  # gain index only, and only with control
        self.caps.notes.append(f"{DEVICE_NAMES.get(d['device_type'], 'device')}; can_control={bool(self.sync['can_control'])}")
        fmt = FMT_INT16 if d.get("forced_iq_format", 0) in (0, FMT_INT16) else d["forced_iq_format"]
        self._fmt = fmt
        self._send(set_setting(SET_STREAMING_MODE, STREAM_TYPE_IQ))
        self._send(set_setting(SET_IQ_FORMAT, fmt))
        self._send(set_setting(SET_IQ_DECIMATION, dec))
        self.tune(self.sync["iq_center_hz"] or self.sync["device_center_hz"])
        self._send(set_setting(SET_STREAMING_ENABLED, 1))
        self.opened_at = time.time()

    def close(self) -> None:
        self._running = False
        if self._sock is not None:
            try:
                self._send(set_setting(SET_STREAMING_ENABLED, 0))
            except Exception:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._reader is not None:
            self._reader.join(timeout=3)
            self._reader = None

    def _send(self, data: bytes) -> None:
        with self._send_lock:
            if self._sock is None:
                raise UpstreamUnavailable("SpyServer not connected")
            self._sock.sendall(data)

    # ------------------------------------------------------------------ control
    def tune(self, center_hz: int) -> int:
        f = int(center_hz)
        lo, hi = self.sync.get("min_iq_center_hz", 0), self.sync.get("max_iq_center_hz", 0)
        if hi and not lo <= f <= hi:
            raise BadParam(f"{f} Hz is outside this SpyServer's I/Q range ({lo}–{hi} Hz)",
                           hint="the server's device is tuned elsewhere and this client may not move it")
        self._send(set_setting(SET_IQ_FREQUENCY, f))
        self.center_hz = f
        self._settle_until = (self._ring.written if self._ring else 0) + int(0.2 * (self.caps.sample_rate or 1))
        return f

    def set_gain(self, gain_db):
        if not self.sync.get("can_control"):
            raise CapabilityMissing("this SpyServer does not grant device control (gain is the owner's)")
        return super().set_gain(gain_db)

    # ------------------------------------------------------------------ data
    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            try:
                chunk = self._sock.recv(n - len(buf))
            except socket.timeout:
                if not self._running:
                    raise UpstreamUnavailable("closed") from None
                continue
            if not chunk:
                raise UpstreamUnavailable("SpyServer closed the connection")
            buf += chunk
        return bytes(buf)

    def _read_loop(self) -> None:
        try:
            while self._running and self._sock is not None:
                _pid, mtype, _stype, _seq, size = HEADER.unpack(self._recv_exact(HEADER.size))
                body = self._recv_exact(size) if size else b""
                self._handle(mtype, body)
        except Exception as e:
            if self._running:
                err = e if hasattr(e, "to_dict") else UpstreamUnavailable(f"SpyServer stream ended: {e}")
                self._err = err
                if self._ring is not None:
                    self._ring.fail(err)
        finally:
            self._running = False

    def _handle(self, mtype: int, body: bytes) -> None:
        if mtype == MSG_DEVICE_INFO:
            v = DEVICE_INFO.unpack(body[:DEVICE_INFO.size])
            self.device = dict(zip(("device_type", "serial", "max_sample_rate", "max_bandwidth", "decimation_stages",
                                    "gain_stages", "max_gain_index", "min_hz", "max_hz", "resolution",
                                    "min_iq_decimation", "forced_iq_format"), v))
            self._info_evt.set()
        elif mtype == MSG_CLIENT_SYNC:
            v = CLIENT_SYNC.unpack(body[:CLIENT_SYNC.size])
            self.sync = dict(zip(("can_control", "gain", "device_center_hz", "iq_center_hz", "fft_center_hz",
                                  "min_iq_center_hz", "max_iq_center_hz", "min_fft_center_hz", "max_fft_center_hz"), v))
            if self.caps.sample_rate:
                self.caps.min_hz, self.caps.max_hz = self.sync["min_iq_center_hz"], self.sync["max_iq_center_hz"]
            self._sync_evt.set()
        elif mtype in (MSG_UINT8_IQ, MSG_INT16_IQ, MSG_FLOAT_IQ) and self._ring is not None:
            if mtype == MSG_UINT8_IQ:
                x = (np.frombuffer(body, dtype=np.uint8).astype(np.float32) - 127.5) / 127.5
            elif mtype == MSG_INT16_IQ:
                x = np.frombuffer(body[: len(body) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
            else:
                x = np.frombuffer(body[: len(body) // 4 * 4], dtype="<f4")
            iq = (x[0::2] + 1j * x[1::2]).astype(np.complex64)
            self._ring.write(iq)

    def capture_iq(self, n: int, timeout_s: float = 10.0) -> np.ndarray:
        if self._err is not None:
            raise self._err
        if self._ring is None:
            raise UpstreamUnavailable("SpyServer station is not open")
        skip = max(0, getattr(self, "_settle_until", 0) - self._ring.written)
        x = self._ring.capture(n, timeout_s + (n + skip) / max(1, self.caps.sample_rate), skip=skip)
        self.last_clip_ratio = float(np.mean(np.abs(x.view(np.float32)) > 0.99))
        return x

    def status(self) -> dict:
        d = super().status()
        d.update(host=self.host, port=self.port, device=DEVICE_NAMES.get(self.device.get("device_type"), "?"),
                 can_control=bool(self.sync.get("can_control")), iq_range_hz=[self.caps.min_hz, self.caps.max_hz],
                 sample_rate=self.caps.sample_rate, decimation=self.decimation, stream_alive=bool(self._running))
        return d
