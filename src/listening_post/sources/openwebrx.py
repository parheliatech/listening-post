"""OpenWebRX source (SPEC §2): server-demodulated audio + the waterfall FFT of the current profile.

Protocol (as served by OpenWebRX 1.x, verified against a v1.2.131 server): websocket at /ws/,
text handshake, JSON control messages, binary frames typed by their first byte — 1 = FFT
(float32 dB, or IMA-ADPCM ×100 with a 10-sample pad), 2 = audio (int16 PCM, or IMA-ADPCM with
"SYNC" resynchronisation headers).

Good citizenship: tuning moves only our own demodulator inside the current profile. Changing the
profile would retune the shared SDR for every listener — and this source never does it: a frequency outside the current profile is refused
with the profile list, so the agent can pick a receiver that already covers it.
"""
from __future__ import annotations

import json
import struct
import threading
import time

import numpy as np

from listening_post._vendor.omnisdr.dsp.decoders import ImaAdpcmDecoder
from listening_post.errors import BadParam, CapabilityMissing, EtiquetteLimit, UpstreamUnavailable
from listening_post.sources.base import Capabilities, SampleRing, Source

AUDIO_RATE = 12_000
FFT_PAD = 10
_SYNC = b"SYNC"
MODES = {"am": "am", "nfm": "nfm", "wfm": "wfm", "usb": "usb", "lsb": "lsb", "cw": "cw", "iq": "usb"}


class AdpcmSyncDecoder:
    """OpenWebRX audio ADPCM: a 'SYNC' marker followed by int16 step index and int16 predictor, then
    ~1000 bytes of nibbles; resynchronises on every marker."""

    def __init__(self):
        self.dec = ImaAdpcmDecoder()
        self.synced = 0
        self.counter = 0

    def decode(self, data: bytes) -> np.ndarray:
        out = []
        i, n = 0, len(data)
        while i < n:
            while self.synced < 4 and i < n:
                self.synced = self.synced + 1 if data[i] == _SYNC[self.synced] else (1 if data[i] == _SYNC[0] else 0)
                i += 1
                if self.synced == 4:
                    if i + 4 <= n:
                        step, pred = struct.unpack("<hh", data[i:i + 4])
                        self.dec.reset(pred, step)
                    i += 4
                    self.counter = 1000
            if self.synced < 4:
                break
            take = min(n - i, self.counter)
            if take > 0:
                out.append(self.dec.decode(data[i:i + take]))
                i += take
                self.counter -= take
            if self.counter <= 0:
                self.synced = 0
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


class OpenWebRXSource(Source):
    def __init__(self, url: str, client_name: str = "listening-post"):
        super().__init__()
        if not url:
            raise BadParam("openwebrx station needs params.url")
        self.url = url.rstrip("/")
        self.ident = client_name
        self._ws = None
        self._ring = SampleRing(AUDIO_RATE * 60)
        self._fft_lock = threading.Condition()
        self._fft_rows: list[np.ndarray] = []
        self._fft_dec = ImaAdpcmDecoder()
        self._audio_dec = AdpcmSyncDecoder()
        self.config: dict = {}
        self.profiles: list[dict] = []
        self.clients: int | None = None
        self.smeter: float | None = None
        self._running = False
        self._reader: threading.Thread | None = None
        self._err: Exception | None = None
        self.mode = "usb"
        self.passband = (300, 2700)
        self.dial_hz: int | None = None
        self._send_lock = threading.Lock()
        self.caps = Capabilities(kind="openwebrx", provides_iq=False, provides_audio=True, provides_wideband_fft=True,
                                 sample_rate=AUDIO_RATE, min_hz=0, max_hz=0, retunable=True, public=True,
                                 notes=["remote public receiver: audio is demodulated by the server",
                                        "wideband view is the current profile's FFT; changing profile is refused "
                                        "while other listeners are connected"])

    # ------------------------------------------------------------------ lifecycle
    def open(self) -> None:
        from websockets.sync.client import connect

        ws_url = self.url.replace("https://", "wss://").replace("http://", "ws://") + "/ws/"
        try:
            self._ws = connect(ws_url, open_timeout=8, close_timeout=2, max_size=2**23,
                               user_agent_header=self.ident).__enter__()
        except Exception as e:
            raise UpstreamUnavailable(f"cannot open OpenWebRX at {self.url}: {type(e).__name__}: {e}") from None
        self._send_text(f"SERVER DE CLIENT client={self.ident} type=receiver")
        self._send({"type": "connectionproperties", "params": {"output_rate": AUDIO_RATE, "hd_output_rate": 48_000}})
        self._send({"type": "dspcontrol", "action": "start"})
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not ("center_freq" in self.config and "samp_rate" in self.config):
            self._handle(self._recv(1.0))
        if "center_freq" not in self.config:
            self.close()
            raise UpstreamUnavailable("OpenWebRX sent no receiver configuration", received=list(self.config)[:20])
        if self.clients is not None and self.config.get("max_clients") and self.clients > self.config["max_clients"]:
            self.close()
            raise EtiquetteLimit("OpenWebRX is full", hint="pick another receiver from find_receivers")
        self._update_caps()
        self._running = True
        self._reader = threading.Thread(target=self._read_loop, name=f"owrx-{self.url}", daemon=True)
        self._reader.start()
        self.opened_at = time.time()
        self.tune(int(self.config.get("start_freq") or self.config["center_freq"]))

    def close(self) -> None:
        self._running = False
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
        if self._reader is not None:
            self._reader.join(timeout=3)
            self._reader = None
        self._ws = None

    # ------------------------------------------------------------------ protocol
    def _send_text(self, text: str) -> None:
        with self._send_lock:
            self._ws.send(text)

    def _send(self, obj: dict) -> None:
        self._send_text(json.dumps(obj))

    def _recv(self, timeout: float):
        try:
            return self._ws.recv(timeout=timeout)
        except TimeoutError:
            return None

    def _handle(self, m) -> None:
        if m is None:
            return
        if isinstance(m, str):
            if not m.startswith("{"):
                return
            d = json.loads(m)
            t, v = d.get("type"), d.get("value")
            if t == "config" and isinstance(v, dict):
                self.config.update(v)
                if "center_freq" in v or "samp_rate" in v:
                    self._update_caps()
            elif t == "profiles" and isinstance(v, list):
                self.profiles = v
            elif t == "clients":
                self.clients = int(v)
            elif t == "smeter":
                self.smeter = float(v)
            return
        if not m:
            return
        kind, body = m[0], m[1:]
        if kind == 1:
            if self.config.get("fft_compression") == "adpcm":
                self._fft_dec.reset()
                row = self._fft_dec.decode(body)[FFT_PAD:] * 32768.0 / 100.0
            else:
                row = np.frombuffer(body[: len(body) // 4 * 4], dtype="<f4").astype(np.float32)
            with self._fft_lock:
                self._fft_rows.append(row)
                self._fft_rows = self._fft_rows[-200:]
                self._fft_lock.notify_all()
        elif kind == 2:
            if self.config.get("audio_compression") == "adpcm":
                a = self._audio_dec.decode(body)
            else:
                a = np.frombuffer(body[: len(body) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
            self._ring.write(a.astype(np.complex64))  # real audio in the I channel

    def _read_loop(self) -> None:
        try:
            while self._running:
                self._handle(self._recv(1.0))
        except Exception as e:
            if self._running:
                err = e if hasattr(e, "to_dict") else UpstreamUnavailable(f"OpenWebRX stream ended: {type(e).__name__}: {e}")
                self._err = err
                self._ring.fail(err)
        finally:
            self._running = False

    def _update_caps(self) -> None:
        c, sr = float(self.config.get("center_freq", 0)), float(self.config.get("samp_rate", 0))
        self.center_hz = int(c)
        self.caps.min_hz, self.caps.max_hz = int(c - sr / 2), int(c + sr / 2)

    # ------------------------------------------------------------------ control
    def _alive(self) -> None:
        if self._err is not None:
            raise self._err
        if self._ws is None:
            raise UpstreamUnavailable("OpenWebRX station is closed", hint="reopen the station")

    def tune(self, center_hz: int) -> int:
        """Set our demodulator's dial frequency (inside the current profile)."""
        self._alive()
        f = int(center_hz)
        if not self.caps.min_hz <= f <= self.caps.max_hz:
            self._change_profile(f)
        self.dial_hz = f
        self._dsp()
        self._settle_until = self._ring.written + int(0.5 * AUDIO_RATE)
        return f

    def _change_profile(self, f: int) -> None:
        raise EtiquetteLimit(
            f"{f} Hz is outside this OpenWebRX profile ({self.caps.min_hz}–{self.caps.max_hz} Hz)",
            hint="changing profile retunes the shared SDR for every listener; pick a receiver whose current "
                 "profile covers the frequency (profiles: " + ", ".join(p.get("name", "?") for p in self.profiles[:8]) + ")")

    def set_mode(self, mode: str, low_hz: int, high_hz: int) -> None:
        m = MODES.get(mode.lower())
        if m is None:
            raise BadParam(f"OpenWebRX has no {mode} mode")
        self.mode = m
        if m == "usb":
            lo, hi = 200, max(300, high_hz if high_hz > 0 else 2800)
        elif m == "lsb":
            lo, hi = -max(300, -low_hz if low_hz < 0 else 2800), -200
        else:
            lo, hi = low_hz, high_hz
        self.passband = (int(lo), int(hi))
        if self._ws is not None and self.dial_hz is not None:
            self._dsp()

    def _dsp(self) -> None:
        self._send({"type": "dspcontrol", "params": {"mod": self.mode, "low_cut": self.passband[0],
                                                     "high_cut": self.passband[1],
                                                     "offset_freq": int(self.dial_hz - self.center_hz),
                                                     "squelch_level": -150}})

    # ------------------------------------------------------------------ data
    def capture_audio(self, n: int, timeout_s: float = 10.0) -> np.ndarray:
        self._alive()
        skip = max(0, getattr(self, "_settle_until", 0) - self._ring.written)
        x = self._ring.capture(n, timeout_s + (n + skip) / AUDIO_RATE, skip=skip)
        return x.real.astype(np.float32)

    def capture_iq(self, n: int, timeout_s: float = 10.0) -> np.ndarray:
        raise CapabilityMissing("OpenWebRX provides demodulated audio, not I/Q",
                                hint="analysis runs on the audio passband (degraded); decoders work on audio")

    def wideband_spectrum(self, start_hz: int, stop_hz: int, frames: int = 20, timeout_s: float = 20.0):
        self._alive()
        lo, hi = self.caps.min_hz, self.caps.max_hz
        if stop_hz <= lo or start_hz >= hi:
            raise BadParam(f"range is outside this OpenWebRX profile ({lo}–{hi} Hz)")
        with self._fft_lock:
            have = len(self._fft_rows)
            deadline = time.monotonic() + timeout_s
            while len(self._fft_rows) < have + frames and time.monotonic() < deadline:
                self._fft_lock.wait(0.5)
            rows = self._fft_rows[have:have + frames] or self._fft_rows[-frames:]
        if not rows:
            raise UpstreamUnavailable("OpenWebRX delivered no waterfall frames")
        n = min(len(r) for r in rows)
        arr = np.array([r[:n] for r in rows])
        sr = float(self.config["samp_rate"])
        freqs = self.center_hz - sr / 2 + (np.arange(n) + 0.5) * sr / n
        return freqs, arr, {"span_hz": sr, "rbw_hz": sr / n, "profile": self.config.get("profile_id"),
                            "clipped_to_profile": bool(start_hz < lo or stop_hz > hi)}

    def status(self) -> dict:
        d = super().status()
        d.update(url=self.url, dial_hz=self.dial_hz, mode=self.mode, clients=self.clients, smeter=self.smeter,
                 profile_span_hz=[self.caps.min_hz, self.caps.max_hz], stream_alive=bool(self._running))
        return d

    def clock(self) -> float:
        return time.time()
