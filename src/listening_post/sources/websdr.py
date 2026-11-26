"""PA3FWM WebSDR source (Phase 4b): server-demodulated audio over /~~stream (vendored OmniSDR client).

Headless: bands come from the server's tmp/bandinfo.js; tuning and mode are /~~param commands on the
stream socket. Audio only (no I/Q, no waterfall data), so scanning is not available; listen, analyze
(degraded) and decode work.
"""
from __future__ import annotations

import re
import threading
import time
import urllib.request

import numpy as np

from listening_post.errors import BadParam, CapabilityMissing, UpstreamUnavailable
from listening_post.sources.base import Capabilities, SampleRing, Source

# /~~param mode numbers: 0 = SSB/CW (sideband from the lo/hi signs), 1 = AM, 4 = FM
_MODE = {"usb": (0, 0.3, 2.7), "lsb": (0, -2.7, -0.3), "cw": (0, 0.5, 1.0), "am": (1, -4.0, 4.0),
         "nfm": (4, -6.0, 6.0), "wfm": (4, -6.0, 6.0)}


def parse_bandinfo(js: str) -> list[dict]:
    bands = []
    for m in re.finditer(r"\{\s*centerfreq:\s*([\d.]+),\s*samplerate:\s*([\d.]+),.*?name:\s*'([^']*)'", js, re.S):
        c, sr = float(m.group(1)), float(m.group(2))
        bands.append({"index": len(bands), "name": m.group(3), "center_khz": c, "lo_hz": int((c - sr / 2) * 1e3),
                      "hi_hz": int((c + sr / 2) * 1e3)})
    return bands


class WebSDRSource(Source):
    def __init__(self, url: str, client_name: str = "listening-post", fetch=None, stream_factory=None):
        super().__init__()
        if not url:
            raise BadParam("websdr station needs params.url")
        self.url = url.rstrip("/") + "/"
        self.ident = client_name
        self._fetch = fetch or self._http
        self._factory = stream_factory
        self.bands: list[dict] = []
        self._ring = SampleRing(8_000 * 60)
        self._stream = None
        self._rate = 8_000
        self._rate_seen = threading.Event()
        self.mode, self.band = "usb", 0
        self.caps = Capabilities(kind="websdr", provides_iq=False, provides_audio=True, provides_wideband_fft=False,
                                 sample_rate=8_000, min_hz=0, max_hz=0, public=True,
                                 notes=["remote public receiver: audio is demodulated by the server (8 kHz)"])

    def _http(self, url: str) -> str:
        req = urllib.request.Request(url, headers={"User-Agent": self.ident})
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.read().decode("utf-8", errors="replace")

    def open(self) -> None:
        try:
            self.bands = parse_bandinfo(self._fetch(self.url + "tmp/bandinfo.js"))
        except Exception as e:
            raise UpstreamUnavailable(f"cannot read the WebSDR band list at {self.url}: {e}") from None
        if not self.bands:
            raise UpstreamUnavailable("WebSDR band list is empty or in an unknown format")
        self.caps.min_hz = min(b["lo_hz"] for b in self.bands)
        self.caps.max_hz = max(b["hi_hz"] for b in self.bands)
        if self._factory is not None:
            self._stream = self._factory(self.url, self._on_audio)
        else:
            from listening_post._vendor.omnisdr.network.websdr_audio import WebSDRNativeAudioStream
            self._stream = WebSDRNativeAudioStream(self.url, self._on_audio)
            self._stream.client_name = self.ident
            self._stream.max_failures = 5
        b = self.bands[0]
        self.center_hz = int(b["center_khz"] * 1e3)
        m, lo, hi = _MODE["usb"]
        self._stream.start(self.center_hz / 1e3, 0, lo, hi, m)
        if not self._rate_seen.wait(12):
            self.close()
            raise UpstreamUnavailable("WebSDR sent no audio", hint="the server may be full or down")
        self.opened_at = time.time()

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream = None

    def _on_audio(self, samples: np.ndarray, rate: int) -> None:
        if rate and rate != self._rate:
            self._rate = int(rate)
            self.caps.sample_rate = int(rate)
        self._rate_seen.set()
        a = np.asarray(samples, dtype=np.float32)
        if a.size and np.abs(a).max() > 2:  # int16-scaled samples
            a = a / 32768.0
        self._ring.write(a.astype(np.complex64))

    def tune(self, center_hz: int) -> int:
        f = int(center_hz)
        band = next((b for b in self.bands if b["lo_hz"] <= f <= b["hi_hz"]), None)
        if band is None:
            raise BadParam(f"{f} Hz is outside this WebSDR's bands",
                           hint=", ".join(f"{b['name']} {b['lo_hz'] / 1e6:.3f}–{b['hi_hz'] / 1e6:.3f} MHz" for b in self.bands))
        self.band = band["index"]
        self.center_hz = f
        m, lo, hi = _MODE.get(self.mode, _MODE["usb"])
        self._stream.send_params(freq_khz=f / 1e3, band=self.band, lo_khz=lo, hi_khz=hi, mode=m)
        self._settle_until = self._ring.written + int(0.7 * self._rate)
        return f

    def set_mode(self, mode: str, low_hz: int, high_hz: int) -> None:
        if mode.lower() not in _MODE:
            raise BadParam(f"WebSDR has no {mode} mode")
        self.mode = mode.lower()
        if self._stream is not None:
            m, lo, hi = _MODE[self.mode]
            self._stream.send_params(lo_khz=lo, hi_khz=hi, mode=m)

    def capture_audio(self, n: int, timeout_s: float = 10.0) -> np.ndarray:
        if getattr(self._stream, "failed", False):
            raise UpstreamUnavailable("WebSDR stream gave up after repeated failures", hint="reopen the station later")
        skip = max(0, getattr(self, "_settle_until", 0) - self._ring.written)
        return self._ring.capture(n, timeout_s + (n + skip) / self._rate, skip=skip).real.astype(np.float32)

    def capture_iq(self, n: int, timeout_s: float = 10.0):
        raise CapabilityMissing("WebSDR provides demodulated audio, not I/Q")

    def status(self) -> dict:
        d = super().status()
        d.update(url=self.url, mode=self.mode, band=self.bands[self.band]["name"] if self.bands else None,
                 bands=[{k: b[k] for k in ("name", "lo_hz", "hi_hz")} for b in self.bands], audio_rate=self._rate)
        return d

    def clock(self) -> float:
        return time.time()
