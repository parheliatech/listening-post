"""Replay of a recorded I/Q file (cu8 / cs16 / cf32) or 12 kHz WAV audio. Fixed centre, loops by default."""
from __future__ import annotations

import time
import wave
from pathlib import Path

import numpy as np

from listening_post.errors import BadParam, CapabilityMissing
from listening_post.sources.base import Capabilities, Source


def load_iq(path: Path, fmt: str) -> np.ndarray:
    if fmt == "cu8":
        raw = np.fromfile(path, dtype=np.uint8).astype(np.float32)
        return ((raw[0::2] - 127.5) + 1j * (raw[1::2] - 127.5)).astype(np.complex64) / 127.5
    if fmt == "cs16":
        raw = np.fromfile(path, dtype="<i2").astype(np.float32)
        return (raw[0::2] + 1j * raw[1::2]).astype(np.complex64) / 32768
    if fmt == "cf32":
        return np.fromfile(path, dtype=np.complex64)
    raise BadParam(f"unknown I/Q format {fmt!r}", hint="cu8, cs16 or cf32")


class FileSource(Source):
    def __init__(self, path: str, center_hz: int | None = None, sample_rate: int | None = None,
                 fmt: str | None = None, loop: bool = True):
        super().__init__()
        self.path = Path(path).expanduser()
        if not self.path.exists():
            raise BadParam(f"file not found: {self.path}")
        self.loop = loop
        self._pos = 0
        suffix = self.path.suffix.lower().lstrip(".")
        if suffix == "wav":
            with wave.open(str(self.path)) as w:
                rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
                raw = w.readframes(w.getnframes())
            if width != 2:
                raise BadParam("only 16-bit WAV is supported")
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
            if ch == 2:
                self._iq = (x[0::2] + 1j * x[1::2]).astype(np.complex64)
                self._audio = None
            else:
                self._iq, self._audio = None, x
            sr = rate
        else:
            if sample_rate is None or center_hz is None:
                raise BadParam("I/Q files need center_hz and sample_rate")
            self._iq, self._audio = load_iq(self.path, fmt or suffix), None
            sr = int(sample_rate)
        self.center_hz = int(center_hz or 0)
        self.caps = Capabilities(kind="file", provides_iq=self._iq is not None, provides_audio=self._audio is not None,
                                 provides_wideband_fft=False, sample_rate=sr, min_hz=self.center_hz - sr // 2,
                                 max_hz=self.center_hz + sr // 2, retunable=False, usable_fraction=0.9,
                                 notes=[f"replay of {self.path.name}"])

    def open(self) -> None:
        self.opened_at = time.time()

    def close(self) -> None:
        pass

    def tune(self, center_hz: int) -> int:
        return self.center_hz  # fixed centre; tools tune inside the recorded span

    def clock(self) -> float:
        return self._pos / self.caps.sample_rate

    def wait_until(self, t: float) -> None:
        pass  # replay: decode whatever the file holds from the current position

    @property
    def realtime(self) -> bool:
        return False

    def _take(self, arr: np.ndarray, n: int) -> np.ndarray:
        out = []
        while n > 0:
            if self._pos >= len(arr):
                if not self.loop:
                    break
                self._pos = 0
            k = min(n, len(arr) - self._pos)
            out.append(arr[self._pos:self._pos + k])
            self._pos += k
            n -= k
        return np.concatenate(out) if out else arr[:0]

    def capture_iq(self, n: int, timeout_s: float = 10.0) -> np.ndarray:
        if self._iq is None:
            raise CapabilityMissing("this file holds audio, not I/Q")
        x = self._take(self._iq, n)
        self.last_clip_ratio = float(np.mean((np.abs(x.real) > 0.99) | (np.abs(x.imag) > 0.99))) if len(x) else 0.0
        return x

    def capture_audio(self, n: int, timeout_s: float = 10.0) -> np.ndarray:
        if self._audio is None:
            raise CapabilityMissing("this file holds I/Q, not audio")
        return self._take(self._audio, n)
