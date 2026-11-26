"""Source abstraction (SPEC §2): one source per station; tools capture fresh samples from it."""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field

import numpy as np

from listening_post.errors import CapabilityMissing, Timeout


@dataclass
class Capabilities:
    kind: str
    provides_iq: bool
    provides_audio: bool
    provides_wideband_fft: bool
    sample_rate: int  # I/Q rate (or audio rate for audio-only sources)
    min_hz: int
    max_hz: int
    retunable: bool = True
    usable_fraction: float = 0.8  # central fraction of the I/Q span free of filter roll-off
    gain_steps_db: list[float] = field(default_factory=list)
    public: bool = False  # a shared public receiver (etiquette limits apply)
    gps_timestamps: bool = False
    has_dc_spike: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class SampleRing:
    """Thread-safe ring of complex64 samples with an absolute write index.

    `capture(n)` returns the next `n` samples written *after* the call, so data that was
    buffered before a retune is never returned.
    """

    def __init__(self, capacity: int):
        self._buf = np.zeros(capacity, dtype=np.complex64)
        self._cap = capacity
        self._w = 0  # absolute number of samples ever written
        self._cond = threading.Condition()
        self.dropped = 0
        self.last_end = 0  # absolute index just past the most recent capture/read
        self._failure: Exception | None = None

    def fail(self, exc: Exception) -> None:
        """Called by the reader thread when the stream dies; wakes waiting captures."""
        with self._cond:
            self._failure = exc
            self._cond.notify_all()

    @property
    def written(self) -> int:
        return self._w

    def write(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.complex64)
        if len(x) > self._cap:
            self.dropped += len(x) - self._cap
            x = x[-self._cap:]
        with self._cond:
            i = self._w % self._cap
            k = min(len(x), self._cap - i)
            self._buf[i:i + k] = x[:k]
            if k < len(x):
                self._buf[: len(x) - k] = x[k:]
            self._w += len(x)
            self._cond.notify_all()

    def capture(self, n: int, timeout_s: float, skip: int = 0) -> np.ndarray:
        if n + skip > self._cap:
            raise ValueError(f"capture of {n + skip} samples exceeds ring capacity {self._cap}")
        with self._cond:
            start = self._w + skip
            end = start + n
            deadline = time.monotonic() + timeout_s
            while self._w < end:
                if self._failure is not None:
                    raise self._failure
                left = deadline - time.monotonic()
                if left <= 0:
                    raise Timeout(f"source delivered {max(0, self._w - start)}/{n} samples in {timeout_s:.1f}s",
                                  hint="the source may be stalled or disconnected; check station_status")
                self._cond.wait(left)
            if self._w - start > self._cap:
                raise Timeout("capture overrun: reader fell behind the ring", hint="retry with a shorter duration")
            idx = np.arange(start, end) % self._cap
            self.last_end = end
            return self._buf[idx].copy()

    def read_at(self, start: int, n: int, timeout_s: float) -> np.ndarray:
        """Samples [start, start+n) by absolute index, waiting for them if needed. Used to continue
        a capture without gaps (`Source.stream_iq`)."""
        if n > self._cap:
            raise ValueError(f"read of {n} samples exceeds ring capacity {self._cap}")
        end = start + n
        with self._cond:
            deadline = time.monotonic() + timeout_s
            while self._w < end:
                if self._failure is not None:
                    raise self._failure
                left = deadline - time.monotonic()
                if left <= 0:
                    raise Timeout(f"source stalled: {max(0, self._w - start)}/{n} samples in {timeout_s:.1f}s",
                                  hint="the source may be stalled or disconnected; check station_status")
                self._cond.wait(left)
            if self._w - start > self._cap:
                raise Timeout("capture overrun: processing fell behind the source",
                              hint="retry with a shorter duration or a lower sample rate")
            idx = np.arange(start, end) % self._cap
            self.last_end = end
            return self._buf[idx].copy()


class Source(ABC):
    caps: Capabilities

    def __init__(self) -> None:
        self.center_hz: int = 0
        self.gain_db: float | None = None  # None = automatic
        self.last_clip_ratio: float = 0.0
        self.opened_at: float | None = None
        self._lock = threading.RLock()

    # lifecycle -------------------------------------------------------------
    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    # control ---------------------------------------------------------------
    @abstractmethod
    def tune(self, center_hz: int) -> int:
        """Retune the source centre; returns the frequency actually set."""

    def set_gain(self, gain_db: float | None) -> float | None:
        raise CapabilityMissing(f"{self.caps.kind} has no gain control")

    def set_mode(self, mode: str, low_hz: int, high_hz: int) -> None:
        """Server-side demodulation mode (remote receivers); I/Q sources ignore it."""

    # data ------------------------------------------------------------------
    def capture_iq(self, n: int, timeout_s: float = 10.0) -> np.ndarray:
        raise CapabilityMissing(f"{self.caps.kind} does not provide I/Q", hint="use listen/decode, which take audio")

    def capture_audio(self, n: int, timeout_s: float = 10.0) -> np.ndarray:
        raise CapabilityMissing(f"{self.caps.kind} does not provide demodulated audio")

    def stream_iq(self, total: int, chunk: int, timeout_s: float = 10.0):
        """Yield `total` contiguous I/Q samples in chunks of `chunk` (the last may be shorter).

        Ring-backed sources continue from the end of the previous chunk by absolute index, so
        processing time between chunks never drops samples; others capture sequentially, which is
        contiguous for replay and simulated sources."""
        ring: SampleRing | None = getattr(self, "_ring", None)
        left = int(total)
        first = True
        while left > 0:
            k = min(chunk, left)
            if first or ring is None:
                x = self.capture_iq(k, timeout_s)
                first = False
            else:
                x = ring.read_at(ring.last_end, k, timeout_s + k / self.caps.sample_rate)
                self._on_samples(x)
            left -= len(x)
            yield x
            if len(x) < k:  # non-looping file ran out
                return

    def _on_samples(self, x: np.ndarray) -> None:
        """Hook for per-block bookkeeping (clip ratio) on streamed samples."""

    def clock(self) -> float:
        """Time of the next sample, seconds. Wall clock for live sources; stream time for virtual ones."""
        return time.time()

    def wait_until(self, t: float) -> None:
        """Let the stream reach time `t` (on this source's clock) before the next capture."""
        dt = t - self.clock()
        if dt > 0:
            time.sleep(dt)

    @property
    def realtime(self) -> bool:
        return True

    def wideband_spectrum(self, start_hz: int, stop_hz: int, frames: int, timeout_s: float = 20.0):
        raise CapabilityMissing(f"{self.caps.kind} has no wideband spectrum stream")

    def status(self) -> dict:
        return {"kind": self.caps.kind, "center_hz": self.center_hz, "gain_db": self.gain_db,
                "last_clip_ratio": round(self.last_clip_ratio, 5)}

    # helpers ---------------------------------------------------------------
    def settle_samples(self) -> int:
        """Samples to discard after a retune before data is valid."""
        return 0

    def nearest_gain(self, gain_db: float) -> float:
        steps = self.caps.gain_steps_db
        if not steps:
            return gain_db
        return min(steps, key=lambda g: abs(g - gain_db))
