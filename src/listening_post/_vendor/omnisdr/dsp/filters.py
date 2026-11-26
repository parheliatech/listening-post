from __future__ import annotations

import numpy as np
from scipy import signal

from listening_post._vendor.omnisdr.core.models import AGCMode


class ComplexBandpassFilter:
    """Filtro paso banda complejo (asimetrico para USB/LSB o simetrico para AM/FM)."""

    def __init__(self, sample_rate: int = 48_000, num_taps: int = 129) -> None:
        self.sample_rate = sample_rate
        self.num_taps = num_taps
        self._low_hz = -5000
        self._high_hz = 5000
        self._taps = np.array([1.0 + 0j], dtype=np.complex64)
        self._zi = np.zeros(num_taps - 1, dtype=np.complex64)
        self.design(-5000, 5000)

    def design(self, low_hz: int, high_hz: int, sample_rate: int | None = None) -> None:
        if sample_rate is not None and sample_rate > 0:
            self.sample_rate = sample_rate
        nyq = self.sample_rate * 0.5
        low = max(-nyq * 0.95, min(nyq * 0.95, float(low_hz)))
        high = max(-nyq * 0.95, min(nyq * 0.95, float(high_hz)))
        if high <= low + 50:
            high = low + 50
        self._low_hz = int(low)
        self._high_hz = int(high)

        bw = high - low
        center = 0.5 * (high + low)
        cutoff = min(0.49, max(0.002, (bw * 0.5) / self.sample_rate))
        lp_taps = signal.firwin(self.num_taps, cutoff * 2.0, window="hann")
        n = np.arange(self.num_taps) - (self.num_taps - 1) / 2.0
        shift = np.exp(1j * 2.0 * np.pi * (center / self.sample_rate) * n)
        self._taps = (lp_taps * shift).astype(np.complex64)
        self._zi = np.zeros(self.num_taps - 1, dtype=np.complex64)

    def process(self, iq: np.ndarray) -> np.ndarray:
        if len(iq) == 0:
            return iq
        out, self._zi = signal.lfilter(self._taps, [1.0], iq, zi=self._zi)
        return out.astype(np.complex64, copy=False)


class AGCProcessor:
    """Control Automático de Ganancia con ataque rápido y decaimiento configurable."""

    def __init__(self, sample_rate: int = 48_000) -> None:
        self.sample_rate = sample_rate
        self.gain = 1.0
        self.envelope = 1e-4

    def process(self, audio: np.ndarray, mode: AGCMode, manual_gain_db: float = 20.0) -> np.ndarray:
        if len(audio) == 0:
            return audio
        if mode == AGCMode.OFF:
            lin = 10.0 ** (manual_gain_db / 20.0)
            return np.tanh(audio * lin * 0.25).astype(np.float32)

        decay_sec = {
            AGCMode.FAST: 0.08,
            AGCMode.MEDIUM: 0.35,
            AGCMode.SLOW: 1.10,
        }[mode]

        block_peak = float(np.max(np.abs(audio))) + 1e-7
        alpha_attack = 0.45
        alpha_decay = min(1.0, len(audio) / (self.sample_rate * decay_sec))

        if block_peak > self.envelope:
            self.envelope += alpha_attack * (block_peak - self.envelope)
        else:
            self.envelope += alpha_decay * (block_peak - self.envelope)

        target_gain = min(250.0, 0.35 / max(self.envelope, 1e-5))
        self.gain += 0.35 * (target_gain - self.gain)
        return np.clip(audio * self.gain, -0.95, 0.95).astype(np.float32)


class NoiseBlanker:
    """Supresor de pulsos impulsivos (Noise Blanker) en dominio I/Q."""

    def process(self, iq: np.ndarray, threshold_sigma: float = 4.0) -> np.ndarray:
        if len(iq) == 0:
            return iq
        mag = np.abs(iq)
        med = float(np.median(mag)) + 1e-9
        limit = med * threshold_sigma
        mask = mag > limit
        if np.any(mask):
            out = iq.copy()
            out[mask] = 0.0 + 0.0j
            return out
        return iq


class SpectralDNR:
    """Reducción de ruido digital por sustracción espectral suave (OLA)."""

    def __init__(self) -> None:
        self.noise_floor: np.ndarray | None = None

    def process(self, audio: np.ndarray, strength: float = 0.45) -> np.ndarray:
        n = len(audio)
        if n < 64:
            return audio
        win = signal.windows.tukey(n, alpha=0.12).astype(np.float32)
        spec = np.fft.rfft(audio * win)
        mag = np.abs(spec)
        if self.noise_floor is None or len(self.noise_floor) != len(mag):
            self.noise_floor = mag.copy()
        else:
            self.noise_floor = 0.92 * self.noise_floor + 0.08 * np.minimum(mag, self.noise_floor * 1.4)

        gain = np.maximum(0.12, 1.0 - strength * (self.noise_floor / (mag + 1e-7)))
        # Aplicar ganancia suavizada y conservar amplitud continua sin desvanecer bordes
        cleaned = np.fft.irfft(np.fft.rfft(audio) * gain, n=n).astype(np.float32)
        return cleaned


class AutoNotchFilter:
    """Filtro Auto-Notch espectral para eliminar portadoras heterodinas constantes."""

    def process(self, audio: np.ndarray) -> np.ndarray:
        n = len(audio)
        if n < 64:
            return audio
        spec = np.fft.rfft(audio)
        mag = np.abs(spec)
        med = float(np.median(mag)) + 1e-7
        peaks = mag > (med * 6.5)
        if np.any(peaks):
            # Atenuar bins con tonos estrechos persistentes
            spec[peaks] *= 0.05
            return np.fft.irfft(spec, n=n).astype(np.float32)
        return audio
