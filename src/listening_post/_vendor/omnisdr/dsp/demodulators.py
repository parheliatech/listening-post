from __future__ import annotations

import numpy as np

from listening_post._vendor.omnisdr.core.models import DemodMode


class DemodulatorBank:
    """Conjunto de demoduladores DSP vectorizados para muestras I/Q complejas."""

    def __init__(self, sample_rate: int = 48_000) -> None:
        self.sample_rate = sample_rate
        self._prev_iq: complex = 0.0 + 0.0j
        self._dc_state: float = 0.0
        self._sam_phase: float = 0.0
        self._sam_freq: float = 0.0
        self._cw_phase: float = 0.0
        self._wfm_deemph_state: float = 0.0

    def demodulate(self, iq: np.ndarray, mode: DemodMode, cw_pitch_hz: int = 700) -> np.ndarray:
        if len(iq) == 0:
            return np.empty(0, dtype=np.float32)

        if mode == DemodMode.AM:
            env = np.abs(iq)
            return self._dc_block(env)

        if mode == DemodMode.SAM:
            # PLL simplificado de 2o orden para Synchronous AM
            out = np.empty(len(iq), dtype=np.float32)
            phase = self._sam_phase
            freq = self._sam_freq
            alpha = 0.04
            beta = 0.0015
            for i, sample in enumerate(iq):
                ref = np.exp(-1j * phase)
                prod = sample * ref
                err = float(np.angle(prod))
                freq += beta * err
                phase += freq + alpha * err
                out[i] = float(np.real(prod))
            self._sam_phase = float(np.mod(phase, 2.0 * np.pi))
            self._sam_freq = freq
            return self._dc_block(out)

        if mode in (DemodMode.USB, DemodMode.LSB):
            # Como el filtro paso banda complejo ya aisló la banda lateral deseada,
            # la parte real recupera directamente el audio SSB.
            return np.real(iq).astype(np.float32)

        if mode == DemodMode.CW:
            # Batido BFO configurable (pitch)
            n = np.arange(len(iq), dtype=np.float64)
            phases = self._cw_phase + 2.0 * np.pi * (cw_pitch_hz / self.sample_rate) * n
            self._cw_phase = float(np.mod(phases[-1] + 2.0 * np.pi * (cw_pitch_hz / self.sample_rate), 2.0 * np.pi))
            bfo = np.exp(1j * phases)
            return np.real(iq * bfo).astype(np.float32)

        if mode in (DemodMode.NFM, DemodMode.WFM):
            # Discriminador polar: angle(x[n] * conj(x[n-1]))
            padded = np.empty(len(iq) + 1, dtype=np.complex64)
            padded[0] = self._prev_iq
            padded[1:] = iq
            self._prev_iq = complex(iq[-1])
            dem = np.angle(padded[1:] * np.conj(padded[:-1])).astype(np.float32)
            if mode == DemodMode.WFM:
                # De-énfasis 50us IIR simple
                alpha = 0.25
                out = np.empty_like(dem)
                st = self._wfm_deemph_state
                for i in range(len(dem)):
                    st = st + alpha * (dem[i] - st)
                    out[i] = st
                self._wfm_deemph_state = st
                return out * 0.65
            return dem * 0.55

        # RAW I/Q -> Canal real para escucha directa
        return np.real(iq).astype(np.float32)

    def _dc_block(self, x: np.ndarray) -> np.ndarray:
        """Filtro DC blocker rápido para portadora AM."""
        mean_val = float(np.mean(x))
        self._dc_state = 0.85 * self._dc_state + 0.15 * mean_val
        return (x - self._dc_state).astype(np.float32)
