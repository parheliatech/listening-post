"""Multi-pass FT8 decoder built on the vendored OmniSDR FtxDecoder.

Each pass decodes, then regenerates every newly decoded signal as a GFSK waveform,
estimates its slowly-varying complex amplitude against the received audio and
subtracts it (the WSJT-X `subtractft8` approach). Weaker signals hidden under
stronger ones become decodable on the next pass.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.special import erf

from listening_post._vendor.omnisdr.dsp import ftx_decoder as fx

RATE = 12_000
NSPS = 1920  # samples per symbol (0.16 s)
TONE_HZ = RATE / NSPS  # 6.25 Hz
_DATA_SLOTS = np.array([s for s in range(79) if not (s < 7 or 36 <= s < 43 or s >= 72)])


@dataclass
class Ft8Decode:
    message: str
    freq_hz: float  # audio frequency of tone 0
    dt_s: float  # start time relative to start of the audio window
    snr_db: int
    pass_no: int


def _gfsk_pulse(bt: float, n_sym: int = 3) -> np.ndarray:
    t = (np.arange(n_sym * NSPS) - n_sym * NSPS / 2 + 0.5) / NSPS
    k = np.pi * np.sqrt(2.0 / np.log(2.0))
    return 0.5 * (erf(k * bt * (t + 0.5)) - erf(k * bt * (t - 0.5)))


_PULSE = _gfsk_pulse(2.0)


def ft8_phase(tones: np.ndarray, f0_hz: float) -> np.ndarray:
    """Phase trajectory (radians) of an FT8 GFSK signal with tone-0 frequency f0, length 79*NSPS."""
    n = len(tones)
    # Frequency (in tone units) per sample: impulses at symbol starts convolved with the GFSK pulse.
    # One padding symbol at each end; real symbol 0 starts 2*NSPS into the full convolution.
    seq = np.concatenate([[tones[0]], tones, [tones[-1]]]).astype(np.float64)
    up = np.zeros((n + 2) * NSPS)
    up[np.arange(n + 2) * NSPS] = seq
    freq_tones = signal.fftconvolve(up, _PULSE, mode="full")[2 * NSPS : 2 * NSPS + n * NSPS]
    dphi = (2 * np.pi / NSPS) * freq_tones + 2 * np.pi * f0_hz / RATE
    return np.cumsum(dphi)


def _tones_from_bits(bits77: np.ndarray) -> np.ndarray:
    return fx.encode_ft8_tones(bits77.astype(np.uint8))


_DEC = 40  # 12 kHz → 300 Hz for the fine alignment search
_LP = signal.firwin(161, 80.0, fs=RATE)


def _refine(x: np.ndarray, tones: np.ndarray, f0: float, start: int) -> tuple[float, int]:
    """Fine search of f0 (±1.6 Hz, 0.2 Hz) and start (±60 ms, 3.3 ms) on a decimated baseband copy."""
    n = 79 * NSPS
    lo, hi = max(0, start - 960), min(len(x), start + n + 960)
    k = np.arange(lo, hi)
    xb = signal.lfilter(_LP, 1.0, x[lo:hi] * np.exp(-2j * np.pi * f0 * k / RATE))
    xb = np.roll(xb, -80)[::_DEC]  # undo FIR group delay, decimate
    base = np.exp(1j * ft8_phase(tones, 0.0)[::_DEC])
    tb = np.arange(len(base)) * _DEC / RATE
    best = (-1.0, f0, start)
    for df in np.arange(-1.6, 1.61, 0.2):
        ref = np.conj(base * np.exp(2j * np.pi * df * tb))
        for ds in range(-720, 721, _DEC):
            s0 = (start + ds - lo) // _DEC
            a, b = max(0, s0), min(len(xb), s0 + len(ref))
            if b - a < len(ref) // 2:
                continue
            c = abs(np.dot(xb[a:b], ref[a - s0 : b - s0]))
            if c > best[0]:
                best = (c, f0 + df, start + ds)
    return best[1], best[2]


def subtract(x: np.ndarray, tones: np.ndarray, f0: float, start: int) -> np.ndarray:
    """Subtract one FT8 signal from real audio x (in place on a copy) using LP-filtered amplitude estimation."""
    n = 79 * NSPS
    ph = ft8_phase(tones, f0)
    a, b = max(0, start), min(len(x), start + n)
    if b <= a:
        return x
    seg_ph = ph[a - start : b - start]
    ref = np.exp(1j * seg_ph)
    prod = x[a:b] * np.conj(ref)
    nfilt = 4000
    win = np.sin(np.pi * np.arange(nfilt) / nfilt) ** 2
    win /= win.sum()
    amp = signal.fftconvolve(prod, win, mode="same")
    # edge correction: normalize by the window coverage near segment ends
    cov = signal.fftconvolve(np.ones(len(prod)), win, mode="same")
    amp /= np.maximum(cov, 1e-3)
    y = x.copy()
    y[a:b] -= 2.0 * np.real(amp * ref)
    return y


class MultiPassFt8:
    def __init__(self, passes: int = 3, max_candidates: int = 100):
        self.passes = passes
        self.max_candidates = max_candidates
        self._dec = fx.FtxDecoder()

    def _decode_once(self, audio: np.ndarray, seen: set[str]) -> list[tuple[Ft8Decode, np.ndarray, float]]:
        d = self._dec
        t_osr, f_osr = 2, 2
        wf = d._compute_spectrogram(audio.astype(np.float32), nsps=NSPS, time_osr=t_osr, freq_osr=f_osr)
        if wf.size == 0:
            return []
        cands = d._find_costas_candidates_8fsk(
            wf, (fx.FT8_COSTAS,) * 3, df_hz=TONE_HZ, dt_step_s=NSPS / RATE / t_osr,
            max_candidates=self.max_candidates,
        )
        out = []
        for sc, t0, t_sub, f_sub, f_bin in cands:
            plane = wf[:, t_sub, f_sub, :]
            sym_db = plane[t0 + _DATA_SLOTS, f_bin : f_bin + 8]
            llr = d._normalize_llr(d._llr_8fsk(sym_db, gray_decode=True))
            cw = fx.decode_ldpc_bp(llr, fx._MAT_91, max_iters=22)
            if cw is None or not np.any(cw):
                continue
            a91 = cw[:91]
            if not fx.check_crc14_ftx(a91):
                continue
            msg = fx.unpack_ftx_message(a91[:77], d._hash_table)
            if not msg or msg in seen:
                continue
            seen.add(msg)
            f0 = (f_bin + f_sub / f_osr) * TONE_HZ
            dt = (t0 + t_sub / t_osr) * NSPS / RATE
            out.append((Ft8Decode(msg, f0, dt, 0, 0), a91[:77].copy(), float(sc)))
        return out

    def decode(self, audio_12k: np.ndarray) -> list[Ft8Decode]:
        x = np.asarray(audio_12k, dtype=np.float64)
        x = x - x.mean()
        seen: set[str] = set()
        results: list[Ft8Decode] = []
        for p in range(1, self.passes + 1):
            found = self._decode_once(x, seen)
            if not found:
                break
            for dec, bits, _sc in found:
                tones = _tones_from_bits(bits)
                f0, start = _refine(x, tones, dec.freq_hz, int(round(dec.dt_s * RATE)))
                dec.freq_hz, dec.dt_s, dec.pass_no = f0, start / RATE, p
                dec.snr_db = _estimate_snr(x, tones, f0, start)
                x = subtract(x, tones, f0, start)
                results.append(dec)
        return results


def _estimate_snr(x: np.ndarray, tones: np.ndarray, f0: float, start: int) -> int:
    """WSJT-X style SNR in 2500 Hz: signal power from the matched tone vs. median noise per 6.25 Hz bin."""
    n = 79 * NSPS
    a, b = max(0, start), min(len(x), start + n)
    if b - a < NSPS * 10:
        return -24
    ph = ft8_phase(tones, f0)[a - start : b - start]
    amp = np.abs(np.mean(x[a:b] * np.exp(-1j * ph))) * 2
    sig_p = amp**2 / 2
    f, pxx = signal.welch(x, RATE, nperseg=NSPS)
    noise_per_hz = float(np.median(pxx[(f > 200) & (f < 3000)])) / 2  # one-sided → per Hz approx
    snr = 10 * np.log10(max(sig_p, 1e-20) / (noise_per_hz * 2500 + 1e-20))
    return int(np.clip(round(snr), -30, 30))
