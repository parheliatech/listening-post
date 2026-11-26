"""Channelization and demodulation helpers shared by tools (pure NumPy/SciPy, offline on captured blocks)."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal as sps

AUDIO_RATE = 12_000

MODES = ("am", "nfm", "wfm", "usb", "lsb", "cw", "iq")
DEFAULT_BW = {"am": 8_000, "nfm": 12_500, "wfm": 200_000, "usb": 2_800, "lsb": 2_800, "cw": 500, "iq": 10_000}


def _ratio(out_rate: float, in_rate: float) -> tuple[int, int]:
    fr = Fraction(out_rate / in_rate).limit_denominator(2000)
    return fr.numerator, fr.denominator


def channelize(iq: np.ndarray, fs: float, offset_hz: float, out_rate: float, bw_hz: float) -> np.ndarray:
    """Mix `offset_hz` to DC, low-pass to bw/2, resample to out_rate. Returns complex64."""
    n = np.arange(len(iq))
    x = iq * np.exp(-2j * np.pi * offset_hz * n / fs).astype(np.complex64)
    up, down = _ratio(out_rate, fs)
    # resample_poly's own anti-alias filter handles out_rate; add an explicit channel filter for bw
    y = sps.resample_poly(x, up, down)
    if bw_hz / 2 < out_rate / 2 * 0.95:
        taps = sps.firwin(129, bw_hz / 2, fs=out_rate)
        y = sps.lfilter(taps, 1.0, y)
        y = np.concatenate([y[64:], np.zeros(64, dtype=y.dtype)])
    return y.astype(np.complex64)


def _sideband(bb: np.ndarray, rate: float, low: float, high: float) -> np.ndarray:
    """Complex band-pass [low, high] Hz (may be negative), then real part → real audio."""
    mid, half = (low + high) / 2, (high - low) / 2
    n = np.arange(len(bb))
    rot = np.exp(-2j * np.pi * mid * n / rate)
    taps = sps.firwin(255, half, fs=rate)
    y = sps.lfilter(taps, 1.0, bb * rot)
    y = np.concatenate([y[127:], np.zeros(127, dtype=y.dtype)]) / rot
    return (2 * y.real).astype(np.float32)


def demod(bb: np.ndarray, rate: float, mode: str, *, cw_pitch_hz: float = 700.0, bw_hz: float | None = None) -> np.ndarray:
    """Demodulate complex baseband `bb` (carrier/dial at 0 Hz) to real audio at the same rate."""
    mode = mode.lower()
    if mode == "am":
        a = np.abs(bb)
        return (a - a.mean()).astype(np.float32)
    if mode in ("nfm", "wfm"):
        d = np.angle(bb[1:] * np.conj(bb[:-1]))
        d = np.concatenate([[0.0], d])
        if mode == "wfm":  # 75 µs de-emphasis
            a = np.exp(-1.0 / (rate * 75e-6))
            d = sps.lfilter([1 - a], [1, -a], d)
        return d.astype(np.float32)
    if mode == "usb":
        return _sideband(bb, rate, 100.0, (bw_hz or 2_900.0) + 100.0)
    if mode == "lsb":
        return _sideband(bb, rate, -((bw_hz or 2_900.0) + 100.0), -100.0)
    if mode == "cw":
        # carrier at 0 Hz → shift up to the pitch, narrow band-pass
        n = np.arange(len(bb))
        half = (bw_hz or 500.0) / 2
        taps = sps.firwin(255, half, fs=rate)
        y = sps.lfilter(taps, 1.0, bb)
        y = np.concatenate([y[127:], np.zeros(127, dtype=y.dtype)])
        return (2 * np.real(y * np.exp(2j * np.pi * cw_pitch_hz * n / rate))).astype(np.float32)
    raise ValueError(f"unknown mode {mode!r}; one of {MODES}")


def to_audio(iq: np.ndarray, fs: float, offset_hz: float, mode: str, *, bw_hz: float | None = None,
             out_rate: int = AUDIO_RATE) -> np.ndarray:
    """I/Q block → demodulated real audio at out_rate, for a signal `offset_hz` from the I/Q centre."""
    mode = mode.lower()
    bw = bw_hz or DEFAULT_BW.get(mode, 10_000)
    if mode == "wfm":
        mid_rate = 240_000 if fs >= 240_000 else fs
        bb = channelize(iq, fs, offset_hz, mid_rate, min(bw, mid_rate * 0.9))
        a = demod(bb, mid_rate, "wfm")
        a = sps.resample_poly(a, *_ratio(out_rate, mid_rate))
        b, aa = sps.butter(6, 15_000 / (out_rate / 2) if out_rate > 30_000 else 0.95, btype="low")
        return sps.lfilter(b, aa, a).astype(np.float32)
    if mode in ("usb", "lsb", "cw"):
        ch_bw = (bw + 400) * 2  # keep both sides; sideband selection happens in demod
        bb = channelize(iq, fs, offset_hz, out_rate, min(ch_bw, out_rate * 0.95))
    else:
        bb = channelize(iq, fs, offset_hz, out_rate, min(bw, out_rate * 0.95))
    return demod(bb, out_rate, mode, bw_hz=bw if mode in ("usb", "lsb", "cw") else None)


def normalize_audio(a: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(a))) if len(a) else 0.0
    return (a * (peak / m)).astype(np.float32) if m > 0 else a.astype(np.float32)


def write_wav(path, audio: np.ndarray, rate: int = AUDIO_RATE) -> None:
    import wave

    pcm = np.clip(normalize_audio(audio) * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.tobytes())
