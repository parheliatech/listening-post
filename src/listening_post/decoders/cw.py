"""Offline CW decoder (replaces the vendored envelope tracker, which fails below about −3 dB).

The whole capture is available, so nothing has to be causal:
  1. pitch = strongest steady line in 250–1500 Hz;
  2. mix to baseband, low-pass narrowly, take the envelope power;
  3. for each candidate speed, matched-filter the envelope with a dit-long window, split on/off at
     the midpoint of a two-cluster fit (log domain), measure marks and gaps in dit units, decode;
  4. keep the speed whose decode is most Morse-like (valid characters, plausible element lengths).
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

RATE = 12_000
MORSE = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G", "....": "H", "..": "I",
    ".---": "J", "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R",
    "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y", "--..": "Z",
    "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4", ".....": "5", "-....": "6",
    "--...": "7", "---..": "8", "----.": "9", "-..-.": "/", "..--..": "?", ".-.-.-": ".", "--..--": ",",
    "-...-": "=", ".-.-.": "+", "-....-": "-",
}
ENV_RATE = 500  # envelope sample rate (2 ms)


def find_pitch(audio: np.ndarray, rate: int = RATE, lo: float = 250, hi: float = 1500) -> float:
    f, p = sps.welch(audio, rate, nperseg=8192)
    sel = (f >= lo) & (f <= hi)
    return float(f[sel][np.argmax(p[sel])])


def envelope(audio: np.ndarray, pitch: float, rate: int = RATE, bw: float = 100.0) -> np.ndarray:
    n = np.arange(len(audio))
    bb = audio * np.exp(-2j * np.pi * pitch * n / rate)
    sos = sps.butter(4, bw / 2, fs=rate, output="sos")
    y = sps.sosfiltfilt(sos, bb)
    p = np.abs(y) ** 2
    d = rate // ENV_RATE
    env = p[: len(p) // d * d].reshape(-1, d).mean(axis=1)
    # floor at −60 dB from the peak: digitally silent stretches would otherwise form their own
    # "off" cluster far below the filter ringing between elements
    return np.maximum(env, (env.max() if len(env) else 0.0) * 1e-6)


def _two_level_threshold(x: np.ndarray) -> float:
    lx = np.log10(x + 1e-20)
    lo, hi = np.percentile(lx, 10), np.percentile(lx, 90)
    for _ in range(20):  # 1-D k-means in the log domain
        mid = (lo + hi) / 2
        a, b = lx[lx < mid], lx[lx >= mid]
        if not len(a) or not len(b):
            break
        lo, hi = a.mean(), b.mean()
    # midpoint in the log domain, but never more than 6 dB under the marks: with little noise the
    # midpoint sits so low that the smoothed pulse tails count as "on" and dits grow into dahs
    return float(max(10 ** ((lo + hi) / 2), 10 ** hi * 0.25)), float(hi - lo)


def _runs(on: np.ndarray) -> list[tuple[bool, int]]:
    edges = np.flatnonzero(np.diff(on.astype(np.int8))) + 1
    bounds = np.concatenate([[0], edges, [len(on)]])
    return [(bool(on[a]), int(b - a)) for a, b in zip(bounds[:-1], bounds[1:])]


def decode_at(env: np.ndarray, dit_s: float) -> tuple[str, float]:
    """Decode with a given dit length; returns (text, quality 0..1)."""
    w = max(1, int(round(dit_s * ENV_RATE * 0.8)))
    sm = np.convolve(env, np.ones(w) / w, mode="same")
    thr, contrast = _two_level_threshold(sm)
    on = sm > thr
    runs = _runs(on)
    unit = dit_s * ENV_RATE
    out, sym, good, bad, marks = [], "", 0, 0, 0
    for state, n in runs:
        u = n / unit
        if state:
            if u < 0.3:  # noise spike
                continue
            sym += "." if u < 2.0 else "-"
            marks += 1
            if u > 5:
                bad += 1
        else:
            if u >= 2.0 and sym:
                ch = MORSE.get(sym)
                if ch:
                    out.append(ch)
                    good += len(sym)
                else:
                    out.append("*")
                    bad += len(sym)
                sym = ""
            if u >= 5.0 and out and out[-1] != " ":
                out.append(" ")
    if sym:
        ch = MORSE.get(sym)
        out.append(ch or "*")
        good, bad = (good + len(sym), bad) if ch else (good, bad + len(sym))
    text = "".join(out).strip()
    quality = good / max(1, good + bad) * min(1.0, contrast / 0.6) if marks >= 3 else 0.0
    return text, float(quality)


def decode(audio: np.ndarray, rate: int = RATE, pitch: float | None = None) -> dict:
    audio = np.asarray(audio, dtype=np.float64)
    if len(audio) < rate:
        return {"text": "", "quality": 0.0}
    pitch = pitch or find_pitch(audio, rate)
    best = {"text": "", "quality": 0.0, "pitch_hz": round(pitch, 1)}
    for bw in (60.0, 120.0):
        env = envelope(audio, pitch, rate, bw)
        for wpm in range(5, 51, 1):
            dit = 1.2 / wpm
            text, q = decode_at(env, dit)
            # prefer the longer valid decode at equal quality (a too-slow speed merges characters)
            score = q * min(1.0, len(text.replace("*", "")) / 8)
            if score > best.get("_score", -1):
                best = {"text": text, "quality": round(q, 3), "wpm": wpm, "pitch_hz": round(pitch, 1),
                        "filter_hz": bw, "_score": score}
    best.pop("_score", None)
    return best
