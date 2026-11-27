"""JS8 demodulator and frame decoder.

JS8 (JS8Call) frames: 79 8-FSK symbols, three 7-symbol Costas arrays at 0, 36 and 72, 58 data
symbols carrying an LDPC(174,87) codeword (87 bits: 72 data + 3 frame-type + 12 CRC). Unlike FT8
there is no Gray mapping and no pulse shaping (continuous-phase FSK). Submodes differ in symbol
length, slot period, start delay and Costas set (JS8Call commons.h / JS8.hpp).

Copyright (C) 2026 listening-post contributors. GPL-3.0-or-later: parameters and frame layout
follow JS8Call (GPLv3); see LICENSE.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from listening_post._vendor.omnisdr.dsp import ftx_decoder as fx
from listening_post._vendor.omnisdr.dsp.ftx_tables import LDPC_174_87_COLORDER

RATE = 12_000
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-+"
COSTAS_ORIGINAL = ((4, 2, 5, 6, 1, 3, 0),) * 3
COSTAS_MODIFIED = ((0, 6, 2, 3, 5, 4, 1), (1, 5, 0, 2, 3, 6, 4), (2, 5, 0, 6, 4, 1, 3))
SYNC_POS = (0, 36, 72)
DATA_SYMS = np.array([s for s in range(79) if not (s < 7 or 36 <= s < 43 or s >= 72)])


@dataclass(frozen=True)
class Submode:
    name: str
    letter: str
    nsps: int  # samples per symbol at 12 kHz
    period_s: int  # slot period
    start_s: float  # nominal transmit start after the slot boundary
    costas: tuple


SUBMODES = {
    "normal": Submode("normal", "A", 1920, 15, 0.5, COSTAS_ORIGINAL),
    "fast": Submode("fast", "B", 1200, 10, 0.2, COSTAS_MODIFIED),
    "turbo": Submode("turbo", "C", 600, 6, 0.1, COSTAS_MODIFIED),
    "slow": Submode("slow", "E", 3840, 30, 0.5, COSTAS_MODIFIED),
}


@dataclass
class Frame:
    submode: str
    frame: str  # the 12-character frame text (JS8 alphabet)
    i3: int  # 3-bit transmission type (first/last/data flags)
    freq_hz: float  # audio frequency of tone 0
    dt_s: float  # start relative to the nominal start in the window
    snr_db: int
    nerr: int  # hard-decision errors corrected


# ----------------------------------------------------------------------------- encode (tests, subtraction)

def frame_bits(frame: str, i3: int) -> np.ndarray:
    bits = np.zeros(87, np.uint8)
    for k, ch in enumerate(frame):
        v = ALPHABET.index(ch)
        bits[6 * k:6 * k + 6] = [(v >> (5 - b)) & 1 for b in range(6)]
    bits[72:75] = [(i3 >> 2) & 1, (i3 >> 1) & 1, i3 & 1]
    crc = fx.compute_crc12_js8(bits[:75])
    bits[75:87] = [(crc >> (11 - b)) & 1 for b in range(12)]
    return bits


def tones_for(frame: str, i3: int, costas) -> np.ndarray:
    bits = frame_bits(frame, i3)
    parity = (fx._GEN_87 @ bits) % 2
    itmp = np.concatenate([parity, bits])
    cw = np.zeros(174, np.uint8)
    for s, d in enumerate(LDPC_174_87_COLORDER):
        cw[d] = itmp[s]
    tones = np.zeros(79, np.int32)
    for k, p in enumerate(SYNC_POS):
        tones[p:p + 7] = costas[k]
    tones[DATA_SYMS] = cw[0::3] * 4 + cw[1::3] * 2 + cw[2::3]
    return tones


def synth(tones: np.ndarray, f0: float, nsps: int, amp: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """Continuous-phase 8-FSK, tone spacing 12000/nsps (as JS8Call's Modulator)."""
    df = RATE / nsps
    f = np.repeat(f0 + df * tones.astype(np.float64), nsps)
    ph = phase + 2 * np.pi * np.cumsum(f) / RATE
    return (amp * np.sin(ph)).astype(np.float32)


# ----------------------------------------------------------------------------- decode

def _spectrogram(a: np.ndarray, nsps: int, t_osr: int = 4, f_osr: int = 2) -> np.ndarray:
    """Power at quarter-symbol steps (rows) and half-tone bins (cols)."""
    step = nsps // t_osr
    nfft = nsps * f_osr
    n = (len(a) - nsps) // step + 1
    if n <= 0:
        return np.zeros((0, nfft // 2), np.float32)
    idx = np.arange(nsps)[None, :] + step * np.arange(n)[:, None]
    w = np.hanning(nsps).astype(np.float32)
    X = np.fft.rfft(a[idx] * w, n=nfft, axis=1)[:, : nfft // 2]
    return (X.real ** 2 + X.imag ** 2).astype(np.float32)


def _candidates(P: np.ndarray, sm: Submode, fmin: float, fmax: float, t_osr=4, f_osr=2,
                max_cand: int = 120, min_sync: float = 1.6) -> list[tuple[float, int, int]]:
    """FT8-style Costas sync score over (time step, frequency bin)."""
    nt, nf = P.shape
    df_bin = RATE / sm.nsps / f_osr
    k0, k1 = int(fmin / df_bin), min(int(fmax / df_bin), nf - 8 * f_osr)
    span = 78 * t_osr
    if nt <= span or k1 <= k0:
        return []
    J = nt - span
    tone_sum = np.zeros((J, k1 - k0), np.float32)
    all_sum = np.zeros_like(tone_sum)
    ks = np.arange(k0, k1)
    for blk, p in enumerate(SYNC_POS):
        for i, tone in enumerate(sm.costas[blk]):
            rows = P[(p + i) * t_osr:(p + i) * t_osr + J]
            tone_sum += rows[:, ks + tone * f_osr]
            all_sum += sum(rows[:, ks + t * f_osr] for t in range(8))
    sync = tone_sum / np.maximum((all_sum - tone_sum) / 7.0, 1e-12)
    # best time per frequency, then frequency peaks
    out = []
    jbest = np.argmax(sync, axis=0)
    sbest = sync[jbest, np.arange(sync.shape[1])]
    order = np.argsort(-sbest)
    taken = np.zeros(len(sbest), bool)
    for c in order:
        if sbest[c] < min_sync or len(out) >= max_cand:
            break
        if taken[max(0, c - f_osr):c + f_osr + 1].any():
            continue
        taken[c] = True
        out.append((float(sbest[c]), int(jbest[c]), int(c + k0)))
    return out


def _downmix(X: np.ndarray, n: int, f0: float, nsps: int, ndown: int) -> np.ndarray:
    """Complex baseband around tone 0 (f0) … tone 7, at RATE/ndown samples/s, from the full FFT X."""
    df = RATE / nsps
    fs2 = RATE / ndown
    nfft2 = int(round(len(X) / ndown))
    bins_per_hz = len(X) / RATE
    lo = f0 - 1.5 * df
    hi = f0 + 8.5 * df
    i0, i1 = int(np.floor(lo * bins_per_hz)), int(np.ceil(hi * bins_per_hz))
    c0 = int(round(f0 * bins_per_hz))
    Y = np.zeros(nfft2, np.complex64)
    seg = X[i0:i1]
    taper = np.ones(len(seg), np.float32)
    nt = max(1, len(seg) // 12)
    taper[:nt] = np.hanning(2 * nt)[:nt]
    taper[-nt:] = np.hanning(2 * nt)[nt:]
    Y[(np.arange(i0, i1) - c0) % nfft2] = seg * taper
    y = np.fft.ifft(Y) * (nfft2 / len(X))
    return y.astype(np.complex64), fs2


def _costas_ref(sm: Submode, sps2: int) -> list[np.ndarray]:
    t = np.arange(sps2)
    out = []
    for blk in range(3):
        out.append(np.concatenate([np.exp(2j * np.pi * tone * t / sps2) for tone in sm.costas[blk]]))
    return out


def _sync_score(y: np.ndarray, i0: int, sps2: int, refs, dphi: np.ndarray | None) -> float:
    s = 0.0
    for blk, p in enumerate(SYNC_POS):
        a = i0 + p * sps2
        b = a + 7 * sps2
        if a < 0 or b > len(y):
            continue
        seg = y[a:b] if dphi is None else y[a:b] * dphi[a - i0:b - i0]
        r = refs[blk]
        # per-symbol coherent, then incoherent across symbols
        prod = (seg * np.conj(r)).reshape(7, sps2).sum(axis=1)
        s += float(np.sum(np.abs(prod) ** 2))
    return s


def decode(audio: np.ndarray, submode: str = "normal", *, fmin: float = 100.0, fmax: float = 3300.0,
           max_cand: int = 120, passes: int = 2) -> list[Frame]:
    """Decode every JS8 frame of one submode in a slot-aligned window of 12 kHz audio. The window
    should start at the slot boundary (dt is reported relative to the nominal transmit start)."""
    sm = SUBMODES[submode]
    a = np.asarray(audio, np.float32).copy()
    if not len(a) or not np.any(a):
        return []
    a /= max(float(np.std(a)), 1e-9)
    out: list[Frame] = []
    seen: set[tuple[str, int]] = set()
    sps2 = 32 if sm.nsps % 32 == 0 else 20 if sm.nsps % 20 == 0 else 12
    ndown = sm.nsps // sps2
    refs = _costas_ref(sm, sps2)
    for _pass in range(passes):
        P = _spectrogram(a, sm.nsps)
        cands = _candidates(P, sm, fmin, fmax, max_cand=max_cand)
        if not cands:
            break
        nfft = 1 << int(np.ceil(np.log2(len(a))))
        X = np.fft.fft(a, nfft)
        new = 0
        for sc, j, k in cands:
            f0 = k * RATE / sm.nsps / 2
            t0 = j * (sm.nsps // 4) / RATE
            fr = _decode_one(a, X, nfft, sm, f0, t0, sps2, ndown, refs)
            if fr is None:
                continue
            key = (fr.frame, fr.i3)
            if key in seen:
                continue
            seen.add(key)
            out.append(fr)
            new += 1
            # subtract the decoded signal so weaker ones beneath it decode next pass
            a = _subtract(a, fr, sm)
        if new == 0:
            break
    return out


def _decode_one(a, X, nfft, sm: Submode, f0, t0, sps2, ndown, refs) -> Frame | None:
    df = RATE / sm.nsps
    y, fs2 = _downmix(X, nfft, f0, sm.nsps, ndown)
    y = y[: int(np.ceil(len(a) / ndown))]
    # fine time / frequency search
    best = (-1.0, 0, 0.0)
    i_c = int(round(t0 * fs2))
    tt = np.arange(79 * sps2) / fs2
    for dfh in np.arange(-2.5, 2.51, 0.5) * (df / 6.25):
        dphi = np.exp(-2j * np.pi * dfh * tt).astype(np.complex64)
        for di in range(-sps2 // 2, sps2 // 2 + 1, 2):
            s = _sync_score(y, i_c + di, sps2, refs, dphi)
            if s > best[0]:
                best = (s, i_c + di, dfh)
    _, i0, dfh = best
    for di in (-1, 1):
        dphi = np.exp(-2j * np.pi * dfh * tt).astype(np.complex64)
        s = _sync_score(y, i0 + di, sps2, refs, dphi)
        if s > best[0]:
            best = (s, i0 + di, dfh)
    _, i0, dfh = best
    seg = np.zeros(79 * sps2, np.complex64)
    lo, hi = max(0, i0), min(len(y), i0 + 79 * sps2)
    if hi - lo < 60 * sps2:
        return None
    seg[lo - i0:hi - i0] = y[lo:hi]
    seg *= np.exp(-2j * np.pi * dfh * tt).astype(np.complex64)
    S = np.fft.fft(seg.reshape(79, sps2), axis=1)[:, :8]
    mag = np.abs(S)
    # sync quality: Costas tones should be the strongest
    hits = sum(int(np.argmax(mag[p + i]) == sm.costas[b][i]) for b, p in enumerate(SYNC_POS) for i in range(7))
    if hits < 6:
        return None
    for variant in ("mag", "pow"):
        s = mag[DATA_SYMS] if variant == "mag" else mag[DATA_SYMS] ** 2
        s = s / max(float(np.median(s)), 1e-12)
        llr = np.empty(174, np.float32)
        llr[0::3] = s[:, 4:8].max(1) - s[:, 0:4].max(1)
        llr[1::3] = s[:, [2, 3, 6, 7]].max(1) - s[:, [0, 1, 4, 5]].max(1)
        llr[2::3] = s[:, [1, 3, 5, 7]].max(1) - s[:, [0, 2, 4, 6]].max(1)
        llr = llr / max(float(np.std(llr)), 1e-9) * 2.83
        cw = fx.decode_ldpc_bp(llr, fx._MAT_87, max_iters=30)
        if cw is None or not cw.any():
            continue
        bits = np.array([cw[LDPC_174_87_COLORDER[87 + k]] for k in range(87)], np.uint8)
        if not fx.check_crc12_js8(bits):
            continue
        frame = "".join(ALPHABET[int("".join(map(str, bits[6 * k:6 * k + 6])), 2)] for k in range(12))
        i3 = int(bits[72]) * 4 + int(bits[73]) * 2 + int(bits[74])
        nerr = int(np.sum((llr > 0).astype(np.uint8) != cw))
        # SNR in 2500 Hz: signal power per symbol vs noise per bin
        tones = tones_for(frame, i3, sm.costas)
        p_sig = float(np.mean(mag[np.arange(79), tones] ** 2))
        noise_mask = np.ones_like(mag, bool)
        noise_mask[np.arange(79), tones] = False
        p_noise = float(np.mean(mag[noise_mask] ** 2))
        snr_lin = max((p_sig - p_noise) / max(p_noise, 1e-12), 1e-3)
        snr = int(round(10 * np.log10(snr_lin) + 10 * np.log10(df / 2500.0)))
        return Frame(sm.name, frame, i3, round(f0 + dfh, 1), round(i0 / fs2 - sm.start_s, 2), max(-30, snr), nerr)
    return None


def _subtract(a: np.ndarray, fr: Frame, sm: Submode) -> np.ndarray:
    tones = tones_for(fr.frame, fr.i3, sm.costas)
    n0 = int(round((fr.dt_s + sm.start_s) * RATE))
    L = 79 * sm.nsps
    lo, hi = max(0, n0), min(len(a), n0 + L)
    if hi - lo < L // 2:
        return a
    ref = np.exp(1j * 2 * np.pi * np.cumsum(np.repeat(fr.freq_hz + RATE / sm.nsps * tones, sm.nsps)) / RATE)
    ref = ref[lo - n0:hi - n0]
    seg = a[lo:hi]
    # slowly varying complex amplitude, per symbol
    nb = max(1, (hi - lo) // sm.nsps)
    out = a.copy()
    for b in range(nb + 1):
        s0, s1 = b * sm.nsps, min(hi - lo, (b + 1) * sm.nsps)
        if s1 <= s0:
            continue
        r = ref[s0:s1]
        c = 2 * np.vdot(r, seg[s0:s1]) / len(r)
        out[lo + s0:lo + s1] -= np.real(c * r).astype(np.float32)
    return out
