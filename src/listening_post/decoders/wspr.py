"""WSPR (type-1 messages): encoder for tests and a decoder for 2-minute slots of 12 kHz USB audio.

Format (G4JNT / K1JT): 50-bit message (28-bit callsign, 15-bit locator, 7-bit power) + 31 zero tail
bits → K=32 rate-1/2 convolutional code (polynomials 0xF2D05351, 0xE4613C47) → 162 bits,
bit-reversal interleaved → channel symbol = sync bit + 2 × data bit, 4-FSK, 1.4648 Bd, 1.4648 Hz
spacing, starting 1 s into an even UTC minute.

Decoding: sync search over frequency (0.73 Hz steps) and time (¼-symbol steps), soft data bits from
the per-symbol tone energies, deinterleave, sequential (stack) decoding of the long-constraint code,
unpack. A decode is valid when the sequential decoder reaches the end with a zero tail, the
re-encoded symbols match the received hard decisions closely, and the callsign/locator/power are
well formed.
"""
from __future__ import annotations

import heapq
import math

import numpy as np
from scipy import signal as sps

RATE = 12_000
NSPS = 8192  # samples per symbol at 12 kHz
BAUD = RATE / NSPS  # 1.4648
POLY1, POLY2 = 0xF2D05351, 0xE4613C47
SYNC = np.array([int(c) for c in (
    "110000001000111000100101111000000010010100000010110011010001101000011010101010010010110001101010"
    "001000001001001110110011010001110000010100110000000110101100011000")], dtype=np.int8)
POWERS = [0, 3, 7, 10, 13, 17, 20, 23, 27, 30, 33, 37, 40, 43, 47, 50, 53, 57, 60]
_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ "
assert len(SYNC) == 162


def _parity(x: int) -> int:
    return bin(x).count("1") & 1


def _bitrev8(i: int) -> int:
    return int(f"{i:08b}"[::-1], 2)


_PERM = [j for j in (_bitrev8(i) for i in range(256)) if j < 162]  # coded bit k goes to channel position _PERM[k]


# ----------------------------------------------------------------------------------- packing

def _norm_call(call: str) -> str:
    c = call.upper().strip()
    if len(c) >= 2 and c[1].isdigit() and not (len(c) >= 3 and c[2].isdigit()):
        c = " " + c
    return c.ljust(6)


def pack(call: str, grid: str, power: int) -> list[int]:
    c = _norm_call(call)
    if len(c) != 6 or not c[2].isdigit() or power not in POWERS:
        raise ValueError(f"not encodable as WSPR type 1: {call} {grid} {power}")
    n = _CHARS.index(c[0])
    n = n * 36 + _CHARS.index(c[1])
    n = n * 10 + int(c[2])
    for ch in c[3:]:
        n = n * 27 + (26 if ch == " " else ord(ch) - 65)
    g = grid.upper()
    m = (179 - 10 * (ord(g[0]) - 65) - int(g[3])) * 180 + 10 * (ord(g[1]) - 65) + int(g[2])
    m = m * 128 + power + 64
    return [(n >> (27 - i)) & 1 for i in range(28)] + [(m >> (21 - i)) & 1 for i in range(22)]


def unpack(bits: list[int]) -> tuple[str, str, int] | None:
    n = int("".join(map(str, bits[:28])), 2)
    m = int("".join(map(str, bits[28:50])), 2)
    chars = []
    for base in (27, 27, 27):
        v = n % base
        n //= base
        chars.append(" " if v == 26 else chr(65 + v))
    d = n % 10
    n //= 10
    c1 = n % 36
    n //= 36
    c0 = n
    if c0 > 36 or c1 > 35:
        return None
    call = (_CHARS[c0] + _CHARS[c1] + str(d) + "".join(reversed(chars))).strip()
    power = (m % 128) - 64
    loc = m // 128
    a, b = loc // 180, loc % 180
    g0 = (179 - a) // 10
    g3 = (179 - a) % 10
    g1, g2 = b // 10, b % 10
    if not (0 <= g0 < 18 and 0 <= g1 < 18) or power not in POWERS or not call or " " in call:
        return None
    return call, f"{chr(65 + g0)}{chr(65 + g1)}{g2}{g3}", power


# ----------------------------------------------------------------------------------- coding

def encode_bits(bits50: list[int]) -> list[int]:
    reg, out = 0, []
    for b in list(bits50) + [0] * 31:
        reg = ((reg << 1) | b) & 0xFFFFFFFF
        out += [_parity(reg & POLY1), _parity(reg & POLY2)]
    return out


def symbols(call: str, grid: str, power: int) -> np.ndarray:
    coded = encode_bits(pack(call, grid, power))
    inter = np.zeros(162, dtype=np.int8)
    for k, j in enumerate(_PERM):
        inter[j] = coded[k]
    return SYNC + 2 * inter


def audio(call: str, grid: str, power: int, f0_hz: float = 1500.0, start_s: float = 1.0, total_s: float = 120.0) -> np.ndarray:
    """12 kHz audio of one transmission: CPFSK, tone k at f0 + (k − 1.5) × 1.4648 Hz."""
    sym = symbols(call, grid, power)
    f = np.repeat(f0_hz + (sym - 1.5) * BAUD, NSPS)
    x = np.zeros(int(total_s * RATE), dtype=np.float64)
    tx = np.sin(np.cumsum(2 * np.pi * f / RATE))
    a = int(start_s * RATE)
    x[a:a + len(tx)] = tx[: len(x) - a]
    return x.astype(np.float32)


# ----------------------------------------------------------------------------------- decoding

def _stack_decode(llr: np.ndarray, max_pops: int = 200_000) -> list[int] | None:
    """Sequential decoding of the K=32 code: best-first search over the 81-bit input tree with the
    Fano metric (log2 2P(bit) − R per coded bit), tail bits forced to zero."""
    # per coded bit: metric if the bit is 0 / 1
    l = np.clip(llr, -30, 30)
    m1 = 1 - np.log2(1 + np.exp(-l)) - 0.5
    m0 = 1 - np.log2(1 + np.exp(l)) - 0.5
    heap = [(-0.0, 0, 0, ())]
    pops = 0
    while heap and pops < max_pops:
        negm, depth, reg, path = heapq.heappop(heap)
        pops += 1
        if depth == 81:
            return list(path[:50])
        for b in ((0, 1) if depth < 50 else (0,)):
            r = ((reg << 1) | b) & 0xFFFFFFFF
            k = 2 * depth
            p1, p2 = _parity(r & POLY1), _parity(r & POLY2)
            bm = (m1[k] if p1 else m0[k]) + (m1[k + 1] if p2 else m0[k + 1])
            heapq.heappush(heap, (negm - bm, depth + 1, r, path + (b,)))
    return None


def _baseband(x: np.ndarray, center_hz: float = 1500.0) -> tuple[np.ndarray, float]:
    """12 kHz real audio → complex 375 Hz baseband around center_hz."""
    an = sps.hilbert(x.astype(np.float64))
    n = np.arange(len(an))
    bb = an * np.exp(-2j * np.pi * center_hz * n / RATE)
    return sps.resample_poly(bb, 1, 32), RATE / 32


def _tone_energies(bb: np.ndarray, rate: float, f0: float, t0: float) -> np.ndarray:
    """|DFT|² of every symbol at the four tone frequencies: shape (162, 4)."""
    ns = int(round(NSPS * rate / RATE))  # 256 samples per symbol
    start = int(round(t0 * rate))
    out = np.zeros((162, 4))
    t = np.arange(ns) / rate
    refs = np.exp(-2j * np.pi * (f0 + (np.arange(4)[:, None] - 1.5) * BAUD) * t[None, :])
    for s in range(162):
        a = start + s * ns
        if a < 0 or a + ns > len(bb):
            continue
        out[s] = np.abs(refs @ bb[a:a + ns]) ** 2
    return out


def _sync_score(e: np.ndarray) -> float:
    # sync bit 1 → tone 1 or 3; 0 → tone 0 or 2
    odd, even = e[:, 1] + e[:, 3], e[:, 0] + e[:, 2]
    sgn = 2 * SYNC - 1
    return float(np.sum(sgn * (odd - even)) / (np.sum(odd + even) + 1e-30))


def decode(x: np.ndarray, *, center_hz: float = 1500.0, span_hz: float = 150.0, max_candidates: int = 12) -> list[dict]:
    """Decode WSPR transmissions in a ~2-minute slot of 12 kHz USB audio starting near the even minute."""
    bb, rate = _baseband(x, center_hz)
    ns = int(round(NSPS * rate / RATE))
    # coarse candidates: peaks of the long-term spectrum within the WSPR window
    f, p = sps.welch(bb, rate, nperseg=1024, return_onesided=False)
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    sel = np.abs(f) <= span_hz / 2
    fs_, ps_ = f[sel], p[sel]
    floor = np.median(ps_)
    peaks, _ = sps.find_peaks(ps_, height=floor * 1.6, distance=max(1, int(4 / (f[1] - f[0]))))
    peaks = sorted(peaks, key=lambda i: -ps_[i])[:max_candidates]
    found, seen = [], set()
    for pi in peaks:
        best = None
        for df in np.arange(-2.2, 2.21, BAUD / 2):
            fc = fs_[pi] + df
            for dt in np.arange(-1.0, 4.01, 1 / (4 * BAUD)):
                e = _tone_energies(bb, rate, fc, dt)
                sc = _sync_score(e)
                if best is None or sc > best[0]:
                    best = (sc, fc, dt, e)
        sc, fc, dt, e = best
        if sc < 0.15:
            continue
        # soft data bits: tone (sync + 2) vs (sync), normalised by the per-symbol noise estimate
        hi = e[np.arange(162), SYNC + 2]
        lo = e[np.arange(162), SYNC]
        noise = np.median(e[np.arange(162), 3 - SYNC] + e[np.arange(162), 1 - SYNC]) / 2 + 1e-30
        llr_ch = (hi - lo) / noise
        llr = np.array([llr_ch[j] for j in _PERM]) * 1.5
        bits = _stack_decode(llr)
        if bits is None:
            continue
        msg = unpack(bits)
        if not msg:
            continue
        call, grid, power = msg
        # re-encode and compare with the hard channel decisions
        ref = symbols(call, grid, power)
        hard = SYNC + 2 * (hi > lo).astype(np.int8)
        agree = float(np.mean(ref == hard))
        if agree < 0.75 or msg in seen:
            continue
        seen.add(msg)
        # SNR in 2500 Hz: energy in the transmitted tone's bin over the per-bin noise, scaled from the
        # tone bin (≈ 1 baud wide) to 2.5 kHz
        sig = float(np.mean(np.where(ref >= 2, hi, lo)))
        snr = 10 * math.log10(max(sig / noise - 1, 1e-3) * BAUD / 2500)
        found.append({"message": f"{call} {grid} {power}", "call": call, "grid": grid, "power_dbm": power,
                      "audio_hz": round(float(center_hz + fc), 2), "dt_s": round(float(dt - 1.0), 2),
                      "snr_db": int(round(snr)), "sync": round(float(sc), 3), "symbol_agreement": round(agree, 3)})
    return found
