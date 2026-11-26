"""Deterministic audio-baseband test-signal generators (12 kHz real audio).

These are the seed of the labelled corpus (SPEC §10): each generator produces a
known modulation with known content, so decoders and the classifier can be
measured without hardware.
"""
from __future__ import annotations

import numpy as np

RATE = 12_000

_MORSE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.", "G": "--.",
    "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..", "M": "--", "N": "-.",
    "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-", "U": "..-",
    "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--", "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    "/": "-..-.", "?": "..--..", ".": ".-.-.-", ",": "--..--", "=": "-...-",
}

_ITA2_LTRS = "\0E\nA SIU\rDRJNFCKTZLWHYPQOBG\x00MXV\x00"
_ITA2_FIGS = "\x003\n- \a87\r$4',!:(5\")2#6019?&\x00./=\x00"
_LTRS, _FIGS = 31, 27


def awgn(x: np.ndarray, snr_db: float, bandwidth_hz: float = 2500.0, seed: int = 0) -> np.ndarray:
    """Add white noise so SNR is measured in `bandwidth_hz` (WSJT-X convention uses 2500 Hz)."""
    rng = np.random.default_rng(seed)
    sig_p = float(np.mean(x**2))
    noise_p_in_bw = sig_p / (10 ** (snr_db / 10))
    noise_p_total = noise_p_in_bw * (RATE / 2) / bandwidth_hz
    return (x + rng.normal(0.0, np.sqrt(noise_p_total), len(x))).astype(np.float32)


def _shaped_keying(keys: np.ndarray, samples_per_unit: int, rise_s: float = 0.005) -> np.ndarray:
    env = np.repeat(keys.astype(np.float64), samples_per_unit)
    n = max(1, int(rise_s * RATE))
    win = np.hanning(2 * n + 1)
    return np.convolve(env, win / win.sum(), mode="same")


def cw(text: str, wpm: float = 20.0, pitch_hz: float = 700.0, lead_s: float = 0.5) -> np.ndarray:
    """ITU Morse with raised-cosine keying. One dit = 1.2 / wpm seconds."""
    units: list[int] = [0] * int(lead_s * wpm / 1.2)
    for word in text.upper().split():
        for ci, ch in enumerate(word):
            for si, sym in enumerate(_MORSE[ch]):
                units += [1] * (1 if sym == "." else 3)
                units += [0]  # intra-character gap
            units += [0, 0]  # → 3-unit inter-character gap
        units += [0, 0, 0, 0]  # → 7-unit word gap
    units += [0] * int(lead_s * wpm / 1.2)
    spu = int(round(1.2 / wpm * RATE))
    env = _shaped_keying(np.array(units), spu)
    t = np.arange(len(env)) / RATE
    return (0.5 * env * np.sin(2 * np.pi * pitch_hz * t)).astype(np.float32)


def _ita2_codes(text: str) -> list[int]:
    codes = [_LTRS, _LTRS]
    figs = False
    for ch in text.upper():
        if ch in _ITA2_LTRS and ch not in "\0\x00":
            if figs and ch not in " \n\r":
                codes.append(_LTRS); figs = False
            codes.append(_ITA2_LTRS.index(ch))
        elif ch in _ITA2_FIGS:
            if not figs:
                codes.append(_FIGS); figs = True
            codes.append(_ITA2_FIGS.index(ch))
    return codes


def rtty(text: str, baud: float = 45.45, mark_hz: float = 2125.0, space_hz: float = 2295.0,
         stop_bits: float = 1.5, lead_s: float = 0.5) -> np.ndarray:
    """Continuous-phase FSK ITA2: start(space) + 5 data bits LSB first + stop(mark)."""
    seq: list[tuple[int, float]] = [(1, lead_s * baud)]
    for code in _ita2_codes(text):
        seq.append((0, 1.0))
        seq += [((code >> i) & 1, 1.0) for i in range(5)]
        seq.append((1, stop_bits))
    seq.append((1, lead_s * baud))
    freq = np.concatenate([np.full(int(round(dur * RATE / baud)), mark_hz if b else space_hz) for b, dur in seq])
    phase = 2 * np.pi * np.cumsum(freq) / RATE
    return (0.5 * np.sin(phase)).astype(np.float32)


def psk31(text: str, carrier_hz: float = 1000.0, lead_s: float = 1.0) -> np.ndarray:
    """DBPSK 31.25 Bd with varicode: '0' = phase reversal, '1' = no change; raised-cosine at reversals."""
    from listening_post._vendor.omnisdr.dsp.digital_decoder import _PSK31_VARICODE

    enc = {ch: code for code, ch in _PSK31_VARICODE.items()}
    enc["\n"] = "11101"
    nlead = int(lead_s * 31.25)
    bitstr = "0" * nlead + "".join(enc[ch] + "00" for ch in text) + "0" * 8 + "1" * nlead
    sps = int(round(RATE / 31.25))
    # symbol phases (±1)
    sym = [1.0]
    for b in bitstr:
        sym.append(sym[-1] if b == "1" else -sym[-1])
    sym = np.array(sym)
    # cosine-shaped transition between successive symbols
    k = np.arange(sps) / sps
    shape = 0.5 * (1 + np.cos(np.pi * k))  # 1 → 0 across the symbol
    amp = np.concatenate([a * shape + b * (1 - shape) for a, b in zip(sym[:-1], sym[1:])])
    t = np.arange(len(amp)) / RATE
    return (0.5 * amp * np.cos(2 * np.pi * carrier_hz * t)).astype(np.float32)


def pseudo_speech(duration_s: float = 8.0, seed: int = 0) -> np.ndarray:
    """Speech-like audio: glottal pulse train (100–180 Hz, drifting pitch) through moving formants,
    with a 3–5 Hz syllabic envelope and pauses. Not intelligible, but it has the statistics
    the voice detector looks for (syllabic modulation, pitch, formant structure)."""
    from scipy import signal as sps

    rng = np.random.default_rng(seed)
    n = int(duration_s * RATE)
    t = np.arange(n) / RATE
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 6)) + 10 * rng.standard_normal()
    phase = np.cumsum(f0 / RATE)
    pulses = (np.diff(np.floor(phase), prepend=0) > 0).astype(np.float64)
    src = sps.lfilter([1.0], [1.0, -0.97], pulses) + 0.05 * rng.standard_normal(n)  # glottal tilt + breath
    out = np.zeros(n)
    seg = int(RATE / 4.0)  # ~4 syllables per second
    formants = [(730, 1090, 2440), (270, 2290, 3010), (300, 870, 2240), (530, 1840, 2480), (570, 840, 2410)]
    for i in range(0, n, seg):
        f1, f2, f3 = formants[rng.integers(len(formants))]
        chunk = src[i:i + seg]
        y = np.zeros(len(chunk))
        for f, bw in ((f1, 90), (f2, 110), (f3, 170)):
            r = np.exp(-np.pi * bw / RATE)
            y += sps.lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / RATE), r * r], chunk)
        out[i:i + seg] = y
    syll = 0.5 * (1 - np.cos(2 * np.pi * 4.0 * t)) ** 1.5
    words = (np.sin(2 * np.pi * 0.45 * t + rng.uniform(0, 6)) > -0.6).astype(np.float64)
    words = np.convolve(words, np.hanning(601) / np.hanning(601).sum(), mode="same")
    out *= syll * words
    b, a = sps.butter(4, [300, 3000], btype="band", fs=RATE)
    out = sps.lfilter(b, a, out)
    return (0.8 * out / max(1e-9, np.max(np.abs(out)))).astype(np.float32)


def afsk1200_bits(duration_s: float = 1.0, seed: int = 0) -> np.ndarray:
    """Bell 202 AFSK (mark 1200 Hz, space 2200 Hz, 1200 Bd), NRZI, flag preamble then random payload."""
    rng = np.random.default_rng(seed)
    nbits = int(duration_s * 1200)
    flags = np.tile([0, 1, 1, 1, 1, 1, 1, 0], 24)
    data = np.concatenate([flags, rng.integers(0, 2, max(0, nbits - len(flags)))])[:nbits]
    level, tones = 1, []
    for b in data:  # NRZI: 0 → toggle, 1 → hold
        if b == 0:
            level ^= 1
        tones.append(1200.0 if level else 2200.0)
    sps_ = RATE / 1200
    freq = np.repeat(tones, int(round(sps_)))
    return (0.8 * np.sin(2 * np.pi * np.cumsum(freq) / RATE)).astype(np.float32)


def ax25_frame(src: str, dst: str, info: str, path: tuple[str, ...] = ("WIDE1-1",)) -> bytes:
    """AX.25 UI frame (addresses, control 0x03, PID 0xF0, info) with its FCS (CRC-16/X.25, LSB first)."""
    def addr(call: str, last: bool) -> bytes:
        c, _, ssid = call.partition("-")
        b = bytes((ord(ch) << 1) for ch in c.upper().ljust(6)[:6])
        return b + bytes([0x60 | ((int(ssid or 0) & 0x0F) << 1) | (1 if last else 0)])
    calls = [dst, src, *path]
    body = b"".join(addr(c, i == len(calls) - 1) for i, c in enumerate(calls)) + b"\x03\xf0" + info.encode("ascii")
    fcs = 0xFFFF
    for byte in body:
        fcs ^= byte
        for _ in range(8):
            fcs = (fcs >> 1) ^ 0x8408 if fcs & 1 else fcs >> 1
    fcs ^= 0xFFFF
    return body + bytes([fcs & 0xFF, fcs >> 8])


def afsk1200_packet(frame: bytes, preamble_flags: int = 32, tail_flags: int = 4, gap_s: float = 0.3) -> np.ndarray:
    """Bell 202 AFSK of one HDLC frame: flags, bit-stuffed payload (LSB first), flags, then silence."""
    bits: list[int] = []
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    bits += flag * preamble_flags
    ones = 0
    for byte in frame:
        for i in range(8):
            b = (byte >> i) & 1
            bits.append(b)
            ones = ones + 1 if b else 0
            if ones == 5:
                bits.append(0)
                ones = 0
    bits += flag * tail_flags
    level, tones = 1, []
    for b in bits:  # NRZI: 0 → toggle, 1 → hold
        if b == 0:
            level ^= 1
        tones.append(1200.0 if level else 2200.0)
    spb = RATE / 1200
    n = int(round(len(tones) * spb))
    idx = np.minimum((np.arange(n) / spb).astype(int), len(tones) - 1)
    freq = np.asarray(tones)[idx]
    x = 0.8 * np.sin(2 * np.pi * np.cumsum(freq) / RATE)
    return np.concatenate([x, np.zeros(int(gap_s * RATE))]).astype(np.float32)
