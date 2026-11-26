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
