"""Helpers for FT8 fixture tests: load WAVs and WSJT-X reference decodes."""
from __future__ import annotations

import re
import wave
from pathlib import Path

import numpy as np

FT8_DIR = Path(__file__).parent / "fixtures" / "ft8"


def load_wav_12k(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == 12_000 and w.getsampwidth() == 2 and w.getnchannels() == 1
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def load_reference(path: Path) -> set[str]:
    """Parse WSJT-X ALL.TXT-style lines: 'HHMMSS snr dt freq ~  MESSAGE   [country]'."""
    msgs = set()
    for line in path.read_text().splitlines():
        if "~" not in line:
            continue
        text = line.split("~", 1)[1].strip()
        text = re.split(r"\s{2,}", text)[0]  # drop trailing country annotation
        msgs.add(normalize(text))
    return msgs


def normalize(msg: str) -> str:
    return " ".join(msg.upper().split())


def fixtures() -> list[Path]:
    return sorted(FT8_DIR.glob("*.wav"))
