"""Off-air KiwiSDR I/Q (ZL1ROT, 7.074 MHz FT8, 12 kHz complex, GPS-locked) → USB demod → multi-pass FT8."""
import json
from pathlib import Path

import numpy as np
import pytest

from listening_post.decoders.ft8 import MultiPassFt8
from listening_post.dsp import to_audio

BASE = Path(__file__).parent / "fixtures" / "kiwi" / "ft8_zl1rot_7074k_20261126T155545Z"


@pytest.fixture(scope="module")
def meta():
    return json.loads(BASE.with_suffix(".json").read_text())


def test_iq_path_reproduces_live_decodes(meta):
    iq = np.fromfile(BASE.with_suffix(".cf32"), dtype=np.complex64)
    audio = to_audio(iq, meta["iq_rate"], meta["dial_hz"] - meta["iq_center_hz"], "usb")
    got = {d.message for d in MultiPassFt8().decode(audio)}
    expected = set(meta["decodes"])
    assert len(got & expected) >= len(expected) - 1, sorted(expected - got)


def test_known_strong_signal(meta):
    iq = np.fromfile(BASE.with_suffix(".cf32"), dtype=np.complex64)
    audio = to_audio(iq, meta["iq_rate"], -1500, "usb")
    msgs = {d.message: d for d in MultiPassFt8().decode(audio)}
    d = msgs["I4OQA VA7QI CO70"]
    assert abs(d.freq_hz - 637) < 5
