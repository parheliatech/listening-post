"""Decoder CER regression floors (SPEC §5, §10) and the experimental decoders end to end.

Floors are the measured CER on 2026-11-26 plus a margin (2 noise seeds; tests/decoder_cer.py prints
the full table). Raise them as decoders improve; never relax one to make a change pass.
"""
import numpy as np
import pytest

from decoder_cer import measure
from listening_post.decoders import registry

FLOORS = [  # (case, snr_db, max_cer)
    ("cw", -9, 0.05), ("cw_12wpm", -9, 0.05), ("cw_30wpm", -9, 0.05),
    ("rtty", -3, 0.05), ("psk31", -9, 0.05),
    ("olivia_8_250", -12, 0.05), ("olivia_16_500", -12, 0.05), ("olivia_32_1000", -9, 0.05),
    ("amtor_fec", -3, 0.05), ("pactor1", -3, 0.05),
]


@pytest.mark.parametrize("case,snr,max_cer", FLOORS)
def test_cer_floor(case, snr, max_cer):
    assert measure(case, snr, seeds=(0, 1)) <= max_cer


@pytest.mark.parametrize("case", [c for c, _, _ in FLOORS])
def test_clean_is_exact(case):
    assert measure(case, None) == 0.0


def test_experimental_decoders_are_listed_with_quality():
    rows = {d["name"]: d for d in registry.status()}
    for n in ("olivia", "navtex", "pactor1"):
        assert rows[n]["stability"] == "experimental" and rows[n]["cer_by_snr_db"] and rows[n]["promotion"]
    assert rows["cw"]["stability"] == "stable" and rows["cw"]["cer_by_snr_db"]["-9"] == 0.0


def test_navtex_message_parsed_but_not_confirmable():
    from listening_post._vendor.omnisdr.dsp.amtor_decoder import encode_amtor_audio
    msg = "ZCZC EA12\nNAVAREA I 123/26 GALE WARNING DOVER STRAIT\nNNNN"
    audio = encode_amtor_audio(msg, "FEC").astype(np.float32)
    res = registry.REGISTRY["navtex"].run(audio, {})
    assert res.valid and res.stability == "experimental"
    m = res.messages[0]
    assert m["station"] == "E" and m["subject"] == "A" and m["serial"] == "12" and "GALE" in m["body"]


def test_experimental_decode_never_confirms(app):
    """Through the tool layer: a valid experimental decode is logged but does not confirm the signal."""
    from listening_post._vendor.omnisdr.dsp.olivia_decoder import encode_olivia_audio
    from listening_post.sources.sim import SimSignal
    from test_server import call, ok
    import wave, tempfile, os
    st = app.stations.open("sim", {"sample_rate": 240_000})
    a = encode_olivia_audio("CQ CQ DE W1AW W1AW PSE K " * 3, 8, 250)
    path = os.path.join(tempfile.mkdtemp(), "olivia.wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(12_000)
        w.writeframes((a / np.abs(a).max() * 0.8 * 32767).astype("<i2").tobytes())
    st.source.scene = [SimSignal(14_106_500, "usb", -60, f"wav:{path}")]
    (r,) = call(app, ("decode", {"station": st.handle, "freq": 14_108_000, "decoder": "olivia", "duration_s": 25}))
    d = ok(r)["result"]
    att = d["attempts"][0]
    assert att["valid"] and "W1AW" in att["text"] and att["stability"] == "experimental"
    assert d["confirmed"] is None and not att["confirmed"]


from test_server import app  # noqa: E402,F401  (fixture)
