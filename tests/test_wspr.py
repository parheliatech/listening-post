"""WSPR: codec round trip, synthetic sensitivity, an off-air slot (KiwiSDR ZL1ROT, 20 m), no false
decodes from noise, and the decode tool end to end on the recording."""
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from listening_post.decoders import wspr
from listening_post.sim import generators as g

FIX = Path(__file__).parent / "fixtures" / "kiwi" / "wspr_14095k_20261126T213600Z"


def _wav(p):
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


@pytest.mark.parametrize("call,grid,pwr", [("K1ABC", "FN42", 37), ("W1AW", "FN31", 30), ("VK4ATV", "QH03", 23),
                                           ("G4XYZ", "IO91", 0), ("ZL1ROT", "RF81", 60)])
def test_pack_roundtrip(call, grid, pwr):
    assert wspr.unpack(wspr.pack(call, grid, pwr)) == (call, grid, pwr)


def test_two_signals_at_minus_25_db():
    x = wspr.audio("K1ABC", "FN42", 37, 1520) + 0.7 * wspr.audio("G4XYZ", "IO91", 23, 1460)
    got = {d["message"] for d in wspr.decode(g.awgn(x, -25, seed=1))}
    assert got == {"K1ABC FN42 37", "G4XYZ IO91 23"}


def test_snr_estimate_is_calibrated():
    d = wspr.decode(g.awgn(wspr.audio("K1ABC", "FN42", 37), -20, seed=2))[0]
    assert abs(d["snr_db"] - -20) <= 2


def test_offair_slot():
    got = {d["message"] for d in wspr.decode(_wav(FIX.with_suffix(".wav")))}
    assert got >= {"W3DVX FN11 23", "VK4ATV QH03 23"}
    assert set(json.loads(FIX.with_suffix(".json").read_text())["decodes"]) <= got


def test_sequential_decoder_rejects_noise():
    for seed in range(5):
        assert wspr._stack_decode(np.random.default_rng(seed).standard_normal(162) * 1.5, max_pops=100_000) is None


def test_decode_tool_on_recording(app):
    from test_server import call, ok
    st = app.stations.open("file", {"path": str(FIX.with_suffix(".wav"))})
    (r,) = call(app, ("decode", {"station": st.handle, "freq": "14.0971M", "decoder": "wspr"}))
    d = ok(r)["result"]
    assert d["confirmed"] == "wspr"
    msgs = {m["message"]: m for m in d["attempts"][0]["messages"]}
    assert "W3DVX FN11 23" in msgs and msgs["W3DVX FN11 23"]["rf_hz"] // 1000 == 14097


from test_server import app  # noqa: E402,F401
