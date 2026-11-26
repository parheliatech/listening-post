"""Classification on off-air recordings, labelled by a confirmed decode or by what the channel is
(SPEC §10). Small, but it checks the classifier against real signals, not only the simulator."""
from pathlib import Path

from test_server import app, call, ok  # noqa: F401

FIX = Path(__file__).parent / "fixtures"


def _classify(app, kind, path, freq, bw):
    st = app.stations.open(kind, {"path": str(path)})
    (r,) = call(app, ("classify_signal", {"station": st.handle, "freq": freq, "bandwidth": bw, "capture_s": 6}))
    return ok(r)["result"]


def test_ft8_iq_from_kiwisdr(app):
    """ZL1ROT 40 m FT8 slot (16 decodes confirmed in tests/test_kiwi_fixture.py)."""
    r = _classify(app, "file", FIX / "kiwi" / "ft8_zl1rot_7074k_20261126T155545Z.cf32", 7_075_500, 3000)
    assert r["class"] == "data"
    assert r.get("best", "").startswith("FT8"), r["candidates"]


def test_noaa_weather_radio_audio(app):
    """NOAA WX 162.400 MHz recording (transcribed in test_stt.py): speech in demodulated audio."""
    r = _classify(app, "file", next((FIX / "audio").glob("noaa_wx_*.wav")), 162_400_000, 10_000)
    assert r["class"] == "analog_voice", r


def test_wspr_audio_is_not_voice(app):
    r = _classify(app, "file", FIX / "kiwi" / "wspr_14095k_20261126T213600Z.wav", 14_097_100, 200)
    assert r["class"] != "analog_voice"
