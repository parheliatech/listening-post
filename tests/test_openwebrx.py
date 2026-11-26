"""OpenWebRX source against a fake server: control, waterfall scan, audio decode, etiquette, ADPCM."""
import numpy as np
import pytest

from fake_owrx import FakeOpenWebRX, adpcm_sync_stream
from listening_post.sources.openwebrx import AdpcmSyncDecoder
from test_server import app, call, ok  # noqa: F401


@pytest.fixture()
def owrx():
    s = FakeOpenWebRX()
    yield s
    s.close()


def test_open_scan_tune_and_decode(app, owrx):
    st, scan, tune, dec = call(app,
        ("station_open", {"kind": "openwebrx", "params": {"url": owrx.url}}),
        ("scan_band", {"station": "st-1", "start": "14.0M", "stop": "14.2M", "dwell_s": 1}),
        ("tune", {"station": "st-1", "freq": "14.08079M", "mode": "usb"}),
        ("decode", {"station": "st-1", "freq": "14.083M", "decoder": "rtty"}))
    caps = ok(st)["capabilities"]
    assert caps["provides_audio"] and not caps["provides_iq"] and caps["public"]
    assert caps["min_hz"] == 13_975_000 and caps["max_hz"] == 14_225_000
    sigs = ok(scan)["result"]["signals"]
    assert any(abs(s["freq_hz"] - 14_083_000) < 1_500 for s in sigs)
    assert any(abs(s["freq_hz"] - 14_120_000) < 1_500 for s in sigs)
    assert ok(tune)["freq_hz"] == 14_080_790
    d = ok(dec)["result"]
    assert d["confirmed"] == "rtty" and "W1AW" in d["attempts"][0]["text"]
    last = owrx.dsp[-1]
    assert last["mod"] == "usb" and last["offset_freq"] == 14_083_000 - 2_210 - 14_100_000


def test_outside_profile_is_refused(app, owrx):
    _, r = call(app, ("station_open", {"kind": "openwebrx", "params": {"url": owrx.url}}),
                ("tune", {"station": "st-1", "freq": "7.074M"}))
    assert r.is_error and r.structured_content["error"] == "etiquette_limit"
    assert "20m" in r.structured_content["hint"]


def test_classify_on_audio_only_source(app, owrx):
    _, r = call(app, ("station_open", {"kind": "openwebrx", "params": {"url": owrx.url}}),
                ("classify_signal", {"station": "st-1", "freq": "14.08321M", "bandwidth": 400}))
    res = ok(r)["result"]
    assert any("audio only" in n for n in res["notes"])
    assert res["candidates"][0]["name"].startswith("RTTY")


def test_adpcm_sync_roundtrip():
    t = np.arange(12000) / 12000
    x = 0.5 * np.sin(2 * np.pi * 700 * t)
    stream = adpcm_sync_stream(x)
    dec = AdpcmSyncDecoder()
    # arbitrary chunking, starting mid-stream: the decoder must resynchronise on the next SYNC
    out = np.concatenate([dec.decode(stream[i:i + 777]) for i in range(300, len(stream), 777)])
    assert len(out) > 9000
    ref = 0.5 * np.sin(2 * np.pi * 700 * np.arange(len(out)) / 12000)
    # phase is unknown after resync: compare the tone's spectrum instead of samples
    spec = np.abs(np.fft.rfft(out * np.hanning(len(out))))
    f = np.fft.rfftfreq(len(out), 1 / 12000)[np.argmax(spec)]
    assert abs(f - 700) < 3 and 0.3 < np.std(out) * np.sqrt(2) < 0.7 and len(ref)
