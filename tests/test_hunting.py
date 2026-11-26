"""Signal-hunting tools end to end on the simulator: the acceptance demos (SPEC §12.2, §12.3) in Tier 0 form."""
import pytest

from test_server import app, call, ok  # noqa: F401  (fixture + helpers)


def _survey(app, start, stop, rate):
    st, sv = call(app, ("station_open", {"kind": "sim", "params": {"sample_rate": rate}}),
                  ("survey", {"station": "st-1", "start": start, "stop": stop, "budget_s": 240, "wait_s": 55}))
    res = ok(sv)
    while res["state"] == "running":
        (res,) = call(app, ("job_status", {"job": res["job"], "wait_s": 55}))
        res = ok(res)
    assert res["state"] == "done", res
    return {round(r["freq_hz"] / 1e3): r for r in res["result"]["inventory"]}, res["result"]


def _near(inv, khz, tol=3):
    hits = [r for k, r in inv.items() if abs(k - khz) <= tol]
    assert hits, (khz, sorted(inv))
    return hits[0]


def test_hf_survey_40m(app):
    """Acceptance 3 shape: FT8 confirmed by decode; CW and SSB voice classified; RTTY decoded."""
    inv, res = _survey(app, "7.0M", "7.3M", 240_000)
    ft8 = _near(inv, 7075, 2)
    assert ft8["confirmed"] == "ft8" and ft8["identified"] == "FT8"
    cw = _near(inv, 7030)
    assert cw["class"] == "cw" and cw["identified"] == "CW"
    lsb = _near(inv, 7199)
    assert lsb["class"] == "analog_voice" and lsb["identified"] == "LSB voice"
    rtty = _near(inv, 7045)
    assert rtty["confirmed"] == "rtty" and "W1AW" in rtty["decode_excerpt"]
    assert set(res["confirmed"]) >= {ft8["signal"], rtty["signal"]}


def test_vhf_survey_2m(app):
    """Acceptance 2 shape: a voice signal classified analog_voice, APRS decoded and confirmed, the spur set aside."""
    inv, res = _survey(app, "144M", "147M", 2_400_000)
    voice = _near(inv, 146520)
    assert voice["class"] == "analog_voice" and voice["identified"] == "NFM voice"
    aprs = _near(inv, 144390)
    assert aprs["confirmed"] == "afsk1200" and "W1AW-9>APRS" in aprs["decode_excerpt"]
    assert _near(inv, 145000)["class"] == "carrier"
    assert _near(inv, 144000)["class"] == "interference"


def test_classify_then_suggest_then_decode(app):
    _, scan = call(app, ("station_open", {"kind": "sim", "params": {"sample_rate": 240000}}),
                   ("scan_band", {"station": "st-1", "start": "7.02M", "stop": "7.05M", "dwell_s": 0.5}))
    sigs = ok(scan)["result"]["signals"]
    rtty = [s for s in sigs if abs(s["freq_hz"] - 7_045_200) < 300][0]["signal"]
    cls, sug, dec, log = call(app, ("classify_signal", {"target": rtty}), ("suggest_decoders", {"target": rtty}),
                              ("decode", {"target": rtty}), ("log_search", {"handle": rtty}))
    c = ok(cls)["result"]
    assert c["best"] == "RTTY 45.45 Bd / 170 Hz" and not c["unidentified"]
    assert c["candidates"][0]["matched"] and c["event"].startswith("ev-")
    assert ok(sug)["suggestions"][0]["decoder"] == "rtty"
    d = ok(dec)["result"]
    assert d["confirmed"] == "rtty"
    ev = ok(log)
    assert ev["confirmed"] and ev["payload"]["best"] == "RTTY 45.45 Bd / 170 Hz"


def test_unknown_signal_is_reported_unidentified(app):
    """A modulation with no signature (16-FSK at an odd rate) must come back unidentified with features."""
    from listening_post.sources.sim import SimSignal
    st = app.stations.open("sim", {"sample_rate": 240000})
    st.source.scene = [SimSignal(10_200_000, "fsk", -60, symbol_rate=333, levels=16, spacing_hz=310)]
    (r,) = call(app, ("classify_signal", {"station": st.handle, "freq": 10_200_000, "bandwidth": 6000}))
    res = ok(r)["result"]
    assert res["unidentified"], res["candidates"][0]
    assert res["measured"]["bw"] > 3000 and res["features"]


def test_decode_auto_without_runnable_decoder(app):
    from listening_post.sources.sim import SimSignal
    st = app.stations.open("sim", {"sample_rate": 240000})
    st.source.scene = [SimSignal(441_000_000, "fsk", -60, symbol_rate=4800, levels=4, spacing_hz=1296,
                                 period_s=0.06, on_s=0.03)]
    (r,) = call(app, ("decode", {"station": st.handle, "freq": "441 MHz"}))
    s = ok(r)
    assert s["state"] == "failed" and s["error"]["error"] == "decoder_missing", s
    assert s["error"]["details"]["classification"] == "DMR"  # it says what the signal is and what would decode it


def test_correlate_ft8_across_two_stations(app):
    """Two stations decoding the same slot (the Kiwi recording replayed on two file stations) link by content."""
    from pathlib import Path
    kiwi = str(Path(__file__).parent / "fixtures" / "kiwi" / "ft8_zl1rot_7074k_20261126T155545Z.cf32")
    r = call(app, ("station_open", {"kind": "file", "params": {"path": kiwi}, "task": "rx A"}),
             ("station_open", {"kind": "file", "params": {"path": kiwi}, "task": "rx B"}),
             ("decode", {"station": "st-1", "freq": 7_074_000, "decoder": "ft8"}),
             ("decode", {"station": "st-2", "freq": 7_074_000, "decoder": "ft8"}),
             ("correlate_signals", {"stations": ["st-1", "st-2"]}))
    res = ok(r[-1])
    msgs = {link["content"] for link in res["content_links"]}
    assert "I4OQA VA7QI CO70" in msgs and len(msgs) >= 15
    link = next(x for x in res["content_links"] if x["content"] == "I4OQA VA7QI CO70")
    assert link["stations"] == ["st-1", "st-2"] and link["decoder"] == "ft8"
    assert "virtual clocks" in res["note"] and res["event"].startswith("ev-")


def test_compare_stations(app):
    r = call(app, ("station_open", {"kind": "sim"}),
             ("station_open", {"kind": "sim", "params": {"noise_db": -52}}),  # a deafer receiver
             ("compare_stations", {"stations": ["st-1", "st-2"], "start": "144M", "stop": "147M"}))
    res = ok(r[-1])["result"]
    per = res["stations"]
    assert per["st-1"]["signals"] >= per["st-2"]["signals"] and per["st-1"]["best_on_shared"] >= 1
    voice = next(s for s in res["signals"] if abs(s["freq_hz"] - 146.52e6) < 5e3)
    assert set(voice["heard_by"]) == {"st-1", "st-2"} and voice["best_station"] == "st-1"
