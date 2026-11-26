"""End-to-end through the MCP tool layer with an in-process client (sim + recorded fixtures only)."""
import asyncio
import time
from pathlib import Path

import pytest
from mcp import Client

from listening_post.config import Config
from listening_post.server import App, build_server

KIWI = Path(__file__).parent / "fixtures" / "kiwi" / "ft8_zl1rot_7074k_20261126T155545Z.cf32"


@pytest.fixture()
def app(tmp_path):
    a = App.create(Config(data_dir=tmp_path), db_path=str(tmp_path / "ev.sqlite"))
    yield a
    a.stations.close_all()


def call(app, *calls):
    """Run tool calls in order on one client session; returns their results."""
    mcp, _ = build_server(app)

    async def go():
        out = []
        async with Client(mcp) as c:
            for name, args in calls:
                r = await c.call_tool(name, args)
                out.append(r)
        return out
    return asyncio.run(go())


def ok(r):
    assert not r.is_error, r.structured_content or r.content
    return r.structured_content


def test_scan_logs_signals_and_tags(app):
    st, scan = call(app, ("station_open", {"kind": "sim", "task": "2m survey"}),
                    ("scan_band", {"station": "st-1", "start": "144 MHz", "stop": "147M", "dwell_s": 0.5}))
    assert ok(st)["station"] == "st-1"
    res = ok(scan)
    assert res["state"] == "done"
    sigs = res["result"]["signals"]
    by_f = {round(s["freq_hz"] / 1e4) * 1e4: s for s in sigs}
    assert 146_520_000 in by_f and by_f[146_520_000]["signal"].startswith("sig-")
    spur = [s for s in sigs if abs(s["freq_hz"] - 144e6) < 1e3]
    assert spur and "possible_spur" in spur[0]["tags"]
    aprs = [s for s in sigs if abs(s["freq_hz"] - 144.39e6) < 5e3]
    assert aprs and aprs[0]["hints"][:1] == ["afsk1200"]
    (log,) = call(app, ("log_search", {"kind": "signal"}))
    assert ok(log)["count"] == len(sigs)
    assert app.stations.get("st-1").source.center_hz == 100_000_000  # tuning restored after the sweep


def test_ft8_decode_on_sim_confirms(app):
    _, dec = call(app, ("station_open", {"kind": "sim", "params": {"sample_rate": 240000}}),
                  ("decode", {"station": "st-1", "freq": "7.074 MHz"}))
    res = ok(dec)["result"]
    assert res["confirmed"] == "ft8"
    msgs = {m["message"] for m in res["attempts"][0]["messages"]}
    assert "CQ R7IW LN35" in msgs
    assert all(7_074_000 < m["rf_hz"] < 7_077_000 for m in res["attempts"][0]["messages"])


def test_ft8_from_kiwi_recording(app):
    _, dec = call(app, ("station_open", {"kind": "file", "params": {"path": str(KIWI)}}),
                  ("decode", {"station": "st-1", "freq": 7_074_000, "decoder": "ft8"}))
    res = ok(dec)["result"]
    msgs = {m["message"] for m in res["attempts"][0]["messages"]}
    assert "I4OQA VA7QI CO70" in msgs and len(msgs) >= 15


def test_scan_then_decode_target_marks_signal_confirmed(app):
    _, scan = call(app, ("station_open", {"kind": "sim", "params": {"sample_rate": 240000}}),
                   ("scan_band", {"station": "st-1", "start": "7.06M", "stop": "7.09M", "dwell_s": 0.5}))
    sigs = ok(scan)["result"]["signals"]
    ft8 = [s for s in sigs if "ft8" in s["hints"]]
    assert ft8, sigs
    h = ft8[0]["signal"]
    (dec,) = call(app, ("decode", {"target": h}))
    assert ok(dec)["result"]["confirmed"] == "ft8"
    (got,) = call(app, ("log_search", {"handle": h}))
    ev = ok(got)
    assert ev["confirmed"] and ev["payload"]["confirmed_by"] == "ft8"


def test_typed_errors(app):
    bad, missing, nost, unk = call(
        app, ("identify_frequency", {"freq": "14.074"}),
        ("station_open", {"kind": "sim"}),
        ("tune", {"station": "st-9", "freq": "100M"}),
        ("station_open", {"kind": "carrier-pigeon"}))
    assert bad.is_error and bad.structured_content["error"] == "bad_freq"
    assert "14.074 MHz" in bad.structured_content["hint"]
    assert nost.is_error and nost.structured_content["error"] == "not_found"
    assert unk.is_error and unk.structured_content["error"] == "source_unsupported"


def test_missing_subprocess_decoder_is_reported(app, monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "which", lambda b: None)
    _, r, status = call(app, ("station_open", {"kind": "sim"}),
                        ("decode", {"station": "st-1", "freq": "446.00625M", "decoder": "dsd-fme"}),
                        ("decoder_status", {}))
    assert r.is_error and r.structured_content["error"] == "decoder_missing" and r.structured_content["hint"]
    rows = {d["name"]: d for d in ok(status)["decoders"]}
    assert rows["ft8"]["installed"] and not rows["dsd-fme"]["installed"] and rows["dsd-fme"]["install_hint"]


def test_identify_frequency():
    from listening_post.bandplan import identify
    r = identify(144_390_000)
    assert any(c["name"].startswith("APRS") for c in r["channels"])
    r = identify(14_075_200)
    assert r["ft8"]["dial_hz"] == 14_074_000 and r["band"] == "20m"


def test_tune_listen_and_set_dsp(app):
    _, tune, lst, dsp_r = call(app, ("station_open", {"kind": "sim"}),
                               ("tune", {"station": "st-1", "freq": "162.55 MHz", "mode": "nfm"}),
                               ("listen", {"station": "st-1", "duration_s": 2}),
                               ("set_dsp", {"station": "st-1", "gain_db": 20, "nb": True}))
    t = ok(tune)
    assert t["mode"] == "nfm" and abs(t["source_center_hz"] - 162.55e6) >= 100_000  # clear of the DC spike
    rec = ok(lst)["result"]
    import wave
    with wave.open(rec["path"]) as w:
        assert abs(w.getnframes() / w.getframerate() - 2.0) < 0.05
    assert rec["peak_db"] > rec["rms_db"] and not rec["overload"]
    d = ok(dsp_r)
    assert d["applied"]["gain_db"] == 19.7 and d["unsupported"] == ["nb"]


def test_long_scan_returns_job_handle(app):
    _, r = call(app, ("station_open", {"kind": "sim"}),
                ("scan_band", {"station": "st-1", "start": "88M", "stop": "108M", "dwell_s": 0.3, "wait_s": 0}))
    j = ok(r)
    assert j["state"] == "running" and j["job"].startswith("job-")
    (done,) = call(app, ("job_status", {"job": j["job"], "wait_s": 30}))
    assert ok(done)["state"] == "done" and ok(done)["result"]["signal_count"] == 2


def test_public_station_etiquette(app):
    st = app.stations.open("sim")
    st.source.caps.public = True
    st2 = app.stations.open("sim")
    st2.source.caps.public = True
    from listening_post.errors import EtiquetteLimit
    with pytest.raises(EtiquetteLimit):
        s3 = app.stations.open("sim")  # sim is not public, so this one is allowed…
        s3.source.caps.public = True
        app.stations.open("kiwisdr", {"host": "127.0.0.1", "port": 9})  # …but a third public one is not
    closed = app.stations.reap(now=time.time() + app.cfg.public_idle_disconnect_s + 1)
    assert {c["station"] for c in closed} >= {st.handle, st2.handle}
    assert all("idle" in c["reason"] for c in closed)
