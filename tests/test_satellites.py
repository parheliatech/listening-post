"""Satellites: passes and Doppler from a fixed TLE, and a Doppler-tracked capture of a simulated ISS APRS
downlink through the tool layer."""
import time
from pathlib import Path

import pytest

from listening_post import satellites
from test_server import call, ok

TLE = (Path(__file__).parent / "fixtures" / "tle" / "iss_20261126.tle").read_text()
QTH = (40.0, -100.0)
T0 = 1795_700_000.0  # 2026-11-26, near the TLE epoch


@pytest.fixture()
def sats(tmp_path):
    return satellites.Satellites(tmp_path, tle_text=TLE)


def test_passes_and_doppler_shape(sats):
    ps = sats.passes("ISS (ZARYA)", QTH, hours=24, start=T0)
    assert ps and all(p["los"] > p["tca"] > p["aos"] for p in ps)
    p = max(ps, key=lambda p: p["max_elev_deg"])
    up = sats.doppler("ISS", QTH, 145_825_000, p["aos"])
    mid = sats.doppler("ISS", QTH, 145_825_000, p["tca"])
    down = sats.doppler("ISS", QTH, 145_825_000, p["los"])
    assert 2_000 < up["shift_hz"] < 4_000 and abs(mid["shift_hz"]) < 300 and -4_000 < down["shift_hz"] < -2_000


def test_capture_tracks_doppler_and_decodes(app):
    from listening_post.sources.sim import SimSignal
    app.tle_text = TLE
    st = app.stations.open("sim", {})
    st.source.scene = [SimSignal(145_825_000, "nfm", -60, "aprs:RS0ISS>APRS:>hello from orbit", deviation_hz=3000)]
    p = max(app.sats().passes("ISS (ZARYA)", QTH, hours=24, start=T0), key=lambda p: p["max_elev_deg"])
    # three 8 s chunks starting at AOS (simulated source: pass time advances with the stream)
    (r,) = call(app, ("sat_capture", {"station": st.handle, "satellite": "iss-aprs", "aos": p["aos"],
                                      "los": p["aos"] + 24, "chunk_s": 8, "near": "40,-100", "wait_s": 55}))
    res = ok(r)
    while res["state"] == "running":
        (res,) = call(app, ("job_status", {"job": res["job"], "wait_s": 55}))
        res = ok(res)
    out = res["result"]
    assert len(out["chunks"]) == 3 and out["chunks"][0]["shift_hz"] > out["chunks"][-1]["shift_hz"] > 0
    assert any("RS0ISS>APRS" in d for d in out["unique_decodes"]) and Path(out["wav"]).exists()


def test_need_position(app):
    app.tle_text = TLE
    (r,) = call(app, ("sat_passes", {"satellite": "iss-aprs"}))
    assert r.is_error and "LP_QTH" in r.structured_content["hint"]


from test_server import app  # noqa: E402,F401


def test_iss_uhf_aprs_downlink_known():
    from listening_post.satellites import KNOWN
    d = next(k for k in KNOWN if k["key"] == "iss-aprs-uhf")
    assert d["freq_hz"] == 437_825_000 and d["decoder"] == "afsk1200"


def test_rtl_ppm_default_from_config():
    from dataclasses import replace
    from listening_post.config import Config
    from listening_post.stations import make_source
    cfg = replace(Config(), rtl_ppm=-3)
    assert make_source("rtl_tcp", {}, cfg).ppm == -3
    assert make_source("rtl_tcp", {"ppm": 5}, cfg).ppm == 5


def test_rtl_ppm_per_dongle():
    from dataclasses import replace
    from listening_post.config import Config, parse_ppm_map
    from listening_post.stations import make_source
    m = parse_ppm_map(" 192.168.86.113:1234=-4, local:1=7,junk,bad=x,=2")
    assert m == {"192.168.86.113:1234": -4, "local:1": 7}
    cfg = replace(Config(), rtl_ppm=2, rtl_ppm_by_dongle=m)
    pi = make_source("rtl_tcp", {"managed": False, "host": "192.168.86.113"}, cfg)  # port defaults to 1234
    assert (pi.ppm, pi.ppm_from, pi.dongle_key) == (-4, "LP_RTL_PPM_BY_DONGLE", "192.168.86.113:1234")
    loc1 = make_source("rtl_tcp", {"device_index": 1}, cfg)
    assert (loc1.ppm, loc1.dongle_key) == (7, "local:1")
    loc0 = make_source("rtl_tcp", {}, cfg)  # not listed: falls back to LP_RTL_PPM
    assert (loc0.ppm, loc0.ppm_from, loc0.dongle_key) == (2, "LP_RTL_PPM", "local:0")
    explicit = make_source("rtl_tcp", {"managed": False, "host": "192.168.86.113", "ppm": 0}, cfg)
    assert (explicit.ppm, explicit.ppm_from) == (0, "params")


def _fake_rtl_tcp(tuner: int):
    """A one-client rtl_tcp server: RTL0 header with the given tuner type, then silence."""
    import socket, struct, threading
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)

    def serve():
        c, _ = srv.accept()
        c.sendall(b"RTL0" + struct.pack(">II", tuner, 29))
        try:
            while True:
                c.sendall(bytes([127, 128]) * 16384)
        except OSError:
            pass
        finally:
            c.close(); srv.close()

    threading.Thread(target=serve, daemon=True).start()
    return srv.getsockname()[1]


def test_rtl_v4_covers_hf():
    from listening_post.config import Config
    from listening_post.stations import make_source
    cases = [(6, {}, 500_000), (5, {}, 24_000_000), (6, {"hf": False}, 24_000_000), (5, {"hf": True}, 500_000)]
    for tuner, extra, min_hz in cases:
        port = _fake_rtl_tcp(tuner)
        src = make_source("rtl_tcp", {"managed": False, "port": port, **extra}, Config())
        src.open()
        try:
            assert src.caps.min_hz == min_hz, (tuner, extra)
            assert any("upconverter" in n for n in src.caps.notes) == (min_hz == 500_000)
        finally:
            src.close()
