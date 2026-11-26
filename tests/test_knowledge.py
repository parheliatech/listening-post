"""Directory, callsign lookups and geo helpers with network access replaced by fixtures."""
import json
from pathlib import Path

import pytest

from listening_post import geo
from listening_post.config import Config
from listening_post.lookups import CtyDat, base_call
from listening_post.server import App
from test_server import call, ok

FIX = Path(__file__).parent / "fixtures" / "directory"
HAMDB_W1AW = {"hamdb": {"callsign": {"call": "W1AW", "class": "", "status": "A", "grid": "FN31pr", "lat": "41.71",
                                     "lon": "-72.73", "name": "ARRL HQ OPERATORS CLUB", "addr1": "225 MAIN ST",
                                     "addr2": "NEWINGTON", "state": "CT", "country": "United States"},
                        "messages": {"status": "OK"}}}
HAMDB_NONE = {"hamdb": {"callsign": {"call": "NOT_FOUND"}, "messages": {"status": "NOT_FOUND"}}}


def fake_fetch(calls):
    def fetch(url):
        calls.append(url)
        if "kiwisdr_com.js" in url:
            return (FIX / "kiwisdr_com_sample.js").read_text()
        if "receiverbook" in url:
            return (FIX / "receiverbook_sample.html").read_text()
        if "hamdb.org/v1/W1AW/" in url:
            return json.dumps(HAMDB_W1AW)
        if "hamdb.org" in url:
            return json.dumps(HAMDB_NONE)
        if "callook.info" in url:
            return json.dumps({"status": "INVALID"})
        if "dxsummit" in url:
            return json.dumps([
                {"info": "FT8 -12 dB", "dx_country": "Madeira Islands", "dx_latitude": 32.75, "dx_longitude": 16.95,
                 "de_call": "W1XYZ-@", "frequency": 7074.0, "time": "2026-11-26T21:19:35", "dx_call": "CT3IQ"},
                {"info": "CW", "dx_country": "France", "frequency": 14025.0, "time": "2026-11-26T21:18:00",
                 "dx_call": "F4HIK", "de_call": "K1AB"}])
        if "pskreporter" in url:
            return ('<?xml version="1.0"?><receptionReports>'
                    '<receptionReport receiverCallsign="ZL1ROT" receiverLocator="RF81" senderCallsign="CT3IQ" '
                    'senderLocator="IM12" frequency="7075123" flowStartSeconds="1795727000" mode="FT8" sNR="-14"/>'
                    '<receptionReport receiverCallsign="G4ABC" receiverLocator="IO91" senderCallsign="CT3IQ" '
                    'senderLocator="IM12" frequency="7075120" flowStartSeconds="1795727100" mode="FT8" sNR="3"/>'
                    '</receptionReports>')
        if url.endswith("/status"):
            return "status=active\noffline=no\nusers=1\nusers_max=4\nname=Test Kiwi North\n"
        raise OSError(f"unexpected URL {url}")
    return fetch


@pytest.fixture()
def kapp(tmp_path):
    calls = []
    a = App.create(Config(data_dir=tmp_path, qth="EN34"), db_path=str(tmp_path / "ev.sqlite"),
                   fetch=fake_fetch(calls), cty_text=(FIX / "cty_sample.dat").read_text())
    a._calls = calls
    yield a
    a.stations.close_all()


def test_find_receivers_filters_and_sorts(kapp):
    r1, r2, r3 = call(kapp, ("find_receivers", {}), ("find_receivers", {"gps": True, "tdoa": True, "free": True}),
                      ("find_receivers", {"kind": None, "freq": "14.074M", "ping": 1}))
    rows = ok(r1)["receivers"]
    urls = [r["url"] for r in rows]
    assert urls == ["http://kiwi-north.example:8073", "http://kiwi-far.example:8073"]  # no-API and offline left out
    assert rows[0]["distance_km"] < 200 and rows[0]["gps_locked"] and rows[0]["tdoa"] and rows[0]["free_slots"] == 3
    assert [r["url"] for r in ok(r2)["receivers"]] == ["http://kiwi-north.example:8073"]  # far one is full
    allk = ok(r3)["receivers"]
    assert {r["kind"] for r in allk} >= {"kiwisdr", "openwebrx", "websdr"}
    assert allk[0]["ping"]["ok"] and allk[0]["ping"]["status"]["users"] == "1"
    # cached: one fetch of each list across three calls
    assert sum("kiwisdr_com" in u for u in kapp._calls) == 1


def test_lookup_callsign_merged_with_source(kapp):
    w, vk, pmob = call(kapp, ("lookup_callsign", {"call": "W1AW"}), ("lookup_callsign", {"call": "VK6ABC"}),
                       ("lookup_callsign", {"call": "VK2/W1AW"}))
    w = ok(w)
    assert w["answered_by"] == "HamDB" and w["licence"]["grid"] == "FN31pr"
    assert "addr1" not in json.dumps(w) and "225 MAIN" not in json.dumps(w)  # no street addresses
    assert w["dxcc"]["entity"] == "United States" and w["dxcc"]["exact_call_entry"] and w["dxcc"]["cq_zone"] == 5
    assert w["path"]["to"] == "licence location" and 1000 < w["path"]["short_path"]["distance_km"] < 2500
    vk = ok(vk)
    assert vk["answered_by"].startswith("cty.dat") and vk["dxcc"]["cq_zone"] == 29 and vk["dxcc"]["lon"] == 115.85
    assert ok(pmob)["dxcc"]["entity"] == "Australia"  # operating from VK2


def test_base_call_and_cty():
    assert base_call("VK2/W1AW") == ("W1AW", "VK2")
    assert base_call("W1AW/P") == ("W1AW", "W1AW")
    assert base_call("KH6ABC/W4") == ("KH6ABC", "W4")  # the shorter part is the operating location
    cty = CtyDat((FIX / "cty_sample.dat").read_text())
    assert cty.lookup("KH6XYZ").entity.name == "Hawaii" and cty.lookup("K1ABC").entity.name == "United States"
    assert cty.lookup("3A2MW").entity.lon == 7.40


def test_geo():
    lat, lon = geo.locator_to_latlon("FN31pr")
    assert abs(lat - 41.73) < 0.03 and abs(lon - -72.71) < 0.05
    assert geo.latlon_to_locator(41.714, -72.728) == "FN31pr"
    p = geo.path(geo.parse_position("FN31"), geo.parse_position("JN58"))
    assert 6000 < p["short_path"]["distance_km"] < 6600 and 40 < p["short_path"]["bearing_deg"] < 60
    assert abs(p["short_path"]["distance_km"] + p["long_path"]["distance_km"] - 40030) < 10


def test_great_circle_tool(kapp):
    (r,) = call(kapp, ("great_circle", {"to": "OF78"}))
    res = ok(r)
    assert res["from"]["grid"].startswith("EN34") and res["short_path"]["distance_km"] > 14000


def test_spots_and_consensus(kapp):
    kapp.events.add("decode", station="st-1", confirmed=True, f_center=7_074_000,
                    payload={"decoder": "ft8", "valid": True,
                             "messages": [{"message": "CQ CT3IQ IM12", "rf_hz": 7_075_120, "snr_db": -9}]})
    dx, psk, cons = call(kapp, ("dx_spots", {"band": "40m"}), ("psk_reports", {"callsign": "ct3iq"}),
                         ("dx_consensus", {"callsign": "CT3IQ"}))
    d = ok(dx)
    assert d["count"] == 1 and d["spots"][0]["dx_call"] == "CT3IQ" and d["spots"][0]["dx_lon"] == -16.95
    p = ok(psk)
    assert p["count"] == 2 and p["reports"][0]["receiver"] == "G4ABC" and p["reports"][0]["snr_db"] == 3
    c = ok(cons)
    assert c["agreeing_sources"] == 3 and c["ours"][0]["text"] == "CQ CT3IQ IM12"
    # cached: a second PSKReporter query inside 5 minutes does not refetch
    n = sum("pskreporter" in u for u in kapp._calls)
    call(kapp, ("psk_reports", {"callsign": "CT3IQ"}))
    assert sum("pskreporter" in u for u in kapp._calls) == n


QRZ_NS = 'xmlns="http://xmldata.qrz.com"'


def qrz_fetch(log, *, expire_first=False, bad_login=False):
    state = {"logins": 0, "lookups": 0}

    def fetch(url):
        log.append(url)
        if "password=" in url:
            state["logins"] += 1
            if bad_login:
                return f'<QRZDatabase {QRZ_NS}><Session><Error>Username/password incorrect</Error></Session></QRZDatabase>'
            return f'<QRZDatabase {QRZ_NS}><Session><Key>k{state["logins"]}</Key></Session></QRZDatabase>'
        if "callsign=" in url:
            state["lookups"] += 1
            if expire_first and state["lookups"] == 1:
                return f'<QRZDatabase {QRZ_NS}><Session><Error>Session Timeout</Error></Session></QRZDatabase>'
            return (f'<QRZDatabase {QRZ_NS}><Callsign><call>DL1ABC</call><fname>Hans</fname><name>Muster</name>'
                    '<addr1>Hauptstr 1</addr1><addr2>Berlin</addr2><country>Germany</country><grid>JO62qm</grid>'
                    '<lat>52.5</lat><lon>13.4</lon><cqzone>14</cqzone><ituzone>28</ituzone></Callsign>'
                    '<Session><Key>k1</Key></Session></QRZDatabase>')
        if "hamdb" in url or "callook" in url:
            raise AssertionError("QRZ answered: the chain must stop there")
        raise OSError(url)
    return fetch, state


def test_qrz_lookup_with_session_renewal(tmp_path):
    from listening_post.lookups import Lookups
    log = []
    fetch, state = qrz_fetch(log, expire_first=True)
    L = Lookups(tmp_path, fetch=fetch, cty_text=(FIX / "cty_sample.dat").read_text(), qrz_user="me", qrz_key="s3cret")
    r = L.lookup("DL1ABC")
    assert r["answered_by"] == "QRZ" and r["licence"]["grid"] == "JO62qm" and r["licence"]["name"] == "Hans Muster"
    assert "Hauptstr" not in json.dumps(r)  # street address dropped
    assert state["logins"] == 2  # expired session → one re-login
    assert "s3cret" not in json.dumps(r)


def test_qrz_bad_login_falls_through_without_leaking(tmp_path):
    from listening_post.lookups import Lookups
    log = []
    fetch, _ = qrz_fetch(log, bad_login=True)

    def chained(url):  # QRZ refuses; the free services answer
        if "qrz.com" in url:
            return fetch(url)
        return fake_fetch([])(url)
    L = Lookups(tmp_path, fetch=chained, cty_text=(FIX / "cty_sample.dat").read_text(), qrz_user="me", qrz_key="s3cret")
    r = L.lookup("W1AW")
    assert r["answered_by"] == "HamDB" and "QRZ" in r["lookup_errors"]
    assert "s3cret" not in json.dumps(r) and "incorrect" in r["lookup_errors"]["QRZ"]


def test_qrz_not_used_without_credentials(kapp):
    (r,) = call(kapp, ("lookup_callsign", {"call": "W1AW"}))
    assert ok(r)["answered_by"] == "HamDB" and not any("qrz.com" in u for u in kapp._calls)
