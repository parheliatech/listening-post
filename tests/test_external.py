"""Subprocess decoder adapters: plumbing and parsing with fake executables on PATH, plus the real
tools (skipped until installed)."""
import json
import os
import shutil
import stat
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from listening_post.decoders import external, registry
from listening_post.sim import generators as g

# real libacars output (decode_acars_apps, LA_JSON=1): CPDLC uplink, ADS-C, CPDLC downlink, Data Comm logon
LIBACARS = str(Path(__file__).parent / "fixtures" / "libacars" / "samples.jsonl")

FAKES = {
    "multimon-ng": r'''
        import sys
        data = sys.stdin.buffer.read()
        assert "-t" in sys.argv and "raw" in sys.argv and "POCSAG1200" in sys.argv, sys.argv
        assert len(data) > 22050 * 2, len(data)  # ≥ 1 s of s16 audio at 22.05 kHz
        print("POCSAG1200: Address: 1234567  Function: 3  Alpha:   TEST PAGE<NUL>")
        print("EAS: ZCZC-WXR-TOR-029095+0030-1051700-KEAX/NWS-")
        print("DTMF: 5")
        print("AFSK1200: fm W1AW-9 to APRS UI  pid=F0")
    ''',
    "direwolf": r'''
        import sys
        data = sys.stdin.buffer.read()
        assert "-r" in sys.argv and "22050" in sys.argv and sys.argv[-1] == "-", sys.argv
        print("Dire Wolf version 1.8")
        print("[0.4] W1AW-9>APRS,WIDE1-1:!4140.00N/07240.00W>hello")
        print("[0.4] W1AW-9>APRS,WIDE1-1:!4140.00N/07240.00W>hello")
    ''',
    "rtl_433": r'''
        import sys, json
        data = sys.stdin.buffer.read()
        i = sys.argv.index("-s"); assert sys.argv[i + 1] == "250000"
        assert "cu8:-" in sys.argv and len(data) % 2 == 0 and len(data) >= 250000 * 2 * 5, len(data)
        print("rtl_433 version 25.12")
        print(json.dumps({"time": "@0.5s", "model": "Acurite-Tower", "id": 1234, "temperature_C": 21.5, "mic": "CHECKSUM"}))
        print(json.dumps({"time": "@0.9s", "model": "Generic-Remote", "id": 77, "cmd": 4}))
    ''',
    "readsb": r"""
        import sys
        data = sys.stdin.buffer.read()
        a = sys.argv
        assert a[a.index("--device-type") + 1] == "ifile" and a[a.index("--ifile") + 1] == "-", a
        assert a[a.index("--iformat") + 1] == "UC8" and "--raw" in a, a
        assert len(data) >= 2_400_000 * 2 * 4, len(data)  # ≥ 4 s of 2.4 MS/s CU8
        print("*8D4840D6202CC371C32CE0576098;")   # KLM1023 identification (mode-s.org test vector)
        print("*8D4840D6202CC371C32CE0576098;")
        print("*8D40621D58C382D690C8AC2863A7;")   # airborne position, ICAO 40621D
        print("*5D4840D6E5A0B3;")                  # DF11 all-call reply from 4840D6
        print("*20001838CA3804;")                  # DF4: address/parity overlay
    """,
    "AIS-catcher": r"""
        import sys, json
        data = sys.stdin.buffer.read()
        a = sys.argv
        assert a[a.index("-r") + 1] == "CU8" and a[a.index("-r") + 2] == "." and a[a.index("-s") + 1] == "288000", a
        assert a[a.index("-o") + 1] == "5" and len(data) >= 288_000 * 2 * 9, len(data)
        print("AIS-catcher v0.70")
        for m in ({"class": "AIS", "mmsi": 366123456, "type": 1, "channel": "A", "lat": 37.81, "lon": -122.41,
                   "speed": 10.2, "nmea": ["!AIVDM,1,1,,A,15MgK45P3@G?fl0E`JbR0OwT0@MS,0*4E"]},
                  {"class": "AIS", "mmsi": 366123456, "type": 5, "channel": "B", "shipname": "EXAMPLE STAR",
                   "callsign": "WDA1234", "nmea": ["!AIVDM,2,1,1,B,...,0*00"]},
                  {"class": "AIS", "mmsi": 211000001, "type": 18, "channel": "B", "lat": 37.80, "lon": -122.40,
                   "nmea": ["!AIVDM,1,1,,B,B5NJ;PP005l4ot5Isbl03wsUkP06,0*76"]}):
            print(json.dumps(m))
    """,
    "acarsdec": r"""
        import sys, json
        data = sys.stdin.buffer.read()
        a = sys.argv
        i = a.index("--iqfile"); sr = a[i + 1]
        assert sr.startswith("file=/dev/stdin,sr=") and sr.endswith(",format=U8"), a
        centre, chans = a[a.index("-c") + 1], a[a.index("json:file") + 1:]
        print(json.dumps({"argv": {"sr": sr, "centre": centre, "chans": chans}}))
        print(json.dumps({"timestamp": 1752154097.8, "channel": 0, "freq": 131.55, "level": -34.6, "error": 0,
                          "mode": "2", "label": "H1", "block_id": "9", "ack": False, "tail": "N827NW",
                          "flight": "NW0183", "msgno": "D52A", "text": "POSN 4040N07350W"}))
        cpdlc = json.loads(open(LIBACARS).readline())  # a real libacars FANS-1/A CPDLC uplink
        print(json.dumps({"channel": 1, "freq": 131.725, "error": 0, "mode": "2", "label": "AA", "tail": ".9M-MTB",
                          "text": "/AKLCDYA.AT1.9M-MTB215B659D84995674293583561CB9906744E9AF40F9EB",
                          "libacars": cpdlc}))
    """,
    "dumpvdl2": r"""
        import sys, json
        data = sys.stdin.buffer.read()
        a = sys.argv
        assert a[a.index("--iq-file") + 1] == "/dev/stdin" and a[a.index("--oversample") + 1] == "10", a
        assert "decoded:json:file:path=-" in a and len(data) >= 1_050_000 * 2 * 9, len(data)
        chans = a[a.index("decoded:json:file:path=-") + 1:]
        print(json.dumps({"argv": {"centre": a[a.index("--centerfreq") + 1], "chans": chans}}))
        print(json.dumps({"vdl2": {"freq": 136975000, "sig_level": -30.1, "avlc": {
            "src": {"addr": "A1B2C3", "type": "Aircraft"}, "dst": {"addr": "10816B", "type": "Ground station"},
            "frame_type": "I", "acars": {"reg": ".N123AB", "flight": "UA0001", "label": "H1", "msg_text": "HELLO"}}}}))
        lines = open(LIBACARS).read().splitlines()
        adsc = json.loads(lines[1])  # a real libacars ADS-C report
        print(json.dumps({"vdl2": {"freq": 136800000, "sig_level": -28.0, "avlc": {
            "src": {"addr": "4B1A2C", "type": "Aircraft"}, "frame_type": "I",
            "acars": {"reg": ".HB-JNB", "label": "B6", "msg_text": "/CTUE1YA.ADS.HB-JNB14...", **adsc}}}}))
    """,
    "dsd-fme": r"""
        import sys, wave
        a = sys.argv
        assert a[1] in ("-fa", "-fs") and a[a.index("-o") + 1] == "null", a
        with wave.open(a[a.index("-i") + 1]) as w:
            assert w.getframerate() == 48000 and w.getnchannels() == 1 and w.getnframes() >= 48000 * 4
        e = sys.stderr
        print("Sync: +DMR  [slot1]  slot2 | Color Code=01 | CSBK", file=e)
        print(" SLOT 1 TGT=31337 SRC=3101234 FLCO=0x00 FID=0x00 SVC=0x00 Group Call", file=e)
        print(" SLOT 1 TGT=31337 SRC=3101234 FLCO=0x00 FID=0x00 SVC=0x00 Group Call", file=e)
        print("Sync: +DMR  [slot1]  slot2 | Color Code=01 | VLC (CRC ERR)", file=e)
    """,
}


@pytest.fixture()
def fake_bin(tmp_path, monkeypatch):
    for name, body in FAKES.items():
        p = tmp_path / name
        p.write_text(f"#!{sys.executable}\nLIBACARS = {LIBACARS!r}\n" + textwrap.dedent(body))
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    return tmp_path


def test_multimon_adapter(fake_bin):
    res = registry.REGISTRY["multimon-ng"].run(np.random.default_rng(0).standard_normal(12_000 * 3) * 0.1, {})
    assert res.valid
    byp = {m["protocol"]: m for m in res.messages}
    assert byp["POCSAG1200"]["address"] == 1234567 and byp["POCSAG1200"]["text"].startswith("TEST PAGE")
    assert byp["EAS"]["header"].startswith("ZCZC-WXR-TOR") and byp["EAS"]["checked"]
    assert not byp["DTMF"]["checked"]


def test_direwolf_adapter_dedupes(fake_bin):
    res = registry.REGISTRY["direwolf"].run(np.zeros(12_000 * 2), {})
    assert res.valid and len(res.messages) == 1 and res.messages[0]["frame"].startswith("W1AW-9>APRS")


def test_rtl433_through_decode_tool(app, fake_bin):
    """decode(decoder=rtl_433) captures a 250 kS/s I/Q channel and hands it to the tool."""
    from listening_post.sources.sim import SimSignal
    from test_server import call, ok
    st = app.stations.open("sim", {})
    st.source.scene = [SimSignal(433_920_000, "ook", -58, period_s=1.0, on_s=0.2)]
    (r,) = call(app, ("decode", {"station": st.handle, "freq": "433.92M", "decoder": "rtl_433", "duration_s": 10}))
    d = ok(r)["result"]
    att = d["attempts"][0]
    assert d["confirmed"] == "rtl_433" and att["messages"][0]["model"] == "Acurite-Tower"
    # no "mic" field: rtl_433 only prints messages its protocol decoder accepted, so it counts as checked
    assert "mic" not in att["messages"][1] and att["messages"][1]["checked"]


def test_missing_binary_is_reported(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda b: None)
    with pytest.raises(Exception) as e:
        registry.get("multimon-ng")
    assert getattr(e.value, "code", "") == "decoder_missing" and "apt install multimon-ng" in e.value.hint


def test_rtl433_repeats_collapse():
    line = '{"time": "@%ss", "model": "Oregon-THGR810", "id": 1, "temperature_C": 22.8, "mic": "CHECKSUM", "rssi": %s}'
    msgs = external.parse_rtl433("\n".join(line % (t, r) for t, r in ((0.1, -1), (0.2, -2), (0.3, -1))))
    assert len(msgs) == 1 and msgs[0]["repeats"] == 3


def test_parsers_ignore_noise_lines():
    assert external.parse_multimon("multimon-ng 1.3\nEnabled demodulators: POCSAG1200\n") == []
    assert external.parse_rtl433("not json\n{\"x\": 1}\n") == []


need = lambda b: pytest.mark.skipif(shutil.which(b) is None, reason=f"{b} not installed")  # noqa: E731


def _aprs_audio():
    a = g.afsk1200_packet(g.ax25_frame("W1AW-9", "APRS", "!4140.00N/07240.00W>real tool test"))
    return np.tile(a, 3)


@need("multimon-ng")
def test_real_multimon_decodes_aprs():
    res = registry.REGISTRY["multimon-ng"].run(_aprs_audio(), {"modes": ["AFSK1200"]})
    assert res.valid and "W1AW-9" in res.text


@need("direwolf")
def test_real_direwolf_decodes_aprs():
    res = registry.REGISTRY["direwolf"].run(_aprs_audio(), {})
    assert res.valid and "W1AW-9>APRS" in res.text


from test_server import app  # noqa: E402,F401


# ----------------------------------------------------------------------------- the I/Q adapters added in Phase 3b

def _noise_iq(rate: float, seconds: float) -> np.ndarray:
    rng = np.random.default_rng(1)
    n = int(rate * seconds)
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.1).astype(np.complex64)


def test_modes_callsign_vector():
    """mode-s.org's identification example decodes to KLM1023."""
    assert external._modes_callsign(bytes.fromhex("8D4840D6202CC371C32CE0576098")[4:11]) == "KLM1023"


def test_readsb_adapter(fake_bin):
    res = registry.REGISTRY["readsb"].run(None, {"iq": _noise_iq(2_400_000, 5), "iq_rate": 2_400_000,
                                                  "center_hz": 1_090_000_000})
    assert res.valid
    by = {m.get("icao"): m for m in res.messages}
    assert by["4840D6"]["callsign"] == "KLM1023" and by["4840D6"]["count"] == 3 and by["4840D6"]["checked"]
    assert "40621D" in by and by["40621D"]["protocol"] == "ADS-B"
    other = by[None]
    assert other["other_messages"] == 1 and not other["checked"]


def test_ais_adapter_merges_by_mmsi(fake_bin):
    res = registry.REGISTRY["ais-catcher"].run(None, {"iq": _noise_iq(300_000, 10), "iq_rate": 300_000,
                                                       "center_hz": 162_000_000})
    assert res.valid and len(res.messages) == 2
    v = next(m for m in res.messages if m["mmsi"] == 366123456)
    assert v["count"] == 2 and v["shipname"] == "EXAMPLE STAR" and v["lat"] == 37.81 and v["nmea"].startswith("!AIVDM")


def _argv_line(text):
    return next(json.loads(x)["argv"] for x in text.splitlines() if x.startswith('{"argv"'))


def test_acarsdec_adapter(fake_bin):
    """A narrow capture centred on one channel decodes the channels it holds, and CPDLC comes out as 'atc'."""
    out = external._run(["acarsdec", "--iqfile", "file=/dev/stdin,sr=240000,format=U8", "-c", "131.5500",
                         "--output", "json:file", "131.550"], b"", 5)
    assert _argv_line(out)["chans"] == ["131.550"]
    res = registry.REGISTRY["acarsdec"].run(None, {"iq": _noise_iq(250_000, 3), "iq_rate": 250_000,
                                                    "center_hz": 131_550_000})
    plain, cp = res.messages
    assert res.valid and plain["tail"] == "N827NW" and plain["flight"] == "NW0183" and plain["error"] == 0
    assert "atc" not in plain and plain["protocol"] == "ACARS"
    assert cp["protocol"] == "ACARS/CPDLC" and cp["tail"] == "9M-MTB"
    atc = cp["atc"]
    assert atc["direction"] == "uplink" and atc["gs_addr"] == "AKLCDYA" and atc["air_addr"] == "9M-MTB"
    assert atc["elements"][0]["element"].startswith("AT [position] CONTACT")
    assert "fix=LUNBI" in atc["summary"] and "vhf=123.9 MHz" in atc["summary"]


def test_acarsdec_channels_in_span():
    from listening_post.decoders import external as ex
    full = ex.channels_in_span(ex.ACARS_CHANNELS_MHZ, ex.ACARS_CENTER_HZ, ex.ACARS_RATE, 15_000,
                               fixed_center_hz=ex.ACARS_CENTER_HZ)
    assert full == [130_025_000, 130_425_000, 130_450_000, 131_125_000, 131_450_000, 131_525_000, 131_550_000,
                    131_725_000]
    narrow = ex.channels_in_span(ex.ACARS_CHANNELS_MHZ, 131_550_000, 240_000, 15_000,
                                 fixed_center_hz=ex.ACARS_CENTER_HZ)
    assert narrow == [131_450_000, 131_525_000, 131_550_000]
    odd = ex.channels_in_span(ex.ACARS_CHANNELS_MHZ, 129_500_000, 240_000, 15_000, fixed_center_hz=ex.ACARS_CENTER_HZ)
    assert odd == [129_500_000]  # an unlisted frequency the caller asked for is still decoded


def test_dumpvdl2_adapter(fake_bin):
    res = registry.REGISTRY["dumpvdl2"].run(None, {"iq": _noise_iq(1_200_000, 10), "iq_rate": 1_200_000,
                                                    "center_hz": external.VDL2_CENTER_HZ})
    plain, adsc = res.messages
    assert res.valid and plain["src"] == "A1B2C3" and plain["flight"] == "UA0001" and plain["text"] == "HELLO"
    assert plain["reg"] == "N123AB" and "atc" not in plain
    assert adsc["protocol"] == "VDL2/ADS-C" and adsc["atc"]["air_addr"] == "HB-JNB"
    assert adsc["atc"]["reports"][0] == {"tag": "wpt_change_event", "lat": 51.566563, "lon": 19.261093, "alt_ft": 36000}


def test_vdl2_ground_station_names():
    """Frames from a real Tucson capture: the ground-station end is named from the bundled table."""
    frames = external.parse_dumpvdl2((Path(LIBACARS).parent / "vdl2_tucson.jsonl").read_text())
    assert frames[0]["ground_station"]["icao"] == "KTYL" and frames[0]["dst"] == "2A6745"
    gs = frames[1]["ground_station"]
    assert gs["icao"] == "KSVC" and gs["addr"] == "1012BA" and abs(gs["lat"] - 32.632) < 0.01 and gs["lon"] < 0
    assert external.vdl2_ground_station("1041ea")["icao"] == "KTUS"
    assert external.vdl2_ground_station("FFFFFF") is None and external.vdl2_ground_station(None) is None


def test_atc_datalink_on_real_libacars_output():
    from listening_post.decoders.external import atc_datalink
    rows = [atc_datalink(json.loads(x)) for x in open(LIBACARS).read().splitlines()]
    assert [r["app"] for r in rows] == ["CPDLC", "ADS-C", "CPDLC", "CPDLC"]
    down = rows[2]
    assert down["direction"] == "downlink" and down["elements"][0]["element"] == "POSITION REPORT [positionreport]"
    assert "fix=SUPUR" in down["elements"][0]["values"] and "temp_deg_c=-60 C" in down["elements"][0]["values"]
    assert len(down["summary"]) <= 300
    assert rows[3]["air_addr"] == "N856DN" and "icao_facility_designation=KATL" in rows[3]["summary"]
    assert atc_datalink({"media-adv": {"err": False}}) is None and atc_datalink(None) is None


def test_dsd_fme_adapter_is_experimental(fake_bin):
    res = registry.REGISTRY["dsd-fme"].run(None, {"iq": _noise_iq(48_000, 5), "iq_rate": 48_000, "center_hz": 446e6,
                                                   "protocol": "DMR"})
    assert res.valid  # the tool's own check passed for the TGT/SRC line...
    assert registry.REGISTRY["dsd-fme"].stability == "experimental"  # ...but an experimental decoder never confirms
    good = [m for m in res.messages if m["checked"]]
    assert len(good) == 1 and good[0]["talkgroup"] == "31337" and good[0]["source"] == "3101234"
    assert any(not m["checked"] and "CRC ERR" in m["raw"] for m in res.messages)


def test_iq_adapters_need_iq():
    for name in ("readsb", "ais-catcher", "acarsdec", "dumpvdl2", "dsd-fme"):
        with pytest.raises(Exception) as e:
            registry.REGISTRY[name].run(np.zeros(100), {})
        assert "needs I/Q" in str(e.value)


def test_ais_through_decode_tool_uses_fixed_centre(app, fake_bin):
    """decode(freq=161.975M, decoder=ais-catcher) captures around 162.000 MHz so both channels are in it."""
    from test_server import call, ok
    st = app.stations.open("sim", {})
    (r,) = call(app, ("decode", {"station": st.handle, "freq": "161.975M", "decoder": "ais-catcher", "duration_s": 10}))
    d = ok(r)["result"]
    assert d["confirmed"] == "ais-catcher" and {m["mmsi"] for m in d["attempts"][0]["messages"]} == {366123456, 211000001}


def test_readsb_through_decode_tool_gets_full_rate(app, fake_bin):
    """ADS-B needs the station's full 2.4 MS/s, not the 250 kS/s rtl_433 channel."""
    from test_server import call, ok
    st = app.stations.open("sim", {})
    (r,) = call(app, ("decode", {"station": st.handle, "freq": "1090M", "decoder": "readsb", "duration_s": 5}))
    d = ok(r)["result"]
    assert d["confirmed"] == "readsb"


def test_decoder_status_reports_iq_input():
    info = registry.REGISTRY["readsb"].info()
    assert info["input"] == "I/Q 2400 kS/s"


def test_acarsdec_repeats_collapse():
    line = json.dumps({"freq": 131.725, "tail": ".XA-VSI", "label": "SA", "msgno": "S85A", "text": "0EV092832V"})
    (m,) = external.parse_acarsdec("\n".join([line] * 3))
    assert m["repeats"] == 3 and m["tail"] == "XA-VSI"


def test_acars_and_vdl2_capture_their_whole_band():
    from listening_post.hunt import dial_for
    acars, vdl2 = registry.REGISTRY["acarsdec"], registry.REGISTRY["dumpvdl2"]
    assert dial_for(acars, 131_550_000) == dial_for(acars, 130_025_000) == external.ACARS_CENTER_HZ
    assert dial_for(acars, 129_125_000) == 129_125_000  # outside the span: captured on its own
    assert dial_for(vdl2, 136_975_000) == dial_for(vdl2, 136_650_000) == external.VDL2_CENTER_HZ


def test_cpdlc_logoff_and_reply_reference():
    """Data Comm frames heard live (KTUS area, 2026-12-01): a WILCO answering uplink 8, then a logoff."""
    from listening_post.decoders.external import atc_datalink
    wilco = {"arinc622": {"msg_type": "fans1a_cpdlc_msg", "crc_ok": True, "gs_addr": "USADCXA", "air_addr": ".N989NN",
             "cpdlc": {"err": False, "atc_downlink_msg": {"header": {"msg_id": 8, "msg_ref": 8, "timestamp": {
                 "hour": 13, "min": 52, "sec": 55}}, "atc_downlink_msg_element_id": {
                 "choice_label": "WILCO", "choice": "dM0NULL", "data": {}}}}}}
    w = atc_datalink(wilco)
    assert w["summary"] == "WILCO" and w["direction"] == "downlink" and w["msg_ref"] == 8 and "msg_type" not in w
    bye = atc_datalink({"arinc622": {"msg_type": "fans1a_cpdlc_disconnect_request", "crc_ok": True,
                                     "gs_addr": "USADCXA", "air_addr": ".N989NN", "cpdlc": {"err": False}}})
    assert bye["summary"] == "CPDLC disconnect request" and bye["air_addr"] == "N989NN"
