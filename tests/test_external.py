"""Subprocess decoder adapters: plumbing and parsing with fake executables on PATH, plus the real
tools (skipped until installed)."""
import os
import shutil
import stat
import sys
import textwrap

import numpy as np
import pytest

from listening_post.decoders import external, registry
from listening_post.sim import generators as g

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
}


@pytest.fixture()
def fake_bin(tmp_path, monkeypatch):
    for name, body in FAKES.items():
        p = tmp_path / name
        p.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body))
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
