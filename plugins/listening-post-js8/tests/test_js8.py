"""JS8 plugin: reference unpacking, modem round trip, false-decode rate, message assembly.

js8call_reference_frames.tsv was produced by JS8Call's own Varicode::buildMessageFrames and
DecodedText (compiled from the JS8Call source) for the messages in js8call_reference_cases.txt.
"""
from pathlib import Path

import numpy as np
import pytest

from listening_post_js8 import assemble, decode_frames, modem, varicode

HERE = Path(__file__).parent


def reference():
    msgs, cur = [], None
    for ln in (HERE / "js8call_reference_frames.tsv").read_text().splitlines():
        p = ln.split("\t")
        if p[0] == "MSG":
            cur = {"msg": p[1], "frames": []}
            msgs.append(cur)
        elif p[0] == "F":
            cur["frames"].append((p[1], int(p[2]), p[3]))
    return msgs


def submode_of(msg_index):
    cases = (HERE / "js8call_reference_cases.txt").read_text().splitlines()
    return {0: "normal", 1: "fast", 2: "turbo", 4: "slow"}[int(cases[msg_index].split("|")[5])]


def test_unpack_matches_js8call():
    frames = [f for m in reference() for f in m["frames"]]
    assert len(frames) == 41
    for fr, i3, want in frames:
        assert varicode.unpack(fr, i3).text == want, fr


def test_heartbeat_fields():
    u = varicode.unpack("2VhoRh5uOpDm", 3)
    assert (u.kind, u.callsign, u.grid) == ("heartbeat", "K7ABC", "DM42")


def _slot(frames, sub, snr, rng, f0s):
    sm = modem.SUBMODES[sub]
    n = int((sm.period_s + 0.5) * 12000)
    a = rng.normal(size=n).astype(np.float32)
    for (fr, i3), f0 in zip(frames, f0s):
        amp = np.sqrt(2 * 10 ** (snr / 10) * 2500 / 6000)
        x = modem.synth(modem.tones_for(fr, i3, sm.costas), f0, sm.nsps, amp, rng.uniform(0, 6.28))
        n0 = int(sm.start_s * 12000)
        a[n0:n0 + len(x)] += x[: n - n0]
    return a


@pytest.mark.parametrize("sub", ["normal", "fast", "turbo", "slow"])
def test_modem_round_trip_reference_frames(sub):
    rng = np.random.default_rng(7)
    sm = modem.SUBMODES[sub]
    tones_costas = sm.costas
    picks = [("VkKV5VAPtU00", 3), ("2VhoRh5uOpDm", 3)]
    a = _slot(picks, sub, -12, rng, [800.0, 1600.0])
    got = decode_frames(a, sub, dial_hz=28_078_000)
    assert {(g["frame"], g["i3"]) for g in got} == set(picks)
    by = {g["frame"]: g for g in got}
    assert by["VkKV5VAPtU00"]["text"] == "K7ABC: W1AW SNR? "
    assert abs(by["2VhoRh5uOpDm"]["rf_hz"] - 28_079_600) <= 3
    assert tones_costas  # costas set exercised per submode


def test_normal_sensitivity_floor():
    rng = np.random.default_rng(3)
    ok = 0
    for k in range(6):
        a = _slot([("tYuMyw7BF+ZV", 0)], "normal", -19, rng, [500.0 + 300 * k])
        ok += any(g["frame"] == "tYuMyw7BF+ZV" for g in decode_frames(a, "normal"))
    assert ok >= 5


def test_no_false_decodes_on_noise():
    rng = np.random.default_rng(11)
    for _ in range(15):
        a = rng.normal(size=int(15.5 * 12000)).astype(np.float32)
        assert decode_frames(a, "normal") == []


def test_assembler_joins_multiframe_message():
    m = next(m for m in reference() if m["msg"].startswith("W1AW HELLO HOW"))
    asm = assemble.Assembler()
    done = []
    for k, (fr, i3, text) in enumerate(m["frames"]):
        f = {"frame": fr, "i3": i3, "first": bool(i3 & 1), "last": bool(i3 & 2), "text": text,
             "kind": varicode.unpack(fr, i3).kind, "callsign": "K7ABC" if k == 0 else None, "to": None, "grid": None,
             "submode": "normal", "audio_hz": 1200.0 + k, "rf_hz": 28_079_200, "snr_db": -10}
        done += asm.feed(1000.0 + 15 * k, 15, "normal", [f])
    assert len(done) == 1 and done[0]["complete"]
    assert done[0]["text"] == "K7ABC: W1AW  HELLO HOW ARE YOU TODAY? GOOD COPY HERE IN TUCSON"
