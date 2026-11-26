"""Pin the vendored native FT8 decoder against WSJT-X reference decodes (ft8_lib test set).

Baseline measured 2026-11-25: 115/206 messages (55.8 %), 0 false decodes; every reference
message at ≥ +15 dB decoded. Recall is low at all SNRs (11/21 in 0..+4 dB), pointing to
missing multi-pass subtraction rather than only weak-signal sensitivity — see PLANS.md.
These thresholds are regression floors, not goals.
"""
import pytest

from ft8_util import fixtures, load_reference, load_wav_12k, normalize
from listening_post._vendor.omnisdr.dsp.ftx_decoder import FtxDecoder

FILES = fixtures()


@pytest.fixture(scope="module")
def results():
    out = {}
    for wav in FILES:
        got = {normalize(r.message) for r in FtxDecoder().decode_ft8(load_wav_12k(wav))}
        out[wav.name] = (load_reference(wav.with_suffix(".txt")), got)
    return out


def test_fixture_set_present():
    assert len(FILES) == 14


@pytest.mark.parametrize("name", [w.name for w in FILES])
def test_no_false_decodes(results, name):
    ref, got = results[name]
    assert got <= ref, f"decodes not in WSJT-X reference: {sorted(got - ref)}"


def test_overall_recall_floor(results):
    ref_n = sum(len(r) for r, _ in results.values())
    hit_n = sum(len(r & g) for r, g in results.values())
    assert ref_n == 206
    assert hit_n >= 110, f"recall regressed: {hit_n}/{ref_n}"


def test_known_message_decodes(results):
    _, got = results["191111_110130.wav"]
    assert "CQ R7IW LN35" in got
