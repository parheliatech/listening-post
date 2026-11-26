"""Multi-pass (decode → subtract → re-decode) FT8 decoder vs WSJT-X references.

Baseline 2026-11-26: 147/206 (71.4 %) vs 115/206 single-pass vendored decoder. Three
decodes are not in the WSJT-X references; all are structurally coherent (e.g.
'JO1COV PA0CAH JO21' — Dutch call with Dutch grid, −25 dB) and judged real signals
below WSJT-X's reporting threshold, so a small number of well-formed extras is allowed.
"""
import re

import pytest

from ft8_util import fixtures, load_reference, load_wav_12k, normalize
from listening_post.decoders.ft8 import MultiPassFt8

CALL = re.compile(r"^(<\.\.\.>|<[A-Z0-9/]+>|CQ|DE|QRZ|[A-Z0-9]{1,3}[0-9][A-Z0-9]{0,4}(/[A-Z0-9]+)?)$")


@pytest.fixture(scope="module")
def results():
    return {w.name: (load_reference(w.with_suffix(".txt")), MultiPassFt8().decode(load_wav_12k(w))) for w in fixtures()}


def test_recall_floor(results):
    hit = sum(len(ref & {normalize(d.message) for d in got}) for ref, got in results.values())
    assert hit >= 142, f"multi-pass recall regressed: {hit}/206"


def test_extras_are_few_and_well_formed(results):
    extras = [d.message for ref, got in results.values() for d in got if normalize(d.message) not in ref]
    assert len(extras) <= 5, extras
    for m in extras:
        first = m.split()[0]
        assert CALL.match(first) or first.startswith("CQ"), f"malformed extra decode: {m!r}"


def test_subtraction_finds_more_than_one_pass(results):
    assert any(d.pass_no >= 2 for _, got in results.values() for d in got)


def test_reported_fields_are_sane(results):
    for _, got in results.values():
        for d in got:
            assert 100 <= d.freq_hz <= 3200
            assert -1.0 <= d.dt_s <= 3.0
            assert -30 <= d.snr_db <= 30
