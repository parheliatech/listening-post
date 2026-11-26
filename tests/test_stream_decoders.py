"""Native CW / RTTY / PSK31 stream decoders on deterministic synthetic signals.

Baselines measured 2026-11-25 (CER, mean of 3 noise seeds, SNR in 2.5 kHz):
  cw 20 wpm : 0 dB 0.00, −3 dB 0.20, −6 dB > 1   (weak — Phase 3 improvement)
  rtty 45.45: 0 dB 0.00, −3 dB 0.03, −6 dB 0.17
  psk31     : 0 dB to −9 dB 0.00, −12 dB 0.33
Thresholds below sit at the baseline with a margin; they are regression floors.
"""
import numpy as np
import pytest

from listening_post.sim import generators as g
from stream_cer import CASES, cer, run

SEEDS = (0, 1, 2)


def mean_cer(case, snr):
    msg, gen, mk, is_cw = CASES[case]
    clean = gen(msg)
    return float(np.mean([cer(msg, run(mk(), g.awgn(clean, snr, seed=s), cw=is_cw)) for s in SEEDS]))


@pytest.mark.parametrize("case", list(CASES))
def test_clean_signal_decodes_exactly(case):
    msg, gen, mk, is_cw = CASES[case]
    assert run(mk(), gen(msg), cw=is_cw).strip() == msg


@pytest.mark.parametrize(
    "case,snr,max_cer",
    [("cw20", 0, 0.05), ("rtty", 0, 0.05), ("rtty", -3, 0.15), ("psk31", -9, 0.05)],
)
def test_noise_floor(case, snr, max_cer):
    assert mean_cer(case, snr) <= max_cer
