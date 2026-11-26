"""Off-air broadcast FM I/Q from the local RTL-SDR, demodulated with the vendored WFM demodulator."""
from pathlib import Path

import numpy as np
from scipy import signal

from listening_post._vendor.omnisdr.core.models import DemodMode
from listening_post._vendor.omnisdr.dsp.demodulators import DemodulatorBank

PATH = Path(__file__).parent / "fixtures" / "iq" / "fm_99p3M_1p2Msps_g2p7.cu8"
FS, CENTER, STATION = 1_200_000, 99_300_000, 99_500_000


def load_cu8(p):
    raw = np.fromfile(p, dtype=np.uint8)
    return ((raw[0::2] - 127.5) + 1j * (raw[1::2] - 127.5)).astype(np.complex64) / 127.5, raw


def pilot_db(rf_hz):
    x, _ = load_cu8(PATH)
    n = np.arange(len(x))
    bb = signal.resample_poly(x * np.exp(-2j * np.pi * (rf_hz - CENTER) * n / FS), 1, 5).astype(np.complex64)
    audio = DemodulatorBank(240_000).demodulate(bb, DemodMode.WFM)
    f, p = signal.welch(audio, 240_000, nperseg=8192)
    return 10 * np.log10(p[np.argmin(abs(f - 19_000))] / np.median(p[(f > 16_500) & (f < 18_500)]))


def test_fixture_is_clean():
    x, raw = load_cu8(PATH)
    assert len(x) == 1_800_000
    assert np.mean((raw < 2) | (raw > 253)) < 1e-3, "fixture clips"


def test_station_demodulates_with_stereo_pilot():
    assert pilot_db(STATION) > 35


def test_empty_channel_has_no_pilot():
    assert pilot_db(99_000_000) < 15
