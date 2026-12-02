"""Crystal calibration against known carriers (fake dongle with a set crystal error)."""
from types import SimpleNamespace

import numpy as np
import pytest

from listening_post import calibrate


class FakeDongle:
    """Shows carriers at ref·(1 + (err + ppm)·1e-6): a correction of −err cancels the error."""

    def __init__(self, err_ppm, refs, outliers=None, seed=1):
        self.err, self.ppm, self.center_hz = err_ppm, 0, 0
        self.refs = list(refs)
        self.outliers = outliers or {}  # ref -> transmitter's own offset in Hz
        self.rng = np.random.default_rng(seed)
        self.caps = SimpleNamespace(provides_iq=True, sample_rate=2_400_000, min_hz=24_000_000, max_hz=1_766_000_000)

    def tune(self, f):
        self.center_hz = int(f)
        return self.center_hz

    def set_ppm(self, p):
        self.ppm = int(p)
        return self.ppm

    def capture_iq(self, n, timeout_s=10.0):
        fs = self.caps.sample_rate
        t = np.arange(n) / fs
        x = (self.rng.normal(size=n) + 1j * self.rng.normal(size=n)) * 0.05
        for r in self.refs:
            seen = (r + self.outliers.get(r, 0)) * (1 + (self.err + self.ppm) * 1e-6) - self.center_hz
            if abs(seen) < fs / 2:
                x = x + np.exp(2j * np.pi * seen * t)
        return x.astype(np.complex64)


def test_peak_offset_subbin():
    fs = 2_400_000
    t = np.arange(1 << 20) / fs
    off, snr = calibrate.peak_offset(np.exp(2j * np.pi * (300_000 + 123.4) * t), fs, 300_000)
    assert off == pytest.approx(123.4, abs=0.5) and snr > 40


def test_consensus_rejects_offset_transmitters():
    rows = [{"ppm": v} for v in (3.0, 3.1, 2.9, 3.05, 16.4, -21.0, 0.48)]
    c = calibrate.consensus(rows)
    assert c["ppm"] == pytest.approx(3.01, abs=0.05) and c["n_used"] == 4


def test_measure_recovers_error_and_recommends_setting():
    pilots = calibrate.atsc_pilots()
    live = [pilots[i] for i in (1, 8, 10, 14, 20, 25)]
    src = FakeDongle(2.8, live, outliers={live[2]: 7_000})
    r = calibrate.measure(src)
    assert r["ppm"] == pytest.approx(2.8, abs=0.05)
    assert r["recommended_ppm"] == -3 and r["n_used"] == 5
    src.set_ppm(-3)  # measured error is the dongle's, whatever correction is applied
    assert calibrate.measure(src)["ppm"] == pytest.approx(2.8, abs=0.05)


def test_persist_keeps_other_lines(tmp_path):
    p = tmp_path / "config.env"
    p.write_text("# c\nLP_QTH=DM42\nLP_RTL_PPM=0\n")
    calibrate.persist_ppm(p, -3)
    assert p.read_text() == "# c\nLP_QTH=DM42\nLP_RTL_PPM=-3\n"


def test_persist_per_dongle_keeps_other_dongles(tmp_path):
    p = tmp_path / "config.env"
    p.write_text("LP_RTL_PPM=-4\nLP_RTL_PPM_BY_DONGLE=192.168.86.113:1234=-4\n")
    calibrate.persist_ppm(p, 3, dongle="local:0")
    assert p.read_text() == "LP_RTL_PPM=-4\nLP_RTL_PPM_BY_DONGLE=192.168.86.113:1234=-4,local:0=3\n"
    calibrate.persist_ppm(p, -5, dongle="192.168.86.113:1234")
    assert "LP_RTL_PPM_BY_DONGLE=192.168.86.113:1234=-5,local:0=3" in p.read_text()
    q = tmp_path / "new.env"
    calibrate.persist_ppm(q, 1, dongle="local:0")
    assert q.read_text() == "LP_RTL_PPM_BY_DONGLE=local:0=1\n"


def test_history_per_dongle(tmp_path):
    base = {"measured_at": 0, "ppm": 0.0, "spread_ppm": 0.1, "n_used": 3, "recommended_ppm": 0}
    calibrate.log_history(tmp_path, {**base, "ppm": 1.0})  # pre-per-dongle entry, no key
    calibrate.log_history(tmp_path, {**base, "ppm": 2.0, "dongle": "local:0", "tuner": "R820T"})
    calibrate.log_history(tmp_path, {**base, "ppm": 3.0, "dongle": "192.168.86.113:1234"})
    assert [r["ppm"] for r in calibrate.history(tmp_path, 1, dongle="local:0")] == [2.0]
    assert calibrate.history(tmp_path, 5, dongle="local:0")[0]["tuner"] == "R820T"
    assert [r["ppm"] for r in calibrate.history(tmp_path, 5)] == [1.0, 2.0, 3.0]
