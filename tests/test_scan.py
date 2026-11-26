"""scan_iq against the simulator scene (ground truth in sources/sim.py:default_scene)."""
import numpy as np
import pytest

from listening_post.errors import BadParam
from listening_post.scan import ScanParams, merge_fragments, scan_iq
from listening_post.sources.sim import SimSignal, SimSource


def _scan(lo, hi, scene=None, **kw):
    src = SimSource(scene=scene)
    src.open()
    return src, scan_iq(src, ScanParams(int(lo), int(hi), **kw))


def _near(dets, f, tol):
    return [d for d in dets if abs(d.freq_hz - f) <= tol]


def test_fm_band_finds_both_stations_and_backs_off_gain():
    src, r = _scan(88e6, 108e6, dwell_s=0.3)
    assert len(_near(r.detections, 99.5e6, 20e3)) == 1
    assert len(_near(r.detections, 98.1e6, 20e3)) == 1
    assert len(r.detections) == 2, [d.to_dict() for d in r.detections]
    strong = [h for h in r.hops if abs(h["center_hz"] - 99.5e6) < 0.9e6]
    assert all(h["backoffs"] > 0 and not h["overload"] for h in strong)
    assert src.gain_db == 29.7  # restored after the scan
    d = _near(r.detections, 99.5e6, 20e3)[0]
    assert 50e3 < d.bw99_hz < 200e3


def test_2m_tags_spur_and_carrier():
    _, r = _scan(144e6, 147e6, dwell_s=0.5)
    spur = _near(r.detections, 144.0e6, 1e3)
    assert spur and "possible_spur" in spur[0].tags  # 5 × 28.8 MHz
    car = _near(r.detections, 145.0e6, 2e3)
    assert car and "carrier" in car[0].tags and "possible_spur" not in car[0].tags
    voice = _near(r.detections, 146.52e6, 5e3)
    assert voice and "carrier" not in voice[0].tags
    assert _near(r.detections, 144.39e6, 5e3)  # APRS burst is on at the scan start


def test_40m_narrowband_modes():
    _, r = _scan(7.0e6, 7.3e6, dwell_s=0.5)
    assert _near(r.detections, 7_030_000, 100)  # CW
    assert _near(r.detections, 7_045_200, 300)  # RTTY (USB, 2125/2295 Hz tones)
    assert _near(r.detections, 7_075_000, 1_500)  # FT8 activity
    assert _near(r.detections, 7_199_500, 800)  # LSB voice
    for d in r.detections:
        assert d.bandwidth_hz < 3_000


def test_ook_burst_is_one_bursty_detection():
    scene = [SimSignal(433_920_000, "ook", -58, period_s=1.0, on_s=0.15)]
    _, r = _scan(433.6e6, 434.2e6, scene=scene, dwell_s=2.0)
    hits = _near(r.detections, 433.92e6, 20e3)
    assert len(hits) == 1, [d.to_dict() for d in r.detections]
    d = hits[0]
    assert "bursty" in d.tags and d.duty < 0.5 and d.bursts >= 2
    assert len(r.detections) == 1


def test_overload_is_flagged_when_gain_cannot_back_off():
    scene = [SimSignal(100e6, "wfm", 0, "tone:1000")]
    src = SimSource(scene=scene)
    src.open()
    r = scan_iq(src, ScanParams(int(99.5e6), int(100.5e6), dwell_s=0.2, auto_gain=False))
    assert r.hops[0]["overload"] and r.hops[0]["clip_ratio"] > 0.002
    assert all("overload" in d.tags for d in r.detections)


def test_noise_only_has_no_detections():
    src = SimSource(scene=[], spurs=False)
    src.open()
    r = scan_iq(src, ScanParams(int(200e6), int(204e6), dwell_s=0.3))
    assert r.detections == [], [d.to_dict() for d in r.detections]


def test_bad_ranges():
    src = SimSource(scene=[])
    with pytest.raises(BadParam):
        scan_iq(src, ScanParams(100, 50))
    with pytest.raises(BadParam):
        scan_iq(src, ScanParams(1_700_000_000, 1_800_000_000))


def test_merge_fragments():
    occ = np.zeros(100, dtype=bool)
    occ[10:30] = True   # wide signal
    occ[34:37] = True   # excursion 4 bins away → merged
    occ[60:62] = True   # narrow signals 10 bins apart → separate
    occ[72:74] = True
    assert merge_fragments(occ) == [(10, 36), (60, 61), (72, 73)]
