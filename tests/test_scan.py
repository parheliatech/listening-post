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
    occ[32:36] = True   # similar fragment 2 bins away → merged
    occ[60:62] = True   # narrow signals 10 bins apart → separate
    occ[72:74] = True
    assert merge_fragments(occ) == [(10, 35), (60, 61), (72, 73)]
    # weak 4-bin satellite 6 bins from a 20-bin parent merges; an equally strong one does not
    occ = np.zeros(100, dtype=bool)
    occ[10:30] = True
    occ[36:40] = True
    s = np.zeros(100)
    s[10:30], s[36:40] = 40, 25
    assert merge_fragments(occ, s) == [(10, 39)]
    s[36:40] = 38
    assert merge_fragments(occ, s) == [(10, 29), (36, 39)]
    # a moderately wide weak station 117 kHz from a 417 kHz HD envelope stays separate (live 92.9/93.3)
    occ = np.zeros(300, dtype=bool)
    occ[0:89] = occ[114:148] = True
    s = np.zeros(300)
    s[0:89], s[114:148] = 47, 22
    assert len(merge_fragments(occ, s)) == 2
    # chains do not snowball: 60-bin parent, then equal 60-bin neighbours 20 bins apart stay apart
    occ = np.zeros(300, dtype=bool)
    occ[0:60] = occ[80:140] = occ[160:220] = True
    assert len(merge_fragments(occ)) == 3


def test_recorded_fm_band_replay():
    """Per-hop spectra from the local R820T dongle (88–108 MHz, 2026-11-26, clip-driven gain back-off
    active). US FM channels sit on odd tenths of a MHz; every detection should land on one."""
    from pathlib import Path

    from listening_post.scan import replay_hops

    z = np.load(Path(__file__).parent / "fixtures" / "rtl" / "fm_band_hops_20261126.npz")
    r = replay_hops(ScanParams(88_000_000, 108_000_000), z["centers"], z["mean"], z["maxh"], float(z["fs"]),
                    overload=z["overload"], gains=z["gains"])
    assert len(r.detections) >= 30
    def grid_err(f):
        e = (f - 100_000) % 200_000
        return min(e, 200_000 - e)
    off_grid = [d.freq_hz for d in r.detections if grid_err(d.freq_hz) > 25_000]
    assert len(off_grid) <= 2, off_grid  # merged neighbours (e.g. 100.7 + 100.9) may land between
    assert max(d.bw99_hz for d in r.detections) < 500_000  # no band-wide blobs


def test_recorded_fm_hd_neighbours_stay_separate():
    """Second dongle recording: 92.9 and 93.7 carry HD-Radio sidebands (~400 kHz envelopes) with a
    weak analog 93.3 between them. They once chained into one 1.1 MHz detection."""
    from pathlib import Path

    from listening_post.scan import replay_hops

    z = np.load(Path(__file__).parent / "fixtures" / "rtl" / "fm_band_hops_20261126b.npz")
    r = replay_hops(ScanParams(88_000_000, 108_000_000), z["centers"], z["mean"], z["maxh"], float(z["fs"]),
                    overload=z["overload"], gains=z["gains"])
    for f in (92.9e6, 93.3e6, 93.7e6):
        hits = _near(r.detections, f, 30e3)
        assert len(hits) == 1, (f, [d.to_dict() for d in _near(r.detections, f, 300e3)])
    assert _near(r.detections, 92.9e6, 30e3)[0].bw99_hz > 250e3  # HD sidebands joined to their carrier
    assert max(d.bw99_hz for d in r.detections) < 500_000
