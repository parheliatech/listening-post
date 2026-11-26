"""TDoA solver on synthetic captures with known truth, plus propagation and planning sanity."""
import json

import numpy as np
import pytest

from listening_post import tdoa
from tdoa_synth import make

CHU = (45.2947, -75.7525)  # CHU Ottawa
RXS = [(40.7, -74.0), (42.4, -83.0), (47.6, -71.0), (39.0, -77.5), (44.0, -88.0)]


def test_hf_path_delay_is_longer_than_ground():
    d = np.array([100.0, 1000.0, 5000.0])
    hf, gw = tdoa.path_delay_s(d, True), tdoa.path_delay_s(d, False)
    assert np.all(hf > gw) and hf[0] > 2 * tdoa.F_LAYER_KM / tdoa.C_KM_S * 0.99


def test_pair_tdoa_recovers_delay():
    caps = make(CHU, RXS[:2], seconds=8)
    t, sig = tdoa.common_timebase(caps)
    r = tdoa.pair_tdoa(sig[0], sig[1], 12_000)
    from listening_post.geo import distance_km
    want = (tdoa.path_delay_s(np.array([distance_km(CHU, RXS[0])]), True)
            - tdoa.path_delay_s(np.array([distance_km(CHU, RXS[1])]), True))[0]
    assert r["usable"] and abs(r["tdoa_s"] - want) < 15e-6, (r, want)


@pytest.mark.parametrize("seed", [0, 1])
def test_solver_contains_truth(seed):
    caps = make(CHU, RXS, seed=seed, model_jitter_s=60e-6)
    res = tdoa.solve(caps, 7_850_000, bbox=(30, 60, -100, -55), step_deg=0.1)
    assert tdoa.contains(res, *CHU, 0.5), res["best"]
    from listening_post.geo import distance_km
    assert distance_km(CHU, (res["best"]["lat"], res["best"]["lon"])) < 150
    gj = tdoa.geojson(res)
    assert [f["properties"].get("region") for f in gj["features"][:2]] == ["90%", "50%"]
    json.dumps(gj)


def test_unmodulated_carrier_refuses(tmp_path):
    caps = make(CHU, RXS[:3], seconds=6)
    for k, c in enumerate(caps):  # a pure carrier with each receiver's own noise: nothing to correlate
        c.iq = (np.exp(1j * np.arange(len(c.iq)) * 0.01)
                + 0.01 * np.random.default_rng(k).standard_normal(len(c.iq))).astype(np.complex64)
    with pytest.raises(Exception) as e:
        tdoa.solve(caps, 7_850_000)
    assert "modulation" in str(e.value.message if hasattr(e.value, "message") else e.value)


def test_save_load_png(tmp_path):
    caps = make(CHU, RXS[:4], seconds=6)
    p = tmp_path / "cap.npz"
    tdoa.save(caps, str(p), {"freq_hz": 7_850_000})
    back, meta = tdoa.load(str(p))
    assert len(back) == 4 and meta["freq_hz"] == 7_850_000 and abs(back[0].rate - caps[0].rate) < 1e-9
    res = tdoa.solve(back, meta["freq_hz"], bbox=(30, 60, -100, -55), step_deg=0.25)
    tdoa.heatmap_png(res, str(tmp_path / "m.png"), truth=CHU)
    assert (tmp_path / "m.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_guard_cooldown():
    g = tdoa.Guard(cooldown_s=600)
    g.check(4, 15)
    with pytest.raises(Exception):
        g.check(4, 15)
    with pytest.raises(Exception):
        tdoa.Guard().check(7, 15)


def test_kiwi_connection_budget():
    from listening_post.errors import EtiquetteLimit
    from listening_post.sources.kiwisdr import ConnectionBudget
    b = ConnectionBudget(per_host=2, total=3)
    b.take("a"); b.take("a")
    with pytest.raises(EtiquetteLimit):
        b.take("a")
    b.take("b")
    with pytest.raises(EtiquetteLimit):
        b.take("c")
