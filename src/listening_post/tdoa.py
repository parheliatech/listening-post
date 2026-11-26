"""GPS-timed TDoA with public KiwiSDRs (SPEC §7).

Pipeline
  plan     choose 3–6 GPS-locked, TDoA-enabled KiwiSDRs with free slots that cover the frequency,
           spread for good geometry around the region of interest;
  capture  open them together, record ≤ 30 s of I/Q with per-frame GPS stamps, close them together;
           per receiver, fit GPS time against sample index (rejecting stale fixes and bad fits);
  solve    resample every receiver onto one GPS time base, cross-correlate each pair → TDOA with an
           uncertainty, and evaluate the likelihood of every grid point given a propagation model
           (straight line on VHF/ground wave, F-layer hops on HF); report the most likely point and
           the 50 % / 90 % highest-density regions as GeoJSON, plus a PNG heat map.

Method after the open-source KiwiSDR TDoA tooling (hcab14/TDoA), reimplemented with NumPy/SciPy.
"""
from __future__ import annotations

import json
import math
import struct
import threading
import time
import zlib
from dataclasses import dataclass, field

import numpy as np

from listening_post.errors import BadParam, EtiquetteLimit, UpstreamUnavailable
from listening_post.geo import EARTH_KM, distance_km

C_KM_S = 299_792.458
MAX_RECEIVERS = 6
MAX_SECONDS = 30
COOLDOWN_S = 600
F_LAYER_KM = 300.0
MAX_HOP_KM = 4000.0
STALE_FIX_S = 10  # a receiver whose last GPS solution is older than this is rejected


# ----------------------------------------------------------------------------------- propagation

def path_delay_s(d_km: np.ndarray, hf: bool) -> np.ndarray:
    """One-way propagation time for great-circle distance d. HF: the fewest F-layer hops (each ≤ 4000 km
    of ground range) via a mirror at F_LAYER_KM; VHF/ground wave: the great-circle arc."""
    d = np.asarray(d_km, dtype=np.float64)
    if not hf:
        return d / C_KM_S
    n = np.maximum(1, np.ceil(d / MAX_HOP_KM))
    theta = d / n / EARTH_KM  # central angle per hop
    r, rh = EARTH_KM, EARTH_KM + F_LAYER_KM
    half = np.sqrt(r**2 + rh**2 - 2 * r * rh * np.cos(theta / 2))  # ground → reflection point
    return n * 2 * half / C_KM_S


def _dist_grid(lat: np.ndarray, lon: np.ndarray, rx: tuple[float, float]) -> np.ndarray:
    la1, lo1 = map(math.radians, rx)
    la2, lo2 = np.radians(lat), np.radians(lon)
    h = np.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.minimum(1.0, np.sqrt(h)))


# ----------------------------------------------------------------------------------- plan

def plan(directory, freq_hz: float, *, near: tuple[float, float] | None = None, n: int = 5,
         radius_km: float = 3000.0, check_reachable: bool = True) -> dict:
    """Pick receivers: GPS-locked with fixes, TDoA-enabled, a free slot, covering freq. Greedy
    farthest-point selection gives spread (TDoA geometry is poor when receivers bunch together)."""
    n = max(3, min(int(n), MAX_RECEIVERS))
    rows = directory.find(near=near, freq_hz=freq_hz, kind="kiwisdr", gps=True, tdoa=True, free=True, limit=100)
    rows = [r for r in rows if r.get("lat") is not None and (near is None or r.get("distance_km", 0) <= radius_km)]
    # only receivers that answer a status request from here (rate-limited and cached by the directory)
    unreachable = []
    if check_reachable:
        keep = []
        for r in rows[:30]:
            (keep if directory.ping(r["url"]).get("ok") else unreachable).append(r)
        rows = keep
    if len(rows) < 3:
        raise UpstreamUnavailable(f"only {len(rows)} GPS-locked TDoA KiwiSDRs with a free slot found",
                                  hint="widen radius_km, move `near`, or try another time")
    chosen = [rows[0]]
    while len(chosen) < n and len(chosen) < len(rows):
        best = max((r for r in rows if r not in chosen),
                   key=lambda r: min(distance_km((r["lat"], r["lon"]), (c["lat"], c["lon"])) for c in chosen))
        chosen.append(best)
    spread = min(distance_km((a["lat"], a["lon"]), (b["lat"], b["lon"])) for i, a in enumerate(chosen) for b in chosen[i + 1:])
    return {"freq_hz": int(freq_hz), "receivers": [{k: r.get(k) for k in ("url", "name", "lat", "lon", "grid",
                                                                           "free_slots", "distance_km")} for r in chosen],
            "min_pair_distance_km": round(spread), "candidates_considered": len(rows),
            **({"unreachable": [r["url"] for r in unreachable]} if unreachable else {})}


# ----------------------------------------------------------------------------------- capture

@dataclass
class RxCapture:
    url: str
    lat: float
    lon: float
    iq: np.ndarray
    t0: float  # GPS seconds (of week) of iq[0]
    rate: float  # GPS-measured samples per second
    fit_rms_us: float
    stamped_fraction: float
    last_fix_age_s: int
    name: str = ""
    error: str | None = None


def _capture_one(rx: dict, freq_hz: float, seconds: float, client: str, out: dict, sync: dict, passband_hz: int):
    """Connect, report in, wait for the coordinator's go, record, close. A receiver that cannot connect
    only drops itself."""
    from listening_post.sources.kiwisdr import KiwiSource
    k = None
    try:
        k = KiwiSource(url=rx["url"], client_name=client, passband_hz=passband_hz)
        k.open()
        k.tune(int(freq_hz))
        sync["connected"].add(rx["url"])
        sync["reported"].release()
        if not sync["go"].wait(timeout=60) or sync["abort"]:
            raise UpstreamUnavailable("run aborted: too few receivers connected")
        x = k.capture_iq(int(seconds * k.sample_rate), timeout_s=seconds + 15)
        end = k._ring.last_end
        stamps = [st for st in k.gps_stamps(10_000) if st.gpssec > 0 and end - len(x) <= st.write_index < end]
        total = max(1, len(x) // 512)
        if len(stamps) < 0.8 * total:
            raise UpstreamUnavailable(f"only {len(stamps)}/{total} frames carried GPS time")
        age = max(st.last_solution for st in stamps)
        if age > STALE_FIX_S:
            raise UpstreamUnavailable(f"stale GPS fix ({age} s since last solution)")
        idx = np.array([st.write_index - (end - len(x)) for st in stamps], dtype=np.float64)
        t = np.array([st.time for st in stamps])
        t = np.where(t < t[0] - 302_400, t + 604_800, t)  # GPS seconds of week wrap weekly
        a, b = np.polyfit(idx, t, 1)
        rms = float(np.std(t - (a * idx + b)) * 1e6)
        if rms > 5:
            raise UpstreamUnavailable(f"GPS stamps do not fit a steady clock (rms {rms:.1f} µs)")
        out[rx["url"]] = RxCapture(rx["url"], rx["lat"], rx["lon"], x, float(b), float(1 / a), rms,
                                   len(stamps) / total, int(age), rx.get("name", ""))
    except Exception as e:
        if rx["url"] not in sync["connected"]:
            sync["reported"].release()  # report in as failed
        out[rx["url"]] = RxCapture(rx["url"], rx.get("lat") or 0, rx.get("lon") or 0, np.zeros(0, np.complex64), 0, 0,
                                   0, 0, 255, rx.get("name", ""), error=f"{type(e).__name__}: {getattr(e, 'message', e)}")
    finally:
        if k is not None:
            k.close()


class Guard:
    """Etiquette for TDoA: explicit runs only, ≤ 6 receivers, ≤ 30 s, a cooldown between runs."""

    def __init__(self, cooldown_s: float = COOLDOWN_S):
        self.cooldown_s = cooldown_s
        self.last = 0.0

    def check(self, n: int, seconds: float) -> None:
        if n > MAX_RECEIVERS:
            raise EtiquetteLimit(f"at most {MAX_RECEIVERS} receivers per TDoA run")
        if seconds > MAX_SECONDS:
            raise EtiquetteLimit(f"TDoA captures are limited to {MAX_SECONDS} s")
        wait = self.cooldown_s - (time.time() - self.last)
        if wait > 0:
            raise EtiquetteLimit(f"TDoA cooldown: next run in {wait:.0f} s",
                                 hint="each run takes a slot on several volunteer receivers at once")
        self.last = time.time()


def capture(plan_: dict, seconds: float = 15.0, client: str = "listening-post", passband_hz: int = 5000,
            connect_timeout_s: float = 30.0) -> list[RxCapture]:
    """Connect to every planned receiver at once; when all have connected or failed, start recording on
    those that connected (at least three), so they cover the same GPS interval."""
    rxs = plan_["receivers"]
    sync = {"connected": set(), "reported": threading.Semaphore(0), "go": threading.Event(), "abort": False}
    out: dict[str, RxCapture] = {}
    threads = [threading.Thread(target=_capture_one, args=(rx, plan_["freq_hz"], seconds, client, out, sync, passband_hz),
                                daemon=True) for rx in rxs]
    for t in threads:
        t.start()
    deadline = time.monotonic() + connect_timeout_s
    for _ in rxs:
        if not sync["reported"].acquire(timeout=max(0.0, deadline - time.monotonic())):
            break  # stragglers still handshaking are left out
    sync["abort"] = len(sync["connected"]) < 3
    sync["go"].set()
    for t in threads:
        t.join(seconds + 60)
    return [out.get(rx["url"]) or RxCapture(rx["url"], rx["lat"], rx["lon"], np.zeros(0, np.complex64), 0, 0, 0, 0, 255,
                                            error="did not connect in time") for rx in rxs]


def save(caps: list[RxCapture], path: str, meta: dict) -> None:
    good = [c for c in caps if c.error is None]
    np.savez_compressed(path, meta=json.dumps(meta), urls=np.array([c.url for c in good]),
                        names=np.array([c.name for c in good]), lat=np.array([c.lat for c in good]),
                        lon=np.array([c.lon for c in good]), t0=np.array([c.t0 for c in good]),
                        rate=np.array([c.rate for c in good]), fit_rms_us=np.array([c.fit_rms_us for c in good]),
                        **{f"iq{i}": c.iq for i, c in enumerate(good)})


def load(path: str) -> tuple[list[RxCapture], dict]:
    z = np.load(path)
    caps = [RxCapture(str(z["urls"][i]), float(z["lat"][i]), float(z["lon"][i]), z[f"iq{i}"], float(z["t0"][i]),
                      float(z["rate"][i]), float(z["fit_rms_us"][i]), 1.0, 0, str(z["names"][i]))
            for i in range(len(z["urls"]))]
    return caps, json.loads(str(z["meta"]))


# ----------------------------------------------------------------------------------- solve

def common_timebase(caps: list[RxCapture], rate: float = 12_000.0) -> tuple[np.ndarray, list[np.ndarray]]:
    """Resample every receiver onto one GPS time grid covering the window all of them recorded."""
    t_start = max(c.t0 for c in caps) + 0.2  # skip any start-up transient
    t_end = min(c.t0 + len(c.iq) / c.rate for c in caps) - 0.2
    if t_end - t_start < 2:
        raise BadParam(f"receivers share only {max(0, t_end - t_start):.1f} s of GPS time")
    t = np.arange(t_start, t_end, 1 / rate)
    out = []
    for c in caps:
        pos = (t - c.t0) * c.rate
        i = np.arange(len(c.iq))
        out.append((np.interp(pos, i, c.iq.real) + 1j * np.interp(pos, i, c.iq.imag)).astype(np.complex64))
    return t, out


def pair_tdoa(a: np.ndarray, b: np.ndarray, rate: float, max_lag_s: float = 0.03) -> dict:
    """Arrival time of a minus arrival time of b from the cross-correlation peak of the band-limited I/Q
    magnitudes' fluctuations (robust to carrier phase and small frequency offsets)."""
    def prep(x):
        e = np.abs(x).astype(np.float64)
        e -= e.mean()
        return e / (np.linalg.norm(e) + 1e-30)
    ea, eb = prep(a), prep(b)
    n = 1 << int(math.ceil(math.log2(2 * len(ea))))
    xc = np.fft.irfft(np.fft.rfft(ea, n) * np.conj(np.fft.rfft(eb, n)), n)
    m = int(max_lag_s * rate)
    lags = np.concatenate([np.arange(0, m + 1), np.arange(-m, 0)])
    vals = np.concatenate([xc[: m + 1], xc[-m:]])
    k = int(np.argmax(vals))
    peak = float(vals[k])
    # parabolic refinement on the neighbours (indices into the circular correlation)
    i = lags[k] % n
    y0, y1, y2 = xc[(i - 1) % n], xc[i], xc[(i + 1) % n]
    den = y0 - 2 * y1 + y2
    frac = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    lag_s = (lags[k] + frac) / rate
    # width of the main peak (−3 dB) → timing uncertainty; sidelobe ratio → reliability
    half = peak / 2
    j0 = j1 = i
    while xc[(j0 - 1) % n] > half and i - j0 < m:
        j0 -= 1
    while xc[(j1 + 1) % n] > half and j1 - i < m:
        j1 += 1
    width_s = (j1 - j0 + 1) / rate
    mask = np.ones(len(vals), bool)
    mask[max(0, k - (j1 - j0) * 2 - 2): k + (j1 - j0) * 2 + 3] = False
    side = float(np.max(np.abs(vals[mask]))) if mask.any() else 0.0
    ratio = peak / (side + 1e-12)
    sigma = max(width_s / 4, 20e-6) * (1.0 if ratio > 2 else 3.0)
    return {"tdoa_s": float(lag_s), "sigma_s": float(sigma), "peak": round(peak, 4), "peak_to_sidelobe": round(ratio, 2),
            "usable": bool(ratio > 1.4 and peak > 0.05)}


def solve(caps: list[RxCapture], freq_hz: float, *, bbox: tuple[float, float, float, float] | None = None,
          step_deg: float | None = None, model_sigma_s: float | None = None) -> dict:
    caps = [c for c in caps if c.error is None and len(c.iq)]
    if len(caps) < 3:
        raise BadParam("TDoA needs at least three receivers with good GPS time")
    hf = freq_hz < 30e6
    rate = 12_000.0
    _t, sig = common_timebase(caps, rate)
    pairs = []
    for i in range(len(caps)):
        for j in range(i + 1, len(caps)):
            r = pair_tdoa(sig[i], sig[j], rate)
            r.update(a=i, b=j, a_url=caps[i].url, b_url=caps[j].url)
            pairs.append(r)
    good = [p for p in pairs if p["usable"]]
    if len(good) < 2:
        raise UpstreamUnavailable("too few pairs correlate: the signal needs modulation (AM, data, keying) "
                                  "that every receiver hears", details={"pairs": pairs})
    lats, lons = [c.lat for c in caps], [c.lon for c in caps]
    if bbox is None:
        pad = 15.0
        bbox = (max(-80, min(lats) - pad), min(80, max(lats) + pad), min(lons) - pad * 1.5, max(lons) + pad * 1.5)
    la0, la1, lo0, lo1 = bbox
    step = step_deg or max(0.1, min(0.5, (la1 - la0) / 200))
    glat = np.arange(la0, la1 + 1e-9, step)
    glon = np.arange(lo0, lo1 + 1e-9, step)
    LAT, LON = np.meshgrid(glat, glon, indexing="ij")
    delay = [path_delay_s(_dist_grid(LAT, LON, (c.lat, c.lon)), hf) for c in caps]
    # ionospheric path uncertainty dominates on HF
    msig = model_sigma_s if model_sigma_s is not None else (150e-6 if hf else 20e-6)
    ll = np.zeros_like(LAT)
    for p in good:
        pred = delay[p["a"]] - delay[p["b"]]
        s2 = p["sigma_s"] ** 2 + msig**2
        ll -= (pred - p["tdoa_s"]) ** 2 / (2 * s2)
    post = np.exp(ll - ll.max()) * np.cos(np.radians(LAT))  # equal-area weighting
    post /= post.sum()
    k = np.unravel_index(int(np.argmax(post)), post.shape)
    best = (float(LAT[k]), float(LON[k]))
    regions = {}
    order = np.argsort(post, axis=None)[::-1]
    csum = np.cumsum(post.ravel()[order])
    for lvl in (0.5, 0.9):
        cells = order[: int(np.searchsorted(csum, lvl)) + 1]
        regions[lvl] = np.zeros(post.size, bool)
        regions[lvl][cells] = True
        regions[lvl] = regions[lvl].reshape(post.shape)
    area = {lvl: float(np.sum(regions[lvl] * (111.2 * step) ** 2 * np.cos(np.radians(LAT)))) for lvl in regions}
    return {"best": {"lat": round(best[0], 3), "lon": round(best[1], 3)},
            "region_area_km2": {"50%": round(area[0.5]), "90%": round(area[0.9])},
            "pairs": [{k: v for k, v in p.items() if k not in ("a", "b")} | {"tdoa_ms": round(p["tdoa_s"] * 1e3, 4)}
                      for p in pairs],
            "receivers": [{"url": c.url, "name": c.name, "lat": c.lat, "lon": c.lon, "rate": round(c.rate, 5),
                           "gps_fit_rms_us": round(c.fit_rms_us, 3)} for c in caps],
            "model": {"propagation": f"F-layer hops at {F_LAYER_KM:.0f} km" if hf else "straight line",
                      "model_sigma_us": round(msig * 1e6), "grid_step_deg": step, "bbox": list(map(float, bbox))},
            "_grid": (glat, glon, post, regions)}


def contains(res: dict, lat: float, lon: float, level: float = 0.5) -> bool:
    glat, glon, _post, regions = res["_grid"]
    i = int(np.argmin(np.abs(glat - lat)))
    j = int(np.argmin(np.abs(glon - lon)))
    return bool(regions[level][i, j])


def geojson(res: dict) -> dict:
    """Regions as MultiPolygons of grid cells (exact cells, not smoothed contours), the best point
    and the receivers."""
    glat, glon, _post, regions = res["_grid"]
    step = float(glat[1] - glat[0]) if len(glat) > 1 else 0.5
    feats = []
    for lvl in (0.9, 0.5):
        polys = []
        for i, j in zip(*np.nonzero(regions[lvl])):
            la, lo, h = float(glat[i]), float(glon[j]), step / 2
            polys.append([[[lo - h, la - h], [lo + h, la - h], [lo + h, la + h], [lo - h, la + h], [lo - h, la - h]]])
        feats.append({"type": "Feature", "properties": {"region": f"{int(lvl * 100)}%"},
                      "geometry": {"type": "MultiPolygon", "coordinates": polys}})
    feats.append({"type": "Feature", "properties": {"most_likely": True},
                  "geometry": {"type": "Point", "coordinates": [res["best"]["lon"], res["best"]["lat"]]}})
    for r in res["receivers"]:
        feats.append({"type": "Feature", "properties": {"receiver": r["name"] or r["url"]},
                      "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]}})
    return {"type": "FeatureCollection", "features": feats}


def heatmap_png(res: dict, path: str, truth: tuple[float, float] | None = None) -> None:
    """Likelihood heat map (log scale), 50 % region outlined, receivers white, truth (if known) green."""
    glat, glon, post, regions = res["_grid"]
    v = np.log10(post + post.max() * 1e-6)
    v = (v - v.min()) / (np.ptp(v) + 1e-12)
    rgb = np.stack([np.clip(1.5 * v, 0, 1), np.clip(1.5 * v - 0.5, 0, 1), np.clip(0.5 - v, 0, 1) * 0.6], -1)
    edge = regions[0.5] & ~(np.roll(regions[0.5], 1, 0) & np.roll(regions[0.5], -1, 0)
                            & np.roll(regions[0.5], 1, 1) & np.roll(regions[0.5], -1, 1))
    rgb[edge] = [1, 1, 1]

    def mark(lat, lon, color):
        i = int(np.argmin(np.abs(glat - lat)))
        j = int(np.argmin(np.abs(glon - lon)))
        rgb[max(0, i - 2):i + 3, max(0, j - 2):j + 3] = color
    for r in res["receivers"]:
        mark(r["lat"], r["lon"], [1, 1, 1])
    if truth:
        mark(*truth, [0, 1, 0])
    mark(res["best"]["lat"], res["best"]["lon"], [0, 1, 1])
    img = (rgb[::-1] * 255).astype(np.uint8)  # north up
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)
