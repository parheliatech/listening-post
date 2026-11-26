"""Band scanning and signal detection (SPEC §4.1).

I/Q sources hop across the range (half-overlapping hops when the hardware has a DC spike, so
every frequency is also seen away from some hop's centre), with automatic gain back-off while
the ADC clips. Remote receivers with a waterfall stream are scanned from that instead.

Detection runs on two spectra per bin, each relative to its own noise floor:
  * mean power  → steady signals
  * max-hold    → short bursts that averaging would hide
The noise floor is a rolling low percentile, so dense bands don't lift it.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from listening_post.errors import BadParam
from listening_post.sources.base import Source

CLIP_MAX = 0.002  # fraction of ADC samples at full scale that we tolerate
SPUR_BASE_HZ = 28_800_000  # RTL2832U crystal; harmonics show up as internal spurs


@dataclass
class ScanParams:
    start_hz: int
    stop_hz: int
    dwell_s: float = 0.5
    rbw_hz: float | None = None
    snr_min_db: float = 6.0
    max_gain_backoffs: int = 6
    auto_gain: bool = True


@dataclass
class Detection:
    freq_hz: float
    peak_hz: float
    bandwidth_hz: float
    bw99_hz: float
    snr_mean_db: float
    snr_peak_db: float
    duty: float
    bursts: int
    mean_burst_s: float | None
    level_db: float  # mean power at the peak, dBFS at the hop's gain
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in self.__dict__.items()}
        d["freq_hz"] = int(round(self.freq_hz))
        d["peak_hz"] = int(round(self.peak_hz))
        d["bandwidth_hz"] = int(round(self.bandwidth_hz))
        d["bw99_hz"] = int(round(self.bw99_hz))
        return d


@dataclass
class ScanResult:
    params: ScanParams
    rbw_hz: float
    freqs: np.ndarray  # global grid
    mean_db: np.ndarray  # SNR of mean power (dB above floor)
    max_db: np.ndarray  # SNR of max-hold
    frames_db: np.ndarray | None  # waterfall (frames × bins) when the scan was a single window
    detections: list[Detection]
    hops: list[dict]
    floor_dbfs: float | None
    elapsed_s: float


def default_rbw(span_hz: float, fs: float) -> float:
    """Aim for a few thousand bins across the span; never finer than 50 Hz or coarser than 25 kHz."""
    return float(np.clip(span_hz / 4000, 50, 25_000))


def _nfft_for(fs: float, rbw: float) -> int:
    n = 2 ** int(math.ceil(math.log2(max(64, fs / rbw))))
    return int(min(n, 1 << 18))


def rolling_floor(db: np.ndarray, window: int) -> np.ndarray:
    """Noise floor: 20th percentile in a sliding window, then median-smoothed. Computed on a
    decimated copy for speed and interpolated back."""
    n = len(db)
    window = max(9, int(window) | 1)
    step = max(1, window // 32)
    coarse = db[::step]
    w = max(5, (window // step) | 1)
    fl = ndimage.percentile_filter(coarse, 20, size=w, mode="nearest")
    fl = ndimage.median_filter(fl, size=max(3, (w // 2) | 1), mode="nearest")
    return np.interp(np.arange(n), np.arange(0, n, step)[: len(fl)], fl)


def _frames_psd(iq: np.ndarray, nfft: int) -> np.ndarray:
    """Per-frame power spectra (frames × nfft), fftshifted, linear, tone-calibrated (a full-scale
    carrier reads 0 dBFS in its bin). 50 % overlap, Hann."""
    win = np.hanning(nfft).astype(np.float32)
    norm = float(np.sum(win)) ** 2
    hop = nfft // 2
    nfr = max(1, (len(iq) - nfft) // hop + 1)
    idx = np.arange(nfft)[None, :] + hop * np.arange(nfr)[:, None]
    seg = iq[idx] * win
    spec = np.fft.fftshift(np.fft.fft(seg, axis=1), axes=1)
    return (np.abs(spec) ** 2 / norm).astype(np.float32)


def _capture_hop(src: Source, center: int, n: int, p: ScanParams, job=None,
                 start_gain: float | None = None) -> tuple[np.ndarray, dict]:
    src.tune(center)
    if p.auto_gain and src.caps.gain_steps_db and start_gain is not None and src.gain_db != start_gain:
        src.set_gain(start_gain)
    tries = 0
    info = {"center_hz": center, "gain_db": src.gain_db, "clip_ratio": None, "overload": False, "backoffs": 0}
    while True:
        x = src.capture_iq(n, timeout_s=10)
        clip = src.last_clip_ratio
        info.update(gain_db=src.gain_db, clip_ratio=round(clip, 5))
        steps = src.caps.gain_steps_db
        if clip <= CLIP_MAX or not p.auto_gain or not steps or tries >= p.max_gain_backoffs:
            info["overload"] = clip > CLIP_MAX
            return x, info
        cur = src.gain_db if src.gain_db is not None else max(steps)
        lower = [g for g in steps if g <= cur - 5.5] or [min(steps)]
        if cur <= min(steps):
            info["overload"] = True
            return x, info
        src.set_gain(max(lower))
        tries += 1
        info["backoffs"] = tries
        if job is not None:
            job.check()


def scan_iq(src: Source, p: ScanParams, job=None, spurs: list[float] | None = None) -> ScanResult:
    t0 = time.time()
    fs = src.caps.sample_rate
    if p.stop_hz <= p.start_hz:
        raise BadParam("stop must be above start")
    if p.start_hz < src.caps.min_hz or p.stop_hz > src.caps.max_hz:
        raise BadParam(f"range outside this source's coverage ({src.caps.min_hz}–{src.caps.max_hz} Hz)")
    span = p.stop_hz - p.start_hz
    rbw_req = p.rbw_hz or default_rbw(span, fs)
    nfft = _nfft_for(fs, rbw_req)
    rbw = fs / nfft
    usable = fs * src.caps.usable_fraction
    if not src.caps.retunable:
        centers = [src.center_hz]
    else:
        step = usable / 2 if src.caps.has_dc_spike else usable
        first = p.start_hz + usable / 2 - (usable / 4 if src.caps.has_dc_spike else 0)
        centers, c = [], first
        while True:
            centers.append(int(round(c)))
            if c + usable / 2 >= p.stop_hz:
                break
            c += step
    n = int(max(p.dwell_s * fs, nfft * 8))
    grid = _Grid(p.start_hz, rbw, len(np.arange(p.start_hz, p.stop_hz, rbw)))
    dc_guard = 3 * rbw if src.caps.has_dc_spike else 0.0
    start_gain = src.gain_db  # every hop starts here; restored after the scan
    try:
        hops = _run_hops(src, centers, n, nfft, rbw, fs, usable, dc_guard, p, job, start_gain, grid)
    finally:
        if src.caps.gain_steps_db and src.gain_db != start_gain:
            src.set_gain(start_gain)
    return _finish(grid, hops, p, (nfft // 2) / fs, (spurs or []) + _spur_candidates(src, p), t0)


def _finish(grid: "_Grid", hops: list[dict], p: ScanParams, frame_dt: float, spurs: list[float], t0: float) -> ScanResult:
    grid.finish()
    dets = detect(grid.freqs, grid.mean_db, grid.max_db, grid.level, grid.rbw, p.snr_min_db,
                  frame_lookup=lambda i0, i1: _frames_for(grid.frames_by_hop, grid.hop_of_bin, grid.freqs, i0, i1),
                  frame_dt=frame_dt, overload_bins=grid.overload, spurs=spurs, spur_tol=2 * grid.rbw)
    wf = grid.frames_by_hop[0][0] if len(grid.frames_by_hop) == 1 else None
    floors = [h["floor_dbfs"] for h in hops if h.get("floor_dbfs") is not None]
    return ScanResult(p, grid.rbw, grid.freqs, grid.mean_db, grid.max_db, wf, dets, hops,
                      float(np.median(floors)) if floors else None, time.time() - t0)


def replay_hops(p: ScanParams, centers, mean_lin, max_lin, fs: float, *, usable_fraction: float = 0.8,
                has_dc_spike: bool = True, overload=None, gains=None) -> ScanResult:
    """Run detection on recorded per-hop mean / max-hold spectra (offline regression fixtures)."""
    t0 = time.time()
    nfft = mean_lin.shape[1]
    rbw = fs / nfft
    grid = _Grid(p.start_hz, rbw, len(np.arange(p.start_hz, p.stop_hz, rbw)))
    hops = []
    for hi, ctr in enumerate(centers):
        ov = bool(overload[hi]) if overload is not None else False
        fl = grid.add_hop(hi, float(ctr), mean_lin[hi], max_lin[hi], None, fs * usable_fraction,
                          3 * rbw if has_dc_spike else 0.0, ov)
        hops.append({"center_hz": int(ctr), "floor_dbfs": fl, "overload": ov,
                     "gain_db": float(gains[hi]) if gains is not None else None})
    spurs = []
    if has_dc_spike:
        k0 = max(1, int(p.start_hz // SPUR_BASE_HZ))
        spurs = [k * SPUR_BASE_HZ for k in range(k0, int(p.stop_hz // SPUR_BASE_HZ) + 2)]
    return _finish(grid, hops, p, 0.0, spurs, t0)


class _Grid:
    """Global frequency grid that hop spectra are stitched into; each bin keeps the hop that saw it
    closest to that hop's centre (least roll-off)."""

    def __init__(self, start_hz: float, rbw: float, nb: int):
        self.start, self.rbw = start_hz, rbw
        self.freqs = start_hz + np.arange(nb) * rbw
        self.mean_db = np.full(nb, np.nan)
        self.max_db = np.full(nb, np.nan)
        self.level = np.full(nb, np.nan)
        self.best_dist = np.full(nb, -1.0)
        self.overload = np.zeros(nb, dtype=bool)
        self.hop_of_bin = np.full(nb, -1, dtype=np.int32)
        self.frames_by_hop: list = []

    def add_hop(self, hi: int, ctr: float, mean_lin: np.ndarray, max_lin: np.ndarray, frames_db: np.ndarray | None,
                usable: float, dc_guard: float, overload: bool) -> float | None:
        """Floor-normalise one hop's spectra and merge them in. Returns the hop's median floor (dBFS)."""
        nfft = len(mean_lin)
        m_db = 10 * np.log10(mean_lin + 1e-20)
        mx_db = 10 * np.log10(max_lin + 1e-20)
        # Floor window: half the hop. Narrower windows ride up inside wide signals (broadcast FM is
        # ~200 kHz) and inside dense clusters; the floor across one hop is close to flat anyway.
        win = max(15, nfft // 2)
        fl_m = rolling_floor(m_db, win)
        fl_x = rolling_floor(mx_db, win)
        f_hop = ctr + (np.arange(nfft) - nfft // 2) * self.rbw
        dist = np.abs(f_hop - ctr)
        ok = dist <= usable / 2
        if dc_guard:
            ok &= dist > dc_guard
        floor = round(float(np.median(fl_m[ok])), 1) if ok.any() else None
        nb = len(self.freqs)
        gi = np.round((f_hop - self.start) / self.rbw).astype(np.int64)
        ok &= (gi >= 0) & (gi < nb)
        sel = np.where(ok)[0]
        better = dist[sel] < np.where(self.best_dist[gi[sel]] < 0, np.inf, self.best_dist[gi[sel]])
        s_ = sel[better]
        g = gi[s_]
        self.mean_db[g] = m_db[s_] - fl_m[s_]
        self.max_db[g] = mx_db[s_] - fl_x[s_]
        self.level[g] = m_db[s_]
        self.best_dist[g] = dist[s_]
        self.overload[g] = overload
        self.hop_of_bin[g] = hi
        self.frames_by_hop.append(((frames_db - fl_m[None, :]) if frames_db is not None else None, f_hop))
        return floor

    def finish(self) -> None:
        for a in (self.mean_db, self.max_db):
            a[np.isnan(a)] = 0.0
        lv = self.level
        lv[np.isnan(lv)] = np.nanmin(lv) if np.isfinite(lv).any() else -120


def _run_hops(src, centers, n, nfft, rbw, fs, usable, dc_guard, p, job, start_gain, grid: _Grid):
    hops: list[dict] = []
    for hi, ctr in enumerate(centers):
        if job is not None:
            job.report(hi / len(centers), f"hop {hi + 1}/{len(centers)} at {ctr / 1e6:.3f} MHz")
        x, info = _capture_hop(src, ctr, n, p, job, start_gain)
        fr = _frames_psd(x, nfft)
        info["floor_dbfs"] = grid.add_hop(hi, ctr, fr.mean(axis=0), fr.max(axis=0), 10 * np.log10(fr + 1e-20),
                                          usable, dc_guard, info["overload"])
        hops.append(info)
    return hops


def _spur_candidates(src: Source, p: ScanParams) -> list[float]:
    if not src.caps.has_dc_spike:  # proxy for RTL-class hardware
        return []
    k0 = max(1, int(p.start_hz // SPUR_BASE_HZ))
    return [k * SPUR_BASE_HZ for k in range(k0, int(p.stop_hz // SPUR_BASE_HZ) + 2)]


def _frames_for(frames_by_hop, hop_of_bin, grid, i0, i1):
    """Per-frame SNR (frames × bins) for global bins i0..i1 from the hop that owns the peak region."""
    hops = hop_of_bin[i0:i1 + 1]
    if not len(hops) or hops.max() < 0:
        return None
    h = int(np.bincount(hops[hops >= 0]).argmax())
    fr, f_hop = frames_by_hop[h]
    if fr is None:  # replayed spectra carry no frames
        return None
    rbw = grid[1] - grid[0] if len(grid) > 1 else 1.0
    j0 = int(round((grid[i0] - f_hop[0]) / rbw))
    j1 = int(round((grid[i1] - f_hop[0]) / rbw))
    j0, j1 = max(0, j0), min(fr.shape[1] - 1, j1)
    if j1 < j0:
        return None
    return fr[:, j0:j1 + 1]


def merge_fragments(occ: np.ndarray, strength: np.ndarray | None = None, rel_gap: float = 0.3,
                    sat_width: float = 1 / 3, sat_gap: float = 1.5, sat_db: float = 10.0,
                    min_gap_bins: int = 2) -> list[tuple[int, int]]:
    """Occupied runs as (first, last) bin ranges, with fragments of one signal joined.

    Comparable runs merge when the gap is at most `rel_gap` × the narrower one, so a weak station
    beside a wide HD-Radio envelope stays separate. A *satellite* — under `sat_width` × its
    neighbour's width (the merged span so far, on the left), `sat_db` weaker at its peak, and
    within `sat_gap` × its own width (or half the neighbour's) of the neighbour — is joined to it: FM deviation excursions, OOK pulse sidebands, HD-Radio digital
    sidebands. Allowances use the original runs, so a merged span cannot grow its own allowance."""
    lab, _n = ndimage.label(occ)
    runs = [(int(sl[0].start), int(sl[0].stop) - 1) for sl in ndimage.find_objects(lab)]
    if strength is None:
        strength = np.zeros(len(occ))
    peak = [float(np.max(strength[a:b + 1])) for a, b in runs]
    width = [b - a + 1 for a, b in runs]

    def satellite(s: int, parent: int, parent_w: int, gap: int) -> bool:
        return (width[s] <= sat_width * parent_w and peak[s] <= peak[parent] - sat_db
                and gap <= max(3, sat_gap * width[s], 0.5 * width[parent]))

    merged: list[tuple[int, int]] = []
    prev = None  # index of the original run that anchors the current merged span
    for k, (a, b) in enumerate(runs):
        if merged and prev is not None:
            gap = a - merged[-1][1] - 1
            if (gap <= max(min_gap_bins, rel_gap * min(width[prev], width[k]))
                    or satellite(k, prev, merged[-1][1] - merged[-1][0] + 1, gap)
                    or satellite(prev, k, width[k], gap)):
                merged[-1] = (merged[-1][0], b)
                if width[k] >= width[prev]:  # the wider run anchors later comparisons
                    prev = k
                continue
        merged.append((a, b))
        prev = k
    return merged


def detect(freqs: np.ndarray, mean_db: np.ndarray, max_db: np.ndarray, level_db: np.ndarray, rbw: float,
           snr_min: float, *, frame_lookup=None, frame_dt: float = 0.0, overload_bins=None,
           spurs: list[float] | None = None, spur_tol: float = 0.0) -> list[Detection]:
    # max-hold of noise sits well above its own floor-percentile; require a larger margin there
    occ = (mean_db > snr_min) | (max_db > snr_min + 6.0)
    occ = ndimage.binary_closing(occ, structure=np.ones(3))  # bridge single-bin gaps
    occ = ndimage.binary_opening(occ, structure=np.ones(2)) | (mean_db > snr_min + 6)  # drop lone noise bins
    out: list[Detection] = []
    spurs = spurs or []
    strength = np.maximum(mean_db, max_db - 6)
    for i0, i1 in merge_fragments(occ, strength):
        m = mean_db[i0:i1 + 1]
        x = max_db[i0:i1 + 1]
        ip = int(np.argmax(np.maximum(m, x - 6)))
        peak_hz = float(freqs[i0 + ip])
        lin = 10 ** (np.maximum(m, 0) / 10) - 1
        lin = np.maximum(lin, 0)
        if lin.sum() > 0:
            c = np.cumsum(lin) / lin.sum()
            a, b = int(np.searchsorted(c, 0.005)), int(np.searchsorted(c, 0.995))
            bw99 = (b - a + 1) * rbw
            centroid = float(np.sum(freqs[i0:i1 + 1] * lin) / lin.sum())
        else:
            bw99, centroid = (i1 - i0 + 1) * rbw, peak_hz
        width = (i1 - i0 + 1) * rbw
        det = Detection(freq_hz=centroid, peak_hz=peak_hz, bandwidth_hz=width, bw99_hz=bw99,
                        snr_mean_db=float(m.max()), snr_peak_db=float(x.max()), duty=1.0, bursts=0,
                        mean_burst_s=None, level_db=float(level_db[i0 + ip]))
        if frame_lookup is not None:
            fr = frame_lookup(i0, i1)
            if fr is not None and fr.shape[0] > 1:
                on = fr.max(axis=1) > snr_min + 3
                if frame_dt:  # pulses inside one transmission (OOK, keying) count as one burst
                    gap = max(1, int(round(0.02 / frame_dt)))
                    on = ndimage.binary_closing(np.pad(on, gap), structure=np.ones(gap + 1))[gap:-gap]
                det.duty = float(on.mean())
                runs = np.diff(np.concatenate([[0], on.astype(int), [0]]))
                starts, ends = np.where(runs == 1)[0], np.where(runs == -1)[0]
                det.bursts = int(len(starts))
                if len(starts) and frame_dt:
                    det.mean_burst_s = float(np.mean(ends - starts) * frame_dt)
                steady = float(np.std(fr[:, min(ip, fr.shape[1] - 1)])) if det.duty > 0.9 else None
            else:
                steady = None
        else:
            steady = None
        narrow = width <= 3 * rbw
        if narrow and det.duty > 0.9 and steady is not None and steady < 2.0:
            det.tags.append("carrier")
        if spurs and narrow and any(abs(peak_hz - s) <= spur_tol for s in spurs):
            det.tags.append("possible_spur")
        if det.duty < 0.6 and det.bursts >= 1:
            det.tags.append("bursty")
        if overload_bins is not None and overload_bins[i0:i1 + 1].any():
            det.tags.append("overload")
        out.append(det)
    return out


def scan_wideband(src: Source, p: ScanParams, job=None, max_windows: int = 8) -> ScanResult:
    """Scan from a remote waterfall stream (KiwiSDR). Splits the range into windows if the requested
    resolution needs it."""
    t0 = time.time()
    span = p.stop_hz - p.start_hz
    if span <= 0:
        raise BadParam("stop must be above start")
    bins = 1024
    rbw_req = p.rbw_hz or max(span / bins, 50.0)
    nwin = int(min(max_windows, max(1, math.ceil(span / (bins * rbw_req)))))
    edges = np.linspace(p.start_hz, p.stop_hz, nwin + 1)
    frames = max(6, int(p.dwell_s * 8))
    all_f, all_m, all_x, all_l, rbws, hops = [], [], [], [], [], []
    wf_rows = None
    for wi in range(nwin):
        if job is not None:
            job.report(wi / nwin, f"waterfall window {wi + 1}/{nwin}")
        f, rows, meta = src.wideband_spectrum(int(edges[wi]), int(edges[wi + 1]), frames=frames)
        sel = (f >= edges[wi]) & (f < edges[wi + 1])
        m_db = 10 * np.log10(np.mean(10 ** (rows / 10), axis=0))
        mx_db = rows.max(axis=0)
        fl_m = rolling_floor(m_db, max(15, bins // 16))
        fl_x = rolling_floor(mx_db, max(15, bins // 16))
        all_f.append(f[sel]); all_m.append((m_db - fl_m)[sel]); all_x.append((mx_db - fl_x)[sel]); all_l.append(m_db[sel])
        rbws.append(meta["rbw_hz"])
        hops.append({"window": [int(edges[wi]), int(edges[wi + 1])], **meta, "frames": int(rows.shape[0])})
        if nwin == 1:
            wf_rows = (rows - fl_m[None, :])[:, sel]
    freqs = np.concatenate(all_f)
    mean_db, max_db, lvl = np.concatenate(all_m), np.concatenate(all_x), np.concatenate(all_l)
    rbw = float(max(rbws))
    dets = detect(freqs, mean_db, max_db, lvl, rbw, p.snr_min_db,
                  frame_lookup=(lambda i0, i1: wf_rows[:, i0:i1 + 1]) if wf_rows is not None else None,
                  frame_dt=1 / 8)
    return ScanResult(p, rbw, freqs, mean_db, max_db, wf_rows, dets, hops, None, time.time() - t0)
