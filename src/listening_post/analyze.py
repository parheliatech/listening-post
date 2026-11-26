"""Signal feature extraction from I/Q (SPEC §4.2).

Every feature is a measurement with the numbers behind it; nothing here names a mode. The
classifier (classify.py) turns features into ranked candidates. Envelope statistics are
corrected for the measured noise so a constant-envelope signal at 8 dB SNR still reads as
constant.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal as sps

_BASE_RATES = [10, 12.5, 16.7, 20, 25, 31.25, 45.45, 50, 62.5, 75, 100, 110, 125, 150, 200, 245, 300, 600,
               1200, 1600, 2400, 3200, 3600, 4800, 6250, 9600, 16000, 19200, 38400]


def _standard_rates() -> list[float]:
    """Base list plus every rate a signature names, so a mode's own rate is always a snap target."""
    try:
        from listening_post.classify import signatures
        extra = {float(r) for s in signatures() for r in s.get("rate", [])}
    except Exception:  # signature file unreadable: the base list still works
        extra = set()
    return sorted(set(_BASE_RATES) | extra)


STANDARD_RATES = _standard_rates()


def _r(x, n=3):
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    x = float(x)
    return None if not math.isfinite(x) else round(x, n)


def snap_rate(r: float, tol: float = 0.03) -> tuple[float, bool]:
    best = min(STANDARD_RATES, key=lambda s: abs(s - r) / s)
    return (best, True) if abs(best - r) / best <= tol else (r, False)


# --------------------------------------------------------------------------------------- spectrum

def _psd(x: np.ndarray, rate: float, res_hz: float | None = None):
    n = len(x)
    nper = 1 << int(np.clip(round(math.log2(rate / (res_hz or rate / 2048))), 6, 16))
    nper = min(nper, 1 << int(math.log2(max(64, n // 4))))
    f, p = sps.welch(x, rate, nperseg=nper, return_onesided=False, detrend=False, scaling="density")
    return np.fft.fftshift(f), np.fft.fftshift(p)


def spectrum_features(x: np.ndarray, rate: float, span_hz: float | None = None) -> dict:
    f, p = _psd(x, rate)
    if span_hz:  # only the requested channel; the capture can be wider (DC spike, neighbours)
        keep = np.abs(f) <= span_hz / 2
        f, p = f[keep], p[keep]
    df = f[1] - f[0]
    floor = noise_density(p)
    # only bins clearly above the floor count as signal; summing noise excess over a wide capture
    # would otherwise swamp a weak signal's 99 % band
    sig = np.where(p > 2 * floor, p - floor, 0.0)
    tot = sig.sum()
    peak_i = int(np.argmax(p))
    out: dict = {"res_hz": _r(df, 2), "floor_density": floor}
    if tot <= 0:
        return {**out, "occupied": False}
    c = np.cumsum(sig) / tot
    lo_i, hi_i = int(np.searchsorted(c, 0.005)), int(np.searchsorted(c, 0.995))
    lo_i, hi_i = min(lo_i, len(f) - 1), min(hi_i, len(f) - 1)
    # −20 dB width: contiguous region around the peak within 20 dB of it (on a lightly smoothed PSD)
    ps = np.convolve(p, np.ones(3) / 3, mode="same")
    thr = ps[peak_i] / 100
    a = peak_i
    while a > 0 and ps[a - 1] >= thr:
        a -= 1
    b = peak_i
    while b < len(ps) - 1 and ps[b + 1] >= thr:
        b += 1
    # occupied extent: union of the 99 % power band and everything ≥ 10 dB over the floor (carrier-heavy
    # AM puts > 95 % of its power in the carrier, so the 99 % band alone would cut its sidebands)
    ps5 = np.convolve(p, np.ones(5) / 5, mode="same")
    # ≥ 10 dB over the floor, but never below −40 dB from the peak: at very high SNR the skirts of
    # an FSK/PSK spectrum stay above the floor far outside any practical occupied band
    above = np.where(ps5 > max(10 * floor, ps5[peak_i] * 10 ** -4.0))[0]
    if len(above):
        # keep the contiguous-ish cluster around the peak: gaps up to 5 % of the span or 250 Hz (weak
        # SSB speech shows as separate pitch harmonics ~100–200 Hz apart; it is still one signal)
        gapmax = max(3, len(p) // 20, int(250 / df))
        lo_x = hi_x = peak_i
        for i in above[above < peak_i][::-1]:
            if lo_x - i > gapmax:
                break
            lo_x = i
        for i in above[above > peak_i]:
            if i - hi_x > gapmax:
                break
            hi_x = i
        # the 99 % band reaching well past the peak's cluster can mean other signals share the span
        # (crowded CW segments) — or one signal with gaps (2-FSK tones, speech harmonics, OOK
        # sidebands). Spectral gaps cannot tell these apart, so flag it and keep measuring the union.
        others = lo_i < lo_x - 2 * gapmax or hi_i > hi_x + 2 * gapmax
        lo_i, hi_i = min(lo_i, lo_x), max(hi_i, hi_x)
    else:
        others = False
    band = slice(lo_i, hi_i + 1)
    inband = p[band]
    sig_pow = float(sig[band].sum() * df)
    noise_pow = floor * (hi_i - lo_i + 1) * df
    centroid = float(np.sum(f[band] * sig[band]) / max(sig[band].sum(), 1e-30))
    # carrier: power within ±2 bins of the strongest line vs total in-band signal power
    ci = slice(max(0, peak_i - 2), peak_i + 3)
    carrier_frac = float(sig[ci].sum() / max(sig[band].sum(), 1e-30))
    med_in = float(np.median(inband)) if len(inband) else floor
    carrier_db = 10 * math.log10(p[peak_i] / max(med_in, 1e-30))
    steady = _line_persistence(x, rate, f[peak_i]) if carrier_frac > 0.1 else 0.0
    # sideband balance around the carrier (if any) or the centroid
    ref = f[peak_i] if carrier_frac > 0.3 else centroid
    lower = float(sig[band][f[band] < ref - 2 * df].sum())
    upper = float(sig[band][f[band] > ref + 2 * df].sum())
    asym_db = 10 * math.log10((upper + 1e-30) / (lower + 1e-30)) if (upper + lower) > 0 else 0.0
    w = sig[band]
    fb = f[band]
    if w.sum() > 0:
        mu = float(np.sum(fb * w) / w.sum())
        sd = float(np.sqrt(np.sum(w * (fb - mu) ** 2) / w.sum())) + 1e-9
        skew = float(np.sum(w * (fb - mu) ** 3) / w.sum() / sd**3)
    else:
        skew = 0.0
    flat_s = sig[band][sig[band] > 0]
    flatness = float(np.exp(np.mean(np.log(flat_s))) / np.mean(flat_s)) if len(flat_s) > 4 else 0.0
    # distinct spectral peaks ≥ 10 dB above floor with 6 dB prominence
    pdb = 10 * np.log10(ps + 1e-30)
    pk, _ = sps.find_peaks(pdb, height=10 * math.log10(floor) + 10, prominence=6,
                           distance=max(1, int(20 / df)))
    pk = pk[(pk >= lo_i) & (pk <= hi_i)]
    out.update(occupied=True, centre_offset_hz=_r(centroid, 1), peak_offset_hz=_r(f[peak_i], 1),
               bw99_hz=_r((int(np.searchsorted(c, 0.995)) - int(np.searchsorted(c, 0.005)) + 1) * df, 1),
               **({"possibly_several_signals": True} if others else {}),
               bw_occupied_hz=_r((hi_i - lo_i + 1) * df, 1), bw20_hz=_r((b - a + 1) * df, 1),
               band_hz=[_r(f[lo_i], 1), _r(f[hi_i], 1)], snr_db=_r(10 * math.log10(max(sig_pow, 1e-30) / max(noise_pow, 1e-30)), 1),
               carrier_fraction=_r(carrier_frac), carrier_db=_r(carrier_db, 1), carrier=bool(carrier_frac > 0.25 and carrier_db > 12 and steady >= 0.8),
               carrier_persistence=_r(steady),
               sideband_asym_db=_r(asym_db, 1), skew=_r(skew), flatness=_r(flatness), spectral_peaks=int(len(pk)),
               peak_offsets_hz=[_r(f[i], 1) for i in pk[:12]])
    return out


def noise_density(p: np.ndarray) -> float:
    """Mean noise level of a PSD: start from the lower half, then iterate on bins near it."""
    est = float(np.mean(np.sort(p)[: max(1, len(p) // 2)]))
    for _ in range(4):
        sel = p[p < 2.0 * est]
        if not len(sel):
            break
        est = float(np.mean(sel))
    return est


def _kmeans1d(v: np.ndarray, k: int, iters: int = 20) -> tuple[np.ndarray, np.ndarray]:
    c = np.quantile(v, (np.arange(k) + 0.5) / k)
    lab = np.zeros(len(v), dtype=int)
    for _ in range(iters):
        lab = np.argmin(np.abs(v[:, None] - c[None, :]), axis=1)
        new = np.array([v[lab == i].mean() if np.any(lab == i) else c[i] for i in range(k)])
        if np.allclose(new, c):
            break
        c = new
    order = np.argsort(c)
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return c[order], remap[lab]


def sync_tones(y: np.ndarray, rate: float, sym_rate: float, mask: np.ndarray | None = None) -> dict:
    """FSK levels from symbol-synchronous averages of the instantaneous frequency: average over
    the central half of each symbol at the timing phase with the widest spread (the open eye),
    then cluster into 2, 4 or 8 levels. Much more noise-tolerant than a raw histogram."""
    sps_ = rate / sym_rate
    if sps_ < 2.5 or len(y) < 50 * sps_:
        return {}
    fi = inst_freq(y, rate)
    cs = np.concatenate([[0.0], np.cumsum(fi)])
    n_sym = int(len(fi) / sps_) - 2
    half = max(1.0, 0.25 * sps_)
    best = None
    for ph in np.linspace(0, 1, 8, endpoint=False):
        c = (np.arange(n_sym) + 0.5 + ph) * sps_
        a = np.clip(np.round(c - half).astype(int), 0, len(fi) - 1)
        b = np.clip(np.round(c + half).astype(int), 1, len(fi))
        vals = (cs[b] - cs[a]) / np.maximum(b - a, 1)
        if mask is not None and len(mask) >= len(fi):
            vals = vals[mask[np.clip(c.astype(int), 0, len(mask) - 1)]]
        if len(vals) < 50:
            continue
        sp = float(np.percentile(vals, 95) - np.percentile(vals, 5))
        if best is None or sp > best[0]:
            best = (sp, vals)
    if best is None:
        return {}
    vals = best[1]
    vals = vals[(vals > np.percentile(vals, 1)) & (vals < np.percentile(vals, 99))]
    tot = float(np.var(vals)) + 1e-9
    res = {}
    for k in (2, 4, 8):
        if len(vals) < 20 * k:
            break
        c, lab = _kmeans1d(vals, k)
        within = float(np.mean([np.var(vals[lab == i]) for i in range(k) if np.any(lab == i)]))
        pops = np.bincount(lab, minlength=k) / len(lab)
        d = np.diff(c)
        res[k] = {"centres": c, "fisher": (tot - within) / (within + 1e-9), "min_pop": float(pops.min()),
                  "spacing_cv": float(np.std(d) / (np.mean(d) + 1e-9)), "spacing": float(np.median(d)),
                  "sep": float(np.min(d) / (2 * math.sqrt(within) + 1e-9))}
    out = {"sync_fisher": {k: _r(v["fisher"], 2) for k, v in res.items()}}
    m = 1
    for k in (2, 4, 8):
        r = res.get(k)
        if not r:
            break
        prev = res.get(k // 2)
        # k-means also splits a unimodal blob into "equally spaced" clusters (Fisher ≈ 1.75 for k=2,
        # separation ≈ 1.3); real levels give a large Fisher gain over k/2 and well-separated centres
        plausible = (r["min_pop"] > 0.5 / k and r["spacing_cv"] < (0.3 if k <= 4 else 0.2) and r["sep"] > 1.5)
        gain = (r["fisher"] / prev["fisher"]) if prev else r["fisher"]
        if plausible and (k == 2 and r["fisher"] > 3 or k > 2 and gain > 4):
            m = k
        else:
            break
    out["sync_levels"] = m
    if m >= 2:
        c = res[m]["centres"]
        out.update(sync_spacing_hz=_r(res[m]["spacing"], 1), sync_shift_hz=_r(c[-1] - c[0], 1),
                   sync_tone_offsets_hz=[_r(x, 1) for x in c])
    return out


def _line_persistence(x: np.ndarray, rate: float, f0: float, seg_s: float = 0.25) -> float:
    """Fraction of short segments in which a line at f0 stands ≥ 10 dB over that segment's median."""
    n = int(seg_s * rate)
    if n < 64 or len(x) < 2 * n:
        return 1.0
    k = len(x) // n
    segs = x[: k * n].reshape(k, n) * np.hanning(n)
    S = np.abs(np.fft.fft(segs, axis=1)) ** 2
    fr = np.fft.fftfreq(n, 1 / rate)
    i = int(np.argmin(np.abs(fr - f0)))
    lo, hi = max(0, i - 1), i + 2
    line = S[:, lo:hi].max(axis=1)
    med = np.median(S, axis=1) + 1e-30
    return float(np.mean(line > 10 * med))


def band_limit(x: np.ndarray, rate: float, lo: float, hi: float, margin: float = 0.15) -> np.ndarray:
    """Shift [lo, hi] to be centred at 0 and zero everything outside it (FFT mask)."""
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * (1 + margin) + 2 * rate / len(x)
    n = np.arange(len(x))
    y = x * np.exp(-2j * np.pi * mid * n / rate)
    Y = np.fft.fft(y)
    fr = np.fft.fftfreq(len(y), 1 / rate)
    Y[np.abs(fr) > half] = 0
    return np.fft.ifft(Y).astype(np.complex64)


# --------------------------------------------------------------------------------------- envelope / timing

def envelope_features(y: np.ndarray, rate: float, noise_pow: float) -> dict:
    """y: band-limited baseband; noise_pow: expected noise power per sample in y's band."""
    p = (np.abs(y) ** 2).astype(np.float64)
    blk = max(1, int(rate / 2000))  # 0.5 ms envelope resolution
    nb = len(p) // blk
    env = p[: nb * blk].reshape(nb, blk).mean(axis=1)
    env_dt = blk / rate
    on = env > 4 * noise_pow  # 6 dB above noise
    gap = max(1, int(0.01 / env_dt))
    on = ndimage_close(on, gap)
    duty = float(on.mean()) if len(on) else 0.0
    runs = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    st, en = np.where(runs == 1)[0], np.where(runs == -1)[0]
    durs = (en - st) * env_dt
    out = {"duty": _r(duty), "bursts": int(len(st)), "env_res_s": env_dt, "_runs": list(zip(st.tolist(), en.tolist()))}
    if len(st):
        out["burst_s"] = {"median": _r(np.median(durs), 4), "min": _r(durs.min(), 4), "max": _r(durs.max(), 4)}
    if len(st) >= 3:
        per = np.diff(st) * env_dt
        out["burst_period_s"] = {"median": _r(np.median(per), 4), "cv": _r(np.std(per) / max(np.mean(per), 1e-9))}
    # SNR-corrected envelope variation on the on-samples
    mask = np.zeros(len(p), dtype=bool)
    mask[: nb * blk] = np.repeat(on, blk)
    pon = p[mask] if mask.any() else p
    m = float(pon.mean())
    S = max(m - noise_pow, 1e-30)
    excess = float(pon.var()) - (2 * S * noise_pow + noise_pow**2)
    cv = math.sqrt(max(excess, 0.0)) / S
    out["envelope_cv"] = _r(cv)
    out["on_snr_db"] = _r(10 * math.log10(S / max(noise_pow, 1e-30)), 1)
    if duty < 0.85 and len(st) >= 1:
        cls = "on_off"
    elif cv < 0.2:  # SNR-corrected; FM/FSK/carriers ≤ 0.07 at high SNR, ~0.15 near 15 dB; PSK ~0.3, OFDM ~1
        cls = "constant"
    else:
        cls = "varying"
    out["envelope"] = cls
    return out


def ndimage_close(b: np.ndarray, gap: int) -> np.ndarray:
    from scipy import ndimage
    if gap <= 0 or not len(b):
        return b
    return ndimage.binary_closing(np.pad(b, gap), structure=np.ones(gap + 1))[gap:-gap]


# --------------------------------------------------------------------------------------- frequency / phase

def inst_freq(y: np.ndarray, rate: float) -> np.ndarray:
    d = y[1:] * np.conj(y[:-1])
    return np.angle(d) * rate / (2 * np.pi)


def fsk_features(y: np.ndarray, rate: float, bw: float, mask: np.ndarray) -> dict:
    fi = inst_freq(y, rate)
    m = mask[1:] if len(mask) == len(y) else np.ones(len(fi), bool)
    # light smoothing: average over ~1/(2·bw)… keeps symbol structure, cuts noise
    k = max(1, int(rate / max(bw, 1) / 2))
    fs_ = np.convolve(fi, np.ones(k) / k, mode="same")[m]
    out: dict = {}
    if len(fs_) < 100:
        return {"tones": 0}
    span = max(bw * 0.75, 50)
    hist, edges = np.histogram(fs_, bins=120, range=(-span, span))
    hist = np.convolve(hist, np.ones(3) / 3, mode="same")
    centres = (edges[:-1] + edges[1:]) / 2
    pk, props = sps.find_peaks(hist, prominence=hist.max() * 0.12, distance=4)
    # tones: histogram peaks separated by a dip to < 55 % of the smaller neighbour
    tones = []
    for i in pk:
        if tones:
            j = tones[-1]
            if hist[j:i + 1].min() > 0.55 * min(hist[i], hist[j]):
                if hist[i] > hist[j]:
                    tones[-1] = i
                continue
        tones.append(i)
    tf = [float(centres[i]) for i in tones]
    out["if_std_hz"] = _r(float(np.std(fs_)), 1)
    out["tones"] = len(tf)
    out["tone_offsets_hz"] = [_r(t, 1) for t in tf[:8]]
    if len(tf) >= 2:
        sp = np.diff(tf)
        out["tone_spacing_hz"] = _r(float(np.median(sp)), 1)
        out["shift_hz"] = _r(tf[-1] - tf[0], 1)
    out["_fi"] = fs_
    return out


class _LineSpectrum:
    """Spectrum of a real feature signal, for picking cyclostationary lines."""

    def __init__(self, x: np.ndarray, rate: float, segments: list[tuple[int, int]] | None = None):
        if segments:
            # bursty signal: average per-burst periodograms so the burst gating adds no lines
            segs = [(a, b) for a, b in segments if b - a >= 128]
            self.ok = bool(segs)
            if not self.ok:
                return
            n = 1 << int(math.ceil(math.log2(max(b - a for a, b in segs))))
            acc = np.zeros(n // 2 + 1)
            for a, b in segs:
                seg = x[a:b]
                acc += np.abs(np.fft.rfft((seg - seg.mean()) * np.hanning(len(seg)), n)) ** 2
            self.X = acc / len(segs)
            self.fr = np.fft.rfftfreq(n, 1 / rate)
            self.df = rate / n
            self.nseg = len(segs)
            return
        self.nseg = 1
        n = len(x)
        self.ok = n >= 256
        if not self.ok:
            return
        self.X = np.abs(np.fft.rfft((x - np.mean(x)) * np.hanning(n))) ** 2
        self.fr = np.fft.rfftfreq(n, 1 / rate)
        self.df = rate / n

    def strength_at(self, f: float, tol: float = 0.02) -> float:
        """dB of the strongest bin within ±tol·f of f, over the median of its neighbourhood."""
        if not self.ok or f <= 0 or f > self.fr[-1]:
            return 0.0
        i = int(round(f / self.df))
        w = max(1, int(tol * f / self.df))
        lo, hi = max(1, i - w), min(len(self.X) - 1, i + w + 1)
        if hi <= lo:
            return 0.0
        pk = float(self.X[lo:hi].max())
        nw = max(16, 10 * w)
        neigh = self.X[max(1, i - nw):min(len(self.X), i + nw + 1)]
        return 10 * math.log10(pk / (float(np.median(neigh)) + 1e-30))

    def strongest(self, fmin: float, fmax: float) -> tuple[float | None, float]:
        if not self.ok:
            return None, 0.0
        sel = np.where((self.fr >= fmin) & (self.fr <= fmax))[0]
        if not len(sel):
            return None, 0.0
        # whitened: divide by a running median so a sloped background does not win
        X = self.X[sel]
        w = max(9, (len(sel) // 50) | 1)
        from scipy import ndimage
        base = ndimage.median_filter(X, size=w, mode="nearest") + 1e-30
        j = int(np.argmax(X / base))
        i = sel[j]
        if 0 < i < len(self.X) - 1:
            a, b, c = (np.log(self.X[k] + 1e-30) for k in (i - 1, i, i + 1))
            d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        else:
            d = 0.0
        return float(self.fr[i] + d * self.df), float(10 * math.log10(X[j] / base[j]))


def symbol_rate_features(y: np.ndarray, rate: float, bw: float, fi: np.ndarray | None, mask: np.ndarray,
                         *, fsk: bool = False, frame_rate_hz: float | None = None,
                         bursts: list[tuple[int, int]] | None = None) -> dict:
    """Cyclostationary symbol-rate estimate from three feature signals: |y|² (amplitude
    transitions), |Δ inst. freq| (FSK transitions) and |Δ phase| (PSK transitions). The strongest
    whitened line is taken back to its fundamental when sub-harmonics are present too."""
    fmax = min(rate / 3, max(bw * 1.5, 60))
    fmin = 5.0
    yy = y[: 1 << 20]
    feats = {"envelope": np.abs(yy) ** 2,
             "phase": np.abs(np.angle(yy[1:] * np.conj(yy[:-1])))}
    if fi is not None and len(fi) > 512:
        d = np.abs(np.diff(fi[: 1 << 20]))
        if len(mask) == len(fi) + 1 and mask.mean() < 0.95:  # TDMA: off-time noise would drown the line
            d = d * mask[1: len(d) + 1]
        feats["inst_freq"] = d
    order = (["inst_freq", "phase", "envelope"] if fsk else ["phase", "envelope", "inst_freq"])
    cands = []
    for m in order:
        if m not in feats:
            continue
        segs = None
        if bursts:
            n = len(feats[m])
            segs = [(max(0, a + (b - a) // 10), min(n, b - (b - a) // 10)) for a, b in bursts]
        ls = _LineSpectrum(feats[m], rate, segs)
        f, st = ls.strongest(fmin, fmax)
        if not f:
            continue
        if frame_rate_hz and abs(f - frame_rate_hz) / frame_rate_hz < 0.05:  # TDMA frame rate, not symbols
            f2, st2 = ls.strongest(max(fmin, frame_rate_hz * 3), fmax)
            if f2:
                f, st = f2, st2
        for k in (5, 4, 3, 2):  # fall back to a sub-harmonic that is itself a clear line
            if f / k >= fmin and ls.strength_at(f / k) >= max(12, st - 10):
                f = f / k
                break
        cands.append((m, f, st, ls.nseg))
    out: dict = {"rate_lines": [{"method": m, "hz": _r(f, 2), "strength_db": _r(st, 1)} for m, f, st, _ in cands]}
    good = []
    for m, f, st, nseg in cands:
        # an average of many periodograms has far less noise variance: a lower line threshold holds
        thr = 13 if nseg < 10 else 9
        snapped, ok = snap_rate(f)
        if not ok:  # transitions of alternating patterns can put the line at 2× the rate
            half, ok_half = snap_rate(f / 2)
            if ok_half:
                f, snapped, ok = f / 2, half, True
        if (ok and st >= thr) or st >= thr + 9:
            good.append((m, f, st, snapped, ok))
    if good:
        # the preferred method for this signal type wins when it has a usable line
        # a line that snaps to a standard rate beats an unsnapped one; then the preferred method
        m, f, st, snapped, ok = min(good, key=lambda g: (not g[4], order.index(g[0]), -g[2]))
        # several strong lines: the symbol rate is the fundamental most of them share (RTTY shows 2×
        # and 4× its baud plus character-rate lines, POCSAG 1× and 2×). Count, per candidate standard
        # rate, the lines that are low multiples of it; at least two must agree.
        if len(good) >= 2:
            lines = [g[1] for g in good]
            votes: dict[float, int] = {}
            for base in lines:
                for k in range(1, 6):
                    snap_d, ok_d = snap_rate(base / k)
                    if not ok_d or snap_d in votes:
                        continue
                    # a line counts when it sits within 2 % of an exact low multiple (relative to the line,
                    # not scaled by the multiple: that let high multiples of any small rate "fit")
                    votes[snap_d] = sum(1 for x in lines
                                        if 1 <= round(x / snap_d) <= 8
                                        and abs(x - round(x / snap_d) * snap_d) / x < 0.02)
            if votes:
                best_d = max(votes, key=lambda d: (votes[d], d))
                if votes[best_d] >= 2 and best_d != snapped:
                    f, snapped, ok = best_d, best_d, True
                    m = f"{m}+common fundamental"
        out.update(symbol_rate=_r(snapped if ok else f, 2), symbol_rate_raw=_r(f, 2), symbol_rate_snapped=ok,
                   symbol_rate_method=m, symbol_rate_strength_db=_r(st, 1))
    return out


def psk_features(y: np.ndarray, rate: float, carrier_hz: float | None = None, bw: float | None = None) -> dict:
    z = y[: 1 << 19]
    if carrier_hz is not None:
        # a carrier puts lines in every power x^k; remove its least-squares sinusoid first, at a
        # frequency refined to a small fraction of a bin (a coarse estimate leaves a large residual)
        n = np.arange(len(z))
        nf = 1 << int(math.ceil(math.log2(len(z)))) + 2
        Zc = np.abs(np.fft.fft(z, nf))
        fr = np.fft.fftfreq(nf, 1 / rate)
        win = np.abs(fr - carrier_hz) <= max(20.0, 4 * rate / len(z))
        i = int(np.argmax(np.where(win, Zc, 0)))
        a_, b_, c_ = (np.log(Zc[(i + d) % nf] + 1e-30) for d in (-1, 0, 1))
        dd = 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_) if (a_ - 2 * b_ + c_) != 0 else 0.0
        carrier_hz = float(fr[i] + dd * rate / nf)
        ref = np.exp(2j * np.pi * carrier_hz * n / rate)
        z = z - ref * (np.vdot(ref, z) / len(z))
    rms = np.sqrt(np.mean(np.abs(z) ** 2)) + 1e-30
    z = z / rms
    out = {}
    order = None
    fr_all = np.fft.fftfreq(len(z), 1 / rate)
    for k in (2, 4, 8):
        zk = z ** k
        Z = np.abs(np.fft.fft(zk * np.hanning(len(zk)))) ** 2
        near = np.abs(fr_all) <= k * max(100.0, 0.02 * rate)  # the line sits at k × residual offset
        i = int(np.argmax(np.where(near, Z, 0)))
        # reference: median over z^k's own support (k × the band); outside it the spectrum is ~0
        support = np.abs(fr_all) <= (k * (bw or rate) / 2 if bw else rate / 2)
        ref = float(np.median(Z[support & ~near])) if (support & ~near).any() else float(np.median(Z))
        strength = 10 * math.log10(Z[i] / (ref + 1e-30))
        fr = fr_all[i]
        out[f"x{k}_line_db"] = _r(strength, 1)
        out[f"x{k}_line_hz"] = _r(fr, 1)
    best = max(out[f"x{k}_line_db"] for k in (2, 4, 8))
    for k in (2, 4, 8):  # the true order's line dominates; lower powers can show weaker residual lines
        if out[f"x{k}_line_db"] > 25 and out[f"x{k}_line_db"] >= best - 10:
            order = k
            break
    out["psk_order"] = order
    return out


def ofdm_features(y: np.ndarray, rate: float, bw: float) -> dict:
    """Cyclic-prefix autocorrelation: OFDM repeats the tail of each symbol, giving a correlation
    peak at the useful symbol length Tu."""
    z = y[: min(len(y), int(rate * 2))]
    n = len(z)
    if n < 2048 or bw <= 0:
        return {}
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    Z = np.fft.fft(z, nfft)
    r = np.fft.ifft(np.abs(Z) ** 2)[: n // 2]
    r = np.abs(r) / (np.abs(r[0]) + 1e-30)
    lmin = int(max(8, 6 * rate / bw))
    lmax = min(len(r) - 1, int(rate * 0.03))  # DRM's useful symbol is 9–24 ms
    if lmax <= lmin:
        return {}
    seg = r[lmin:lmax]
    i = int(np.argmax(seg)) + lmin
    peak = float(r[i])
    base = float(np.median(seg)) + 1e-9
    out = {"cp_corr": _r(peak), "cp_corr_ratio": _r(peak / base, 1)}
    if peak > 0.08 and peak / base > 4:
        tu = i / rate
        out.update(ofdm=True, ofdm_tu_s=_r(tu, 6), ofdm_spacing_hz=_r(1 / tu, 2),
                   ofdm_carriers=int(round(bw / (1 / tu))), ofdm_cp_fraction_est=_r(peak / max(1 - peak, 1e-6), 3))
    else:
        out["ofdm"] = False
    return out


LORA_BW = [7_812.5, 10_417, 15_625, 20_833, 31_250, 41_667, 62_500, 125_000, 250_000, 500_000]


def chirp_features(y: np.ndarray, rate: float, bw_occ: float) -> dict:
    """LoRa-like chirps: dechirp with each (bandwidth, SF) candidate and look for the energy to
    collapse into a few tones per symbol. Gain is the peak-to-mean of symbol-length FFTs after
    dechirping, relative to the same measure on the raw signal."""
    if bw_occ <= 0 or len(y) < 4096:
        return {}
    z = y[: int(min(len(y), rate * 1.0))]
    t = np.arange(len(z)) / rate

    def peakiness(x: np.ndarray, n: int) -> float:
        k = len(x) // n
        if k < 4:
            return 0.0
        S = np.abs(np.fft.fft(x[: k * n].reshape(k, n), axis=1)) ** 2
        return float(np.median(S.max(axis=1) / (S.mean(axis=1) + 1e-30)))

    best = {"chirp": False}
    # at low SNR the occupied estimate shrinks to the strongest part of the sweep: search widely
    for bw in [b for b in LORA_BW if 0.35 * bw_occ <= b <= 3.0 * bw_occ and b < rate]:
        for sf in range(6, 13):
            T = (1 << sf) / bw
            n = int(round(T * rate))
            if n < 32 or len(z) < 4 * n:
                continue
            raw = peakiness(z, n)
            for sign in (1, -1):
                ref = np.exp(-1j * np.pi * sign * (bw / T) * t**2)
                g = peakiness(z * ref, n) / max(raw, 1e-9)
                if g > best.get("_gain", 4.0):
                    best = {"chirp": True, "chirp_bw_hz": bw, "chirp_sf": sf, "chirp_symbol_s": _r(T, 6),
                            "chirp_direction": "up" if sign > 0 else "down", "dechirp_gain_db": _r(10 * math.log10(g), 1),
                            "_gain": g}
    best.pop("_gain", None)
    return best


# --------------------------------------------------------------------------------------- audio / voice

def voice_features(audio: np.ndarray, rate: int = 12_000) -> dict:
    """Speech evidence from demodulated audio: syllabic envelope modulation (2–8 Hz), a voiced
    pitch track that moves, and frame-to-frame spectral change."""
    a = audio.astype(np.float64)
    if len(a) < rate:
        return {"voice_score": None}
    b, aa = sps.butter(4, [200, 3400], btype="band", fs=rate)
    a = sps.lfilter(b, aa, a)
    fl = int(0.02 * rate)
    nfr = len(a) // fl
    fr = a[: nfr * fl].reshape(nfr, fl)
    e = np.sqrt((fr**2).mean(axis=1)) + 1e-12
    edb = 20 * np.log10(e)
    # syllabic modulation: spectrum of the frame-energy track (50 Hz frame rate)
    ee = e - e.mean()
    E = np.abs(np.fft.rfft(ee * np.hanning(len(ee)))) ** 2
    fe = np.fft.rfftfreq(len(ee), 0.02)
    band = E[(fe >= 2) & (fe <= 8)].sum()
    allb = E[(fe >= 0.5) & (fe <= 24)].sum() + 1e-30
    syll = float(band / allb)
    mod_depth = float(np.percentile(edb, 90) - np.percentile(edb, 20))
    # pitch on the loudest half of frames (40 ms windows centred on 20 ms frames)
    loud = np.argsort(e)[nfr // 2:]
    lag_lo, lag_hi = int(rate / 400), int(rate / 75)
    pitches, strengths = [], []
    for i in loud[:200]:
        s0 = a[max(0, i * fl - fl // 2): i * fl + fl + fl // 2]
        if len(s0) < lag_hi * 2:
            continue
        s0 = s0 - s0.mean()
        ac = np.correlate(s0, s0, "full")[len(s0) - 1:]
        ac /= ac[0] + 1e-12
        k = int(np.argmax(ac[lag_lo:lag_hi])) + lag_lo
        strengths.append(ac[k])
        if ac[k] > 0.35:
            pitches.append(rate / k)
    voiced = float(len(pitches) / max(1, len(strengths)))
    pitch_var = float(np.std(12 * np.log2(np.array(pitches) / np.median(pitches)))) if len(pitches) > 5 else 0.0
    # spectral flux (normalised spectra)
    S = np.abs(np.fft.rfft(fr * np.hanning(fl), axis=1))
    S /= S.sum(axis=1, keepdims=True) + 1e-12
    flux = float(np.mean(np.abs(np.diff(S, axis=0)).sum(axis=1))) if nfr > 2 else 0.0
    # tonal stationarity: a few fixed spectral lines dominate (data tones, carriers)
    Sm = S[loud].mean(axis=0)
    top = np.sort(Sm)[::-1]
    tonal = float(top[:4].sum())
    # dominant audio tones (AFSK, SSB data modes): peaks of the long-term audio spectrum
    fa, pa = sps.welch(a, rate, nperseg=2048)
    pdb = 10 * np.log10(pa + 1e-30)
    # whitened against a local median: FM-discriminator noise rises with audio frequency
    from scipy import ndimage
    local = ndimage.median_filter(pdb, size=int(400 / (fa[1] - fa[0])) | 1, mode="nearest")
    pk, _ = sps.find_peaks(pdb - local, height=7, prominence=6, distance=8)
    pk = [i for i in pk if 200 <= fa[i] <= 3400]
    pk = sorted(pk, key=lambda i: -pdb[i])[:6]
    audio_tones = sorted(_r(fa[i], 0) for i in pk)
    score = (np.clip((syll - 0.25) / 0.35, 0, 1) * 0.35 + np.clip((mod_depth - 6) / 14, 0, 1) * 0.2
             + np.clip(voiced / 0.5, 0, 1) * np.clip(pitch_var / 1.0, 0, 1) * 0.3 + np.clip((0.5 - tonal) / 0.3, 0, 1) * 0.15)
    return {"voice_score": _r(score), "syllabic_ratio": _r(syll), "energy_mod_db": _r(mod_depth, 1),
            "voiced_fraction": _r(voiced), "pitch_hz": _r(np.median(pitches), 1) if pitches else None,
            "pitch_var_semitones": _r(pitch_var, 2), "spectral_flux": _r(flux), "tonal_fraction": _r(tonal),
            "audio_tones_hz": audio_tones}


# --------------------------------------------------------------------------------------- top level

def analyze(bb: np.ndarray, rate: float, *, span_hz: float | None = None, audio_only: bool = False, demod=None) -> dict:
    """Full feature record for the strongest signal in a complex baseband capture.

    `demod(mode) -> audio_12k` lets the voice detector listen with candidate modes; without it the
    voice features are computed on an internal demodulation of `bb`."""
    sp = spectrum_features(bb, rate, span_hz)
    feats: dict = {"spectrum": sp, "capture": {"rate_hz": _r(rate, 1), "duration_s": _r(len(bb) / rate, 3)}}
    if audio_only:
        feats["degraded"] = "audio_only"
    if not sp.get("occupied"):
        feats["summary"] = "no signal above the noise floor"
        return feats
    lo, hi = sp["band_hz"]
    bw = max(hi - lo, sp["res_hz"] * 2)
    y = band_limit(bb, rate, lo, hi)
    noise_pow = sp["floor_density"] * bw * 1.15
    env = envelope_features(y, rate, noise_pow)
    feats["envelope"] = env
    p = np.abs(y) ** 2
    mask = p > 4 * noise_pow
    fsk = fsk_features(y, rate, bw, mask)
    fi = fsk.pop("_fi", None)
    feats["frequency"] = fsk
    frame = 1 / env["burst_period_s"]["median"] if env.get("burst_period_s") else None
    bursts = env.pop("_runs", None) if env["envelope"] == "on_off" else None
    env.pop("_runs", None)
    if bursts:
        bursts = [(int(a * env["env_res_s"] * rate), int(b * env["env_res_s"] * rate)) for a, b in bursts]
    feats["symbol"] = symbol_rate_features(y, rate, bw, fi, mask, fsk=fsk.get("tones", 0) >= 2, frame_rate_hz=frame,
                                           bursts=bursts)
    sr = feats["symbol"].get("symbol_rate")
    pure_carrier = sp.get("carrier") and env["envelope"] == "constant" and (sp.get("bw_occupied_hz") or 0) < 150
    # symbol-synchronous levels assume a synchronous bit clock; start-stop modes (RTTY) drift half a bit
    # per character and show a carrier-like steady tone, so they keep the histogram estimate
    if sr and not sp.get("carrier"):
        st = sync_tones(y, rate, sr, mask)
        fsk.update(st)
        if st.get("sync_levels", 1) >= 2 and st["sync_levels"] > fsk.get("tones", 0):
            # the eye-based estimate resolves levels the raw histogram blurred together
            fsk.update(tones=st["sync_levels"], tone_spacing_hz=st["sync_spacing_hz"], shift_hz=st["sync_shift_hz"],
                       tone_offsets_hz=st["sync_tone_offsets_hz"], tones_method="symbol-synchronous")
    # band-limited PSK always has a varying envelope; FM/FSK carriers would only produce artefact lines
    if env["envelope"] == "varying" and fsk.get("tones", 0) <= 1 and not pure_carrier:
        car = (sp["peak_offset_hz"] - (lo + hi) / 2) if sp.get("carrier") else None
        feats["psk"] = psk_features(y, rate, car, bw)
    if env["envelope"] == "varying" and fsk.get("tones", 0) <= 1 and (sp.get("flatness") or 0) > 0.4:
        feats["ofdm"] = ofdm_features(y, rate, bw)
    if bw >= 5_000 and fsk.get("tones", 0) <= 1:
        feats["chirp"] = chirp_features(y, rate, bw)
    # voice: listen with the modes the spectrum allows
    modes = candidate_audio_modes(sp, env, fsk)
    vf: dict = {}
    per_mode: dict = {}
    for m in modes:
        try:
            audio = demod(m) if demod is not None else _internal_demod(bb, rate, sp, m)
        except Exception:
            continue
        v = voice_features(audio)
        v["mode"] = m
        per_mode[m] = v.get("voice_score")
        if v.get("voice_score") is not None and (not vf or v["voice_score"] > vf["voice_score"]):
            vf = v
    if vf:
        vf["by_mode"] = per_mode
    feats["voice"] = vf or {"voice_score": None}
    feats["summary"] = summarize(feats)
    return feats


def candidate_audio_modes(sp: dict, env: dict, fsk: dict) -> list[str]:
    bw = sp.get("bw_occupied_hz") or 0
    if bw > 60_000:
        return ["wfm"]
    modes = []
    if sp.get("carrier") and abs(sp.get("sideband_asym_db") or 0) < 6:
        modes += ["am", "nfm"]
    if not sp.get("carrier") and bw <= 4_000:
        modes += ["usb", "lsb"]  # the demodulation that yields speech settles the sideband
    if (env.get("envelope") == "constant" or bw > 6_000) and "nfm" not in modes:
        modes.append("nfm")
    if not modes:
        modes = ["usb", "lsb", "nfm"] if bw <= 4_000 else ["nfm", "am"]
    return modes[:3]


def _internal_demod(bb: np.ndarray, rate: float, sp: dict, mode: str) -> np.ndarray:
    from listening_post import dsp
    off = sp["peak_offset_hz"] if mode == "am" and sp.get("carrier") else sp["centre_offset_hz"]
    if mode == "usb":
        off = sp["band_hz"][0]
    elif mode == "lsb":
        off = sp["band_hz"][1]
    bw = None if mode in ("am", "nfm", "wfm") else min(3_000, sp["bw_occupied_hz"] + 200)
    if mode == "nfm":
        bw = max(6_000, sp["bw_occupied_hz"] * 1.2)
    return dsp.to_audio(bb, rate, off, mode, bw_hz=bw)


def summarize(f: dict) -> str:
    sp, env, fr, sym = f["spectrum"], f.get("envelope", {}), f.get("frequency", {}), f.get("symbol", {})
    parts = [f"bw {sp['bw_occupied_hz']:.0f} Hz", f"SNR {sp['snr_db']:.0f} dB", f"envelope {env.get('envelope')}"]
    if sp.get("carrier"):
        parts.append("carrier")
    if fr.get("tones", 0) >= 2:
        parts.append(f"{fr['tones']} tones, spacing {fr.get('tone_spacing_hz')} Hz")
    if sym.get("symbol_rate"):
        parts.append(f"{sym['symbol_rate']} Bd ({sym['symbol_rate_method']})")
    if f.get("psk", {}).get("psk_order"):
        parts.append(f"PSK order {f['psk']['psk_order']}")
    if f.get("ofdm", {}).get("ofdm"):
        parts.append(f"OFDM ~{f['ofdm']['ofdm_carriers']} carriers @ {f['ofdm']['ofdm_spacing_hz']} Hz")
    if f.get("chirp", {}).get("chirp"):
        c = f["chirp"]
        parts.append(f"chirp bw {c['chirp_bw_hz']:.0f} SF{c['chirp_sf']}")
    at = f.get("voice", {}).get("audio_tones_hz")
    if at and (f.get("voice", {}).get("voice_score") or 0) < 0.6:
        parts.append(f"audio tones {at}")
    v = f.get("voice", {}).get("voice_score")
    if v is not None:
        parts.append(f"voice score {v:.2f} ({f['voice'].get('mode')})")
    if env.get("duty", 1) < 0.85:
        parts.append(f"duty {env['duty']:.2f}")
    return ", ".join(parts)
