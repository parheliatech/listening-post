"""Frequency calibration of a local RTL-SDR against carriers whose frequency is known (SPEC §11).

The dongle's crystal error is one number in ppm: every frequency it tunes is off by the same
fraction, so a carrier at f appears at f·(1 + e·1e-6) − f. We measure several references, take a
robust consensus (references disagree when a transmitter is itself off), and recommend the
whole-ppm setting rtl_tcp accepts (−round(e)); the fractional residual is reported.

References, best first:
  * ATSC TV pilots (North America): a CW pilot 309.441 kHz above each 6 MHz channel's lower edge,
    usually GPS-disciplined at the station, strong and narrow. Channels 7–13 (174–216 MHz) and
    14–36 (470–608 MHz).
  * NOAA Weather Radio (162.400–162.550 MHz): NFM voice, so the carrier is the mean instantaneous
    frequency over a long capture; less precise (±0.2 ppm) and used only if too few pilots are found.
  * Any carriers the caller names (a beacon, a GPS-locked repeater, a signal generator).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from listening_post.errors import BadParam, CapabilityMissing

ATSC_PILOT_HZ = 309_441
NOAA_WX = [162_400_000, 162_425_000, 162_450_000, 162_475_000, 162_500_000, 162_525_000, 162_550_000]
PEAK_OFFSET_HZ = 300_000  # tune this far from the reference so it is clear of the DC spike


def atsc_pilots() -> list[float]:
    vhf = [174e6 + (ch - 7) * 6e6 + ATSC_PILOT_HZ for ch in range(7, 14)]
    uhf = [470e6 + (ch - 14) * 6e6 + ATSC_PILOT_HZ for ch in range(14, 37)]
    return vhf + uhf


def peak_offset(x: np.ndarray, fs: float, expect_hz: float, search_hz: float = 20_000) -> tuple[float, float]:
    """Frequency (relative to expect_hz, in the baseband of x) and SNR of the strongest narrow line
    within ±search_hz of expect_hz. Parabolic interpolation on a Hann-windowed FFT."""
    n = 1 << int(np.floor(np.log2(len(x))))
    P = np.abs(np.fft.fft(x[:n] * np.hanning(n))) ** 2
    f = np.fft.fftfreq(n, 1 / fs)
    win = np.abs(f - expect_hz) < search_hz
    i = int(np.argmax(np.where(win, P, 0)))
    a, b, c = np.log(P[(i - 1) % n] + 1e-30), np.log(P[i] + 1e-30), np.log(P[(i + 1) % n] + 1e-30)
    den = a - 2 * b + c
    d = 0.5 * (a - c) / den if den else 0.0
    return float(f[i] + d * fs / n - expect_hz), float(10 * np.log10(P[i] / (np.median(P[win]) + 1e-30)))


def fm_carrier_offset(bb: np.ndarray, fs: float) -> float:
    """Carrier offset of an FM channel at baseband: median instantaneous frequency."""
    d = np.angle(bb[1:] * np.conj(bb[:-1])) * fs / (2 * np.pi)
    return float(np.median(d))


def consensus(rows: list[dict], tol_ppm: float = 0.3) -> dict:
    """Median, then the mean of references within max(tol, 3·MAD) of it."""
    e = np.array([r["ppm"] for r in rows])
    med = float(np.median(e))
    mad = float(np.median(np.abs(e - med))) * 1.4826
    lim = max(tol_ppm, 3 * mad)
    keep = np.abs(e - med) <= lim
    for r, k in zip(rows, keep):
        r["used"] = bool(k)
    good = e[keep]
    est = float(np.mean(good))
    se = float(np.std(good, ddof=1) / np.sqrt(len(good))) if len(good) > 1 else None
    return {"ppm": round(est, 3), "spread_ppm": round(float(np.std(good)), 3) if len(good) > 1 else None,
            "stderr_ppm": round(se, 3) if se is not None else None, "n_used": int(keep.sum()), "n_measured": len(rows)}


def measure(src, refs: list[float] | None = None, *, min_snr_db: float = 20, job=None) -> dict:
    """Measure the source's crystal error. Results are in the dongle's own error, independent of the
    correction currently applied (e = measured − applied setting)."""
    if not getattr(src.caps, "provides_iq", False) or not hasattr(src, "set_ppm"):
        raise CapabilityMissing("calibration needs a local RTL-SDR (rtl_tcp station)")
    fs = src.caps.sample_rate
    applied = int(getattr(src, "ppm", 0) or 0)
    lo, hi = src.caps.min_hz, src.caps.max_hz
    auto = refs is None
    cand = [(f, "atsc_pilot") for f in atsc_pilots()] if auto else [(float(f), "named") for f in refs]
    cand = [(f, k) for f, k in cand if lo + PEAK_OFFSET_HZ <= f <= hi - PEAK_OFFSET_HZ]
    rows = []
    n = int(fs * 0.5)
    for i, (f, kind) in enumerate(cand):
        if job is not None:
            job.report(i / (len(cand) + len(NOAA_WX)), f"reference {f / 1e6:.6f} MHz")
        src.tune(int(round(f - PEAK_OFFSET_HZ)))
        x = src.capture_iq(n)
        off, snr = peak_offset(x, fs, PEAK_OFFSET_HZ)
        if snr >= min_snr_db:
            rows.append({"ref_hz": int(round(f)), "kind": kind, "offset_hz": round(off, 1), "snr_db": round(snr, 1),
                         "ppm": round(off / f * 1e6 - applied, 3)})
    if auto and len(rows) < 3:  # outside North America or no TV reception: fall back to NOAA weather radio
        from listening_post import capture
        for j, f in enumerate(NOAA_WX):
            if job is not None:
                job.report((len(cand) + j) / (len(cand) + len(NOAA_WX)), f"NOAA WX {f / 1e6:.3f} MHz")
            ch = capture.capture_channel(src, f, 16_000, 10, min_rate=24_000)
            p = np.abs(ch.bb) ** 2
            snr = 10 * np.log10(np.percentile(p, 90) / (np.percentile(p, 10) + 1e-30))
            if np.mean(p) > 0 and snr < 6:  # strong FM is constant-envelope; noise is not
                off = fm_carrier_offset(ch.bb, ch.rate)
                rows.append({"ref_hz": f, "kind": "noaa_wx", "offset_hz": round(off, 1), "snr_db": None,
                             "ppm": round(off / f * 1e6 - applied, 3)})
    if len(rows) < 2:
        raise BadParam(f"only {len(rows)} usable reference(s) found",
                       hint="pass refs=[...] with carriers whose frequency you know (a beacon, a signal generator)")
    c = consensus(rows)
    rec = -int(round(c["ppm"]))
    return {**c, "applied_ppm": applied, "recommended_ppm": rec,
            "residual_after_ppm": round(c["ppm"] + rec, 3),
            "references": rows, "measured_at": time.time()}


def log_history(data_dir: Path, result: dict) -> None:
    keep = {k: result[k] for k in ("measured_at", "ppm", "spread_ppm", "n_used", "recommended_ppm")}
    keep.update({k: result[k] for k in ("dongle", "tuner") if result.get(k)})
    with open(Path(data_dir) / "calibration.jsonl", "a") as fh:
        fh.write(json.dumps(keep) + "\n")


def history(data_dir: Path, limit: int = 20, dongle: str | None = None) -> list[dict]:
    """Most recent calibrations, oldest first; with dongle, only that dongle's (entries logged before
    per-dongle keys existed have none and are left out)."""
    p = Path(data_dir) / "calibration.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    if dongle is not None:
        rows = [r for r in rows if r.get("dongle") == dongle]
    return rows[-limit:]


def persist_ppm(config_file: Path, ppm: int, dongle: str | None = None) -> None:
    """Save a ppm in the config file, keeping every other line. With dongle, set that dongle's entry in
    LP_RTL_PPM_BY_DONGLE (other dongles' entries are kept); without, set the LP_RTL_PPM fallback."""
    from listening_post.config import format_ppm_map, parse_ppm_map
    p = Path(config_file)
    lines = p.read_text().splitlines() if p.exists() else []
    name = "LP_RTL_PPM_BY_DONGLE" if dongle else "LP_RTL_PPM"

    def value(old: str | None) -> str:
        if not dongle:
            return str(ppm)
        m = parse_ppm_map(old)
        m[dongle] = ppm
        return format_ppm_map(m)

    out, done = [], False
    for ln in lines:
        if ln.strip().startswith(name + "="):
            out.append(f"{name}={value(ln.split('=', 1)[1].strip().strip(chr(34)).strip(chr(39)))}")
            done = True
        else:
            out.append(ln)
    if not done:
        out.append(f"{name}={value(None)}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(out) + "\n")
