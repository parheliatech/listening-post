"""Multi-station correlation (SPEC §6): queries over the event table.

Decoded content links first (the same FT8 message in the same slot heard by two stations is the
same transmission, whatever the frequency calibration); frequency/time overlap of detected
signals second.
"""
from __future__ import annotations

import time
from collections import defaultdict

from listening_post.events import EventStore
from listening_post.freq import fmt_freq


def _decodes(events: EventStore, stations: list[str], t_min: float) -> list[dict]:
    rows = []
    for st in stations:
        rows += events.query(kind="decode", station=st, t_min=t_min, limit=500)
    return rows


def correlate(events: EventStore, stations: list[str], window_s: float = 900, freq_tol_hz: float = 2_000) -> dict:
    t_min = time.time() - window_s
    out: dict = {"stations": stations, "window_s": window_s, "content_links": [], "signal_links": []}
    # ---- decoded content: slotted modes (FT8) by (clock, slot, message); others by text line
    by_key: dict[tuple, list[dict]] = defaultdict(list)
    clocks = set()
    for ev in _decodes(events, stations, t_min):
        p = ev["payload"]
        if not p.get("valid"):
            continue
        if p.get("slot_index") is not None:
            clocks.add(p.get("clock"))
            for m in p.get("messages", []):
                msg = m.get("message")
                if msg:
                    by_key[("slot", p.get("clock"), p["slot_index"], p.get("decoder"), msg)].append(
                        {"station": ev["station"], "event": ev["handle"], "snr_db": m.get("snr_db"),
                         "rf_hz": m.get("rf_hz"), "dt_s": m.get("dt_s")})
        else:
            for line in {ln.strip() for ln in (p.get("text") or "").splitlines() if len(ln.strip()) >= 8}:
                by_key[("text", p.get("decoder"), line)].append(
                    {"station": ev["station"], "event": ev["handle"], "t": ev["t_start"]})
    for key, hits in by_key.items():
        sts = {h["station"] for h in hits}
        if len(sts) < 2:
            continue
        link = {"match": "decoded content", "decoder": key[3] if key[0] == "slot" else key[1],
                "content": key[-1], "stations": sorted(sts), "heard": hits}
        if key[0] == "slot":
            link["slot_index"] = key[2]
            snrs = {h["station"]: h["snr_db"] for h in hits if h.get("snr_db") is not None}
            if len(snrs) >= 2:
                a, b = sorted(snrs)[:2]
                link["snr_delta_db"] = {f"{a}-{b}": snrs[a] - snrs[b]}
            rf = [h["rf_hz"] for h in hits if h.get("rf_hz")]
            if len(rf) >= 2:
                link["rf_spread_hz"] = int(max(rf) - min(rf))
        out["content_links"].append(link)
    if "virtual" in clocks:
        out["note"] = "simulated/replayed stations use virtual clocks; their slots are assumed aligned"
    # ---- signal overlap: detections on different stations at the same frequency in overlapping time
    sigs = []
    for st in stations:
        sigs += events.query(kind="signal", station=st, t_min=t_min, limit=500)
    sigs.sort(key=lambda e: e["f_center"] or 0)
    used = set()
    for i, a in enumerate(sigs):
        group = [a]
        for b in sigs[i + 1:]:
            if (b["f_center"] or 0) - (a["f_center"] or 0) > freq_tol_hz:
                break
            if b["station"] != a["station"] and b["handle"] not in used and _overlap(a, b, 120):
                group.append(b)
        if len({g["station"] for g in group}) >= 2:
            used.update(g["handle"] for g in group)
            out["signal_links"].append({
                "match": "frequency/time overlap", "freq_hz": int(a["f_center"]), "freq": fmt_freq(a["f_center"]),
                "signals": [{"station": g["station"], "signal": g["handle"], "freq_hz": int(g["f_center"]),
                             "snr_db": g["payload"].get("snr_mean_db"), "class": g["payload"].get("class"),
                             "confirmed": g["confirmed"]} for g in group]})
    out["summary"] = (f"{len(out['content_links'])} shared decode(s), "
                      f"{len(out['signal_links'])} co-located signal(s) across {len(stations)} stations")
    return out


def _overlap(a: dict, b: dict, slack: float) -> bool:
    a0, a1 = a["t_start"], a["t_end"] or a["t_start"]
    b0, b1 = b["t_start"], b["t_end"] or b["t_start"]
    return a0 - slack <= b1 and b0 - slack <= a1


def compare(scans: dict[str, dict], freq_tol_hz: float | None = None) -> dict:
    """Side-by-side profile from one scan per station over the same range."""
    tol = freq_tol_hz or max(max((s["rbw_hz"] for s in scans.values()), default=1000) * 3, 1_000)
    rows: list[dict] = []
    for st, sc in scans.items():
        for sig in sc["signals"]:
            hit = next((r for r in rows if abs(r["freq_hz"] - sig["freq_hz"]) <= tol), None)
            if hit is None:
                hit = {"freq_hz": sig["freq_hz"], "by_station": {}}
                rows.append(hit)
            hit["by_station"][st] = {"signal": sig["signal"], "snr_db": sig["snr_mean_db"], "bw_hz": sig["bw99_hz"],
                                     "tags": sig["tags"]}
    rows.sort(key=lambda r: r["freq_hz"])
    names = list(scans)
    for r in rows:
        snr = {s: v["snr_db"] for s, v in r["by_station"].items()}
        r["heard_by"] = sorted(snr)
        if len(snr) >= 2:
            best = max(snr, key=snr.get)
            r["best_station"] = best
            r["snr_db"] = snr
    per = {}
    for s in names:
        heard = [r for r in rows if s in r["by_station"]]
        shared = [r for r in heard if len(r["by_station"]) > 1]
        unique = [r for r in heard if len(r["by_station"]) == 1]
        wins = [r for r in shared if r.get("best_station") == s]
        per[s] = {"signals": len(heard), "unique": len(unique), "shared": len(shared), "best_on_shared": len(wins),
                  "floor_dbfs": scans[s].get("floor_dbfs"), "rbw_hz": scans[s]["rbw_hz"],
                  "coverage": round(len(heard) / max(1, len(rows)), 2)}
    return {"stations": per, "signals": rows, "freq_tol_hz": tol,
            "note": "SNR is relative to each station's own noise floor, so it compares receivers fairly "
                    "even when their dB scales differ"}
