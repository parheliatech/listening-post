"""Signature scoring (SPEC §4.3): feature record → ranked candidates with the evidence for each.

Each signature constraint contributes a match value in [−1, 1] times a weight. The feature score
is the weighted mean over the constraints that could be evaluated, discounted when little
evidence was available. The band-plan prior is a small additive bonus that can never lift a
weak feature match over the confidence threshold on its own.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path

import yaml

WEIGHTS = {"bw": 2.0, "envelope": 1.5, "carrier": 1.5, "sideband": 1.5, "voice": 3.0, "tones": 2.0, "shift": 2.0,
           "spacing": 2.0, "rate": 3.0, "psk": 2.5, "ofdm": 3.0, "ofdm_spacing": 1.5, "chirp": 4.0,
           "audio_tones": 3.0, "burst_s": 1.5, "period_s": 1.5, "voice_mode": 2.5, "burst_envelope": 1.5, "peaks": 2.0}
CONFIDENT = 0.55  # feature score needed for a confident identification
PRIOR_IN, PRIOR_OUT = 0.08, -0.12  # far out of its usual bands is real evidence against a mode
VOICE_TRUE, VOICE_FALSE = 0.65, 0.45


@lru_cache(maxsize=4)
def _load(extra_dir: str | None) -> tuple[dict, ...]:
    sigs = yaml.safe_load((Path(__file__).parent / "data" / "signatures.yaml").read_text())
    if extra_dir and Path(extra_dir).is_dir():
        for p in sorted(Path(extra_dir).glob("*.yaml")):
            sigs += yaml.safe_load(p.read_text()) or []
    return tuple(sigs)


def signatures() -> tuple[dict, ...]:
    d = os.environ.get("LP_DATA_DIR")
    return _load(str(Path(d) / "signatures") if d else None)


# ------------------------------------------------------------------------------------- measurements

def measured(feats: dict) -> dict:
    """Flatten the feature record into the quantities signatures talk about (None = not measured)."""
    sp, env = feats.get("spectrum", {}), feats.get("envelope", {})
    fr, sym, v = feats.get("frequency", {}), feats.get("symbol", {}), feats.get("voice", {})
    asym = sp.get("sideband_asym_db")
    side = None
    if sp.get("carrier") and asym is not None:
        side = "symmetric" if abs(asym) < 4 else ("usb" if asym > 6 else "lsb" if asym < -6 else None)
    elif sp.get("skew") is not None:
        # suppressed carrier: speech energy crowds the carrier edge, so the spectrum leans away from it
        sk = sp["skew"]
        side = "usb" if sk > 0.25 else "lsb" if sk < -0.25 else "symmetric"
    vs = v.get("voice_score")
    voice = None if vs is None else (True if vs >= VOICE_TRUE else False if vs <= VOICE_FALSE else None)
    tones = fr.get("tones")
    vm = None
    bm = v.get("by_mode") or {}
    if voice and bm:
        ranked = sorted(((sc, md) for md, sc in bm.items() if sc is not None), reverse=True)
        if len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= 0.15:
            vm = ranked[0][1]  # the demodulation that makes it speech, when it clearly beats the others
    m = {"voice_mode": vm, "peaks": sp.get("spectral_peaks"), "bw": sp.get("bw_occupied_hz"), "envelope": env.get("envelope"), "carrier": sp.get("carrier"),
         "sideband": side, "voice": voice, "voice_score": vs, "tones": tones,
         "shift": fr.get("shift_hz") if tones == 2 else None,
         "spacing": fr.get("tone_spacing_hz") if (tones or 0) >= 2 else None,
         "rate": sym.get("symbol_rate"), "rate_evaluated": "rate_lines" in sym,
         "psk": feats["psk"].get("psk_order") if "psk" in feats else None, "psk_evaluated": "psk" in feats,
         # not evaluated means the gating ruled it out (envelope, tones or bandwidth incompatible)
         "ofdm": bool((feats.get("ofdm") or {}).get("ofdm")),
         "ofdm_spacing": (feats.get("ofdm") or {}).get("ofdm_spacing_hz"),
         "chirp": bool((feats.get("chirp") or {}).get("chirp")),
         "audio_tones": v.get("audio_tones_hz") if vs is not None else None,
         "burst_s": (env.get("burst_s") or {}).get("median") if env.get("envelope") == "on_off" else None,
         # inside the bursts: keyed (OOK, pulse trains) vs steady (FSK/PSK packets)
         "burst_envelope": (("constant" if (env.get("envelope_cv") or 0) < 0.2 else "varying")
                            if env.get("envelope") == "on_off" else None),
         "period_s": (env.get("burst_period_s") or {}).get("median"),
         "duration_s": feats.get("capture", {}).get("duration_s") or 0}
    return m


def _range_match(x: float, lo: float, hi: float, tol_octaves: float = 1.0) -> float:
    if lo <= x <= hi:
        return 1.0
    edge = lo if x < lo else hi
    if edge <= 0 or x <= 0:
        return -1.0
    r = abs(math.log2(x / edge)) / tol_octaves
    return max(-1.0, 1.0 - 2.0 * min(1.0, r * 2))


def _score_one(sig: dict, m: dict, freq_hz: float | None) -> dict:
    tot_w = ev_w = acc = 0.0
    matched, mismatched, neutral = [], [], []

    def add(key: str, val: float | None, why: str):
        nonlocal ev_w, acc
        if val is None:
            return
        w = WEIGHTS.get(key, 1.0)
        ev_w += w
        acc += w * val
        (matched if val > 0.3 else mismatched if val < -0.3 else neutral).append(f"{why}")

    for key in WEIGHTS:
        if key in sig:
            tot_w += WEIGHTS[key]
    if "bw" in sig and m["bw"] is not None:
        lo, hi = sig["bw"]
        add("bw", _range_match(m["bw"], max(lo, 1), hi), f"bandwidth {m['bw']:.0f} Hz vs {lo}–{hi}")
    if "envelope" in sig and m["envelope"]:
        add("envelope", 1.0 if m["envelope"] in sig["envelope"] else -1.0, f"envelope {m['envelope']} vs {'/'.join(sig['envelope'])}")
    if "carrier" in sig and m["carrier"] is not None:
        add("carrier", 1.0 if bool(m["carrier"]) == sig["carrier"] else -1.0,
            f"carrier {'present' if m['carrier'] else 'absent'} (expected {'present' if sig['carrier'] else 'absent'})")
    if "sideband" in sig and m["sideband"]:
        add("sideband", 1.0 if m["sideband"] == sig["sideband"] else -1.0, f"sideband {m['sideband']} vs {sig['sideband']}")
    if "voice" in sig and m["voice_score"] is not None:
        if m["voice"] is None:  # ambiguous: counts as evaluated, neither for nor against
            add("voice", 0.0, f"speech-likeness ambiguous (score {m['voice_score']:.2f})")
        else:
            add("voice", 1.0 if m["voice"] == sig["voice"] else -1.0,
                f"speech-like audio {'yes' if m['voice'] else 'no'} (score {m['voice_score']:.2f})")
    if "peaks" in sig and m["peaks"] is not None:
        lo, hi = sig["peaks"]
        add("peaks", 1.0 if lo <= m["peaks"] <= hi else -1.0, f"{m['peaks']} distinct spectral peaks vs {lo}–{hi}")
    if "burst_envelope" in sig and m["burst_envelope"]:
        add("burst_envelope", 1.0 if m["burst_envelope"] == sig["burst_envelope"] else -1.0,
            f"envelope inside bursts {m['burst_envelope']} (expected {sig['burst_envelope']})")
    if "voice_mode" in sig and m["voice_mode"]:
        add("voice_mode", 1.0 if m["voice_mode"] in sig["voice_mode"] else -1.0,
            f"speech appears under {m['voice_mode'].upper()} demodulation (expected {'/'.join(sig['voice_mode']).upper()})")
    if "tones" in sig and m["tones"] is not None:
        lo, hi = sig["tones"]
        t = m["tones"]
        if lo <= t <= hi:
            v = 1.0
        elif t < 2 <= lo:  # no FSK structure seen at all where the mode needs it
            v = -1.0
        else:  # adjacent level counts (3 seen for a 4-level mode at moderate SNR)
            v = 0.0 if min(abs(t - lo), abs(t - hi)) == 1 else -1.0
        add("tones", v, f"{t} FSK tone(s) vs {lo}–{hi}")
    for key, label in (("shift", "shift"), ("spacing", "tone spacing")):
        if key in sig:
            lo, hi = sig[key]
            if m[key] is not None:
                add(key, _range_match(m[key], lo, hi, 0.5), f"{label} {m[key]:.0f} Hz vs {lo}–{hi}")
            elif m["tones"] is not None and m["tones"] < 2 and sig.get("tones", [2])[0] >= 2:
                add(key, -0.6, f"no {label} measurable (expected {lo}–{hi} Hz)")
    if "rate" in sig:
        if m["rate"]:
            ok = any(abs(m["rate"] - r) / r < 0.04 for r in sig["rate"])
            near = any(abs(m["rate"] - r) / r < 0.15 for r in sig["rate"])
            add("rate", 1.0 if ok else (-0.3 if near else -1.0), f"symbol rate {m['rate']} Bd vs {sig['rate']}")
        elif m["rate_evaluated"]:
            add("rate", -0.2, f"no symbol-rate line found (expected {sig['rate']})")
    if "psk" in sig and m["psk_evaluated"]:
        add("psk", 1.0 if m["psk"] == sig["psk"] else (-0.5 if m["psk"] is None else -1.0),
            f"PSK order {m['psk']} vs {sig['psk']}")
    if "ofdm" in sig and m["ofdm"] is not None:
        add("ofdm", 1.0 if m["ofdm"] else -1.0, f"OFDM cyclic prefix {'found' if m['ofdm'] else 'not found'}")
    if "ofdm_spacing" in sig and m["ofdm_spacing"]:
        lo, hi = sig["ofdm_spacing"]
        add("ofdm_spacing", _range_match(m["ofdm_spacing"], lo, hi, 0.5), f"OFDM spacing {m['ofdm_spacing']} Hz vs {lo}–{hi}")
    if "chirp" in sig:
        if m["chirp"] is not None:
            add("chirp", 1.0 if m["chirp"] else -1.0, f"chirp {'found' if m['chirp'] else 'not found'}")
    if "audio_tones" in sig and m["audio_tones"] is not None:
        want = sig["audio_tones"]
        got = m["audio_tones"] or []
        hit = sum(any(abs(g - w) / w < 0.1 for g in got) for w in want)
        add("audio_tones", 2 * hit / len(want) - 1, f"audio tones {got} vs {want}")
    for key, label in (("burst_s", "burst length"), ("period_s", "burst period")):
        if key in sig and m[key] is not None and m["duration_s"] >= 2 * sig[key][0]:
            lo, hi = sig[key]
            add(key, _range_match(m[key], lo, hi, 0.5), f"{label} {m[key]:.3g} s vs {lo}–{hi}")
    # strong measured traits the signature does not account for
    unexplained = []
    if m["chirp"] and "chirp" not in sig:
        unexplained.append("chirp")
    if m["ofdm"] and "ofdm" not in sig:
        unexplained.append("OFDM")
    if m["voice"] and "voice" not in sig and sig["class"] != "analog_voice":
        unexplained.append("speech-like audio")
    if (m["tones"] or 0) >= 2 and "tones" not in sig and "audio_tones" not in sig and sig["class"] in ("data", "digital_voice"):
        unexplained.append(f"{m['tones']} FSK tones")
    if m["rate"] and sig["class"] in ("analog_voice", "carrier"):
        unexplained.append(f"symbol-rate line at {m['rate']} Bd")
    if m["psk"] and "psk" not in sig and (m["tones"] or 0) < 2 and sig["class"] in ("data", "digital_voice"):
        unexplained.append(f"PSK order {m['psk']}")
    for u in unexplained:
        ev_w += 0.8
        acc -= 0.8
        mismatched.append(f"unexplained: {u}")
    feat = acc / ev_w if ev_w else 0.0
    evidence = min(1.0, ev_w / 8.0)
    score = feat * (0.5 + 0.5 * evidence)
    if sig.get("generic"):  # catch-alls lose ties to a specific mode
        score *= 0.9
    prior = 0.0
    out_of_band = False
    if freq_hz is not None and sig.get("bands_mhz"):
        f = freq_hz / 1e6
        hits = [(lo, hi) for lo, hi in sig["bands_mhz"] if lo <= f <= hi]
        inband = bool(hits)
        out_of_band = not inband
        # in band: a little more for a narrow allocation (NOAA WX channels beat "anywhere in VHF")
        prior = (PRIOR_IN + (0.02 if min(hi - lo for lo, hi in hits) < 1.0 else 0.0)) if inband else PRIOR_OUT
        (matched if inband else mismatched).append(f"band plan: {'usual' if inband else 'not usual'} at {f:.4f} MHz")
    return {"name": sig["name"], "class": sig["class"], "feature_score": round(feat, 3), "evidence": round(evidence, 2),
            "score": round(score + prior, 3),
            # a catch-all names a family, not a mode: never a confident identification
            # far outside the mode's usual bands it can stay a candidate but not an identification
            # a voice mode is never identified without speech evidence, however well the rest fits
            "confident": bool(not sig.get("generic") and not out_of_band and feat >= CONFIDENT
                              and score + prior >= CONFIDENT * 0.75
                              and (sig.get("voice") is not True or m["voice"] is True)),
            "matched": matched, "mismatched": mismatched, **({"neutral": neutral} if neutral else {}),
            "decoders": sig.get("decoders", []), "_out_of_band": out_of_band, "_generic": bool(sig.get("generic"))}


def classify(feats: dict, freq_hz: float | None = None, top: int = 3, priors: dict[str, float] | None = None) -> dict:
    """Rank signatures for a feature record. `priors` adds per-name bonuses (confirmed decodes near
    this frequency), capped like the band-plan prior."""
    m = measured(feats)
    if not feats.get("spectrum", {}).get("occupied"):
        return {"class": "unknown", "unidentified": True, "reason": "no signal in the capture", "candidates": []}
    rows = [_score_one(s, m, freq_hz) for s in signatures()]
    if priors:
        for r in rows:
            b = min(0.1, priors.get(r["name"], 0.0))
            if b:
                r["score"] = round(r["score"] + b, 3)
                r["matched"].append(f"confirmed decode of this mode nearby (+{b:.2f})")
    # in-band modes first: a 433 MHz device topping the list for a 7 MHz signal helps nobody
    rows.sort(key=lambda r: (r["_out_of_band"], -r["score"]))
    best = rows[0]
    out = {"candidates": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows[:top]], "measured": {k: v for k, v in m.items() if v is not None and k not in ("rate_evaluated", "psk_evaluated")}}
    # identification: the top row that is neither a catch-all nor far outside its bands, if confident
    eligible = [r for r in rows if not r["_out_of_band"] and not r["_generic"]]
    if eligible and eligible[0]["confident"]:
        best = eligible[0]
        out.update({"class": best["class"], "unidentified": False, "best": best["name"]})
    elif best.get("name", "").startswith("generic"):
        out.update({"class": best["class"], "unidentified": True, "family": best["name"].replace("generic ", ""),
                    "reason": f"only the {best['name'].replace('generic ', '')} family fits; no specific mode matches"})
    else:
        # fall back on the voice detector for the top-level class when no signature is confident
        cls = "analog_voice" if m["voice"] else "unknown"
        out.update({"class": cls, "unidentified": True,
                    "reason": f"best match {best['name']} scored {best['feature_score']:.2f} (needs {CONFIDENT})"})
    if m["voice"] and out["class"] not in ("analog_voice",):
        out["note"] = "demodulated audio is speech-like"
    return out
