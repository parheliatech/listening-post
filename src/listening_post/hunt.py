"""Signal-hunting pipeline shared by the tools (SPEC §4): measure → classify → suggest → decode, and the
`survey` composite. Every step logs an event so the agent can cite it."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import signal as sps

from listening_post import bandplan, capture, dsp
from listening_post.analyze import analyze
from listening_post.classify import CONFIDENT, classify, signatures
from listening_post.decoders import registry
from listening_post.errors import BadParam, LPError
from listening_post.events import EventStore, parse_handle
from listening_post.freq import fmt_freq
from listening_post.stations import Station

MIN_SPAN_HZ = 2_000
ANALYSIS_S = 3.0


@dataclass
class Target:
    station: Station
    freq_hz: float
    bandwidth_hz: float | None
    sig: dict | None  # the signal event, when the target is a sig-N

    @property
    def handle(self) -> str | None:
        return self.sig["handle"] if self.sig else None

    @property
    def parent(self) -> int | None:
        return parse_handle(self.sig["handle"]) if self.sig else None


def resolve(events: EventStore, stations, target: str | None, station: str | None, freq: float | None,
            bandwidth: float | None = None) -> Target:
    sig = events.get(target) if target else None
    if sig is not None:
        if sig["kind"] != "signal":
            raise BadParam(f"{target} is a {sig['kind']} event, not a signal")
        st = stations.get(station or sig["station"])
        return Target(st, float(sig["f_center"]), sig["bandwidth"] or bandwidth, sig)
    if station is None or freq is None:
        raise BadParam("give target=sig-N, or station and freq")
    return Target(stations.get(station), float(freq), bandwidth, None)


# ----------------------------------------------------------------------------------- measure

def analysis_span(t: Target) -> float:
    bw = t.bandwidth_hz or 0
    span = max(MIN_SPAN_HZ, bw * 1.6)
    if t.freq_hz > 30e6 and not bw:
        span = max(span, 25_000)  # unknown VHF/UHF signal: room for a 12.5 kHz channel and skirts
    src = t.station.source
    cap = src.caps.sample_rate * src.caps.usable_fraction
    return float(min(span, cap))


def measure(events: EventStore, t: Target, capture_s: float | None = None, job=None) -> dict:
    """Capture the target and extract features. Logs an `analysis` event."""
    src = t.station.source
    if t.sig and t.sig["payload"].get("duty", 1) < 0.6:
        capture_s = capture_s or 8.0  # bursty: give it time to transmit
    dur = float(capture_s or ANALYSIS_S)
    if not 0.5 <= dur <= 30:
        raise BadParam("capture_s must be within 0.5–30 s")
    span = analysis_span(t)
    notes = []
    with t.station.lock:
        if src.caps.provides_iq:
            min_rate = max(24_000, span * 1.25)
            if min_rate > src.caps.sample_rate:
                min_rate = src.caps.sample_rate
            ch = capture.capture_channel(src, t.freq_hz, span * 1.1, dur, min_rate=min_rate, job=job)
            feats = analyze(ch.bb, ch.rate, span_hz=span)
            if ch.clip_ratio > 0.002:
                notes.append(f"ADC clipped {ch.clip_ratio:.1%} during capture: features may include intermod")
            feats["capture"].update(center_hz=ch.center_hz, clip_ratio=round(ch.clip_ratio, 5), gain_db=ch.gain_db)
        else:
            # server-demodulated audio: HF signals through a USB passband (their RF shape survives,
            # shifted to audio); VHF/UHF through NFM, where only the audio-domain features mean anything
            hf = t.freq_hz < 30e6
            mode = "usb" if hf else "nfm"
            audio, _ = capture.capture_audio(src, t.freq_hz - 1_500 if hf else t.freq_hz, mode, dur, job=job)
            an = sps.hilbert(audio.astype(np.float64)).astype(np.complex64)
            if hf:  # analytic audio, passband centre (1.5 kHz) moved to 0 Hz
                an = an * np.exp(-2j * np.pi * 1_500 * np.arange(len(an)) / dsp.AUDIO_RATE).astype(np.complex64)
            feats = analyze(an, dsp.AUDIO_RATE, span_hz=3_000 if hf else None, audio_only=True,
                            demod=lambda m, a=audio: a)
            notes.append(f"source provides demodulated audio only: features measured on its {mode.upper()} audio "
                         "(degraded" + ("" if hf else "; RF bandwidth/envelope/symbol features are of the audio, not the signal") + ")")
        t.station.touch()
    if src.caps.provides_iq and span < (t.bandwidth_hz or 0):
        notes.append(f"capture ({span:.0f} Hz) narrower than the signal ({t.bandwidth_hz:.0f} Hz)")
    if notes:
        feats["notes"] = notes
    feats["freq_hz"] = int(round(t.freq_hz))
    ev = events.add("analysis", station=t.station.handle, task=t.station.task, f_center=t.freq_hz,
                    bandwidth=feats["spectrum"].get("bw_occupied_hz"), summary=feats.get("summary"),
                    payload=feats, parent=t.parent)
    feats["event"] = ev
    return feats


# ----------------------------------------------------------------------------------- classify

def decode_priors(events: EventStore, freq_hz: float, tol_hz: float = 3_000) -> dict[str, float]:
    """Signature bonuses from confirmed decodes near this frequency (SPEC §4.3 feedback)."""
    rows = events.query(kind="decode", confirmed=True, f_min=freq_hz - tol_hz, f_max=freq_hz + tol_hz, limit=50)
    used = {r["payload"].get("decoder") for r in rows}
    out: dict[str, float] = {}
    for s in signatures():
        if any(d in used for d in s.get("decoders", [])):
            out[s["name"]] = 0.1
    return out


def classify_target(events: EventStore, t: Target, feats: dict) -> dict:
    res = classify(feats, t.freq_hz, priors=decode_priors(events, t.freq_hz))
    res["features_event"] = feats.get("event")
    best = res["candidates"][0] if res["candidates"] else None
    summary = (f"{res['best']} ({res['class']})" if not res["unidentified"]
               else f"unidentified ({res['class']}); best guess {best['name'] if best else '-'}")
    ev = events.add("classification", station=t.station.handle, task=t.station.task, f_center=t.freq_hz,
                    bandwidth=feats["spectrum"].get("bw_occupied_hz"), summary=summary, payload=res, parent=t.parent)
    res["event"] = ev
    if t.sig:
        events.update(t.handle, payload_merge={"class": res["class"], "best": res.get("best"),
                                               "unidentified": res["unidentified"], "classification": ev})
    return res


# ----------------------------------------------------------------------------------- suggest

def suggest(t: Target, classification: dict | None) -> list[dict]:
    """Decoders ranked by the classification's candidates, then the band plan, with install state."""
    order: list[tuple[str, str]] = []
    if classification:
        for c in classification.get("candidates", []):
            for d in c.get("decoders", []):
                order.append((d, f"{c['name']} (score {c['score']:.2f})"))
    for d in bandplan.decoder_hints(t.freq_hz, t.bandwidth_hz):
        order.append((d, "band plan"))
    seen, out = set(), []
    for name, why in order:
        if name in seen or name not in registry.REGISTRY:
            continue
        seen.add(name)
        dec = registry.REGISTRY[name]
        info = dec.info()
        out.append({"decoder": name, "because": why, "installed": info["installed"], "runnable": info["runnable"],
                    "stability": dec.stability, **({"install_hint": info["install_hint"]} if info["install_hint"] else {}),
                    **({"notes": info["notes"]} if info["notes"] else {})})
    return out


# ----------------------------------------------------------------------------------- decode

def dial_for(d: registry.Decoder, f: float) -> float:
    if d.fixed_dial_hz and abs(f - d.fixed_dial_hz) <= (d.bandwidth_hz or 0) / 2:
        return d.fixed_dial_hz
    if d.name == "ft8":
        return bandplan.ft8_dial_for(f) or (f - d.dial_offset_hz)
    if d.name == "wspr":
        return bandplan.wspr_dial_for(f) or next((w for w in bandplan.WSPR_DIALS if abs(f - w) < 500), f - d.dial_offset_hz)
    return f - d.dial_offset_hz


def run_decoders(events: EventStore, t: Target, decoders: list[registry.Decoder], *, duration_s: float | None = None,
                 dial_override: float | None = None, job=None, deadline: float | None = None) -> dict:
    attempts, confirmed = [], None
    for i, d in enumerate(decoders):
        if deadline and time.time() > deadline:
            attempts.append({"decoder": d.name, "skipped": "time budget exhausted"})
            continue
        dial_hz = dial_override or dial_for(d, t.freq_hz)
        dur = max(d.min_duration_s, duration_s or d.default_duration_s)
        with t.station.lock:
            src = t.station.source
            lead = 0.0
            if d.slot_s:
                lead = 0.5
                src.wait_until(capture.next_slot(src, d.slot_s, lead))
            t0 = src.clock()
            if d.demod == "iq":  # the tool demodulates: hand it a channel of raw I/Q
                ch = capture.capture_channel(src, dial_hz, d.bandwidth_hz or 200_000, dur,
                                             min_rate=min(d.iq_rate, src.caps.sample_rate))
                audio, iq_ctx = None, {"iq": ch.bb, "iq_rate": ch.rate, "center_hz": dial_hz}
            else:
                audio, ch = capture.capture_audio(src, dial_hz, d.demod, dur, bw_hz=d.bandwidth_hz)
                iq_ctx = {}
            t.station.touch()
        if job is not None:
            job.report(min(0.99, (i + 0.8) / len(decoders)), f"decoding {d.name}")
        att = _decode_and_record(events, t, d, audio, dial_hz, dur, t0, lead, src, ch, iq_ctx)
        attempts.append(att)
        if att["confirmed"]:
            confirmed = d.name
            break
    return {"target": t.handle, "station": t.station.handle, "freq_hz": int(t.freq_hz), "confirmed": confirmed,
            "attempts": attempts}


def _decode_and_record(events: EventStore, t: Target, d: registry.Decoder, audio, dial_hz: float, dur: float,
                       t0: float, lead: float, src, ch, extra: dict | None = None) -> dict:
    """Run one decoder on demodulated audio (or I/Q in `extra`), log the event, confirm if valid."""
    res = d.run(audio, {"dial_hz": dial_hz, "lead_s": lead, **(extra or {})})
    res.stability = d.stability
    ok = res.valid and d.stability == "stable"
    ev = events.add("decode", station=t.station.handle, task=t.station.task, t_start=t0 if src.realtime else None,
                    f_center=t.freq_hz, bandwidth=t.bandwidth_hz, confirmed=ok,
                    summary=f"{d.name}: {res.text[:120]}" if res.text else f"{d.name}: nothing",
                    t_end=(t0 + dur) if src.realtime else None,
                    payload={**res.to_dict(), "dial_hz": dial_hz, "duration_s": dur,
                             **({"slot_start": round(t0 + lead, 3), "slot_s": d.slot_s,
                                 "slot_index": int(round((t0 + lead) / d.slot_s)),
                                 "clock": "utc" if src.realtime else "virtual"} if d.slot_s else {}),
                             **({"clip_ratio": ch.clip_ratio} if ch else {})}, parent=t.parent)
    if ok and t.sig is not None:
        mode = mode_for_decoder(d.name, t)
        events.update(t.handle, confirmed=True, payload_merge={"confirmed_by": d.name, "decode_event": ev,
                                                               **({"best": mode[0], "class": mode[1]} if mode else {})})
    return {"event": ev, "decoder": d.name, "valid": res.valid, "confirmed": ok, "validation": res.validation,
            "stability": d.stability, "dial_hz": dial_hz, "messages": res.messages[:40], "text": res.text[:2000],
            **({"truncated": len(res.messages)} if len(res.messages) > 40 else {})}


# ----------------------------------------------------------------------------------- many signals, one capture

@dataclass
class Item:
    target: Target
    decoder: registry.Decoder
    dial_hz: float
    lo_hz: float  # RF range the channel needs
    hi_hz: float
    min_rate: float
    alternatives: list[str]


def make_item(t: Target, d: registry.Decoder, alternatives: list[str] | None = None) -> Item:
    dial = dial_for(d, t.freq_hz)
    if d.demod == "iq":
        half = (d.bandwidth_hz or 200_000) / 2
        return Item(t, d, dial, dial - half, dial + half, min(d.iq_rate, t.station.source.caps.sample_rate),
                    alternatives or [])
    lo, hi = capture.audio_span(d.demod, d.bandwidth_hz)
    # only the side the demodulator uses (USB: dial … dial + 3.1 kHz), plus a little filter room:
    # on a 12 kHz KiwiSDR window this decides what can share a capture
    return Item(t, d, dial, dial + lo - 300, dial + hi + 300, 240_000 if d.demod == "wfm" else 24_000, alternatives or [])


def plan_groups(st: Station, items: list[Item]) -> tuple[list[list[Item]], list[dict]]:
    """Pack decode items into captures that one I/Q stream can serve: the group's RF extent must fit
    the source's usable bandwidth with the DC spike outside every channel. Sources without I/Q (or a
    single server-side demodulator) run one item per capture. Returns groups and per-item notes."""
    src = st.source
    notes = []
    if not src.caps.provides_iq:
        return [[it] for it in items], [{"note": f"{src.caps.kind} demodulates one channel at a time: "
                                                  "signals are decoded one after another"}]
    span = capture.usable_span(src)
    groups: list[list[Item]] = []
    for it in sorted(items, key=lambda i: i.lo_hz):
        if it.hi_hz - it.lo_hz > span:
            notes.append({"target": it.target.handle or int(it.target.freq_hz),
                          "note": f"needs {it.hi_hz - it.lo_hz:.0f} Hz, more than this source's {span:.0f} Hz"})
            continue
        if not (src.caps.min_hz <= it.lo_hz and it.hi_hz <= src.caps.max_hz):
            notes.append({"target": it.target.handle or int(it.target.freq_hz), "note": "outside this source's coverage"})
            continue
        for g in groups:
            if capture.center_for_group(src, [(i.lo_hz, i.hi_hz) for i in g + [it]]) is not None:
                g.append(it)
                break
        else:
            groups.append([it])
    return groups, notes


def run_group(events: EventStore, st: Station, group: list[Item], *, duration_s: float | None = None, job=None) -> list[dict]:
    """Decode every item of a group from one capture (or sequentially for audio-only sources)."""
    src = st.source
    if not src.caps.provides_iq:
        return [run_decoders(events, it.target, [it.decoder], duration_s=duration_s) for it in group]
    durs = [max(it.decoder.min_duration_s, duration_s or it.decoder.default_duration_s) for it in group]
    slotted = [it.decoder.slot_s for it in group if it.decoder.slot_s]
    dur = max(durs)
    with st.lock:
        center = capture.center_for_group(src, [(i.lo_hz, i.hi_hz) for i in group])
        lead = 0.0
        if slotted:
            lead = 0.5
            src.wait_until(capture.next_slot(src, max(slotted), lead))
        chans = capture.capture_channels(src, [((i.lo_hz + i.hi_hz) / 2, i.hi_hz - i.lo_hz, i.min_rate) for i in group],
                                         dur, center=center, job=job)
        st.touch()
    out = []
    for k, (it, ch) in enumerate(zip(group, chans)):
        if job is not None:
            job.report(0.8 + 0.2 * k / len(group), f"decoding {it.decoder.name} at {fmt_freq(it.target.freq_hz)}")
        # channel centred on the middle of the item's range; move the dial to 0 Hz before demodulating
        mid = (it.lo_hz + it.hi_hz) / 2
        shift = it.dial_hz - mid
        n = np.arange(len(ch.bb))
        bb = (ch.bb * np.exp(-2j * np.pi * shift * n / ch.rate)).astype(np.complex64)
        if it.decoder.demod == "iq":
            audio, extra = None, {"iq": bb, "iq_rate": ch.rate, "center_hz": it.dial_hz}
        else:
            audio = capture.channel_audio(capture.Channel(bb, ch.rate, int(it.dial_hz), ch.center_hz, ch.t_start,
                                                          ch.clip_ratio, ch.gain_db), it.decoder.demod,
                                          it.decoder.bandwidth_hz)
            extra = {}
        att = _decode_and_record(events, it.target, it.decoder, audio, it.dial_hz, dur, ch.t_start, lead, src, ch, extra)
        out.append({"target": it.target.handle, "station": st.handle, "freq_hz": int(it.target.freq_hz),
                    "confirmed": it.decoder.name if att["confirmed"] else None, "attempts": [att],
                    **({"alternatives_not_tried": it.alternatives} if it.alternatives and not att["confirmed"] else {})})
    return out


def decode_many(events: EventStore, st: Station, targets: list[Target], *, decoder: str = "auto",
                duration_s: float | None = None, job=None, plan_only: bool = False) -> dict:
    items, skipped = [], []
    for t in targets:
        if decoder == "auto":
            decs, _cls = auto_decoders(events, t)
            if not decs:
                skipped.append({"target": t.handle or int(t.freq_hz), "note": "no runnable decoder (see suggest_decoders)"})
                continue
            items.append(make_item(t, decs[0], [d.name for d in decs[1:]]))
        else:
            items.append(make_item(t, registry.get(decoder)))
    groups, notes = plan_groups(st, items)

    def describe(g: list[Item]) -> dict:
        durs = [max(i.decoder.min_duration_s, duration_s or i.decoder.default_duration_s) for i in g]
        return {"signals": [i.target.handle or int(i.target.freq_hz) for i in g],
                "decoders": [i.decoder.name for i in g],
                "rf_span_hz": int(max(i.hi_hz for i in g) - min(i.lo_hz for i in g)),
                "capture_s": max(durs), "slot_aligned": any(i.decoder.slot_s for i in g)}

    plan = [describe(g) for g in groups]
    base = {"station": st.handle, "captures": len(groups), "plan": plan,
            "usable_bandwidth_hz": int(capture.usable_span(st.source)) if st.source.caps.provides_iq else None,
            **({"not_decoded": skipped + notes} if skipped or notes else {})}
    if plan_only:
        # one capture per group, back to back; slotted groups may also wait up to one slot first
        base["estimated_s"] = round(sum(p["capture_s"] + (15 if p["slot_aligned"] else 0) for p in plan), 1)
        return base
    results = []
    for gi, g in enumerate(groups):
        if job is not None:
            job.report(gi / max(1, len(groups)), f"capture {gi + 1}/{len(groups)}: {len(g)} signal(s)")
        results += run_group(events, st, g, duration_s=duration_s)
    return {**base, "results": results, "confirmed": [r["target"] or r["freq_hz"] for r in results if r["confirmed"]]}


def mode_for_decoder(decoder: str, t: Target) -> tuple[str, str] | None:
    """(signature name, class) that a confirming decoder implies: the first signature listing that
    decoder whose usual bands include the frequency, else the first listing it at all."""
    f = t.freq_hz / 1e6
    cands = [s for s in signatures() if decoder in s.get("decoders", [])]
    inband = [s for s in cands if any(lo <= f <= hi for lo, hi in s.get("bands_mhz", []))]
    pick = (inband or cands or [None])[0]
    return (pick["name"], pick["class"]) if pick else None


def auto_decoders(events: EventStore, t: Target, job=None) -> tuple[list[registry.Decoder], dict | None]:
    """Decoders worth trying for decode(auto).

    A dial or named channel (FT8 sub-band, APRS frequency) is specific enough to try directly.
    Otherwise the signal is classified first (reusing the latest classification of a sig-N). A
    confident classification limits the attempt to its own modes' decoders; an unidentified one
    adds the broad band-plan guesses."""
    cls = None
    if t.sig and t.sig["payload"].get("classification"):
        cls = events.get(t.sig["payload"]["classification"])["payload"]
    specific = bandplan.decoder_hints(t.freq_hz, t.bandwidth_hz, specific_only=True)
    if cls is None and specific:
        return [registry.REGISTRY[n] for n in specific if registry.REGISTRY[n].run and registry.REGISTRY[n].installed][:3], None
    if cls is None:
        feats = measure(events, t, job=job)
        cls = classify_target(events, t, feats)
    if not cls.get("unidentified"):
        top = cls["candidates"][0]["score"]
        names = []
        for c in cls["candidates"]:
            if c["score"] >= top - 0.15:
                names += [d for d in c.get("decoders", []) if d not in names]
        names = [n for n in specific if n not in names] + names
    else:
        names = [s["decoder"] for s in suggest(t, cls)]
    runnable = [registry.REGISTRY[n] for n in names if n in registry.REGISTRY and registry.REGISTRY[n].installed
                and registry.REGISTRY[n].run]
    return runnable[:3], cls


# ----------------------------------------------------------------------------------- survey

def survey(events: EventStore, st: Station, scan_result: dict, *, budget_s: float, decode_top: int,
           max_signals: int, job=None) -> dict:
    """Measure and classify every scanned signal (strongest first) within the budget, then try
    decoders on the most confident classifications."""
    t_end = time.time() + budget_s
    sigs = scan_result["signals"][:max_signals]
    inventory, skipped = [], []
    for i, s in enumerate(sigs):
        if time.time() > t_end - 2:
            skipped.append(s["signal"])
            continue
        if job is not None:
            job.report(0.3 + 0.5 * i / max(1, len(sigs)), f"analysing {fmt_freq(s['freq_hz'])} ({i + 1}/{len(sigs)})")
        t = resolve(events, _Stations1(st), s["signal"], st.handle, None)
        tags = s.get("tags", [])
        row = {"signal": s["signal"], "freq_hz": s["freq_hz"], "bw_hz": s["bw99_hz"], "snr_db": s["snr_mean_db"],
               "tags": tags}
        if "possible_spur" in tags:
            row.update(**{"class": "interference", "note": "on a 28.8 MHz harmonic: likely receiver spur"})
            inventory.append(row)
            continue
        try:
            # ≥ 4 s: speech pauses make shorter windows unreliable for the voice detector
            feats = measure(events, t, capture_s=4.0 if s.get("duty", 1) >= 0.6 else 8.0, job=None)
            cls = classify_target(events, t, feats)
        except LPError as e:
            row["error"] = e.to_dict()
            inventory.append(row)
            continue
        top = cls["candidates"][:3]
        row.update(**{"class": cls["class"], "identified": None if cls["unidentified"] else cls["best"],
                      "candidates": [{"name": c["name"], "score": c["score"]} for c in top],
                      "features": feats.get("summary"), "classification": cls["event"]})
        row["_score"] = top[0]["score"] if top else 0.0
        row["_target"] = t
        row["_cls"] = cls
        inventory.append(row)
    # decode the most confident first
    # decode identified signals, plus unidentified ones sitting on a dial/channel with a decoder (FT8, APRS)
    ranked = sorted([r for r in inventory if r.get("_cls") and (not r["_cls"]["unidentified"] or
                     bandplan.decoder_hints(r["freq_hz"], r["bw_hz"], specific_only=True))],
                    key=lambda r: (r["_cls"]["unidentified"], -r["_score"]))
    # decode the most confident decode_top signals; signals that fit one capture are decoded together
    items, by_handle = [], {}
    for r in ranked:
        if len(items) >= decode_top:
            break
        tgt = resolve(events, _Stations1(st), r["signal"], st.handle, None)  # re-read: carries its classification
        decs = auto_decoders(events, tgt)[0]
        if not decs:
            r["decode"] = "no installed decoder for this mode"
            continue
        items.append(make_item(tgt, decs[0], [d.name for d in decs[1:]]))
        by_handle[r["signal"]] = r
    groups, _notes = plan_groups(st, items)
    captures = 0
    for g in groups:
        if time.time() > t_end - 2:
            for it in g:
                by_handle[it.target.handle]["decode"] = "time budget exhausted"
            continue
        if job is not None:
            job.report(0.85, f"decoding {len(g)} signal(s) from one capture")
        captures += 1
        for res in run_group(events, st, g):
            r = by_handle[res["target"]]
            r["confirmed"] = res["confirmed"]
            if res["confirmed"]:
                mode = mode_for_decoder(res["confirmed"], r["_target"])
                if mode:
                    r.update(identified=mode[0], **{"class": mode[1]}, identified_by="decode")
            good = [a for a in res["attempts"] if a.get("text")]
            if good:
                r["decode_excerpt"] = good[0]["text"][:200]
            r["decode_events"] = [a["event"] for a in res["attempts"] if a.get("event")]
    for r in inventory:
        for k in ("_score", "_target", "_cls"):
            r.pop(k, None)
    counts: dict[str, int] = {}
    for r in inventory:
        counts[r.get("class", "?")] = counts.get(r.get("class", "?"), 0) + 1
    return {"scan": scan_result["scan"], "signals_found": scan_result["signal_count"], "analysed": len(inventory),
            "decode_captures": captures, "decoded": len(items),
            "by_class": counts, "confirmed": [r["signal"] for r in inventory if r.get("confirmed")],
            "inventory": inventory, **({"not_analysed": skipped} if skipped else {}),
            **({"truncated": f"{scan_result['signal_count'] - len(sigs)} weaker signals beyond max_signals"}
               if scan_result["signal_count"] > len(sigs) else {})}


class _Stations1:
    """Adapter so resolve() can be used with a single known station."""

    def __init__(self, st: Station):
        self.st = st

    def get(self, handle: str) -> Station:
        return self.st
