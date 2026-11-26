"""Listening Post MCP server: thin tool layer over StationManager, the scanner, decoders and the event table."""
from __future__ import annotations

import functools
import json
import time
import traceback
from dataclasses import dataclass
from typing import Any

import numpy as np
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from listening_post import bandplan, capture, dsp
from listening_post.config import Config
from listening_post.decoders import registry
from listening_post.errors import BadParam, CapabilityMissing, LPError
from listening_post.events import EventStore
from listening_post.freq import fmt_freq, parse_freq
from listening_post.jobs import Job, JobManager
from listening_post.scan import ScanParams, scan_iq, scan_wideband
from listening_post.stations import Station, StationManager

INSTRUCTIONS = """\
Listening Post operates radio receivers (a simulator, I/Q files, a local RTL-SDR via rtl_tcp, public KiwiSDRs).
Typical loop: station_open → scan_band (finds signals, each gets a sig-N handle) → identify_frequency /
decode(target=sig-N) → log_search. Long operations return a job handle when they outlast wait_s; poll
job_status. Frequencies accept Hz or units ('7.074 MHz', '433.92M'). Decodes are confirmed only when a
stable decoder's structural check passes (CRC, FCS, callsign-bearing text). Public receivers are shared
volunteer resources: keep sessions short and close stations you no longer need."""

RO = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
MAX_SIGNALS_RETURNED = 60


@dataclass
class App:
    cfg: Config
    events: EventStore
    jobs: JobManager
    stations: StationManager

    @classmethod
    def create(cls, cfg: Config | None = None, db_path: str | None = None) -> "App":
        cfg = cfg or Config()
        cfg.ensure_dirs()
        events = EventStore(db_path or cfg.db_path)
        return cls(cfg, events, JobManager(), StationManager(cfg, events))

    def run_job(self, kind: str, params: dict, fn, wait_s: float | None) -> dict:
        job = self.jobs.submit(kind, params, fn)
        wait = self.cfg.max_tool_block_s if wait_s is None else min(max(0.0, wait_s), self.cfg.max_tool_block_s)
        return self.jobs.wait(job, wait)


def _err(e: Exception) -> CallToolResult:
    d = e.to_dict() if isinstance(e, LPError) else {"error": "internal", "message": f"{type(e).__name__}: {e}",
                                                     "trace": traceback.format_exc(limit=3)}
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(d))], structured_content=d, is_error=True)


def safe(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except Exception as e:  # typed errors become structured tool errors
            return _err(e)
    return wrapper


def _r(x: Any) -> Any:
    if isinstance(x, (np.floating, float)):
        return round(float(x), 3)
    if isinstance(x, np.integer):
        return int(x)
    return x


def build_server(app: App | None = None) -> tuple[MCPServer, App]:
    app = app or App.create()
    mcp = MCPServer("listening-post", instructions=INSTRUCTIONS, version="0.0.1")
    S = app.stations

    # ---------------------------------------------------------------- stations
    @mcp.tool(annotations=ToolAnnotations(openWorldHint=True))
    @safe
    def station_open(kind: str, params: dict[str, Any] | None = None, task: str | None = None) -> dict[str, Any]:
        """Open a station. kind: sim | file | rtl_tcp | kiwisdr.
        params — sim: {sample_rate, seed, noise_db, center_hz}; file: {path, center_hz, sample_rate} (I/Q
        files with a .json sidecar need only path); rtl_tcp: {managed=true, device_index, sample_rate, gain_db,
        host, port}; kiwisdr: {url | host+port, password}. task: free-text tag stored with every event."""
        st = S.open(kind, params, task)
        return S.status(st)

    @mcp.tool()
    @safe
    def station_close(station: str) -> dict[str, Any]:
        """Close a station and release its receiver."""
        return S.close(station)

    @mcp.tool(annotations=RO)
    @safe
    def station_list() -> dict[str, Any]:
        """Open stations with their tuning and remaining public-session time."""
        return {"stations": S.list()}

    @mcp.tool(annotations=RO)
    @safe
    def station_status(station: str) -> dict[str, Any]:
        """Capabilities (I/Q vs audio vs wideband FFT, range, gains), source health, GPS, etiquette timers."""
        return S.status(S.get(station))

    # ---------------------------------------------------------------- control
    @mcp.tool()
    @safe
    def tune(station: str, freq: str | float, mode: str | None = None, bandwidth: str | float | None = None) -> dict[str, Any]:
        """Set the station's working frequency and mode (AM, NFM, WFM, USB, LSB, CW, IQ). For I/Q sources the
        hardware centre is placed so the frequency sits clear of the DC spike."""
        st = S.get(station)
        f = parse_freq(freq)
        m = (mode or st.mode or _default_mode(f)).lower()
        if m == "sam":
            m = "am"
        if m not in dsp.MODES:
            raise BadParam(f"unknown mode {mode!r}", hint=f"one of {', '.join(dsp.MODES)}")
        bw = parse_freq(bandwidth, field="bandwidth") if bandwidth is not None else dsp.DEFAULT_BW[m]
        src = st.source
        with st.lock:
            if src.caps.provides_iq and src.caps.retunable:
                lo, hi = capture.audio_span(m, bw)
                center = capture.choose_center(src, f + lo, f + hi)
                if center != src.center_hz:
                    src.tune(center)
            elif src.caps.retunable:
                src.tune(f)
            src.set_mode(m, -bw // 2, bw // 2)
            st.freq_hz, st.mode, st.bandwidth_hz = f, m, bw
        return {"station": st.handle, "freq_hz": f, "freq": fmt_freq(f), "mode": m, "bandwidth_hz": bw,
                "source_center_hz": src.center_hz}

    @mcp.tool()
    @safe
    def set_dsp(station: str, gain_db: float | None = None, agc: bool | None = None, nb: bool | None = None,
                dnr: bool | None = None, notch: bool | None = None, squelch_db: float | None = None) -> dict[str, Any]:
        """Receiver settings. gain_db sets manual gain (snapped to the device's steps); agc=true selects automatic
        gain. Fields the source cannot apply are listed under `unsupported`, not silently ignored."""
        st = S.get(station)
        applied, unsupported = {}, []
        with st.lock:
            if agc:
                applied["gain_db"] = st.source.set_gain(None)
                applied["agc"] = True
            elif gain_db is not None:
                applied["gain_db"] = st.source.set_gain(gain_db)
            for name, v in (("nb", nb), ("dnr", dnr), ("notch", notch), ("squelch_db", squelch_db)):
                if v is not None:
                    unsupported.append(name)
        return {"station": st.handle, "applied": applied, "unsupported": unsupported,
                **({"note": "nb/dnr/notch/squelch are not implemented for any source yet"} if unsupported else {})}

    # ---------------------------------------------------------------- hunting
    @mcp.tool()
    @safe
    def scan_band(station: str, start: str | float, stop: str | float, dwell_s: float = 0.5,
                  rbw_hz: float | None = None, snr_min_db: float = 6.0, wait_s: float | None = None) -> dict[str, Any]:
        """Scan start..stop for signals. I/Q sources hop across the range with clip-driven gain back-off; KiwiSDRs
        use their waterfall stream. Each detection is logged as a signal event (sig-N) with centre, occupied
        bandwidth, mean/peak SNR, duty cycle, bursts and tags (carrier, possible_spur, bursty, overload).
        Returns the result if it finishes within wait_s (default ~55 s), else a job handle."""
        st = S.get(station)
        p = ScanParams(parse_freq(start, field="start"), parse_freq(stop, field="stop"), dwell_s=float(dwell_s),
                       rbw_hz=rbw_hz, snr_min_db=float(snr_min_db))
        if not 0.05 <= p.dwell_s <= 10:
            raise BadParam("dwell_s must be within 0.05–10 s")

        def work(job: Job) -> dict:
            src = st.source
            with st.lock:
                prev = src.center_hz
                try:
                    if src.caps.provides_wideband_fft:
                        res = scan_wideband(src, p, job)
                    elif src.caps.provides_iq:
                        res = scan_iq(src, p, job)
                    else:
                        raise CapabilityMissing(f"{src.caps.kind} cannot scan (no I/Q or wideband spectrum)")
                finally:
                    if src.caps.retunable and src.center_hz != prev and prev:
                        src.tune(prev)
                st.touch()
            return _record_scan(app, st, p, res)

        return app.run_job("scan_band", {"station": station, "start": p.start_hz, "stop": p.stop_hz}, work, wait_s)

    @mcp.tool()
    @safe
    def listen(station: str, freq: str | float | None = None, mode: str | None = None, duration_s: float = 10.0,
               bandwidth: str | float | None = None, wait_s: float | None = None) -> dict[str, Any]:
        """Record demodulated audio to a WAV in the data directory and report level statistics. Defaults to
        the station's tuned frequency and mode."""
        st = S.get(station)
        f = parse_freq(freq) if freq is not None else st.freq_hz
        if f is None:
            raise BadParam("no frequency given and the station is not tuned", hint="pass freq or call tune first")
        m = (mode or st.mode or _default_mode(f)).lower()
        bw = parse_freq(bandwidth, field="bandwidth") if bandwidth is not None else None
        if not 0.5 <= duration_s <= 120:
            raise BadParam("duration_s must be within 0.5–120 s")

        def work(job: Job) -> dict:
            with st.lock:
                audio, ch = capture.capture_audio(st.source, f, m, duration_s, bw_hz=bw, job=job)
                st.touch()
            path = app.cfg.data_dir / "audio" / f"{st.handle}_{int(f)}_{m}_{time.strftime('%Y%m%dT%H%M%S')}.wav"
            dsp.write_wav(path, audio)
            stats = _audio_stats(audio)
            ev = app.events.add("recording", station=st.handle, task=st.task, f_center=f, bandwidth=bw,
                                t_end=time.time(), summary=f"{fmt_freq(f)} {m.upper()} {duration_s:.0f}s",
                                payload={"path": str(path), "mode": m, "duration_s": duration_s, **stats,
                                         **({"clip_ratio": ch.clip_ratio} if ch else {})})
            return {"event": ev, "path": str(path), "freq_hz": f, "mode": m, "duration_s": duration_s, **stats,
                    **({"clip_ratio": _r(ch.clip_ratio), "overload": ch.clip_ratio > 0.002} if ch else {})}

        return app.run_job("listen", {"station": station, "freq": f}, work, wait_s)

    @mcp.tool()
    @safe
    def decode(target: str | None = None, station: str | None = None, freq: str | float | None = None,
               decoder: str = "auto", duration_s: float | None = None, dial: str | float | None = None,
               wait_s: float | None = None) -> dict[str, Any]:
        """Decode a signal. target is a sig-N handle from scan_band, or give station + freq (the signal's
        frequency; for FT8 the dial frequency, e.g. 7.074 MHz, works too). decoder: auto | ft8 | cw | rtty |
        psk31 | afsk1200 (decoder_status lists all). auto tries band-plan candidates in order. FT8 captures
        align to the next 15 s slot. A valid result from a stable decoder marks the signal confirmed."""
        sig = app.events.get(target) if target else None
        if sig is not None:
            if sig["kind"] != "signal":
                raise BadParam(f"{target} is a {sig['kind']} event, not a signal")
            station = station or sig["station"]
            f = float(sig["f_center"])
            bw = sig["bandwidth"]
        else:
            if station is None or freq is None:
                raise BadParam("give target=sig-N, or station and freq")
            f, bw = float(parse_freq(freq)), None
        st = S.get(station)
        if decoder == "auto":
            names = bandplan.decoder_hints(f, bw)
            if not names:
                raise BadParam(f"no decoder candidates for {fmt_freq(f)} from the band plan",
                               hint="name a decoder explicitly; signal classification arrives in Phase 2")
            cands = [registry.get(n) for n in names[:3] if registry.REGISTRY[n].installed]
        else:
            cands = [registry.get(decoder)]
        dial_override = parse_freq(dial, field="dial") if dial is not None else None

        def work(job: Job) -> dict:
            attempts = []
            confirmed = None
            for i, d in enumerate(cands):
                dial_hz = dial_override or _dial_for(d, f)
                dur = max(d.min_duration_s, duration_s or d.default_duration_s)
                with st.lock:
                    src = st.source
                    lead = 0.0
                    if d.slot_s:
                        lead = 0.5
                        src.wait_until(capture.next_slot(src, d.slot_s, lead))
                    t0 = src.clock()
                    audio, ch = capture.capture_audio(src, dial_hz, d.demod, dur, bw_hz=d.bandwidth_hz, job=None)
                    st.touch()
                job.report((i + 0.8) / len(cands), f"decoding {d.name}")
                res = d.run(audio, {"dial_hz": dial_hz, "lead_s": lead})
                res.stability = d.stability
                ok = res.valid and d.stability == "stable"
                ev = app.events.add("decode", station=st.handle, task=st.task, t_start=t0 if src.realtime else None,
                                    f_center=f, bandwidth=bw, confirmed=ok,
                                    summary=f"{d.name}: {res.text[:120]}" if res.text else f"{d.name}: nothing",
                                    payload={**res.to_dict(), "dial_hz": dial_hz, "duration_s": dur,
                                             **({"clip_ratio": ch.clip_ratio} if ch else {})},
                                    parent=int(target.split("-")[1]) if sig else None)
                attempts.append({"event": ev, "decoder": d.name, "valid": res.valid, "confirmed": ok,
                                 "validation": res.validation, "stability": d.stability, "dial_hz": dial_hz,
                                 "messages": res.messages[:40], "text": res.text[:2000],
                                 **({"truncated": len(res.messages)} if len(res.messages) > 40 else {})})
                if ok:
                    confirmed = d.name
                    if sig is not None:
                        app.events.update(target, confirmed=True, payload_merge={"confirmed_by": d.name, "decode_event": ev})
                    break
            return {"target": target, "station": st.handle, "freq_hz": int(f), "confirmed": confirmed,
                    "attempts": attempts}

        return app.run_job("decode", {"station": st.handle, "freq": f, "decoders": [d.name for d in cands]},
                           work, wait_s)

    # ---------------------------------------------------------------- knowledge / log
    @mcp.tool(annotations=RO)
    @safe
    def identify_frequency(freq: str | float) -> dict[str, Any]:
        """Band-plan allocations, named channels (APRS, NOAA WX, AIS, NAVTEX, time signals…), FT8/FT4/PSK31
        sub-bands and decoder hints for a frequency. A prior, not evidence."""
        f = parse_freq(freq)
        out = bandplan.identify(f)
        out["decoder_hints"] = bandplan.decoder_hints(f)
        recent = app.events.query(f_min=f - 3_000, f_max=f + 3_000, confirmed=True, limit=5)
        if recent:
            out["confirmed_here"] = [{"event": e["handle"], "kind": e["kind"], "summary": e["summary"],
                                      "t": e["t_start"]} for e in recent]
        return out

    @mcp.tool(annotations=RO)
    @safe
    def log_search(kind: str | None = None, station: str | None = None, f_min: str | float | None = None,
                   f_max: str | float | None = None, since_s: float | None = None, text: str | None = None,
                   confirmed: bool | None = None, limit: int = 50, handle: str | None = None) -> dict[str, Any]:
        """Query the event log (signal, decode, recording, station_open/close). handle=sig-N/ev-N returns one
        event in full. since_s limits to the last N seconds. text matches summaries and payloads."""
        if handle:
            return app.events.get(handle)
        rows = app.events.query(kind=kind, station=station,
                                f_min=parse_freq(f_min, field="f_min") if f_min is not None else None,
                                f_max=parse_freq(f_max, field="f_max") if f_max is not None else None,
                                t_min=time.time() - since_s if since_s else None, text=text, confirmed=confirmed,
                                limit=limit)
        for r in rows:  # keep listings compact
            p = r.pop("payload")
            r["payload_keys"] = sorted(p)[:20]
        return {"events": rows, "count": len(rows)}

    @mcp.tool(annotations=RO)
    @safe
    def decoder_status() -> dict[str, Any]:
        """Every decoder with modes, stability, install state and install hints."""
        return {"decoders": registry.status()}

    # ---------------------------------------------------------------- jobs
    @mcp.tool(annotations=RO)
    @safe
    def job_status(job: str | None = None, wait_s: float = 0.0) -> dict[str, Any]:
        """State, progress and (when done) result of a job; wait_s blocks up to that long for completion.
        Without job, lists recent jobs."""
        if job is None:
            return {"jobs": app.jobs.list()}
        return app.jobs.wait(app.jobs.get(job), min(max(0.0, wait_s), app.cfg.max_tool_block_s))

    @mcp.tool()
    @safe
    def job_cancel(job: str) -> dict[str, Any]:
        """Cancel a running job (it stops at its next checkpoint)."""
        return app.jobs.cancel(job)

    return mcp, app


# ---------------------------------------------------------------- helpers

def _default_mode(f: float) -> str:
    from listening_post._vendor.omnisdr.core.bands import infer_mode_for_freq
    m = infer_mode_for_freq(int(f)).value.lower()
    return {"sam": "am", "raw": "iq"}.get(m, m)


def _dial_for(d: registry.Decoder, f: float) -> float:
    if d.name == "ft8":
        return bandplan.ft8_dial_for(f) or (f - d.dial_offset_hz)
    return f - d.dial_offset_hz


def _audio_stats(a: np.ndarray) -> dict:
    if not len(a):
        return {"rms_dbfs": None}
    rms = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
    pk = float(np.max(np.abs(a)))
    # crude activity measure: fraction of 50 ms frames within 10 dB of the loudest
    n = 600
    fr = a[: len(a) // n * n].reshape(-1, n)
    e = 10 * np.log10(np.mean(fr.astype(np.float64) ** 2, axis=1) + 1e-20) if len(fr) else np.zeros(1)
    return {"rms_db": round(20 * np.log10(rms + 1e-20), 1), "peak_db": round(20 * np.log10(pk + 1e-20), 1),
            "active_fraction": round(float(np.mean(e > e.max() - 10)), 3)}


def _record_scan(app: App, st: Station, p: ScanParams, res) -> dict:
    dets = sorted(res.detections, key=lambda d: -max(d.snr_mean_db, d.snr_peak_db - 6))
    now = time.time()
    scan_ev = app.events.add("scan", station=st.handle, task=st.task, t_start=now - res.elapsed_s, t_end=now,
                             f_center=(p.start_hz + p.stop_hz) / 2, bandwidth=p.stop_hz - p.start_hz,
                             summary=f"{fmt_freq(p.start_hz)}–{fmt_freq(p.stop_hz)}: {len(dets)} signal(s)",
                             payload={"rbw_hz": res.rbw_hz, "hops": res.hops, "floor_dbfs": res.floor_dbfs,
                                      "dwell_s": p.dwell_s, "snr_min_db": p.snr_min_db})
    parent = int(scan_ev.split("-")[1])
    out = []
    for d in dets:
        dd = d.to_dict()
        h = app.events.add("signal", station=st.handle, task=st.task, t_start=now - res.elapsed_s, t_end=now,
                           f_center=dd["freq_hz"], bandwidth=dd["bw99_hz"],
                           summary=f"{fmt_freq(dd['freq_hz'])} bw {dd['bw99_hz']} Hz snr {dd['snr_mean_db']:.0f} dB"
                                   + (f" [{', '.join(d.tags)}]" if d.tags else ""),
                           payload={**dd, "scan": scan_ev}, parent=parent)
        out.append({"signal": h, **dd, "hints": bandplan.decoder_hints(dd["freq_hz"], dd["bw99_hz"])})
    result = {"scan": scan_ev, "station": st.handle, "start_hz": p.start_hz, "stop_hz": p.stop_hz,
              "rbw_hz": _r(res.rbw_hz), "hops": len(res.hops), "elapsed_s": _r(res.elapsed_s),
              "floor_dbfs": res.floor_dbfs, "signal_count": len(out), "signals": out[:MAX_SIGNALS_RETURNED]}
    over = [h for h in res.hops if h.get("overload")]
    if over:
        result["overloaded_hops"] = [h.get("center_hz") for h in over]
    backed = [h for h in res.hops if h.get("backoffs")]
    if backed:
        result["gain_backoffs"] = [{"center_hz": h["center_hz"], "gain_db": h["gain_db"]} for h in backed]
    if len(out) > MAX_SIGNALS_RETURNED:
        result["truncated"] = f"{len(out) - MAX_SIGNALS_RETURNED} weaker signals omitted; see log_search kind=signal"
    return result


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="listening-post", description="Listening Post MCP server")
    ap.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    mcp, app = build_server()
    try:
        if a.transport == "stdio":
            mcp.run("stdio")
        else:
            mcp.run("streamable-http", host=a.host, port=a.port)
    finally:
        app.stations.close_all()


if __name__ == "__main__":
    main()
