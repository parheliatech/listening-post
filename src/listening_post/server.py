"""Listening Post MCP server: thin tool layer over StationManager, the scanner, decoders and the event table."""
from __future__ import annotations

import functools
import json
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from listening_post import bandplan, calibrate, capture, correlate, dsp, geo, hunt, tdoa
from listening_post.directory import Directory
from listening_post.lookups import Lookups
from listening_post import satellites as sats_mod
from listening_post.spots import Spots, consensus as dx_consensus_fn
from listening_post.config import Config
from listening_post.decoders import registry
from listening_post.errors import (BadParam, CapabilityMissing, DecoderMissing, EtiquetteLimit, LPError,
                                   UpstreamUnavailable)
from listening_post.events import EventStore
from listening_post.freq import fmt_freq, parse_freq
from listening_post.jobs import Job, JobManager
from listening_post.scan import ScanParams, scan_iq, scan_wideband
from listening_post.stations import Station, StationManager

INSTRUCTIONS = """\
Listening Post operates radio receivers (a simulator, I/Q files, a local RTL-SDR via rtl_tcp, public KiwiSDRs).
Typical loop: station_open → scan_band (finds signals, each gets a sig-N handle) → classify_signal(sig-N)
(measures and ranks modes with evidence) → decode(target=sig-N) → log_search. survey does all of it for a range. Long operations return a job handle when they outlast wait_s; poll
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
    directory: Directory
    lookups: Lookups
    spots: Spots
    tdoa_guard: tdoa.Guard = field(default_factory=tdoa.Guard)
    tle_text: str | None = None  # tests: TLEs instead of Celestrak
    _sats: Any = None

    def sats(self) -> "sats_mod.Satellites":
        if self._sats is None:
            self._sats = sats_mod.Satellites(self.cfg.data_dir, self.cfg.client_name, tle_text=self.tle_text)
        return self._sats

    @classmethod
    def create(cls, cfg: Config | None = None, db_path: str | None = None, *, fetch=None,
               cty_text: str | None = None) -> "App":
        """fetch/cty_text replace network access (tests)."""
        cfg = cfg or Config()
        cfg.ensure_dirs()
        events = EventStore(db_path or cfg.db_path)
        return cls(cfg, events, JobManager(), StationManager(cfg, events),
                   Directory(cfg.data_dir / "directory.sqlite", cfg.client_name, fetch=fetch),
                   Lookups(cfg.data_dir, cfg.client_name, fetch=fetch, cty_text=cty_text,
                           qrz_user=cfg.qrz_user, qrz_key=cfg.qrz_key),
                   Spots(cfg.client_name, fetch=fetch))

    def qth(self) -> tuple[float, float] | None:
        return geo.parse_position(self.cfg.qth) if self.cfg.qth else None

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
        """Open a station. kind: sim | file | rtl_tcp | kiwisdr | openwebrx | spyserver | websdr.
        params — sim: {sample_rate, seed, noise_db, center_hz}; file: {path, center_hz, sample_rate} (I/Q
        files with a .json sidecar need only path); rtl_tcp: {managed=true, device_index, sample_rate, gain_db,
        host, port, ppm, hf} (managed=false + host/port for a remote rtl_tcp server; ppm defaults to the dongle's
        LP_RTL_PPM_BY_DONGLE entry, else LP_RTL_PPM; an RTL-SDR Blog V4 (R828D) also covers HF from 0.5 MHz,
        hf=false turns that off for other R828D dongles); kiwisdr: {url | host+port, password}; openwebrx: {url} (audio + profile FFT only);
        spyserver: {host, port=5555, min_rate} (I/Q window inside the server's tuned band); websdr: {url}
        (8 kHz audio only). task:
        free-text tag stored with every event."""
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

    @mcp.tool()
    @safe
    def station_calibrate(station: str, refs: list[str | float] | None = None, apply: bool = True,
                          persist: bool = False, wait_s: float | None = None) -> dict[str, Any]:
        """Measure a local RTL-SDR's crystal error in ppm against known carriers and correct it.
        refs=None uses North American ATSC TV pilots (falls back to NOAA Weather Radio); otherwise give
        carrier frequencies you know. apply sets the whole-ppm correction on this station and re-checks
        the strongest references; persist saves it for this dongle only (LP_RTL_PPM_BY_DONGLE in the config
        file, keyed "local:<device_index>" or "<host>:<port>") so its new stations start corrected.
        Let the dongle warm up ~10 min first for a stable figure. Returns a job."""
        st = S.get(station)
        rf = [parse_freq(r) for r in refs] if refs else None

        def work(job: Job) -> dict:
            src = st.source
            with st.lock:
                before = src.center_hz
                res = calibrate.measure(src, rf, job=job)
                if apply:
                    src.set_ppm(res["recommended_ppm"])
                    best = sorted((r for r in res["references"] if r["used"] and r["snr_db"]),
                                  key=lambda r: -r["snr_db"])[:3]
                    chk = calibrate.measure(src, [r["ref_hz"] for r in best]) if len(best) >= 2 else None
                    res["applied"] = res["recommended_ppm"]
                    if chk:
                        res["check_after_apply_hz"] = [{"ref_hz": r["ref_hz"], "offset_hz": r["offset_hz"]}
                                                       for r in chk["references"]]
                if before:
                    src.tune(before)
                st.touch()
            dongle = getattr(src, "dongle_key", None)
            res["dongle"], res["tuner"] = dongle, getattr(src, "tuner", None)
            prev = calibrate.history(app.cfg.data_dir, 1, dongle=dongle)
            if prev:
                res["drift_since_last_ppm"] = round(res["ppm"] - prev[-1]["ppm"], 3)
                res["last_calibrated_at"] = prev[-1]["measured_at"]
            calibrate.log_history(app.cfg.data_dir, res)
            if persist:
                from listening_post.config import CONFIG_FILE
                if dongle:
                    calibrate.persist_ppm(CONFIG_FILE, res["recommended_ppm"], dongle=dongle)
                    app.cfg.rtl_ppm_by_dongle[dongle] = res["recommended_ppm"]
                else:
                    calibrate.persist_ppm(CONFIG_FILE, res["recommended_ppm"])
                    app.cfg.rtl_ppm = res["recommended_ppm"]
                res["persisted_to"] = str(CONFIG_FILE)
            res["event"] = app.events.add("calibration", station=st.handle, confirmed=res["n_used"] >= 3,
                                          summary=f"crystal error {res['ppm']:+.2f} ppm from {res['n_used']} refs; "
                                                  f"set ppm {res['recommended_ppm']}",
                                          payload={k: v for k, v in res.items() if k != "references"})
            return res

        return app.run_job("calibrate", {"station": station}, work, wait_s)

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
            return _record_scan(app, st, p, _scan(st, p, job))

        return app.run_job("scan_band", {"station": station, "start": p.start_hz, "stop": p.stop_hz}, work, wait_s)

    @mcp.tool()
    @safe
    def listen(station: str, freq: str | float | None = None, mode: str | None = None, duration_s: float = 10.0,
               bandwidth: str | float | None = None, transcribe: str = "auto", language: str | None = None,
               translate: bool = False, wait_s: float | None = None) -> dict[str, Any]:
        """Record demodulated audio to a WAV in the data directory and report level statistics. Defaults to
        the station's tuned frequency and mode. transcribe: auto (when the audio is speech-like and speech-to-text
        is installed) | yes | no. Transcripts come from Whisper with voice-activity filtering and a hallucination
        filter; treat them as machine transcription of radio audio, not verbatim. translate=true also gives an
        English translation of the speech (Whisper, local)."""
        if transcribe not in ("auto", "yes", "no"):
            raise BadParam("transcribe must be auto, yes or no")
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
            extra: dict = {}
            if transcribe != "no":
                from listening_post import stt
                from listening_post.analyze import voice_features
                vs = voice_features(audio).get("voice_score")
                extra["voice_score"] = vs
                if transcribe == "yes" or (vs is not None and vs >= 0.65):
                    if stt.available():
                        job.report(0.9, "transcribing")
                        tr = stt.transcribe(audio, dsp.AUDIO_RATE, language=language)
                        extra["transcript"] = tr
                        if translate and tr.get("text"):
                            if tr.get("language") == "en":
                                extra["translation"] = {"text": tr["text"], "note": "already English"}
                            else:
                                job.report(0.95, "translating")
                                tx = stt.transcribe(audio, dsp.AUDIO_RATE, language=tr.get("language"), task="translate")
                                extra["translation"] = {"text": tx["text"], "from": tr.get("language"),
                                                        "backend": "whisper (local)"}
                    elif transcribe == "yes":
                        raise DecoderMissing("speech-to-text is not installed",
                                             hint="pip install 'listening-post-mcp[stt]'")
                    else:
                        extra["transcript_note"] = "speech-like audio; install the stt extra for a transcript"
            summary = f"{fmt_freq(f)} {m.upper()} {duration_s:.0f}s"
            if extra.get("transcript", {}).get("text"):
                summary += f": {extra['transcript']['text'][:100]}"
            ev = app.events.add("recording", station=st.handle, task=st.task, f_center=f, bandwidth=bw,
                                t_end=time.time(), summary=summary,
                                payload={"path": str(path), "mode": m, "duration_s": duration_s, **stats, **extra,
                                         **({"clip_ratio": ch.clip_ratio} if ch else {})})
            return {"event": ev, "path": str(path), "freq_hz": f, "mode": m, "duration_s": duration_s, **stats, **extra,
                    **({"clip_ratio": _r(ch.clip_ratio), "overload": ch.clip_ratio > 0.002} if ch else {})}

        return app.run_job("listen", {"station": station, "freq": f}, work, wait_s)

    @mcp.tool()
    @safe
    def analyze_signal(target: str | None = None, station: str | None = None, freq: str | float | None = None,
                       bandwidth: str | float | None = None, capture_s: float | None = None,
                       wait_s: float | None = None) -> dict[str, Any]:
        """Measure a signal from I/Q: occupied bandwidth, carrier, sideband balance, envelope (constant / varying /
        on-off, SNR-corrected), burst timing, FSK tones and shift, symbol rate, PSK order, OFDM, chirp, and whether
        the demodulated audio is speech (and under which demodulation). target=sig-N, or station + freq. Logged as
        an analysis event. Features only; classify_signal turns them into candidates."""
        t = hunt.resolve(app.events, S, target, station, parse_freq(freq) if freq is not None else None,
                         parse_freq(bandwidth, field="bandwidth") if bandwidth is not None else None)

        def work(job: Job) -> dict:
            return hunt.measure(app.events, t, capture_s, job)

        return app.run_job("analyze_signal", {"station": t.station.handle, "freq": t.freq_hz}, work, wait_s)

    @mcp.tool()
    @safe
    def classify_signal(target: str | None = None, station: str | None = None, freq: str | float | None = None,
                        bandwidth: str | float | None = None, analysis: str | None = None,
                        capture_s: float | None = None, wait_s: float | None = None) -> dict[str, Any]:
        """Rank modes for a signal against the signature database: top 3 with score, matched and mismatched
        evidence, decoders. Class is one of analog_voice, digital_voice, data, cw, carrier, interference, unknown;
        `unidentified: true` when no signature is confident (the feature record is kept). Reuses an analysis
        event (analysis=ev-N) or measures first. Confirmed decodes nearby raise matching modes slightly."""
        t = hunt.resolve(app.events, S, target, station, parse_freq(freq) if freq is not None else None,
                         parse_freq(bandwidth, field="bandwidth") if bandwidth is not None else None)

        def work(job: Job) -> dict:
            feats = app.events.get(analysis)["payload"] if analysis else hunt.measure(app.events, t, capture_s, job)
            if analysis:
                feats["event"] = analysis
            res = hunt.classify_target(app.events, t, feats)
            res["features"] = feats.get("summary")
            if feats.get("notes"):
                res["notes"] = feats["notes"]
            return res

        return app.run_job("classify_signal", {"station": t.station.handle, "freq": t.freq_hz}, work, wait_s)

    @mcp.tool(annotations=RO)
    @safe
    def suggest_decoders(target: str | None = None, station: str | None = None,
                         freq: str | float | None = None) -> dict[str, Any]:
        """Decoders for a signal, ranked from its latest classification (if any) and the band plan, with install
        state and hints. Does not capture."""
        t = hunt.resolve(app.events, S, target, station, parse_freq(freq) if freq is not None else None)
        cls = None
        if t.sig and t.sig["payload"].get("classification"):
            cls = app.events.get(t.sig["payload"]["classification"])["payload"]
        out = {"target": t.handle, "freq_hz": int(t.freq_hz), "suggestions": hunt.suggest(t, cls)}
        if cls is None:
            out["note"] = "no classification yet: suggestions come from the band plan only (run classify_signal)"
        return out

    @mcp.tool()
    @safe
    def decode(target: str | None = None, station: str | None = None, freq: str | float | None = None,
               decoder: str = "auto", duration_s: float | None = None, dial: str | float | None = None,
               wait_s: float | None = None) -> dict[str, Any]:
        """Decode a signal. target is a sig-N handle from scan_band, or give station + freq (the signal's
        frequency; for FT8 the dial frequency, e.g. 7.074 MHz, works too). decoder: auto | ft8 | cw | rtty |
        psk31 | afsk1200 (decoder_status lists all). auto uses the signal's classification, then the band plan,
        classifying first when neither offers a decoder. FT8 captures align to the next 15 s slot. A valid result
        from a stable decoder marks the signal confirmed."""
        t = hunt.resolve(app.events, S, target, station, parse_freq(freq) if freq is not None else None)
        dial_override = parse_freq(dial, field="dial") if dial is not None else None
        fixed = None if decoder == "auto" else [registry.get(decoder)]

        def work(job: Job) -> dict:
            cls = None
            decs = fixed
            if decs is None:
                decs, cls = hunt.auto_decoders(app.events, t, job)
                if not decs:
                    raise DecoderMissing(f"no runnable decoder for the signal at {fmt_freq(t.freq_hz)}",
                                         hint="see suggest_decoders for what would decode it and how to install it",
                                         classification=(cls or {}).get("best") or (cls or {}).get("class"))
            res = hunt.run_decoders(app.events, t, decs, duration_s=duration_s, dial_override=dial_override, job=job)
            if cls is not None:
                res["classification"] = {"class": cls["class"], "best": cls.get("best"), "event": cls.get("event")}
            return res

        return app.run_job("decode", {"station": t.station.handle, "freq": t.freq_hz, "decoder": decoder}, work, wait_s)

    @mcp.tool()
    @safe
    def decode_many(station: str, targets: list[str] | None = None, freqs: list[str | float] | None = None,
                    decoder: str = "auto", duration_s: float | None = None, plan_only: bool = False,
                    wait_s: float | None = None) -> dict[str, Any]:
        """Decode several signals on one station with as few captures as possible. Each signal needs an RF
        span set by its decoder (FT8 ~3 kHz, APRS ~16 kHz); signals whose spans fit the station's usable
        bandwidth together (2.4 MS/s dongle ≈ 1.9 MHz, DC spike kept out of every channel) share one I/Q
        capture, each with its own channel. A group starts at the next slot if any member is slotted (FT8) and
        lasts as long as its longest member needs. KiwiSDR I/Q is a 12 kHz window, so only close signals group;
        OpenWebRX demodulates one channel at a time. `plan` shows the grouping; `not_decoded` says why.
        plan_only=true returns the grouping and a time estimate without capturing (decoder=auto still
        classifies unclassified signals to choose decoders)."""
        st = S.get(station)
        tl = [hunt.resolve(app.events, S, h, station, None) for h in (targets or [])]
        tl += [hunt.resolve(app.events, S, None, station, parse_freq(f)) for f in (freqs or [])]
        if not tl:
            raise BadParam("give targets (sig-N) and/or freqs")
        if decoder != "auto":
            registry.get(decoder)

        def work(job: Job) -> dict:
            return hunt.decode_many(app.events, st, tl, decoder=decoder, duration_s=duration_s, job=job,
                                    plan_only=plan_only)

        return app.run_job("decode_many", {"station": station, "n": len(tl)}, work, wait_s)

    @mcp.tool()
    @safe
    def survey(station: str, start: str | float, stop: str | float, budget_s: float = 120, decode_top: int = 3,
               max_signals: int = 20, dwell_s: float = 0.5, snr_min_db: float = 6.0,
               wait_s: float | None = None) -> dict[str, Any]:
        """Scan a range, then measure and classify every signal (strongest first) and try decoders on the most
        confident ones, all within budget_s. Returns an inventory: class, top candidates, confirmation and decode
        excerpts per signal. Always returns a job when the budget exceeds wait_s; poll job_status."""
        st = S.get(station)
        p = ScanParams(parse_freq(start, field="start"), parse_freq(stop, field="stop"), dwell_s=float(dwell_s),
                       snr_min_db=float(snr_min_db))
        if not 10 <= budget_s <= 1800:
            raise BadParam("budget_s must be within 10–1800 s")
        if st.public and budget_s > app.cfg.public_session_cap_s / 3:
            raise EtiquetteLimit("survey budget too long for a shared public receiver",
                                 hint=f"keep it under {app.cfg.public_session_cap_s / 3:.0f} s on public receivers")

        def work(job: Job) -> dict:
            job.report(0.02, "scanning")
            res = _scan(st, p, job)
            scan_res = _record_scan(app, st, p, res)
            job.report(0.3, f"{scan_res['signal_count']} signal(s); classifying")
            return hunt.survey(app.events, st, scan_res, budget_s=budget_s - res.elapsed_s,
                               decode_top=int(decode_top), max_signals=int(max_signals), job=job)

        return app.run_job("survey", {"station": station, "start": p.start_hz, "stop": p.stop_hz}, work, wait_s)

    # ---------------------------------------------------------------- multi-station
    @mcp.tool(annotations=RO)
    @safe
    def correlate_signals(stations: list[str], window_s: float = 900, freq_tol_hz: float = 2_000) -> dict[str, Any]:
        """Link what several stations heard. Decoded content first: the same FT8 message in the same 15 s slot
        (or the same decoded text line) on two stations is one transmission, with per-station SNR. Then
        detections at the same frequency (within freq_tol_hz) at overlapping times. Reads the event log only:
        decode/scan on each station first. Logged as a correlation event."""
        if len(stations) < 2:
            raise BadParam("give at least two stations")
        res = correlate.correlate(app.events, stations, window_s, freq_tol_hz)
        res["event"] = app.events.add("correlation", summary=res["summary"],
                                      payload={k: v for k, v in res.items() if k != "event"})
        return res

    @mcp.tool()
    @safe
    def compare_stations(stations: list[str], start: str | float, stop: str | float, dwell_s: float = 0.5,
                         snr_min_db: float = 6.0, wait_s: float | None = None) -> dict[str, Any]:
        """Scan the same range on several stations at once and line up the detections: who hears what, SNR per
        station (relative to its own floor), signals unique to one station, and per-station coverage."""
        if len(stations) < 2:
            raise BadParam("give at least two stations")
        sts = [S.get(h) for h in stations]
        p = ScanParams(parse_freq(start, field="start"), parse_freq(stop, field="stop"), dwell_s=float(dwell_s),
                       snr_min_db=float(snr_min_db))

        def work(job: Job) -> dict:
            import threading
            results: dict[str, Any] = {}

            def one(st):
                try:
                    results[st.handle] = _record_scan(app, st, p, _scan(st, p, None))
                except Exception as e:  # one station failing should not hide the others
                    results[st.handle] = e
            threads = [threading.Thread(target=one, args=(st,), daemon=True) for st in sts]
            for t in threads:
                t.start()
            for t in threads:
                while t.is_alive():
                    t.join(0.5)
                    job.check()
            errors = {h: (r.to_dict() if isinstance(r, LPError) else {"error": "internal", "message": str(r)})
                      for h, r in results.items() if isinstance(r, Exception)}
            ok_scans = {h: r for h, r in results.items() if not isinstance(r, Exception)}
            if len(ok_scans) < 2:
                raise LPError(f"fewer than two stations completed the scan: {errors}")
            out = correlate.compare(ok_scans)
            out["scans"] = {h: r["scan"] for h, r in ok_scans.items()}
            if errors:
                out["errors"] = errors
            return out

        return app.run_job("compare_stations", {"stations": stations, "start": p.start_hz, "stop": p.stop_hz},
                           work, wait_s)

    # ---------------------------------------------------------------- TDoA
    def _tdoa_outputs(res: dict, cap_path, freq: float, truth=None) -> dict:
        stem = str(cap_path).removesuffix(".npz")
        tdoa.heatmap_png(res, stem + ".png", truth=truth)
        gj = tdoa.geojson(res)
        with open(stem + ".geojson", "w") as fh:
            json.dump(gj, fh)
        out = {k: v for k, v in res.items() if not k.startswith("_")}
        out.update(capture_path=str(cap_path), png_path=stem + ".png", geojson_path=stem + ".geojson")
        if truth:
            out["truth"] = {"lat": truth[0], "lon": truth[1],
                            "inside_50%": tdoa.contains(res, *truth, 0.5), "inside_90%": tdoa.contains(res, *truth, 0.9),
                            "error_km": round(geo.distance_km(truth, (res["best"]["lat"], res["best"]["lon"])))}
        out["event"] = app.events.add("tdoa", f_center=freq, summary=(
            f"TDoA {fmt_freq(freq)}: best {res['best']['lat']:.2f}, {res['best']['lon']:.2f}; "
            f"50% region {res['region_area_km2']['50%']} km²"), payload=out)
        return out

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
    @safe
    def tdoa_plan(freq: str | float, near: str | None = None, receivers: int = 5,
                  radius_km: float = 3000) -> dict[str, Any]:
        """Choose 3–6 GPS-locked, TDoA-enabled public KiwiSDRs with a free slot that cover freq, spread out
        around `near` ('lat,lon' or locator; default LP_QTH) for good geometry. Does not connect to them."""
        f = parse_freq(freq)
        pos = geo.parse_position(near) if near else app.qth()
        app.directory.refresh()
        return tdoa.plan(app.directory, f, near=pos, n=receivers, radius_km=radius_km)

    @mcp.tool(annotations=ToolAnnotations(openWorldHint=True))
    @safe
    def tdoa_locate(freq: str | float, near: str | None = None, plan: dict[str, Any] | None = None,
                    seconds: float = 15, truth: str | None = None, wait_s: float | None = None) -> dict[str, Any]:
        """Locate a transmitter by GPS-timed time difference of arrival. Opens the plan's KiwiSDRs together
        (planning first if no plan is given), records `seconds` (≤ 30) of I/Q with GPS stamps, closes them,
        rejects receivers with stale GPS, cross-correlates every pair and maps the likelihood (F-layer hop model
        on HF). Returns the most likely point, 50 %/90 % region sizes, per-pair TDOAs, and paths to the capture,
        a PNG heat map and GeoJSON. Only on explicit request: each run holds a slot on several volunteer
        receivers, so there is a 10-minute cooldown. truth: known site ('lat,lon'/locator) to score the result.
        The signal needs modulation every receiver hears (AM, keying, data); a bare carrier cannot be timed."""
        f = parse_freq(freq)
        if plan is None:
            pos = geo.parse_position(near) if near else app.qth()
            app.directory.refresh()
            plan = tdoa.plan(app.directory, f, near=pos)
        plan = {**plan, "freq_hz": int(plan.get("freq_hz") or f)}
        app.tdoa_guard.check(len(plan["receivers"]), seconds)
        tpos = geo.parse_position(truth) if truth else None

        def work(job: Job) -> dict:
            job.report(0.05, f"connecting to {len(plan['receivers'])} receivers")
            caps = tdoa.capture(plan, seconds, client=app.cfg.client_name)
            rejected = [{"url": c.url, "reason": c.error} for c in caps if c.error]
            good = [c for c in caps if c.error is None]
            (app.cfg.data_dir / "tdoa").mkdir(exist_ok=True)
            path = app.cfg.data_dir / "tdoa" / f"tdoa_{int(f)}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.npz"
            tdoa.save(caps, str(path), {"freq_hz": int(f), "plan": plan, "seconds": seconds})
            if len(good) < 3:
                raise UpstreamUnavailable(f"only {len(good)} receivers delivered good GPS-timed I/Q",
                                          details={"rejected": rejected, "capture_path": str(path)})
            job.report(0.8, "solving")
            res = tdoa.solve(good, f)
            out = _tdoa_outputs(res, path, f, tpos)
            if rejected:
                out["rejected"] = rejected
            return out

        return app.run_job("tdoa_locate", {"freq": f, "n": len(plan["receivers"])}, work, wait_s)

    @mcp.tool(annotations=RO)
    @safe
    def tdoa_solve(capture_path: str, bbox: list[float] | None = None, step_deg: float | None = None,
                   model_sigma_us: float | None = None, truth: str | None = None) -> dict[str, Any]:
        """Re-solve a saved TDoA capture (no receivers contacted): change the grid (bbox [lat0, lat1, lon0,
        lon1], step_deg) or the propagation-model uncertainty, or score against a known site."""
        caps, meta = tdoa.load(capture_path)
        res = tdoa.solve(caps, meta["freq_hz"], bbox=tuple(bbox) if bbox else None, step_deg=step_deg,
                         model_sigma_s=model_sigma_us * 1e-6 if model_sigma_us is not None else None)
        return _tdoa_outputs(res, capture_path, meta["freq_hz"], geo.parse_position(truth) if truth else None)

    # ---------------------------------------------------------------- satellites
    def _need_qth(near):
        pos = geo.parse_position(near) if near else app.qth()
        if pos is None:
            raise BadParam("satellite passes need a position", hint="pass near='lat,lon' or set LP_QTH")
        return pos

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
    @safe
    def sat_passes(satellite: str = "iss-aprs", hours: float = 24, min_elev_deg: float = 10,
                   near: str | None = None) -> dict[str, Any]:
        """Upcoming passes (AOS, max elevation, LOS) of a satellite over LP_QTH (or near). satellite: a known
        downlink key (iss-aprs, iss-aprs-uhf, iss-voice, so-50, noaa-15, noaa-18, noaa-19, meteor-m2-3) or a Celestrak name.
        TLEs from Celestrak, refreshed at most daily."""
        pos = _need_qth(near)
        try:
            dl = app.sats().downlink(satellite)
            name = dl["match"]
        except BadParam:
            dl, name = None, satellite
        ps = app.sats().passes(name, pos, hours=min(hours, 72), min_elev_deg=min_elev_deg)
        return {"satellite": name, "downlink": dl, "passes": ps, "count": len(ps),
                "known_downlinks": [d["key"] for d in sats_mod.KNOWN]}

    @mcp.tool()
    @safe
    def sat_capture(station: str, satellite: str = "iss-aprs", aos: float | None = None, los: float | None = None,
                    chunk_s: float = 10, near: str | None = None, wait_s: float | None = None) -> dict[str, Any]:
        """Record a satellite pass with Doppler correction: waits for AOS (next pass ≥ 10° if aos/los are not
        given; at most 3 h ahead), records in chunk_s pieces each retuned to f·(1 − ṙ/c), decodes each chunk
        when the downlink has a decoder (ISS APRS → afsk1200), and keeps the whole pass as a WAV. Returns a job."""
        st = S.get(station)
        pos = _need_qth(near)
        dl = app.sats().downlink(satellite)
        if aos is None or los is None:
            ps = app.sats().passes(dl["match"], pos, hours=12)
            if not ps:
                raise BadParam("no pass above 10° in the next 12 h")
            aos, los = ps[0]["aos"], ps[0]["los"]

        def work(job: Job) -> dict:
            return sats_mod.track(app.events, st, app.sats(), dl, pos, aos, los, chunk_s=chunk_s,
                                  audio_dir=app.cfg.data_dir / "audio", job=job)

        return app.run_job("sat_capture", {"station": station, "satellite": dl["key"], "aos": aos}, work, wait_s)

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

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
    @safe
    def find_receivers(freq: str | float | None = None, near: str | None = None, kind: str | None = "kiwisdr",
                       gps: bool = False, tdoa: bool = False, free: bool = False, text: str | None = None,
                       limit: int = 10, ping: int = 0, refresh: bool = False) -> dict[str, Any]:
        """Public receivers from the KiwiSDR list and receiverbook.de, nearest first. near: 'lat,lon' or a
        locator (defaults to LP_QTH). kind: kiwisdr | openwebrx | websdr | None for all. gps: GPS-locked with
        fixes; tdoa: TDoA-enabled; free: a free slot now. Receivers whose operator disallows API clients are left
        out. ping=N checks the first N with a rate-limited status request. The list is cached for an hour."""
        info = app.directory.refresh(force=refresh)
        pos = geo.parse_position(near) if near else app.qth()
        rows = app.directory.find(near=pos, freq_hz=parse_freq(freq) if freq is not None else None, kind=kind,
                                  gps=gps, tdoa=tdoa, free=free, text=text, limit=limit)
        for r in rows[: max(0, min(ping, 10))]:
            r["ping"] = app.directory.ping(r["url"])
        out = {"receivers": rows, "count": len(rows), "directory": info}
        if pos is None:
            out["note"] = "no position given and LP_QTH unset: not sorted by distance"
        return out

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
    @safe
    def lookup_callsign(call: str, online: bool = True) -> dict[str, Any]:
        """DXCC entity, zones and continent from the offline prefix table (AD1C cty.dat), plus the licence
        record from QRZ (when QRZ_USER/QRZ_KEY are set), else HamDB or Callook (US), when online. States which source answered. With LP_QTH set, adds
        short/long-path bearing and distance to the station's grid (or the entity centre)."""
        res = app.lookups.lookup(call, online=online)
        here = app.qth()
        lic = res.get("licence") or {}
        there = ((lic["lat"], lic["lon"]) if lic.get("lat") is not None else
                 (res["dxcc"]["lat"], res["dxcc"]["lon"]) if res.get("dxcc") else None)
        if here and there:
            res["path"] = {**geo.path(here, there), "to": "licence location" if lic.get("lat") is not None else "entity centre"}
        return res

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
    @safe
    def dx_spots(band: str | None = None, call: str | None = None, mode: str | None = None, limit: int = 30) -> dict[str, Any]:
        """Recent DX cluster spots (DX Summit, read-only, cached 60 s). band: 160m…2m; call: spotted callsign;
        mode: text match on the spot comment (FT8, CW…)."""
        return app.spots.dx_spots(band=band, call=call, mode=mode, limit=limit)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
    @safe
    def psk_reports(callsign: str, role: str = "sender", minutes: int = 15, mode: str | None = None,
                    limit: int = 100) -> dict[str, Any]:
        """PSKReporter reception reports: who heard `callsign` (role=sender), what it heard (receiver), or
        either, over the last `minutes`. Cached 5 minutes per query, as PSKReporter asks."""
        return app.spots.psk_reports(callsign, role=role, minutes=minutes, mode=mode, limit=limit)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
    @safe
    def dx_consensus(callsign: str, minutes: int = 30, band: str | None = None) -> dict[str, Any]:
        """Is a station really on the air? Our own confirmed decodes mentioning it, DX cluster spots and
        PSKReporter reports, side by side, with how many of the three agree."""
        return dx_consensus_fn(app.events, app.spots, callsign, minutes, band)

    def _poster():
        from listening_post.spotpost import SpotPoster
        if getattr(app, "_poster", None) is None:
            app._poster = SpotPoster(app.events, app.spots, app.cfg.dx_callsign)
        return app._poster

    @mcp.tool()
    @safe
    def dx_spot_draft(call: str, freq: str | float, comment: str = "", evidence: str | None = None) -> dict[str, Any]:
        """Prepare a DX cluster spot. Off unless DX_CALLSIGN is set. Needs a confirmed decode of `call` within
        3 kHz in the last 30 min (found automatically, or give evidence=ev-N). Sends nothing: it returns a draft
        handle to show the user before posting."""
        return _poster().draft(call, parse_freq(freq), comment, evidence)

    @mcp.tool(annotations=ToolAnnotations(openWorldHint=True, destructiveHint=False))
    @safe
    def dx_spot_post(draft: str, confirm: bool = False) -> dict[str, Any]:
        """Publish a drafted spot to the DX cluster network as DX_CALLSIGN — only with confirm=true and only after
        the user has seen the draft. One per 5 minutes, 10 per day. Reads the spot back from DX Summit and says
        whether it appeared."""
        return _poster().post(draft, confirm)

    @mcp.tool(annotations=RO)
    @safe
    def translate_text(text: str, source: str, target: str = "en") -> dict[str, Any]:
        """Translate decoded text (NAVTEX, transcripts, keyboard-mode traffic) with a local backend (Argos
        Translate, when installed). No cloud backend is enabled: radio content does not leave the machine.
        For speech, use listen(translate=true)."""
        from listening_post import translate as tr_mod
        res = tr_mod.translate_text(text, source, target)
        res["event"] = app.events.add("translation", summary=res["text"][:120], payload=res)
        return res

    @mcp.tool(annotations=RO)
    @safe
    def great_circle(to: str, frm: str | None = None) -> dict[str, Any]:
        """Short- and long-path bearing and distance between two positions ('lat,lon' or Maidenhead locator,
        e.g. an FT8 grid). frm defaults to LP_QTH."""
        a = geo.parse_position(frm) if frm else app.qth()
        if a is None:
            raise BadParam("no origin: pass frm or set LP_QTH")
        b = geo.parse_position(to)
        return {"from": {"lat": round(a[0], 4), "lon": round(a[1], 4), "grid": geo.latlon_to_locator(*a)},
                "to": {"lat": round(b[0], 4), "lon": round(b[1], 4), "grid": geo.latlon_to_locator(*b)}, **geo.path(a, b)}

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
        """Every decoder with modes, stability, measured quality, install state and hints; plus the speech-to-text
        and translation backends."""
        from listening_post import stt, translate as tr_mod
        return {"decoders": registry.status(), "speech_to_text": "installed" if stt.available() else "not installed",
                "translation": tr_mod.backends()}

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


def _scan(st: Station, p: ScanParams, job):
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
    return res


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
