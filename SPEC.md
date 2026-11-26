# Listening Post — Specification

Status: draft v2 (2026-11-25) · Supersedes `docs/archive/SPEC.v1.md`
Target: Model Context Protocol server, Python, stdio + streamable-HTTP transports.

**Purpose.** Let an AI agent operate a receiving station — a local RTL-SDR and public network receivers — to **scan bands, find signals, tell voice from data, work out which decoder fits, decode, and log**, with evidence for every claim. Everything else (correlation, TDoA, lookups) builds on that loop.

---

## 1. Design principles

1. **Agent-driven.** The agent forms hypotheses and tests them. Tools return compact JSON (`structuredContent`); PNG images (waterfall, spectrum, spectrogram, maps) only when requested with `image=true`.
2. **Evidence, not guesses.** Classifications are ranked candidates with the features that support them. A classification becomes *confirmed* only when a decoder produces structurally valid output (CRC, frame check, valid ITA2/varicode stream, etc.).
3. **Deterministic DSP and decoding.** Signal content is never inferred by an LLM. The model interprets; code measures and decodes.
4. **Hardware-free by default.** Every capability works against the simulator and recorded fixtures. CI needs no hardware and no network.
5. **Honest capability reporting.** A source reports what it provides (raw I/Q vs remote audio vs remote FFT). Missing decoders return `decoder_missing` with an install hint, never fake output.
6. **Good citizen on public receivers.** Public KiwiSDR/OpenWebRX/WebSDR slots are volunteer resources: session caps, idle disconnects, identifying client name, low concurrency defaults.
7. **Human-in-the-loop for outbound actions.** Anything posted externally (DX spots) is draft → explicit confirm → read-back verification.
8. **Small tool surface.** Few, composable tools with handles (`st-1`, `sig-17`, `job-3`, `ev-204`) rather than dozens of narrow ones.

## 2. Stations and sources

A **station** is `(source, config, task tag)` with its own pipeline (ring buffer + DSP engine thread). Tools act on a station handle; there is no global radio.

| Kind | Transport | Provides | Phase |
|---|---|---|---|
| `sim` | in-process synthetic I/Q, labelled multi-signal scenes | I/Q | 0 |
| `rtl_tcp` | rtl_tcp protocol; the local dongle is served by a managed local `rtl_tcp` process | I/Q (≤2.4 MS/s) | 1 |
| `kiwisdr` | WebSocket SND (audio **or I/Q with GPS timestamps**) + W/F (wideband FFT, 0–30 MHz) | audio, I/Q, FFT | 1 |
| `file` | WAV / cu8 / cf32 replay | audio or I/Q | 0 |
| `openwebrx` | WebSocket, ADPCM audio + FFT | audio, FFT | 2 |
| `websdr` | PA3FWM `/~~stream` μ-law audio (headless), headless tuning control | audio | 4 |
| `spyserver` | Airspy binary TCP, written from the protocol (not OmniSDR's handshake-only client) | I/Q | 4 |

**Local dongle.** The attached device is an RTL2832U + R820T (generic, not v4). Native range ≈24–1766 MHz; HF needs direct-sampling mode (Q-branch), which is reported as a separate, lower-quality capability. HF scanning prefers KiwiSDR.

**Dongle ownership.** One owner per physical device at a time. Subprocess decoders that need the raw device (e.g. rtl_433 in device mode) take exclusive ownership; the default is to feed them I/Q from the station's buffer instead, so no hand-off is needed.

**Etiquette limits (defaults, configurable):** ≤2 concurrent public-receiver stations; per-session cap 30 min; idle disconnect after 5 min without a tool touching the station; client identifies as `listening-post`; directory pings rate-limited (≤5/s, cached 1 h).

Tools: `station_open(kind, params, task?)`, `station_close(h)`, `station_list()`, `station_status(h)` (rate, drops, owner, capabilities, session time left).

## 3. Station control

- `tune(h, freq, mode?, bandwidth?)` — frequency-string tolerant (`14074000`, `"14.074M"`, `"433.92 MHz"`). Modes: AM, SAM, NFM, WFM, CW, USB, LSB, IQ. Previous tuning is restored after sweeps that retune.
- `set_dsp(h, gain|agc, nb?, dnr?, notch?, squelch?)` — applied where supported; unsupported fields reported, not ignored silently.

## 4. Signal hunting (core)

Four stages, each a tool, plus one composite.

### 4.1 Detect — `scan_band(h, start, stop, dwell_s?, rbw_hz?)` → job
- Dongle: hops ≤2.4 MHz spans with 20 % overlap. KiwiSDR: uses the 0–30 MHz waterfall stream without retuning.
- Per-bin adaptive noise floor (rolling median / CFAR), threshold, connected-bin grouping into signals, tracking across frames.
- Per signal: centre, occupied bandwidth (−20 dB / 99 % power), peak & mean SNR, duty cycle, persistence, burst timing, first/last seen.
- Spurious-signal rejection: learned spur map per device (terminated-antenna calibration run), DC spike, 28.8 MHz clock harmonics; steady unmodulated carriers tagged `carrier`.
- Output: `signals[]` with stable ids `sig-N`, written to the event table; optional waterfall PNG.

### 4.2 Measure — `analyze_signal(sig|h+freq, capture_s?)`
Features are computed from **I/Q**, not demodulated audio, where the source provides I/Q:
- Envelope: constant / on-off / varying (σ/μ of |x|, kurtosis).
- Spectrum: carrier presence, sideband symmetry (SSB vs DSB/AM), flatness, number of spectral peaks.
- Instantaneous frequency histogram → FSK tone count and shift.
- Symbol rate: cyclostationary line from |x|² and from differentiated phase, snapped to standard rates (45.45, 50, 75, 100, 110, 300, 600, 1200, 2400, 4800, 9600…).
- PSK order: spectral lines in x², x⁴, x⁸.
- OFDM: cyclic-prefix autocorrelation → carrier count, spacing, symbol length.
- Timing: burst lengths, slot structure (FT8 15 s, FT4 7.5 s, DMR 30 ms TDMA, ISM bursts).
- Chirp detection (LoRa-like).
For audio-only sources the same features are computed on the demodulated passband and flagged `degraded: audio_only`.

### 4.3 Classify — `classify_signal(sig)`
- Top-level class: `analog_voice`, `digital_voice`, `data`, `cw`, `carrier`, `interference`, `unknown`.
- **Voice detection:** demodulate with candidate mode(s); syllabic envelope modulation (3–5 Hz), pitch track, spectral variability; Silero VAD as confirmation when installed.
- **Mode identification:** a bundled, user-extensible **signature database** (YAML): per mode — modulation family, bandwidth, tones/shift, symbol rate, timing, typical frequencies, decoders. Seeded with ~60–100 modes from public references (sigidwiki).
- Score = feature-match likelihood × band-plan prior. The prior can never on its own produce a confident result.
- Output: top-3 candidates, each with score, matched/mismatched features, and the evidence; `unidentified` when best score < threshold (full feature record kept).
- Confirmed decodes feed back as a per-frequency prior.
- OmniSDR's `DigitalModeClassifier` is **not** reused as the classifier (single-peak, audio-only, dial-frequency-driven, PSK31 fallback); its frequency tables seed the band-plan prior.

### 4.4 Decode — `suggest_decoders(sig)`, `decode(sig|h+freq, decoder=auto|name, duration?)`
- `suggest_decoders` ranks decoders for the top candidates with `installed` status and an install hint.
- `decode(auto)` tries decoders in candidate order within a time budget. Output that passes the decoder's structural check marks the event `confirmed` with the decoder name.
- Decoder registry entries: `name, modes[], input (iq|audio, rate), stability (stable|experimental), validator, kind (native|subprocess)`.

### 4.5 Composite — `survey(h, start, stop, budget_s, decode_top?)` → job
Scan → measure → classify every signal → attempt decodes on the most confident ones within budget → inventory of signals with class, candidates, confirmation status and decode excerpts.

### 4.6 Other observation tools
- `waterfall(h, freq, span, duration)` → PNG + stats.
- `listen(h, freq, mode, duration)` → WAV in data dir, spectrogram PNG optional, transcript when speech and STT are available.
- `activity_monitor(h, range, minutes)` → job; frequency × time occupancy map.

## 5. Decoders

**Native (ported from OmniSDR, audio @ 12 kHz):**

| Decoder | Modes | Stability |
|---|---|---|
| ftx | FT8, FT4 (Costas sync, LDPC(174,91), CRC-14) | stable once Phase 0 fixtures pass |
| cw | CW, adaptive speed | stable |
| rtty | ITA2 45.45/50 Bd | stable |
| psk31 | BPSK31 varicode | stable |
| afsk1200 | Bell 202 / AX.25 | stable (cross-checked with multimon-ng) |
| ftx-js8 | JS8 | experimental |
| wspr | WSPR | experimental |
| olivia | Olivia variants | experimental |
| amtor | AMTOR / SITOR-B (incl. NAVTEX parser) | experimental |
| pactor | PACTOR I (II–IV are proprietary; not attempted) | experimental |

**Subprocess (opt-in, when installed):** dsd-fme (DMR, P25, NXDN, D-STAR, YSF), multimon-ng (POCSAG, FLEX, EAS/SAME, DTMF, APRS), rtl_433 (ISM devices, fed I/Q), direwolf (APRS/AX.25), readsb (ADS-B), AIS-catcher (AIS), acarsdec + dumpvdl2 (ACARS, VDL2), SatDump (later).

**Experimental policy.** Experimental results are tagged `experimental` with a confidence value; they are never auto-logged as confirmed. Promotion to `stable` requires the decoder to reach the agreed character-error-rate on its fixture at a stated SNR (§10). `decoder_status()` reports each decoder's install state and measured quality.

**Scope of use.** No attempt to decode encrypted traffic. The skill and logbook guidance note that intercept/disclosure laws vary (e.g. US ECPA for cellular).

## 6. Multi-station correlation

- Each station has its own pipeline and task tag; budgets per §2.
- **Event table** (SQLite): every detection, measurement, classification, decode and spot is an event `(id, t_start, t_end, f_center, bandwidth, station, kind, payload, confirmed)`. Correlation and the logbook are queries over it.
- `correlate_signals(handles, window_s, freq_tol_hz?)` — matches by **decoded content first** (e.g. same FT8 callsign in same 15 s slot), frequency/time overlap second.
- `compare_stations(handles, range)` — side-by-side profiles, SNR deltas, per-station reliability.
- `dx_consensus(callsign, band)` — native decodes + DX cluster + PSKReporter agreement (Phase 3/4).

## 7. GPS-timed TDoA (Phase 3.5)

- Requires KiwiSDR I/Q mode with GPS timestamps (`gpssec`, `gpsnsec`, last-fix age), compression off.
- `tdoa_plan(freq, region|bbox)` — chooses 3–6 GPS-locked, TDoA-enabled KiwiSDRs from the directory for good geometry and free slots.
- `tdoa_capture(plan, seconds ≤ 30)` — simultaneous start on a common GPS second; stations with stale GPS fixes are rejected.
- Solver: GPS-aligned pairwise cross-correlation → TDOA + confidence → likelihood heatmap on a grid with an HF propagation-path correction. Method ported from the open-source KiwiSDR TDoA tooling (hcab14/TDoA) to NumPy/SciPy.
- Output: PNG map, GeoJSON contours, most-likely point, stated uncertainty; stored as an event. Only runs on explicit request; cooldown between runs.

## 8. Knowledge and lookups

- Station directory (SQLite): receiverbook.de + KiwiSDR public list (incl. GPS/TDoA flags) + WebSDR list; filters; rate-limited ping ranking.
- `identify_frequency(freq)` — band plan / allocations / named channels + nearest directory stations.
- Callsign lookup chain: QRZ (only with user key) → HamQTH → HamDB → Callook → offline prefix/DXCC engine; result states which source answered; cached.
- `dx_cluster(read)`, PSKReporter read; `dx_spot_draft` / `dx_spot_post(draft_id, confirm=true)` (Phase 4, off by default, requires `DX_CALLSIGN`, requires a supporting confirmed decode event, rate-limited, read-back verified).
- Propagation helpers: great-circle SP/LP bearing and distance from station QTH / Maidenhead.
- Satellites (Phase 4): Celestrak TLE cache, `skyfield` passes, `capture_schedule` with Doppler retune.

## 9. Hearing layer

- STT: faster-whisper + Silero VAD (OmniSDR preprocessing + hallucination filter); whisper.cpp for light installs. Requires the Python 3.12 runtime pin (§11).
- Translation (Phase 4): pluggable backends; local first; cloud backends opt-in because they send content off-box.

## 10. Quality measurement

- **Labelled corpus:** simulator-generated signals per modulation family and SNR/offset grid; mode generators where available (fldigi, multimon-ng/direwolf encoders); off-air recordings labelled by confirmed decode.
- **CI metrics:** classifier confusion matrix and accuracy per SNR bucket; decoder character error rate per fixture. Regressions beyond tolerance fail CI.
- Fixtures live in `tests/fixtures/` with a manifest (source, time, frequency, mode, expected decode, licence/provenance).

## 11. Interface contract

- Transports: stdio and streamable HTTP. `structuredContent` with every result.
- Long operations return a job handle; `job_status(job)`, `job_cancel(job)`; no call blocks beyond ~60 s.
- Typed errors with hints: `bad_freq`, `source_unsupported`, `capability_missing`, `device_busy`, `decoder_missing`, `etiquette_limit`, `upstream_unavailable`.
- Config via env / config file: `SDR_DATA_DIR`, `SDR_QTH` (lat/lon or locator), `QRZ_USER`/`QRZ_KEY`, `DX_CALLSIGN`, limits.
- Runtime: Python ≥3.12. Core (Phases 0–2) also runs on 3.14; STT dependencies (ctranslate2/onnxruntime) are pinned to 3.12 when Phase 3 starts.

## 12. Acceptance criteria

1. `pytest` green with zero hardware and zero network.
2. Dongle demo: `survey` 144–148 MHz and 430–440 MHz → signals found → at least one voice signal classified `analog_voice`, at least one data signal decoded and confirmed (e.g. APRS).
3. HF demo: `survey` a KiwiSDR across 7.0–7.3 MHz → FT8 confirmed by decode, CW and SSB voice classified correctly, unknowns reported as `unidentified` with features.
4. Classifier accuracy on the labelled corpus ≥ agreed threshold per SNR bucket, enforced in CI.
5. Correlation demo: dongle + KiwiSDR (or two KiwiSDRs) decode the same FT8 slot and `correlate_signals` links them.
6. TDoA demo: a known transmitter lands inside the 50 % confidence region.
7. All outbound writes gated by confirm and verified by read-back; capability reports match reality; missing decoders reported honestly.
