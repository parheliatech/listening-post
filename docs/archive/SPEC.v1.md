# SDR-MCP — Specification for a comprehensive Software-Defined-Radio MCP server

Status: draft v1 · Target: Model Context Protocol (MCP) server, Python, stdio + HTTP transports
Motivation: an AI agent should be able to *operate* a receiving station — local dongle **and** public network SDRs — reason over what it hears/sees, decode it, and log it. Existing MCP servers cover fragments (dongle-only, app-delegate, or spots-only); this spec is the union, with OmniSDR's verified capabilities as the source of the unique pieces.

---

## 1. Design principles

1. **Agent-driven, not pipeline-fed.** The model picks frequencies, forms hypotheses, tests them. Every tool returns compact JSON (structuredContent) plus optional PNG images (spectrum/waterfall/spectrogram/QTH map) so a multimodal model reasons about signal shape directly.
2. **Stateful server, stateless calls.** The server holds a set of live stations (see §2.5); tools act on a named station handle rather than a single global radio.
3. **Many sources, live and concurrent.** Dongle + several network stations can be up at once, each with its own task; correlation across them is a first-class service, not something the agent has to reconstruct from separate call results.
4. **Replay-first.** Every capability must have a hardware-free mode: built-in I/Q simulator + recorded fixtures (WAV/cf32) so CI, demos, and dry runs work with zero hardware — proven pattern from shack-mcp and OmniSDR's simulator client.
5. **Deterministic decoding, model in the loop only for interpretation.** Decoders are code (native or subprocess), never LLM guesses about signal content.
6. **Human-in-the-loop for outbound side effects.** Posting DX spots, calling QRZ, contacting anything external requires explicit `confirm` semantics at the client layer.

## 2. Source abstraction (the piece no existing MCP server has)

Sources are **not** exclusive: the server holds N concurrent *stations* (see §2.5). Each station wraps one source and has its own pipeline and its own task; physical dongles are the one shared *device*, arbitrated per §2.6. Source kinds:

| Kind | Protocol | Notes |
|---|---|---|
| `dongle` | RTL2832U via librtlsdr/rtl_* | local hardware, gain/ppm/bias-tee control |
| `rtl_tcp` | rtl_tcp wire protocol | OmniSDR's rtl_tcp client verified present |
| `kiwisdr` | WebSocket snd + wf (IMAD-PCM audio, int8 FFT) | remote station, server-side demod; band plan |
| `openwebrx` | WebSocket SIGNAL/AUDIO + ADPCM | profile/band switching |
| `websdr` | PA3FWM stream | incl. headless list endpoint |
| `spyserver` | Airspy binary TCP | **must be implemented properly** — OmniSDR's own client is handshake-only; do not copy it |
| `sim` | synthetic multi-signal I/Q generator | zero-hardware mode |

Tools: `source_connect(kind, params, name?)` → returns a **station handle** (`st-1`), `station_close(handle)`, `station_list()`, `station_status(handle)` (live: samples/s, dropped, fft_seq, owner).

## 2.5 Multi-station model & correlation (core requirement)

The server runs **multiple stations simultaneously**, each an independent pipeline (OmniSDR's architecture already fits: every client owns its ring buffers + a `DSPEngine` thread; a second engine per station is just that pattern generalized).

- **Station = (source, config, task, role tag).** `station_set_task(handle, text)` labels what this station is for ("watch 14.074 FT8", "ISM sweep 433–435", "monitor Twente"). The tag is echoed in all results so the agent can juggle many at once.
- Per-station VFO/mode/DSP (§3 tools all take `handle`); no global VFO. Sweeps retune only their own station.
- **Concurrency budget:** each network station costs one WS connection + one DSP thread; dongle stations share the one device. Default cap ~6 stations, configurable; `station_status` reports CPU/bandwidth per station.

**Correlation primitives (first-class tools, not agent-side glue):**
- `correlate_signals([handles], freq_tol_hz, window_s)` → groups observations of the same signal across stations: frequency agreement within tolerance, first/last sighting per station, SNR series per station, consensus confidence. Answers "the dongle and the Twente WebSDR both lit up at 14.074 MHz — same transmitter?"
- `compare_stations(handles, range)` → side-by-side passband profiles over a range: which stations see it, SNR deltas, reliability score per remote station (use for trusting/distrusting a flaky network source).
- `triangulate(handles, signal)` → relative-SNR + station geographies → bearing band / coarse fix (also usable with Maidenhead locators of DX spotters).
- `dx_consensus(handles|clusters, callsign, band)` → cross-source spot agreement: dxfun telnet + PSKReporter + native decodes from each station; agreement count + disagreement notes feed confidence, and posting waits for confirm (§6 rule applies).
- Cross-station `listen`/`decode_native` accept any handle; a decode on station X can be re-verified by grabbing the same window from station Y (record-and-compare; both windows saved to the logbook with a shared `event_id`).
- **Event model:** every signal detection, decode, and spot is logged against a server-wide event table keyed by (freq-band, time-window), with station handles as observers — correlation is queries over that table, and it also powers the logbook in §8.

## 2.6 Device arbitration (dongles only)

Network sources never contend. The physical dongle(s) are owned resources: subprocess decoders and python-side captures take exclusive device ownership, and hand-off restores prior settings (AetherLink pattern). A dongle *feed* can back several "views" (IQ replay of a buffered window) so analysis of one dongle can run concurrently on buffered data without contention.

## 3. Station control tools

All take a station `handle` from §2.5 (no global station):
- `station_set_vfo(freq)` — accepts Hz, `"14.074M"`, MHz; restores previous VFO after sweeps that had to retune (sdrpp-mcp convention).
- `station_set_mode(mode, bandwidth)` — AM, SAM, NFM, WFM, CW, USB, LSB, RAW (+ CW pitch).
- `station_set_dsp(agc|gain, dnr, noise_blanker, auto_notch, squelch)` — OmniSDR has verified AGC/DNR/NB; remote sources expose only gain/server-side demod, capabilities reported honestly.
- `station_capabilities()` — what the active source actually provides (IQ vs remote-FFT vs remote-audio), so the agent never requests impossible work.

## 4. Observation tools (multimodal core)

- `spectrum_sweep(start, stop)` → JSON signals[] (peak, SNR, width, duty, band-plan tag) + **spectrum PNG**.
- `waterfall(freq, span, duration)` → IQ capture + **waterfall PNG** + stats (occupied bandwidth, duty cycle, bursts, SNR).
- `analyze_signal(freq, capture_s)` → envelope stats, spectral skew/flatness, FSK deviation, symbol-rate snapped to standard bauds, CTCSS/RDS probes, heuristic modulation classification (NFM/WFM/AM/SSB/CW/FSK/digital/carrier).
- `listen(freq, mode, duration)` → demodulated WAV saved to data dir + transcription when speech detected (local Whisper STT, see §7) + **audio spectrogram PNG**.
- `activity_monitor(range, minutes)` → job handle; frequency×time map of intermittent transmitters.

## 5. Decoding (two tiers)

**Native (no external apps):** FT8/FT4/JS8/WSPR via Costas search + LDPC(174,91/174,87) belief propagation + CRC-14/12 — port OmniSDR's `dsp/ftx_decoder.py` (validated: it decoded a real 15 s recording, `CQ IW5ALZ JN53`, CRC-clean). Stream decoders for CW (adaptive speed), RTTY (ITA2), PSK31 (varicode), Olivia, AMTOR, PACTOR. Automatic mode classifier (spectral-temporal + band-plan prior).

**Subprocess tier (opt-in, when installed):** rtl_433 (200+ ISM devices), multimon-ng (POCSAG/FLEX/APRS/EAS/SAME/DTMF/Morse), whisper.cpp. Ownership rules per §2 arbitration.

Tools: `decode_native(kind|auto, freq|auto, duration)`, `decode_devices(freq_range)`, `decode_stream(kind)` for continuous stream modes against the active source.

## 6. Station directory & knowledge

- SQLite-backed public directory sync (receiverbook.de + PA3FWM list; OmniSDR synced 1,376 stations live) with favorites, country/protocol filters, live TCP ping ranking.
- `identify_frequency(freq)` — band plan (US allocations + named channels: NOAA, FRS/GMRS, MURS, APRS, ISM...) + nearest directory stations.
- Callsign lookup: QRZ/HamQTH/HamDB/Callook + offline DXCC/prefix engine (QRZ needs user key).
- `dx_cluster(get|post, filters)` — dxfun telnet + FunCluster; posting requires confirm.
- `propagation(get)` — great-circle SP/LP azimuth + distance from active source QTH or Maidenhead locator.
- PSKReporter spots ingest/filter as its own tool group.

## 7. AI/hearing layer

- Local STT: faster-whisper + Silero VAD (OmniSDR's preprocessing + hallucination filter) or whisper.cpp for light installs.
- Translation (optional endpoints: local Whisper, OpenAI-compatible, Gemini, DeepL) with radio-context prompt (VFO, mode, callsigns) — side-by-side transcript + translation, timestamped.
- Satellite: Celestrak TLEs + pass prediction + Doppler schedule (optional `capture_schedule` feeding activity_monitor/capture tools — shack-mcp pattern).

## 8. Logging & bookkeeping

- SQLite logbook: every identified/decoded signal logged (freq, time, classification, decode text, image refs); `log_search`, `log_delete`, CSV/JSON export.
- Recording: `record_audio(wav)` / `record_iq(cu8|cf32)` with stated duration budget; files in a stated data dir.

## 9. Transport & interface contract

- stdio + HTTP (SSE) transports; `structuredContent` alongside text on every tool.
- Images: PNG via MCP image content, fixed palettes (classic SDR, phosphor, andorra).
- Long ops (`activity_monitor`, `watch_channel`) return a job handle + `job_status(handle)`; never block a tool call beyond ~120 s.
- Errors: typed (`bad_freq`, `source_unsupported`, `device_busy`, `decoder_missing`) with actionable hints the agent can retry on.
- Config: env vars (SDR_DEVICE, LAT/LON, API keys, DATA_DIR); all tools frequency-string tolerant (Hz default, `14.074M`, `433.92 MHz`).

## 10. Acceptance criteria

1. `pytest` green with **zero hardware and zero network** (simulator + fixtures).
2. One live dongle demo: sweep FM band → identify station → `listen` → transcribe → log.
3. One live network demo: connect **two** KiwiSDR stations + the dongle concurrently → decode FT8 window natively on one, `correlate_signals` against the other, read/log a spot.
4. DX post + QRZ paths gated by confirm; all external writes verified by read-back.
5. Server degrades honestly: capability reports match what the source provides; optional tools report `decoder_missing`, not fake results.
