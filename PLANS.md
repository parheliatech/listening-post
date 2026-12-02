# Listening Post — Implementation plan

Status: v2 (2026-11-25) · Implements `SPEC.md` v2 · Previous alternatives analysis: `docs/archive/PLANS.v1.md`

**Approach.** Start a new `listening_post` package and vendor selected OmniSDR modules into it (MIT, headers kept), rather than forking the GUI application. Thin FastMCP tool layer over a `StationManager` and an event table. The signal-hunting loop (scan → measure → classify → decode) is the core product; everything else builds on it.

**Why not reuse more of OmniSDR.** Its core is mostly Qt-free (only `network/websdr_client.py` and `core/i18n.py` import PySide6), but: it has one commit, no tests and no fixtures, so "verified" claims are re-proven in Phase 0; its KiwiSDR client is audio-only with no GPS timestamps; its mode classifier is a single-peak, audio-only heuristic and is replaced; its SpyServer client never reads data.

**Total estimate:** ~19–24 working days. Phases 1–3 deliver the band-scanning tool.

---

## Phase 0 — Prove the reused code (½–1 day)

- New package `listening_post` (pyproject, src layout, venv). Vendor: `core/{ring_buffer,models,bands,config}`, `dsp/{engine,filters,demodulators,decoders,ftx_decoder,ftx_tables,digital_decoder,olivia_decoder,amtor_decoder,pactor_decoder}`, `network/{base_client,simulator_client,kiwisdr_client,rtl_tcp_client}`. Keep `core/i18n` (its Qt import is lazy and never triggered); default language English.
- Record fixtures with manifest: FT8 15 s slot (KiwiSDR, off-air), broadcast FM I/Q (local dongle), CW sample.
- Tests: import smoke test for every vendored module without PySide6; DSP engine headless against the simulator; FT8 decoder pinned to the recorded fixture's decodes; decoder registry smoke.
- **Exit:** `pytest` green offline. If the FT8 decoder does not reproduce, that is known before building on it.

**Status: done 2026-11-25.** 31 tests green offline (~6 s). Findings that change later phases:
- **FT8 native decoder:** 115/206 WSJT-X reference decodes (55.8 %) on the ft8_lib set, **0 false decodes**, 100 % at ≥ +15 dB. Misses occur even at 0..+4 dB (11/21), so the gap is mostly missing multi-pass decode-and-subtract and candidate limits, not only sensitivity. → Phase 1 task: add subtraction passes; target ≥ 80 % recall.
- **Stream decoders (synthetic, CER):** PSK31 clean to −9 dB; RTTY to −3 dB; **CW fails below −3 dB** (envelope/threshold tracking). → Phase 3 task: rewrite CW detector (matched filter + timing estimation), target −10 dB.
- **Local RF environment overloads the dongle:** in the FM band ≥ 8.7 dB tuner gain clips 43–53 % of ADC samples; `rtl_sdr -g 0` is auto-gain, not 0 dB. → Phase 1 task: `scan_band` measures clip ratio per hop and backs off gain automatically; detections from clipped hops are flagged `overload` (intermod risk). Consider an FM-band notch filter for VHF/UHF work.
- OmniSDR modules import cleanly without Qt (lazy Qt import in `i18n` is never triggered).
- Off-air CW and a KiwiSDR-recorded FT8 slot move to Phase 1 with the KiwiSDR client.

## Phase 1 — Core, one station at a time (3–4 days)

- `StationManager` with handles from day one; event table (SQLite) from day one.
- Sources: `sim`, `file`, `rtl_tcp` (managed local rtl_tcp for the dongle), `kiwisdr` **with I/Q mode + GPS timestamp parsing** and the 0–30 MHz waterfall stream.
- Decoder registry with `stability` flags.
- `scan_band` detection: adaptive noise floor, signal grouping/tracking, spur map calibration, carrier tagging.
- Tools (~10): `station_open/close/list/status`, `tune`, `set_dsp`, `scan_band`, `listen`, `decode` (ftx), `identify_frequency`, `log_search`, `job_status/cancel`.
- Hermes companion skill v1 (tool cheatsheet + hypothesis playbook), written alongside.
- **Exit:** dongle scan of 88–108 MHz lists stations with spurs rejected; FT8 decode from a live KiwiSDR; `pytest` green offline.

**Status: done 2026-11-26** (one item deferred). 57 tests green offline (~45 s). Exit checks run live through the MCP tool layer:
- Dongle 88–108 MHz: 41 stations in 21 s, all on the US odd-tenth grid; clip-driven gain back-off on 8 hops, no overload. Two per-hop spectrum recordings are now replay fixtures.
- KiwiSDR ZL1ROT 7.074 MHz: `decode` aligned to the next slot and returned 20 CRC-checked FT8 messages (confirmed). `scan_band` on the waterfall: 40 m in 4 s, 21 signals, FT8 sub-band hinted.
- Tools (14): `station_open/close/list/status`, `tune`, `set_dsp`, `scan_band`, `listen`, `decode`, `identify_frequency`, `log_search`, `decoder_status`, `job_status/cancel`. stdio and streamable HTTP. Companion skill: `skills/listening-post/SKILL.md`.
- Findings that change later work:
  - **Dense real bands broke naive grouping.** One 17 MHz "signal" came from a 150 kHz floor window plus a self-growing merge rule. Fixed with half-hop floor windows, merges sized from original runs, and a narrow/weak/close satellite rule (FM excursions, OOK sidebands, HD-Radio sidebands). Overlapping adjacent stations (e.g. 100.7 + 100.9) can still come out as one detection. Phase 2's per-signal analysis should split them.
  - Long captures stream through a seam-free decimator from a gap-free ring reader; full-rate I/Q for a 15 s slot (~290 MB) is never held in memory.
- **Deferred:** spur-map calibration (terminated-antenna run). Spur tagging uses only the 28.8 MHz harmonic list for now → do it with the Phase 2 dongle demo.

## Phase 2 — Signal hunting + multi-station (4–5 days)

- `analyze_signal` feature extractor (envelope, spectral shape, FSK tones, symbol rate, PSK order, OFDM, burst timing, chirp).
- Voice/data split (syllabic envelope, pitch, spectral variability; Silero VAD when available).
- Signature database (YAML, ~60–100 modes) + scoring with band-plan prior; `classify_signal` top-3 with evidence; confirmed-decode feedback.
- `suggest_decoders`, `decode(auto)` with structural validation → `confirmed`; `survey` composite job.
- Multi-station (etiquette limits enforced), `correlate_signals` (decode-content first), `compare_stations`.
- Directory with GPS/TDoA flags + rate-limited pings; OpenWebRX source; offline prefix + HamDB/Callook lookups.
- **Exit:** acceptance demos 2 and 3 (SPEC §12) pass; dongle + KiwiSDR FT8 slot correlated.

**Status: done 2026-11-26** (one item deferred). 75 tests green offline (~2 min). 23 tools.
- Classifier on the labelled simulator corpus (19 modes × 3 SNR levels, in CI): 38/38 at ≥ 15 dB, 8/8 at 10–15 dB; misses only below 10 dB (LoRa under the noise floor). Signature database: 66 modes.
- Demos 2/3 reproduced on the simulator in CI (2 m: NFM voice classified, APRS confirmed by FCS; 40 m: FT8, CW, RTTY confirmed, LSB voice classified).
- Live: dongle NOAA WX 162.400 → NFM voice; KiwiSDR 40 m survey → AM broadcasters, LSB QSO, FT8 confirmed; OpenWebRX (80 m profile) → 29 FT8 decodes from server audio.
- Correlation: the dongle cannot reach HF FT8 (24 MHz minimum), so it was shown with two KiwiSDRs (SPEC §12.5 allows that): ZL1ROT and ZL1HEX decoded "CQ YC6HIR NJ91" in the same slot, +12 vs −10 dB, RF within 1 Hz.
- Findings that change later work:
  - **Live data broke assumptions the simulator didn't:** 2 s windows miss speech in pauses (now 4 s); a KiwiSDR W/F socket sharing the SND session id tears the I/Q stream down when closed; spectral gaps cannot separate crowded CW from one signal with gaps (2-FSK, speech harmonics), so that case is flagged, not "fixed".
  - **Symbol-rate lines are full of harmonics** (RTTY character rate, TDMA frames, POCSAG 2×). The rate is the standard rate most lines are low exact multiples of; symbol-synchronous checks only suit synchronous FSK (RTTY's start-stop framing defeats them).
  - Every classifier change must be checked against per-bucket accuracy, not just the CI floor: a "fix" from the live surveys quietly cost three modes until the floors were tightened.
  - Silero VAD is not installed (no torch); voice detection is DSP-only for now.
- **Deferred:** spur-map calibration (terminated-antenna run): it needs the antenna disconnected, which is a manual step → a `calibrate_spurs` tool plus instructions, done when someone can unplug the antenna.

## Phase 3 — Decoder breadth + quality gate (4–5 days)

- Python 3.12 runtime pin (STT dependencies).
- Subprocess adapters: dsd-fme, multimon-ng, rtl_433 (fed I/Q), direwolf, readsb, AIS-catcher, acarsdec, dumpvdl2. Each reports install state and hint.
- Labelled corpus: simulator scenes per modulation family × SNR × offset; fldigi / encoder-generated modes; off-air recordings labelled by confirmed decode. Classifier confusion matrix + decoder CER in CI with regression tolerance.
- Experimental decoders against fixtures: Olivia (fldigi + noise), AMTOR via NAVTEX 518 kHz (real off-air, plus NAVTEX message parser), PACTOR I (sigidwiki recordings), JS8, WSPR. `decoder_status` report; promotion rule to `stable`.
- STT (faster-whisper + Silero VAD) in `listen`; DX cluster + PSKReporter read.
- **Exit:** acceptance criterion 4 enforced in CI; each experimental decoder has a measured CER.

**Status: mostly done 2026-11-26.** Exit criteria met: classifier accuracy per SNR bucket and every decoder's CER floor are enforced in CI; every experimental decoder has a measured CER curve. 121 tests green offline (2 skip until multimon-ng/direwolf are installed). 27 tools.
- **No 3.12 pin needed:** ctranslate2/onnxruntime/faster-whisper ship cp314 wheels. STT runs on CPU (the P100 GPUs are not usable by this ctranslate2 build); 20 s of NOAA WX transcribes in ~12 s.
- **CW rewritten** (offline matched filter + speed search): error-free to −9 dB at 12/20/30 WPM (was −3 dB).
- **WSPR (native, stable):** −25 dB with two overlapping signals synthetically; off-air 20 m slot from ZL1ROT decoded W3DVX FN11 23 and VK4ATV QH03 23, with W3DVX's licence grid (FN11lg) as the independent check.
- **Experimental:** Olivia 8/250 / 16/500 / 32/1000 (clean to −12 / −12 / −9 dB), NAVTEX/SITOR-B with message parser (−3 dB), PACTOR I (−3 dB). Measured only against the vendored encoder's audio, so they stay experimental under the promotion rule.
- **Adapters:** multimon-ng (POCSAG/FLEX/EAS/DTMF/AFSK), direwolf, rtl_433 (fed 250 kS/s I/Q, no device hand-off); tested with fake executables until installed (`sudo apt install multimon-ng rtl-433 direwolf`).
- **Spots:** DX Summit, PSKReporter, `dx_consensus`.
- **Corpus:** off-air recordings now classified in CI (Kiwi FT8 slot, NOAA voice, WSPR). A busy FT8 sub-band is many signals at once; it needed its own signature (peak count), which the simulator corpus never exercised.
- **Not done:** JS8 (no reference to validate packing against); off-air NAVTEX reference (two attempts hit quiet slots, and one receiver started refusing repeated connections); fldigi-generated Olivia/PACTOR references.
- **Adapters added 2026-12-01:** readsb (2.4 MS/s CU8 via `--device-type ifile --ifile -`, raw Mode S, per-aircraft merge, CRC-24 DF11/17/18 counted as checked), AIS-catcher (288 kS/s CU8 on stdin, fixed 162.000 MHz centre covering both channels, per-MMSI merge), acarsdec (f00b4r0 fork, `--iqfile` 240 kS/s, JSON), dumpvdl2 (1.05 MS/s, `decoded:json`), dsd-fme (48 kHz flat-discriminator WAV, experimental: console parsing unverified). Decoders now carry their own I/Q rate and an optional fixed dial. Tested with fake executables only: none of the five is installed (not packaged for Ubuntu 26.04).
- **Built and verified 2026-12-01:** readsb, AIS-catcher, libacars 2.2.3, acarsdec 4.7 (f00b4r0) and dumpvdl2 built from source into ~/.local (no sudo; cJSON built too). `iq_to_cu8` now scales by the true peak (unit gain for full-scale input, at most ×16 for a weak channel, chunked): the old 99.9th-percentile scaling clipped ADS-B pulses and decoded nothing. Live on the RTL-SDR: ADS-B aircraft, ACARS on 131.550 + 131.725 in one capture, VDL2 on 136.650. AIS checked with a synthetic GMSK burst through the real binary (no vessels in range). ACARS and VDL2 now capture their whole band around a fixed centre (130.875 MHz at 1.92 MS/s; 136.8125 MHz at 1.05 MS/s) and decode every known channel in it; libacars CPDLC/ADS-C is summarized in an `atc` field (fixtures: tests/fixtures/libacars, real libacars output). ACARS resends collapse to one message with `repeats`. stt: Whisper tries one inference on CUDA while loading, so a GPU without cuBLAS falls back to CPU. Still unverified: dsd-fme (not built), CPDLC from a live capture (none heard yet at night).

## Phase 3.5 — GPS-timed TDoA (3–4 days)

- `tdoa_plan` (GPS-locked, TDoA-enabled KiwiSDRs, geometry + slot availability), `tdoa_capture` (common GPS-second start, stale-fix rejection, ≤30 s, synchronized disconnect, cooldown).
- Solver ported from hcab14/TDoA to NumPy/SciPy: GPS-aligned pairwise cross-correlation, likelihood heatmap with HF path correction; PNG + GeoJSON + uncertainty.
- Recorded multi-Kiwi capture fixture for offline solver tests.
- **Exit:** a known transmitter (time-signal or broadcast with published site) lands inside the 50 % region.

## Phase 4 — Deferred items (4–5 days)

| Step | Item | Notes | Exit |
|---|---|---|---|
| 4a | QRZ XML lookup | only with `QRZ_USER`/`QRZ_KEY`; SQLite cache with TTL; merged lookup chain | merged record names its source |
| 4b | WebSDR source | reuse headless `websdr_audio.py`; headless tuning replaces Qt WebEngine; audio-only capability | FT8 from a WebSDR correlates with a KiwiSDR decode |
| 4c | SpyServer source | from protocol (hello → device info/sync → settings → I/Q); replay fixture | public SpyServer works with `scan_band`/`decode` unchanged |
| 4d | Satellites | Celestrak TLE cache, skyfield passes, `capture_schedule` with Doppler retune | ISS APRS pass auto-captured and decoded |
| 4e | Translation | pluggable; local first; cloud opt-in | transcript + translation logged against event |
| 4f | DX spot posting | off by default; draft → confirm; needs supporting confirmed decode; rate-limited; read-back | one real spot posted and read back |

**Status (2026-11-26): all six built; two exits wait on you.** 148 tests green offline. 35 tools.
- 4a QRZ: session login/renewal, first in the chain when QRZ_USER/QRZ_KEY are set, credentials never surfaced. Exit (merged record names its source) shown with fakes; live needs a QRZ XML subscription.
- 4b WebSDR: headless (bandinfo.js + vendored /~~stream client, now identifying as listening-post and giving up after 5 failures). **Exit met live:** Twente WebSDR 24 FT8 decodes, OpenWebRX 21, 18 shared in the same slot via correlate_signals.
- 4c SpyServer: protocol 2.0.1700 from scratch, no device control unless granted. **Exit met live:** public Airspy HF+ SpyServer, FM broadcast scanned and classified.
- 4d Satellites: Celestrak TLEs, skyfield passes, chunked Doppler-retuned capture with per-chunk decode. Exit (ISS APRS pass decoded) needs LP_QTH set and a pass with ISS APRS active — the indoor antenna may not be enough.
- 4e Translation: Whisper speech→English locally; Argos for text when installed; no cloud backend.
- 4f DX spots: draft → confirm → post → DX Summit read-back, gated by DX_CALLSIGN, evidence, rate limits. Exit (one real spot) needs your callsign and your go-ahead.
- Phase 3.5 live TDoA still pending (KiwiSDR block, see Phase 3.5).

## Testing tiers

- **Tier 0 (CI):** simulator + fixtures; no hardware, no network.
- **Tier 1:** local dongle via rtl_tcp — scan/survey/listen/log.
- **Tier 2:** live public receivers — FT8/NAVTEX/TDoA; recordings captured here become Tier 0 fixtures.
- External writes verified by read-back before success is claimed.

## Naming

Project name **Listening Post** (chosen 2026-11-26). Distribution `listening-post-mcp` (free on PyPI as of 2026-11-26), import package `listening_post`, MCP server name `listening-post`. The working folder is still `~/Vibe/sdr-mcp`.
