---
name: listening-post
description: Use when operating radio receivers through the listening-post MCP server — scanning bands, measuring and classifying signals, decoding FT8/APRS/CW/RTTY/PSK31, surveying a band, comparing or correlating several receivers, finding public receivers, looking up callsigns, or searching the signal log.
version: 2.0.0
author: Listening Post
license: MIT
platforms: [linux]
metadata:
  hermes:
    tags: [sdr, radio, rtl-sdr, kiwisdr, ft8, signals]
    related_skills: []
---

# Listening Post

The `listening-post` MCP server runs receivers; you form hypotheses and test them. Code measures and
decodes, you interpret. Never state what a signal *is* without a decode or measured features.

## Tools

| Tool | Use |
|---|---|
| `station_open(kind, params, task)` | `sim` (synthetic scene), `file` (`{path}`; `.json` sidecar supplies centre/rate), `rtl_tcp` (local dongle; `{gain_db}`), `kiwisdr` (`{url}`), `openwebrx` (`{url}`; audio + FFT of the current profile only), `spyserver` (`{host, port}`; I/Q window inside the server's band), `websdr` (`{url}`; 8 kHz audio only) → `st-N` |
| `station_calibrate(station, refs?, apply, persist)` | local RTL-SDR crystal error in ppm from ATSC TV pilots (or NOAA WX, or carriers you name); applies the whole-ppm fix, `persist` saves it for that dongle only (`LP_RTL_PPM_BY_DONGLE`, keyed `local:<index>` or `<host>:<port>`). Job. Warm up ~10 min first; recheck monthly or when a known signal looks off |
| `station_status` / `station_list` / `station_close` | capabilities (I/Q vs audio vs FFT, range), health, GPS, public-session timers |
| `tune(st, freq, mode, bandwidth)`, `set_dsp(st, gain_db \| agc)` | modes AM NFM WFM USB LSB CW IQ; freq as Hz or `'7.074 MHz'`; unsupported DSP fields are listed |
| `scan_band(st, start, stop, dwell_s)` | signals with `sig-N` handles: centre, `bw99_hz`, SNR, duty, bursts, tags, decoder `hints` |
| `analyze_signal(target=sig-N \| st+freq)` | features: bandwidth, carrier, sideband, envelope, bursts, FSK tones/shift, symbol rate, PSK order, OFDM, chirp, speech (and under which demodulation) |
| `classify_signal(target)` | top-3 modes with matched / mismatched evidence; `unidentified: true` when nothing is confident |
| `suggest_decoders(target)` | decoders for the classification + band plan, with install state |
| `decode(target \| st+freq, decoder=auto)` | stable: `ft8`, `wspr`, `cw`, `rtty`, `psk31`, `afsk1200`, plus `multimon-ng`, `direwolf`, `rtl_433`, `readsb` (ADS-B, 1090 MHz), `ais-catcher` (AIS, 162 MHz), `acarsdec` (ACARS, every channel 130.025–131.725 MHz in one capture), `dumpvdl2` (VDL2, 136.650–136.975 MHz in one capture; each frame gets a `ground_station` field with the station's airport, city and position from a bundled community table) when installed — both decode CPDLC (FAA Data Comm, FANS-1/A, ATN) and ADS-C into an `atc` field with direction, ground station, aircraft and the message elements; experimental: `olivia`, `navtex`, `pactor1`, `dsd-fme` (DMR/P25/NXDN/YSF/D-STAR IDs, never confirms). auto classifies first; FT8 waits for the next 15 s slot, WSPR for the next even minute |
| `decode_many(st, targets \| freqs, plan_only)` | several signals, fewest captures: signals that fit the station's bandwidth share one I/Q stream |
| `survey(st, start, stop, budget_s)` | scan → classify every signal → decode the confident ones (grouped) → inventory |
| `compare_stations([st…], start, stop)` | same range on several receivers: who hears what, SNR per station |
| `correlate_signals([st…])` | same decoded message in the same slot across stations; co-located detections |
| `listen(st, freq, mode, duration_s, transcribe)` | WAV in the data dir + level stats; transcript of speech (auto) |
| `dx_spots(band, call, mode)`, `psk_reports(callsign, role, minutes)` | DX cluster spots; PSKReporter who-heard-whom (cached 5 min) |
| `dx_consensus(callsign)` | own confirmed decodes + cluster + PSKReporter: is it really on the air? |
| `identify_frequency(freq)` | band plan, named channels, FT8/FT4/PSK31 sub-bands — a prior only |
| `find_receivers(freq, near, gps, tdoa, free, ping)` | public KiwiSDR / OpenWebRX / WebSDR, nearest first (LP_QTH) |
| `lookup_callsign(call)`, `great_circle(to, frm)` | DXCC/zones (offline) + licence record (QRZ if configured, else HamDB/Callook); bearings and distance |
| `sat_passes(satellite)`, `sat_capture(st, satellite)` | passes over LP_QTH; Doppler-tracked recording of a pass with per-chunk decoding (ISS APRS) |
| `tdoa_plan(freq, near)`, `tdoa_locate(freq, plan, truth)`, `tdoa_solve(capture_path)` | GPS-timed location with 3–6 KiwiSDRs (explicit request only; 10-min cooldown) |
| `translate_text(text, source)` | local text translation when installed; speech: `listen(translate=true)` |
| `dx_spot_draft(call, freq)`, `dx_spot_post(draft, confirm)` | publish a spot as DX_CALLSIGN — only after the user has seen the draft and said yes |
| `log_search(...)`, `decoder_status()`, `job_status(job, wait_s)`, `job_cancel(job)` | event log, decoder install state, long jobs |

## Hunting loop

1. `station_open` with a `task` tag; check `station_status` capabilities.
2. `survey` for an inventory, or `scan_band` then work signal by signal.
3. Read tags first: `possible_spur` (28.8 MHz harmonic), `overload` (ADC clipped: intermod risk), `carrier`, `bursty` (one scan may have missed most of it).
4. `classify_signal` before `decode`; quote its matched and mismatched evidence, not just the name.
5. Only `confirmed: true` is proof (CRC, AX.25 FCS, callsign-bearing text). A classification is a ranked hypothesis.
6. `unidentified` is a valid answer: report the measured features (`analyze_signal`) instead of guessing.

## Reading classifications

- Voice modes are identified only when the demodulated audio is speech-like; `voice_mode` tells AM from FM from SSB.
- A mode far outside its usual bands can be a candidate but never the identification.
- `possibly_several_signals`: the analysis span held more than one signal (crowded CW): treat features as mixed.
- Audio-only sources (OpenWebRX) give degraded features; VHF through NFM audio says little about the RF.
- Continuous 4-FSK 4800 Bd fits P25, YSF and DMR repeaters alike; `decode(decoder=dsd-fme)` can show which (it is experimental: its talkgroup/source IDs are evidence, not a confirmation).

## Many signals at once: bandwidth vs signal type

Each decode needs an RF span set by its mode: FT8/RTTY/PSK31 about 3.5 kHz on the dial's sideband,
CW 1 kHz, APRS/NFM ~16 kHz, WFM ~200 kHz. Signals share one capture when their combined span fits
the station's usable bandwidth (`usable_bandwidth_hz`) with the DC spike kept out of every channel:

- local dongle at 2.4 MS/s: ~1.9 MHz — e.g. the whole 2 m APRS/repeater/simplex area in one capture;
- KiwiSDR: a 12 kHz I/Q window — only signals within ~9 kHz (an FT8 sub-band and its neighbours);
- OpenWebRX: one server demodulator — always one signal at a time.

Run `decode_many(..., plan_only: true)` first to see the grouping, each group's RF span and capture
length, and the time estimate. If signals land in many groups, prefer a wider-band station for them,
or split them across stations. A group containing FT8 waits for the next 15 s slot and runs at least
15.5 s, so mixing slotted and unslotted modes makes the unslotted ones wait too.

## Multi-station

- Decode the same slot on two stations: start both `decode` calls with `wait_s: 0`, then poll `job_status`; then `correlate_signals`.
- SNRs in `compare_stations` are relative to each receiver's own floor, so they compare fairly across dB scales.

## Etiquette (public receivers)

KiwiSDRs and OpenWebRX servers are volunteers' hardware. At most 2 public stations at once; sessions end
after 30 min or 5 min idle. Open, do the task, `station_close`. Do not loop scans on a public receiver.
A KiwiSDR scan briefly holds a second slot for its waterfall. OpenWebRX tuning stays inside the server's
current profile: changing it would retune the SDR for every listener, so it is refused.

## Decoder quality

`decoder_status` lists each decoder's measured CER by SNR and what it was measured against.
Experimental decoders (Olivia, NAVTEX, PACTOR I) never mark a signal confirmed: report their text
as "experimental decode" and say which SNR range it is reliable in. Transcripts from `listen` are
machine transcription of radio audio: quote them as such.

## Publishing and location

- `dx_spot_post` publishes to the worldwide cluster under the user's callsign: always show the draft line and
  get an explicit yes first. It needs a confirmed decode of the call as evidence.
- `tdoa_locate` holds slots on several volunteer receivers at once: run it only when asked, and report the 50 %
  region size, not just the best point.

## JS8Call

JS8 decoding is the separate GPL plugin `plugins/listening-post-js8` (`pip install -e` it); the core stays MIT. Decoders `js8` (Normal, 15 s slots), `js8-fast` (10 s), `js8-turbo` (6 s), `js8-slow` (30 s); dials 1.842/3.578/7.078/10.130/14.078/18.104/21.078/24.922/28.078/50.318/144.178 MHz USB. A `decode` returns frames (12-character JS8 frames, CRC-12 checked, with JS8Call's own text); multi-frame messages need consecutive slots — `tools/js8_live.py` records and assembles them over hours. Experimental until checked against JS8Call off-air.

## Known limits

- CW decodes cleanly to about −9 dB SNR (2.5 kHz); RTTY and NAVTEX to −3 dB; PSK31 to −9 dB.
- RTL-SDRs cover 24–1766 MHz; an RTL-SDR Blog V4 (tuner R828D) also covers HF from 0.5 MHz (`hf=false` for other R828D dongles). Otherwise use KiwiSDR for HF. On HF keep gain near 20 dB with an active antenna.
- The spur map is only the 28.8 MHz harmonic list (no terminated-antenna calibration yet).
- Strong local FM stations overload the dongle; `scan_band` backs gain off per hop and reports it in `gain_backoffs`.
- LoRa is detected by dechirping, but not below the noise floor.
- No decoding of encrypted traffic. Intercept and disclosure laws vary (e.g. US ECPA for cellular).
