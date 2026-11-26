---
name: listening-post
description: Use when operating radio receivers through the listening-post MCP server — scanning bands, finding and identifying signals, decoding FT8/APRS/CW/RTTY/PSK31, recording audio, or searching the signal log.
version: 1.0.0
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
| `station_open(kind, params, task)` | `sim` (synthetic scene, no hardware), `file` (`{path}`; `.json` sidecar supplies centre/rate), `rtl_tcp` (local dongle; `{gain_db}`), `kiwisdr` (`{url}`) → `st-N` |
| `station_status(st)` | capabilities (I/Q vs audio vs wideband FFT, range, gains), health, GPS, public-session timers |
| `tune(st, freq, mode, bandwidth)` | modes AM NFM WFM USB LSB CW IQ; freq as Hz or `'7.074 MHz'` |
| `set_dsp(st, gain_db \| agc)` | unsupported fields come back under `unsupported` |
| `scan_band(st, start, stop, dwell_s, rbw_hz, snr_min_db)` | signals with `sig-N` handles, centre, `bw99_hz`, SNR, duty, bursts, tags, decoder `hints` |
| `identify_frequency(freq)` | band plan, named channels, FT8/FT4/PSK31 sub-bands, prior confirmed decodes — a prior only |
| `decode(target=sig-N \| station+freq, decoder)` | `auto`, `ft8`, `cw`, `rtty`, `psk31`, `afsk1200`; FT8 waits for the next 15 s slot |
| `listen(st, freq, mode, duration_s)` | WAV in the data dir + level stats |
| `log_search(kind, f_min, f_max, since_s, text, confirmed, handle)` | the event log; `handle=sig-N` for one event in full |
| `decoder_status()` | install state + hints (dsd-fme, multimon-ng, rtl_433, … are not wired yet) |
| `job_status(job, wait_s)`, `job_cancel(job)` | calls that outlast ~55 s return `job-N` |

## Hunting loop

1. `station_open` with a `task` tag. Check `station_status` capabilities before choosing tools.
2. `scan_band` a sensible span: HF sub-band ≤ 300 kHz on KiwiSDR (waterfall, ~4 s); VHF/UHF on the dongle hops 2.4 MHz at a time (~1 s per hop at 0.5 s dwell). Use `dwell_s` ≥ the expected burst period for intermittent signals (APRS ~ minutes, ISM sensors 30–60 s).
3. Read the tags before believing a detection:
   - `possible_spur` — sits on a 28.8 MHz harmonic of the RTL crystal; confirm by retuning or with another station.
   - `overload` — the ADC clipped even after gain back-off; strong-signal intermod can create false signals. Narrow the span or lower gain.
   - `carrier` — steady and unmodulated: a beacon, birdie or idle transmitter.
   - `bursty` — duty < 0.6; one scan may have caught only part of it.
4. Form a hypothesis from `bw99_hz`, duty, `hints` and `identify_frequency`, then test it with `decode`.
5. Only `confirmed: true` is evidence (CRC, AX.25 FCS, or callsign-bearing text from a stable decoder). Otherwise report the features and say *unidentified*.

## Hypothesis cues (Phase 1: band plan + bandwidth only)

| Observation | Try |
|---|---|
| 0–3 kHz above an FT8 dial (7.074, 14.074 … MHz), several narrow signals | `decode decoder=ft8` with the dial |
| ~100 Hz, keyed (bursty), HF | `cw` |
| ~250–400 Hz, steady, two peaks 170 Hz apart | `rtty` (dial = centre − 2210 Hz) |
| ~60 Hz, steady, near 14.070 / 7.070 | `psk31` |
| 144.39 / 144.80 / 145.825 MHz, ~12 kHz, bursty | `afsk1200` (APRS); dwell long enough to catch a packet |
| 88–108 MHz, 130–400 kHz wide | broadcast FM; ~400 kHz envelopes are HD-Radio hybrids |
| 162.40–162.55 MHz, steady NFM | NOAA weather radio; `listen` |
| 433.92 MHz, bursty, a few kHz | ISM device; rtl_433 adapter not wired yet — report features |

Signal classification (`analyze_signal`, `classify_signal`) arrives in Phase 2; until then do not label a
signal by mode from its shape alone.

## Etiquette (public receivers)

KiwiSDRs are volunteers' hardware. At most 2 public stations at once; sessions end after 30 min or 5 min
idle. Open, do the task, `station_close`. Do not loop scans on a public receiver.

## Known limits

- CW decoding is weak below about −3 dB SNR; RTTY degrades below −3 dB.
- The dongle covers 24–1766 MHz; use KiwiSDR for HF.
- The spur map is only the 28.8 MHz harmonic list (no terminated-antenna calibration yet).
- Strong local FM stations overload the dongle; `scan_band` backs gain off per hop and reports it in `gain_backoffs`.
- No decoding of encrypted traffic. Intercept and disclosure laws vary (e.g. US ECPA for cellular).
