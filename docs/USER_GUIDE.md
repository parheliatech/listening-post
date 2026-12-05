# Listening Post — User's Guide

Listening Post is an MCP server that lets an AI agent run a radio receiving station. The agent can
open receivers (a local RTL-SDR, an RTL-SDR on another machine, or public KiwiSDR, OpenWebRX, WebSDR
and SpyServer receivers), scan bands, measure and classify signals, decode them, record audio, and
search a log of everything it found.

One rule runs through the whole design: **code measures and decodes; the agent interprets.** No
signal is ever "identified" by a language model guessing. A classification is a ranked hypothesis
with the measured evidence behind it, and a signal counts as *confirmed* only when a decoder produces
structurally valid output (a CRC, an AX.25 frame check, callsign-bearing text).

This guide covers installation, connecting the server to an agent, configuration, the concepts you
need, everyday workflows, and a reference for all 36 tools. For the design rationale see `SPEC.md`;
for build history and measured results see `PLANS.md`; the short agent-facing cheat sheet is
`skills/listening-post/SKILL.md`.

---

## Contents

1. [Installation](#1-installation)
2. [Connecting to an agent](#2-connecting-to-an-agent)
3. [Configuration](#3-configuration)
4. [Core concepts](#4-core-concepts)
5. [Receivers (stations)](#5-receivers-stations)
6. [Calibrating an RTL-SDR](#6-calibrating-an-rtl-sdr)
7. [Workflows](#7-workflows)
8. [Tool reference](#8-tool-reference)
9. [Decoders](#9-decoders)
10. [Data directory](#10-data-directory)
11. [Errors and troubleshooting](#11-errors-and-troubleshooting)
12. [Limits, etiquette and the law](#12-limits-etiquette-and-the-law)

---

## 1. Installation

### 1.1 Requirements

- Linux, Python ≥ 3.12 (developed on 3.14).
- For a local dongle: `rtl_tcp` from the rtl-sdr tools.
  - **RTL-SDR Blog V4 (R828D tuner):** install the rtl-sdr-blog fork of librtlsdr, not the distribution
    package. The stock driver does not drive the V4 correctly.
  - **RTL-SDR Blog V3 and generic R820T dongles:** the distribution package (`apt install rtl-sdr`) works.
- Nothing else is needed to try it: the simulator and recorded fixtures work with no hardware and no
  network.

### 1.2 Install the package

```bash
git clone https://github.com/parheliatech/listening-post.git
cd listening-post
python3 -m venv .venv
.venv/bin/pip install -e .            # core
.venv/bin/pip install -e '.[stt]'     # optional: speech-to-text in listen (faster-whisper)
.venv/bin/pip install -e '.[sat]'     # optional: satellite passes and Doppler captures (skyfield)
.venv/bin/pip install -e '.[dev]'     # optional: pytest
```

This installs the `listening-post` command at `.venv/bin/listening-post`.

Optional extras that are not pip extras:

| Feature | Install |
|---|---|
| JS8Call decoding (GPL-3.0 plugin) | `.venv/bin/pip install -e plugins/listening-post-js8` |
| Text translation (`translate_text`) | `.venv/bin/pip install argostranslate` plus a language model |
| External decoders | see [§9.2](#92-external-decoders) |

### 1.3 Check the install

```bash
.venv/bin/python -m pytest -q       # ~175 tests, no hardware or network, a few minutes
```

Then, from an agent, `decoder_status` lists every decoder and whether it is installed.

---

## 2. Connecting to an agent

The server speaks MCP over **stdio** (default) or **streamable HTTP**.

```bash
listening-post                                         # stdio
listening-post --transport streamable-http --host 127.0.0.1 --port 8765
```

### 2.1 Claude Code

Register it once, for your user, so it is available in every project. Run this from the repository
folder, so `$PWD` expands to the absolute path of the install:

```bash
claude mcp add -s user listening-post -- "$PWD/.venv/bin/listening-post"
```

Check with `claude mcp list`. Tools then appear as `mcp__listening-post__station_open` and so on.
Restart the Claude Code session after registering, and after changing `config.env` (the server reads
its configuration once, at start-up).

### 2.2 Hermes Agent and other skill-aware agents

Link the companion skill so the agent knows the hunting loop, etiquette and evidence rules. From the
repository folder:

```bash
ln -s "$PWD/skills/listening-post" ~/.hermes/skills/listening-post
```

and add the server to the agent's MCP configuration with the same command as above.

### 2.3 HTTP

For a client on another machine, run the HTTP transport and point the client at
`http://<host>:8765/mcp`. There is no authentication: bind to `127.0.0.1` or a trusted LAN only.

---

## 3. Configuration

Settings come from three places, highest priority first:

1. environment variables (so an MCP client's launch environment wins),
2. the config file `~/.config/listening-post/config.env` (or the path in `LP_CONFIG`),
3. built-in defaults.

The config file is `KEY=VALUE` lines; `#` starts a comment.

| Variable | Default | Meaning |
|---|---|---|
| `LP_QTH` | unset | Your location, `lat,lon` or a Maidenhead locator. Needed for satellite passes, nearest-receiver ranking, bearings, TDoA planning. |
| `LP_DATA_DIR` | `~/.local/share/listening-post` | Where recordings, images, logs and databases go ([§10](#10-data-directory)). |
| `LP_RTL_PPM` | `0` | Crystal correction for any RTL-SDR without its own entry below. |
| `LP_RTL_PPM_BY_DONGLE` | empty | Per-dongle crystal corrections, e.g. `local:0=2,192.168.1.50:1234=-4` ([§6](#6-calibrating-an-rtl-sdr)). |
| `LP_RTL_TCP` | `rtl_tcp` | Path to the `rtl_tcp` binary used for local dongles. |
| `LP_STT_MODEL` | `base` | Whisper model for speech-to-text (`tiny`, `base`, `small`, …). |
| `LP_MAX_STATIONS` | `6` | Most stations open at once. |
| `LP_MAX_PUBLIC_STATIONS` | `2` | Most public-receiver stations open at once. |
| `LP_PUBLIC_SESSION_CAP_S` | `1800` | A public-receiver session is closed after this many seconds. |
| `LP_PUBLIC_IDLE_S` | `300` | …or after this long without a tool touching it. |
| `LP_MAX_TOOL_BLOCK_S` | `55` | Longest a tool call blocks before handing back a job handle. |
| `QRZ_USER`, `QRZ_KEY` | unset | QRZ XML subscription for licence lookups. The key is never logged or returned. |
| `DX_CALLSIGN` | unset | Your callsign. DX spot posting is disabled until it is set. |

Example:

```ini
# ~/.config/listening-post/config.env
LP_QTH=32.25,-110.95
LP_RTL_PPM=0
LP_RTL_PPM_BY_DONGLE=local:0=2,192.168.1.50:1234=-4
DX_CALLSIGN=N0CALL
```

---

## 4. Core concepts

### 4.1 Handles

Everything is addressed by short handles instead of global state:

| Handle | Is | Comes from |
|---|---|---|
| `st-N` | a station: one open receiver with its own buffer and tuning | `station_open` |
| `sig-N` | a detected signal | `scan_band`, `survey`, `compare_stations` |
| `ev-N` | an event in the log (analysis, decode, recording, calibration…) | most tools |
| `job-N` | a long-running operation | any tool that may take more than ~55 s |

There is no "current radio": every tool that touches a receiver takes a station handle, so several
receivers can work side by side.

### 4.2 Jobs

Scans, surveys, decodes, recordings and calibrations can take longer than a tool call should block.
Those tools take `wait_s`. If the work finishes within `wait_s` (default about 55 s) you get the
result directly; otherwise you get a `job-N` handle. Then:

- `job_status(job, wait_s=30)` waits up to 30 s and returns progress or the result;
- `job_cancel(job)` stops it at its next checkpoint;
- `job_status()` with no job lists recent jobs.

Pass `wait_s: 0` to start something and return immediately, e.g. to run decodes on two stations in
the same FT8 slot.

### 4.3 The event log

Every station open/close, detection, analysis, classification, decode, recording, calibration and
correlation is written to an SQLite event table (`events.sqlite`). `log_search` queries it by kind,
station, frequency range, time, text or confirmation; `log_search(handle="ev-42")` returns one event
in full. Correlation between stations is a query over this log, so decode on each station first.

### 4.4 Evidence levels

| Level | Means | Where you see it |
|---|---|---|
| Detection | energy above the noise floor | `scan_band` signals |
| Features | measured properties (bandwidth, tones, symbol rate, envelope…) | `analyze_signal` |
| Classification | ranked candidate modes with matched/mismatched evidence | `classify_signal` |
| **Confirmed** | a stable decoder produced valid output | `confirmed: true` on decodes and signals |

`unidentified: true` is a legitimate answer. Report the measured features rather than a guess.
Experimental decoders never mark a signal confirmed.

### 4.5 Frequencies and modes

Frequencies can be numbers in Hz (`14074000`) or strings (`"14.074 MHz"`, `"433.92M"`, `"7074 kHz"`).
Modes: `AM`, `NFM`, `WFM`, `USB`, `LSB`, `CW`, `IQ` (and `SAM`, treated as AM). If you omit the mode,
the band plan picks a sensible one.

---

## 5. Receivers (stations)

Open a receiver with `station_open(kind, params, task)`. `task` is a free-text tag saved with every
event from that station, which makes `log_search` easier later.

| Kind | What it is | Provides | Key params |
|---|---|---|---|
| `sim` | synthetic multi-signal scene | I/Q | `sample_rate`, `seed`, `noise_db`, `center_hz` |
| `file` | replay a cu8 / cs16 / cf32 I/Q file or a 12 kHz WAV | I/Q or audio | `path` (a `.json` sidecar supplies centre and rate), `center_hz`, `sample_rate`, `fmt`, `loop` |
| `rtl_tcp` | an RTL-SDR, local or remote | I/Q up to 2.4 MS/s, 24–1766 MHz (V4: from 0.5 MHz) | see below |
| `kiwisdr` | public KiwiSDR (HF, 0–30 MHz) | 12 kHz I/Q with GPS timestamps, audio, wideband waterfall | `url`, or `host` + `port`; `password` |
| `openwebrx` | public OpenWebRX | audio + FFT of the server's current profile | `url` |
| `spyserver` | public Airspy SpyServer | I/Q window inside the server's tuned band | `host`, `port` (5555), `min_rate` |
| `websdr` | PA3FWM-style WebSDR | 8 kHz audio only | `url` |

Always check `station_status` after opening: it reports what the source can actually do (I/Q vs audio
vs FFT, frequency range, gain steps, usable bandwidth), its health (dropped samples, clipping), GPS
state, and time left on public sessions. Close stations with `station_close` when done.

### 5.1 A local RTL-SDR

```json
station_open(kind="rtl_tcp", params={"gain_db": 40.2}, task="2m survey")
```

The server starts and manages its own `rtl_tcp` process for the dongle (`managed: true` is the
default). `device_index` picks a dongle when several are plugged in. Only one station can own a
physical dongle at a time; a second open returns `device_busy`.

Gain: manual gain snaps to the tuner's steps (0–49.6 dB). Strong local FM broadcast easily overloads
the 8-bit ADC; `scan_band` backs gain off per hop when it sees clipping and reports it in
`gain_backoffs`.

### 5.2 An RTL-SDR on another machine (Raspberry Pi, etc.)

Run `rtl_tcp` on the remote machine (or anything that serves the rtl_tcp protocol), then:

```json
station_open(kind="rtl_tcp",
             params={"managed": false, "host": "192.168.1.50", "port": 1234, "gain_db": 40.2})
```

`managed: false` means "connect to an existing server, don't start one". The source reads the tuner
type from the server's greeting (`station_status` shows e.g. `R828D` for a V4). Everything works as
for a local dongle; throughput over the LAN is fine for 2.4 MS/s.

On the remote side, bind `rtl_tcp` to the LAN address (`rtl_tcp -a 0.0.0.0 -p 1234`). rtl_tcp serves
one client at a time and has no authentication, so keep it on a trusted network.

### 5.3 Public receivers

`find_receivers` lists public KiwiSDR, OpenWebRX and WebSDR receivers, nearest first:

```json
find_receivers(freq="7.074 MHz", kind="kiwisdr", free=true, limit=5)
```

then open one with its `url`. These are volunteers' hardware: see [§12.1](#121-public-receivers).

Notes per kind:

- **KiwiSDR** is the HF workhorse. Its I/Q window is only 12 kHz wide, so it decodes one signal (or a
  cluster within ~9 kHz) at a time, but `scan_band` uses its 0–30 MHz waterfall and covers a whole HF
  band in seconds. A scan briefly holds a second slot for the waterfall.
- **OpenWebRX** gives demodulated audio only, inside the server's current profile. Tuning outside that
  profile is refused, because changing it would retune the SDR for every listener. Features computed
  from audio are flagged `degraded: audio_only`.
- **WebSDR** gives 8 kHz audio only.
- **SpyServer** gives real I/Q, but only inside the band the server owner has tuned; no device
  control unless the server grants it.

### 5.4 HF on an RTL-SDR Blog V4

The V4 has a built-in upconverter that its driver switches in below 28.8 MHz, so it receives HF from
0.5 MHz with no extra hardware. When the tuner reports itself as an R828D, the station's coverage
starts at 0.5 MHz instead of 24 MHz, and `scan_band`, `decode`, `survey` and the other tools accept HF
frequencies. `station_status` notes it under `notes`.

- The host running `rtl_tcp` must use the rtl-sdr-blog driver; the stock librtlsdr does not switch the
  upconverter.
- Other dongles with an R828D tuner have no upconverter. Open them with `"hf": false`. Conversely
  `"hf": true` forces HF coverage on any tuner (e.g. a dongle behind an external upconverter).
- An HF antenna, especially an amplified active one such as a mini-whip, delivers far more total
  signal than a VHF antenna. Start around 20 dB gain and watch `last_clip_ratio`: on one V4 with an
  amplified mini-whip, 19.7 dB was clean on 40 m and 20 m, while 25 dB and up clipped.

---

## 6. Calibrating an RTL-SDR

Cheap dongle crystals are off by a few parts per million (ppm). At 162 MHz, 1 ppm is 162 Hz; at
1090 MHz it is over 1 kHz. Most decoders tolerate that, but narrow modes, satellite Doppler work and
TDoA benefit from correction.

### 6.1 Measure and save

```json
station_open(kind="rtl_tcp", params={})          -> st-1
// let the dongle run for ~10 minutes so the crystal warms up
station_calibrate(station="st-1", persist=true)  -> job, then job_status
```

`station_calibrate` tunes to reference carriers, measures their offsets and computes the dongle's
error:

- `refs` omitted: North American ATSC digital-TV pilot tones; if fewer than three are heard, NOAA
  Weather Radio channels.
- `refs: ["162.400 MHz", ...]`: carriers you know are accurate.
- `apply` (default true) sets the whole-ppm correction on the open station and re-measures the
  strongest references, reported as `check_after_apply_hz`.
- `persist: true` saves the value for **this dongle only** in the config file.

Each run is appended to `calibration.jsonl` with the dongle and tuner. `drift_since_last_ppm` compares
with that dongle's previous run. Recheck monthly, or whenever a known signal looks off frequency.

### 6.2 Per-dongle values

Each dongle is identified by where it is connected:

| Dongle | Key |
|---|---|
| local, managed | `local:<device_index>` (usually `local:0`) |
| remote rtl_tcp server | `<host>:<port>` exactly as passed to `station_open` |

When a station opens without a `ppm` param, it takes the dongle's entry in `LP_RTL_PPM_BY_DONGLE`,
else `LP_RTL_PPM`. `station_status` shows `dongle`, `ppm` and `ppm_from` (`params`,
`LP_RTL_PPM_BY_DONGLE` or `LP_RTL_PPM`), so you can see which applied.

Caveats: the key follows the address, not the hardware. If you swap dongles between USB slots or
machines, or reach a Pi by hostname instead of IP, recalibrate or edit the entry.

Sign convention: if a known carrier shows up **x** ppm high, the correction is **−x**. A positive ppm
setting moves received signals up in frequency.

---

## 7. Workflows

### 7.1 The hunting loop

1. `station_open` with a `task` tag; read `station_status`.
2. `survey` for an inventory, or `scan_band` and work signal by signal.
3. Read the tags first:
   - `possible_spur`: on a 28.8 MHz clock harmonic; probably the dongle itself;
   - `overload`: the ADC clipped during that hop, so intermodulation products are possible;
   - `carrier`: steady unmodulated tone;
   - `bursty`: intermittent; one scan may have missed most of it.
4. `classify_signal` before `decode`, and quote its matched and mismatched evidence, not just the name.
5. `decode`. Only `confirmed: true` is proof.
6. If nothing fits, `analyze_signal` and report the features.

### 7.2 Survey a band in one call

```json
survey(station="st-1", start="144 MHz", stop="148 MHz", budget_s=180, decode_top=3)
```

Scans the range, measures and classifies every signal (strongest first, up to `max_signals`), tries
decoders on the most confident ones, and returns an inventory: class, top candidates, confirmation and
decode excerpts per signal. It always returns a job when the budget exceeds `wait_s`.

### 7.3 Decode many signals with few captures

A local dongle at 2.4 MS/s sees about 1.9 MHz of usable spectrum at once. `decode_many` groups
signals whose decode spans fit together into one capture, each with its own channel:

```json
decode_many(station="st-1", freqs=["144.390 MHz", "145.825 MHz"], plan_only=true)
```

`plan_only` returns the grouping, each group's span and capture length, and a time estimate without
capturing. Then run it without `plan_only`. Spans per mode: FT8/RTTY/PSK31 ~3.5 kHz, CW 1 kHz,
APRS/NFM ~16 kHz, WFM ~200 kHz. A group containing FT8 waits for the next 15 s slot, so mixing slotted
and unslotted modes makes the unslotted ones wait too.

### 7.4 HF digital modes (FT8, WSPR, JS8, CW, RTTY, PSK31)

An RTL-SDR Blog V4 covers HF itself (see [§5.4](#54-hf-on-an-rtl-sdr-blog-v4)). Other dongles start at
24 MHz, so use a KiwiSDR for HF below that:

```json
find_receivers(freq="14.074 MHz", free=true)
station_open(kind="kiwisdr", params={"url": "http://..."})          -> st-2
decode(station="st-2", freq="14.074 MHz", decoder="ft8")
```

FT8 accepts the dial frequency and waits for the next 15 s slot; WSPR waits for the next even minute;
JS8 (with the plugin) has `js8`, `js8-fast`, `js8-turbo` and `js8-slow` submodes. 10 m and 6 m are in
the dongle's range.

### 7.5 Aircraft and ships

| Signal | Decoder | Capture |
|---|---|---|
| ADS-B (1090 MHz) | `readsb` | aircraft merged per ICAO address; CRC-24 checked |
| ACARS (VHF) | `acarsdec` | every channel 130.025–131.725 MHz in one capture; resends collapsed with `repeats` |
| VDL Mode 2 | `dumpvdl2` | 136.650–136.975 MHz in one capture; each frame gets a `ground_station` (airport, city, position) |
| AIS (162 MHz) | `ais-catcher` | both channels in one capture, merged per MMSI |

ACARS and VDL2 decode CPDLC (FAA Data Comm, FANS-1/A, ATN) and ADS-C into an `atc` field: direction,
ground station, aircraft and the message elements.

```json
decode(station="st-1", freq="136.975 MHz", decoder="dumpvdl2", duration_s=120)
```

### 7.6 Listening and speech

```json
listen(station="st-1", freq="162.400 MHz", mode="NFM", duration_s=20, transcribe="auto")
```

Writes a WAV to the data directory with level statistics. With the `stt` extra installed, speech is
transcribed with Whisper (voice-activity and hallucination filtering); `translate=true` adds an English
translation. Quote transcripts as machine transcription of radio audio, not verbatim.

### 7.7 Comparing and correlating receivers

- `compare_stations(["st-1","st-2"], start, stop)` scans the same range on each and lines up who hears
  what. SNR is relative to each receiver's own noise floor, so it compares fairly.
- `correlate_signals(["st-1","st-2"])` links what the stations decoded: the same FT8 message in the
  same slot (or the same decoded text) is one transmission heard twice, with per-station SNR. To decode
  the same slot on two stations, start both `decode` calls with `wait_s: 0`, then poll `job_status`.

### 7.8 Satellites

Needs `LP_QTH` and the `sat` extra.

```json
sat_passes(satellite="iss-aprs-uhf", hours=24)
sat_capture(station="st-1", satellite="iss-aprs-uhf")       -> job (waits for AOS, ≤ 3 h ahead)
```

Known keys: `iss-aprs`, `iss-aprs-uhf`, `iss-voice`, `so-50`, `noaa-15`, `noaa-18`, `noaa-19`,
`meteor-m2-3`, or any Celestrak name. The capture is recorded in chunks, each retuned for Doppler, and
chunks are decoded as they go when the downlink has a decoder (ISS APRS → `afsk1200`). The whole pass
is kept as a WAV.

### 7.9 Who's on the air? Lookups and spots

| Question | Tool |
|---|---|
| What is this frequency usually used for? | `identify_frequency` (a prior, not evidence) |
| Who is this callsign, where, which bearing? | `lookup_callsign`, `great_circle` |
| What's being spotted on 20 m FT8? | `dx_spots(band="20m", mode="FT8")` |
| Who heard K1ABC in the last 15 min? | `psk_reports(callsign="K1ABC")` |
| Is K1ABC really on the air? | `dx_consensus` — our confirmed decodes + cluster + PSKReporter |

Posting a spot is a two-step, human-confirmed action:

1. `dx_spot_draft(call, freq)` needs `DX_CALLSIGN` and a confirmed decode of that call within 3 kHz in
   the last 30 minutes. It sends nothing and returns a draft handle.
2. Show the draft to the user. Only after an explicit yes: `dx_spot_post(draft, confirm=true)`. It is
   rate-limited (1 per 5 min, 10 per day) and read back from DX Summit to verify it appeared.

### 7.10 Locating a transmitter (TDoA)

Only on explicit request: it holds slots on several volunteer KiwiSDRs at once.

```json
tdoa_plan(freq="10 MHz", near="DM42")                   // picks 3–6 GPS-locked, TDoA-enabled Kiwis
tdoa_locate(freq="10 MHz", plan=<plan>, seconds=15)     // records, solves, maps
tdoa_solve(capture_path=..., bbox=[...])                // re-solve offline, contacts nobody
```

Returns the most likely point, the 50 % and 90 % region sizes, per-pair delays, and paths to a PNG
heat map and GeoJSON. Report the 50 % region size, not only the best point. A bare carrier cannot be
timed; the signal needs modulation. There is a 10-minute cooldown between runs.

### 7.11 Long unattended recordings (JS8 on 10 m)

The JS8 plugin ships two scripts for hours-long watches:

```bash
# record 28.065–28.089 MHz gap-free to hourly float16 I/Q files
.venv/bin/python plugins/listening-post-js8/tools/rec10m.py START_EPOCH STOP_EPOCH
# decode and assemble JS8 messages from those files as they are written
.venv/bin/python plugins/listening-post-js8/tools/js8_live.py START_EPOCH STOP_EPOCH
```

Results go to `<data dir>/js8/` (`frames.jsonl`, `messages.jsonl`, `messages.csv`, `stations.json`)
and one `decode` event per message. `rec10m.py` uses the local dongle; it tunes 150 kHz off the band
to keep RTL-SDR V4 upconverter spurs out of the passband.

---

## 8. Tool reference

Parameters marked `wait_s` follow the job rules in [§4.2](#42-jobs). "target" means a `sig-N` handle,
or `station` + `freq` instead.

### 8.1 Stations

| Tool | Parameters | Does |
|---|---|---|
| `station_open` | `kind`, `params`, `task` | Open a receiver ([§5](#5-receivers-stations)); returns its status with handle `st-N`. |
| `station_status` | `station` | Capabilities, health, GPS, public-session timers, ppm and its source. |
| `station_list` | — | Open stations with tuning and remaining public time. |
| `station_close` | `station` | Close and release the receiver. |
| `station_calibrate` | `station`, `refs`, `apply`, `persist`, `wait_s` | RTL-SDR crystal error in ppm ([§6](#6-calibrating-an-rtl-sdr)). |

### 8.2 Control

| Tool | Parameters | Does |
|---|---|---|
| `tune` | `station`, `freq`, `mode`, `bandwidth` | Set frequency and mode. On I/Q sources the hardware centre is offset so the signal avoids the DC spike. |
| `set_dsp` | `station`, `gain_db`, `agc`, `nb`, `dnr`, `notch`, `squelch_db` | Receiver settings; unsupported fields are listed under `unsupported`. |

### 8.3 Finding and understanding signals

| Tool | Parameters | Does |
|---|---|---|
| `scan_band` | `station`, `start`, `stop`, `dwell_s`, `rbw_hz`, `snr_min_db`, `wait_s` | Detect signals: centre, `bw99_hz`, mean/peak SNR, duty, bursts, tags, decoder hints. |
| `analyze_signal` | target, `bandwidth`, `capture_s`, `wait_s` | Measure features from I/Q: bandwidth, carrier, sidebands, envelope, bursts, FSK tones/shift, symbol rate, PSK order, OFDM, chirp, speech. |
| `classify_signal` | target, `bandwidth`, `analysis`, `capture_s`, `wait_s` | Top-3 modes from the 66-mode signature database, with matched/mismatched evidence; `unidentified` when nothing is confident. |
| `suggest_decoders` | target | Ranked decoders with install state; no capture. |
| `identify_frequency` | `freq` | Band plan, named channels, digital sub-bands. |

### 8.4 Decoding and recording

| Tool | Parameters | Does |
|---|---|---|
| `decode` | target, `decoder`, `duration_s`, `dial`, `wait_s` | Decode one signal; `auto` picks from the classification and band plan. |
| `decode_many` | `station`, `targets` or `freqs`, `decoder`, `duration_s`, `plan_only`, `wait_s` | Several signals in as few captures as possible. |
| `survey` | `station`, `start`, `stop`, `budget_s`, `decode_top`, `max_signals`, `dwell_s`, `snr_min_db`, `wait_s` | Scan → classify → decode → inventory. |
| `listen` | `station`, `freq`, `mode`, `duration_s`, `bandwidth`, `transcribe`, `language`, `translate`, `wait_s` | Record demodulated audio; optional transcript and translation. |
| `sat_passes` | `satellite`, `hours`, `min_elev_deg`, `near` | Upcoming passes. |
| `sat_capture` | `station`, `satellite`, `aos`, `los`, `chunk_s`, `near`, `wait_s` | Doppler-tracked pass recording with per-chunk decoding. |

### 8.5 Several receivers

| Tool | Parameters | Does |
|---|---|---|
| `compare_stations` | `stations`, `start`, `stop`, `dwell_s`, `snr_min_db`, `wait_s` | Same range on several receivers, side by side. |
| `correlate_signals` | `stations`, `window_s`, `freq_tol_hz` | Same transmission heard by several stations (from the log). |
| `tdoa_plan` | `freq`, `near`, `receivers`, `radius_km` | Choose KiwiSDRs for TDoA; connects to none. |
| `tdoa_locate` | `freq`, `near`, `plan`, `seconds`, `truth`, `wait_s` | GPS-timed location. Explicit request only. |
| `tdoa_solve` | `capture_path`, `bbox`, `step_deg`, `model_sigma_us`, `truth` | Re-solve a saved capture offline. |

### 8.6 Lookups and the outside world

| Tool | Parameters | Does |
|---|---|---|
| `find_receivers` | `freq`, `near`, `kind`, `gps`, `tdoa`, `free`, `text`, `limit`, `ping`, `refresh` | Public receivers, nearest first (list cached 1 h). |
| `lookup_callsign` | `call`, `online` | DXCC/zones offline; licence record from QRZ, HamDB or Callook; bearing from `LP_QTH`. |
| `great_circle` | `to`, `frm` | Short/long-path bearing and distance. |
| `dx_spots` | `band`, `call`, `mode`, `limit` | DX Summit spots (read-only, cached 60 s). |
| `psk_reports` | `callsign`, `role`, `minutes`, `mode`, `limit` | PSKReporter reports (cached 5 min). |
| `dx_consensus` | `callsign`, `minutes`, `band` | Own decodes + cluster + PSKReporter agreement. |
| `dx_spot_draft` | `call`, `freq`, `comment`, `evidence` | Prepare a spot; sends nothing. |
| `dx_spot_post` | `draft`, `confirm` | Publish after the user has approved the draft. |
| `translate_text` | `text`, `source`, `target` | Local text translation (Argos); nothing leaves the machine. |

### 8.7 Log, decoders and jobs

| Tool | Parameters | Does |
|---|---|---|
| `log_search` | `kind`, `station`, `f_min`, `f_max`, `since_s`, `text`, `confirmed`, `limit`, `handle` | Query the event log. |
| `decoder_status` | — | Every decoder with stability, measured quality, install state and hints; STT and translation backends. |
| `job_status` | `job`, `wait_s` | Progress or result; no job lists recent jobs. |
| `job_cancel` | `job` | Stop a job at its next checkpoint. |

---

## 9. Decoders

### 9.1 Built in

| Decoder | Modes | Stability | Measured |
|---|---|---|---|
| `ft8` | FT8 | stable | 0 false decodes on the ft8_lib reference set; 100 % at ≥ +15 dB |
| `wspr` | WSPR | stable | to −25 dB synthetic, verified off-air |
| `cw` | Morse, adaptive speed | stable | error-free to −9 dB SNR (2.5 kHz) at 12–30 WPM |
| `rtty` | ITA2 45.45/50 Bd | stable | clean to −3 dB |
| `psk31` | BPSK31 | stable | clean to −9 dB |
| `afsk1200` | Bell 202 / AX.25 (APRS) | stable | FCS checked |
| `olivia` | Olivia 8/250, 16/500, 32/1000 | experimental | −12 / −12 / −9 dB |
| `navtex` | SITOR-B / NAVTEX with message parser | experimental | −3 dB |
| `pactor1` | PACTOR I | experimental | −3 dB |
| `js8`, `js8-fast`, `js8-turbo`, `js8-slow` | JS8Call (plugin, GPL-3.0) | experimental | CRC-12 checked |

`decoder_status` gives the current figures and what they were measured against.

### 9.2 External decoders

Used when installed and on `PATH`; otherwise `decode` returns `decoder_missing` with an install hint.
All are fed I/Q from the station's buffer, so none needs its own access to the dongle.

| Decoder | Covers | Install |
|---|---|---|
| `multimon-ng` | POCSAG, FLEX, EAS/SAME, DTMF, AFSK | `apt install multimon-ng` |
| `direwolf` | APRS / AX.25 | `apt install direwolf` |
| `rtl_433` | ISM-band sensors (433/915 MHz) | `apt install rtl-433` |
| `readsb` | ADS-B 1090 MHz | build from source |
| `ais-catcher` | AIS | build from source |
| `acarsdec` | ACARS (f00b4r0 fork, with libacars) | build from source |
| `dumpvdl2` | VDL Mode 2 (with libacars) | build from source |
| `dsd-fme` | DMR, P25, NXDN, YSF, D-STAR IDs (experimental; never confirms) | build from source |

Source builds can live in `~/.local` (no root needed) as long as the binaries are on the server's
`PATH`.

---

## 10. Data directory

Default `~/.local/share/listening-post/` (`LP_DATA_DIR`):

| Path | Holds |
|---|---|
| `events.sqlite` | the event log |
| `directory.sqlite` | public-receiver directory cache |
| `lookups.sqlite` | callsign lookup cache |
| `calibration.jsonl` | one line per calibration run (ppm, spread, references used, dongle, tuner) |
| `audio/` | WAVs from `listen` and satellite passes |
| `iq/` | I/Q recordings with `.json` sidecars (the 10 m and satellite `.c16` files are float16, read by the JS8 tools, not by `kind="file"`) |
| `images/` | waterfalls, spectra, TDoA maps |
| `captures/` | saved decoder output and TDoA captures |
| `spurmaps/` | per-device spur maps |
| `js8/` | JS8 frames, messages and station lists from the long-watch tools |
| `tle.txt` | Celestrak orbital elements (refreshed at most daily) |

Any cu8, cs16 or cf32 I/Q file with a `.json` sidecar can be reopened as a station
(`station_open(kind="file", params={"path": ...})`) and scanned, classified and decoded exactly like
a live receiver. It loops by default.

---

## 11. Errors and troubleshooting

Errors come back as a typed code with a hint:

| Code | Means | Usually |
|---|---|---|
| `bad_freq` | frequency string not understood, or out of the source's range | check units; a dongle covers 24–1766 MHz (a V4 from 0.5 MHz) |
| `bad_param` | a missing or invalid parameter | read the tool's description |
| `not_found` | unknown handle | the station was closed (public sessions time out) or the handle is from another server run |
| `source_unsupported` | the receiver kind or its software isn't available | install `rtl_tcp`, check the URL |
| `capability_missing` | this source can't do that (e.g. I/Q work on an audio-only source) | use an I/Q source |
| `device_busy` | the dongle is owned by another station or program | close the other station, or the other SDR program |
| `decoder_missing` | decoder not installed | install it ([§9.2](#92-external-decoders)) |
| `etiquette_limit` | public-receiver or station limits reached | close a station |
| `upstream_unavailable` | can't reach the receiver or service | network, or the receiver is full/offline |

Common problems:

- **Tools don't appear in the agent.** The server isn't registered, or the session started before it
  was. Run `claude mcp list`; register it ([§2.1](#21-claude-code)) and start a new session.
- **Config changes have no effect.** The server reads `config.env` only at start-up. Restart the agent
  session (or the HTTP server).
- **`device_busy` on a local dongle** but no station is open: another program (an `rtl_tcp`,
  `rtl_fm`, a GUI SDR) has the USB device. `rtl_test -t` shows whether it is free.
- **Remote rtl_tcp won't connect.** Check the port is open (`nc -z host 1234`) and that `rtl_tcp` is
  bound to the LAN address, not 127.0.0.1. It accepts one client at a time.
- **V4 behaves oddly (no signal, wrong frequencies, HF missing).** The host is using the stock
  librtlsdr. Install the rtl-sdr-blog driver.
- **Everything looks shifted in frequency.** Calibrate ([§6](#6-calibrating-an-rtl-sdr)) and check
  `ppm_from` in `station_status` to see which value applied.
- **Lots of signals in the FM band, odd products elsewhere.** Overload: lower `gain_db`, look for
  `overload` tags, consider an FM-band notch filter.
- **Signals exactly at the tuned centre.** That's the DC spike; `tune` and the decoders keep signals
  away from it, but raw spectra will show it.
- **KiwiSDR disconnects.** Public sessions end after 30 minutes or 5 minutes idle; the receiver may
  also limit session time or reject API clients.

---

## 12. Limits, etiquette and the law

### 12.1 Public receivers

KiwiSDRs and OpenWebRX servers are run by volunteers. Listening Post identifies itself as
`listening-post`, allows at most two public stations at once, ends sessions after 30 minutes or 5
minutes idle, rate-limits directory pings, and leaves out receivers whose operators disallow API
clients. On your side: open, do the task, `station_close`. Don't loop scans on a public receiver, and
run TDoA only when someone actually wants a location.

### 12.2 Known technical limits

- RTL-SDRs cover 24–1766 MHz; an RTL-SDR Blog V4 also covers HF from 0.5 MHz. Otherwise use a KiwiSDR
  for HF.
- The spur map is only the 28.8 MHz harmonic list (no terminated-antenna calibration yet).
- Overlapping adjacent signals (e.g. two FM stations 200 kHz apart) can be detected as one.
- LoRa is detected by dechirping, but not below the noise floor.
- Voice detection is DSP-only (no neural VAD).
- Experimental decoders are measured only against synthetic references; their output is evidence,
  not confirmation.

### 12.3 Legal and privacy

- No attempt is made to decode encrypted traffic.
- Intercept and disclosure laws vary by country (in the US, for example, the ECPA covers cellular
  and some other services). Receiving may be legal where repeating what you heard is not.
- Radio content stays on your machine: speech-to-text and translation are local, and no cloud
  backend is enabled. The only outbound writes are DX spots, which need your callsign, a confirmed
  decode as evidence, and your explicit approval of each draft.
