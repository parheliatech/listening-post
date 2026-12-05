# Listening Post

An [MCP](https://modelcontextprotocol.io) server that lets an AI agent run a radio receiving station.
The agent can open receivers, scan bands, measure and classify signals, decode them, record audio,
and search a log of everything it has found.

Receivers can be a local RTL-SDR, an RTL-SDR on another machine (over `rtl_tcp`), or public KiwiSDR,
OpenWebRX, WebSDR and SpyServer receivers. A built-in simulator and recorded I/Q files let you try
everything with no hardware and no network.

**Code measures and decodes; the agent interprets.** A language model never "identifies" a signal by
guessing. A classification is a ranked hypothesis backed by measured evidence, and a signal counts as
*confirmed* only when a decoder produces structurally valid output: a CRC, an AX.25 frame check, or
callsign-bearing text.

## What it can do

- **Find signals:** band scans with spur, overload, carrier and burst tagging, and one-call surveys of a range.
- **Classify:** rank likely modes from measured features, with the evidence for and against each.
- **Decode:** FT8, WSPR, CW, RTTY, PSK31, APRS/AX.25, Olivia, NAVTEX, PACTOR I and JS8 natively,
  plus POCSAG/FLEX, ISM sensors, ADS-B, AIS, ACARS, VDL2 and digital-voice IDs through external decoders.
- **Listen:** record audio, with optional local speech-to-text and translation.
- **Use several receivers:** compare stations, correlate signals, and locate transmitters by TDoA on KiwiSDRs.
- **Track satellites:** predict passes and make Doppler-tracked captures.
- **Look things up:** callsigns, DX cluster spots, PSKReporter, and great-circle bearings.
- **Keep a log:** every event, tagged by task, searchable later.

## Quick start

Requires Linux and Python 3.12 or newer.

```bash
git clone https://github.com/parheliatech/listening-post.git
cd listening-post
python3 -m venv .venv
.venv/bin/pip install -e .
```

Optional extras:

```bash
.venv/bin/pip install -e '.[stt]'                    # speech-to-text (faster-whisper)
.venv/bin/pip install -e '.[sat]'                    # satellite passes (skyfield)
.venv/bin/pip install -e '.[dev]'                    # tests
.venv/bin/pip install -e plugins/listening-post-js8  # JS8Call decoding (GPL-3.0 plugin)
```

For a local dongle you also need `rtl_tcp`. Use the distribution package (`apt install rtl-sdr`) for
RTL-SDR Blog V3 and generic R820T dongles. An RTL-SDR Blog V4 needs the rtl-sdr-blog fork of librtlsdr.

### Connect it to an agent

The server speaks MCP over stdio (the default) or streamable HTTP.

```bash
# Claude Code: register once, for every project
claude mcp add -s user listening-post -- "$PWD/.venv/bin/listening-post"

# or run it over HTTP (no authentication: bind to localhost or a trusted LAN only)
.venv/bin/listening-post --transport streamable-http --host 127.0.0.1 --port 8765
```

`skills/listening-post/SKILL.md` is a companion skill for agents that support skills. It teaches the
hunting loop, the evidence rules and etiquette for public receivers.

### Try it

Ask your agent something like *"open the simulator and survey it"*, or *"find a KiwiSDR near me and
decode FT8 on 20 m"*. The typical loop is:

```
station_open → scan_band → classify_signal(sig-N) → decode(sig-N) → log_search
```

`survey` runs the whole loop over a range in one call. Long operations return a job handle that you
poll with `job_status`.

## Configuration

Settings are read from environment variables first, then `~/.config/listening-post/config.env`
(`KEY=VALUE` lines), then defaults. The most useful ones:

| Variable | Meaning |
|---|---|
| `LP_QTH` | Your location, `lat,lon` or a Maidenhead locator. Needed for satellite passes, receiver ranking, bearings and TDoA. |
| `LP_DATA_DIR` | Where recordings, images, logs and databases go. Default `~/.local/share/listening-post`. |
| `LP_RTL_PPM` / `LP_RTL_PPM_BY_DONGLE` | RTL-SDR crystal correction. `station_calibrate` measures it for you. |

See the [user's guide](docs/USER_GUIDE.md#3-configuration) for the full list.

## Documentation

- [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md): installation, receivers, calibration, workflows,
  a reference for all 36 tools, decoders and troubleshooting.
- [`SPEC.md`](SPEC.md): the design and its rationale.
- [`PLANS.md`](PLANS.md): build history and measured results.

## Tests

```bash
.venv/bin/python -m pytest -q
```

The default run needs no hardware or network. Tests marked `hardware` (a local RTL-SDR) and `network`
(public receivers) are skipped unless selected with `-m`.

## Etiquette and the law

Public KiwiSDR and OpenWebRX receivers are run by volunteers. Listening Post identifies itself, allows
at most two public stations at once, ends sessions after 30 minutes (or 5 idle), and skips receivers
whose operators disallow API clients. Open a receiver, do the task, and close it.

Listening Post never tries to decode encrypted traffic. Intercept and disclosure laws vary by country:
receiving something may be legal where repeating it is not. Radio content stays on your machine.
Speech-to-text and translation run locally, and the only thing ever sent out is a DX spot, which
needs a confirmed decode and your approval of each draft.

## License

Listening Post is licensed under the [GNU Affero General Public License v3.0 or later](LICENSE).
If you run a modified version as a network service, you must offer its source to the people who use it.

The JS8 plugin in `plugins/listening-post-js8` is a separate package under GPL-3.0-or-later. Code
adapted from [OmniSDR](src/listening_post/_vendor/omnisdr/LICENSE) is MIT-licensed, as are the
[ft8_lib](tests/fixtures/ft8/FT8_LIB_LICENSE) reference recordings used in the tests.
