# SDR-MCP — Implementation plans (alternatives)

All plans target SPEC.md. Ranked by starting point, not by ambition.

---

## Plan A — "OmniSDR core → MCP" (recommended)

Harvest the verified OmniSDR modules behind a thin FastMCP tool layer; OmniSDR is a GUI app whose engine is already cleanly separated from Qt.

**Reuse map (verified by reading/funning the code):**
- `core/ring_buffer.py`, `dsp/engine.py`, `dsp/filters.py`, `dsp/demodulators.py` — DSP pipeline (ran headless: audio + FFT out of the simulator)
- `dsp/ftx_decoder.py` + `ftx_tables.py` — native FT8/FT4/JS8 decoder (decoded a real 15 s recording with clean CRC)
- `dsp/digital_decoder.py` — mode classifier + CW/RTTY/PSK31 stream decoders
- `network/kiwisdr_client.py`, `openwebrx_client.py`, `websdr_client.py`, `rtl_tcp_client.py`, `simulator_client.py` — network clients (Kiwi live-ingest tested against a real station; directory sync pulled 1,376 stations)
- `directory/sync.py`, `database.py`, `dxfun_cluster.py`, `callsign_lookup.py`
- **Drop:** `ui/*` (PySide6), `spyserver_client.py` (handshake-only, never reads data — reimplement or omit), `speech_translator.py` (optional layer, keep as adapter not core)

**Steps:**
1. Fork OmniSDR (MIT) → rename product `SDR-MCP`; strip Qt imports from core modules.
2. Replace MainWindow wiring with a `StationManager`: dict of `Station(handle) -> {client, ring buffers, DSPEngine, task tag}`; OmniSDR already pairs each client with its own buffers+engine, so multi-source = instantiate the trio N times + enforce the concurrency budget and dongle ownership rules.
3. Add the shared **event table** (sqlite alongside the logbook db): every detection/decode/spot is an event row `(freq_band, t_window, station_handle, kind, payload)`; the correlation tools (§2.5) are indexed queries over it — start with `correlate_signals` and `compare_stations`, land `triangulate`/`dx_consensus` after.
4. FastMCP tool definitions per SPEC §3–§8 (every tool takes a handle); job handles for long ops; PNG rendering of FFT buffers via pyqtgraph-free matplotlib/NumPy LUTs (the LUT code in `ui/panadapter.py` is portable).
5. Keep simulator client + WAV fixtures → CI with no hardware; multi-station CI fixture = two simulator stations + one recorded WAV source correlated against each other.
6. Write the Hermes skill (tool cheatsheet + hypotheses playbook), mirroring sdrpp-mcp's companion-skill pattern.

**Effort:** ~2–4 working days (add ~1 day for the StationManager/event-table layer over the single-station case) · **Cost of error:** low (validated code paths) · **Unique coverage:** network stations + native FT8 + callbook + DX, none of which any existing MCP has.

## Plan B — Fork rtl-sdr-mcp, graft OmniSDR pieces

Start from kiritomp3/rtl-sdr-mcp (MIT, brand new, 7 tools, hardware-free-tested NumPy helpers, agent-loop design, image returns). Add: source abstraction (§2) with Kiwi/OpenWebRX clients ported from OmniSDR; native FT8 decoder (§5); directory + DX (§6); logbook.

**Steps:** clone → `uv tool install` smoke test with the dongle → vendor OmniSDR's kiwisdr/ftx modules behind new tools → extend fixtures CI.
**Effort:** ~1–2 days to first extended release · inherits the cleanest existing agent UX, but its dongle path (subprocess rtl_*) differs from OmniSDR's in-process pipeline — two DSP stacks to reconcile. Its single-radio lock must also be generalized to the §2.5 station model before multi-source works.

## Plan C — Greenfield FastMCP build

Own everything: source of truth is the spec. Modules: `station`, `sources/*`, `dsp` (own FFT/ring buffer), `decoders/native`, `decoders/subprocess`, `knowledge` (directory/callbook/DX), `jobs`.
**Effort:** 4–7 days · best long-term architecture, highest short-term cost; only worth it if plans A/B fight against their inherited structures after a week.

## Plan D — Thin bridge (rigctl/GNU Radio host)

MCP front-end to a running SDR++/GNU Radio/rigctld host. Ships in a day, useful as the *escape hatch* toolset inside a bigger server (mirror `sdr_status`-style), not as the comprehensive target — the host app must already be running and correctly configured. Note: a single host app is one radio, so Plan D **cannot** satisfy the multi-source requirement except as one station among others — it is additive, never sufficient alone.

## Recommended sequencing

1. **Plan A now.** It reuses code I've already exercised (DSP pipeline, FT8 decode on a real recording, Kiwi live ingest, directory sync) and covers the gap no existing MCP fills.
2. Ship it as `sdr-mcp` (name collision: existing sandraschi/kiritomp3 projects — use `omnisdr-mcp` or `radiowave-mcp` until settled) with the Hermes skill.
3. Later, merge the best of rtl-sdr-mcp's image returns and shack-mcp's pass-prediction/capture scheduling as optional plugin groups; revisit Plan C only after a month of real agent usage reports what's missing.

## Testing strategy (shared by all plans)

- Tier 0 CI: simulator + recorded fixtures (WAV/cf32, e.g. ft8_lib recordings) — no hardware, no network.
- Tier 1: local dongle (RTL-SDR v3/v4 over rtl_tcp) — sweep/identify/listen/log demo.
- Tier 2: live public KiwiSDR/OpenWebRX station — FT8 window decode; record to fixtures for future CI.
- Every external write (DX post, QRZ fetch metering) verified by read-back before success claims.
