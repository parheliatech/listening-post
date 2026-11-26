# Test fixtures

| Path | What | Source / provenance | Licence | Expected |
|---|---|---|---|---|
| `ft8/191111_*.wav`, `ft8/191111_*.txt` | 9 FT8 15 s slots, 12 kHz mono s16, off-air | ft8_lib `test/wav/` (github.com/kgoba/ft8_lib, fetched 2026-11-25) | MIT (`ft8/FT8_LIB_LICENSE`) | `.txt` = WSJT-X decodes |
| `ft8/busy_01..05.wav/.txt` | 5 busy 20 m FT8 slots | ft8_lib `test/wav/20m_busy/test_01..05` | MIT | `.txt` = WSJT-X decodes |
| `iq/fm_99p3M_1p2Msps_g2p7.cu8` | 1.5 s raw I/Q, unsigned 8-bit interleaved, centre 99.300 MHz, 1.2 MS/s, tuner gain 2.7 dB | Local RTL2832U/R820T, `rtl_sdr`, 2026-11-25 (first 0.17 s discarded for tuner settle) | own recording | Broadcast FM at 99.5 MHz (+200 kHz), ~54 dB above floor, 19 kHz stereo pilot, RDS; weaker carrier near 98.9 MHz; 0 % clipping |

Synthetic signals (CW, RTTY, PSK31) are generated deterministically by `listening_post.sim.generators` rather than stored.

## Notes from capture

- `rtl_sdr -g 0` selects **automatic** gain, not 0 dB; at this site it drives the ADC into ~53 % clipping. Even 8.7 dB manual gain clips ~43 % in the FM band; 2.7 dB is clean. A strong local FM transmitter dominates the front end, so `scan_band` must measure ADC clipping and back off gain before trusting any detection (added to PLANS Phase 1).
- Off-air CW and a KiwiSDR-recorded FT8 slot are Tier 2 captures scheduled with the KiwiSDR client work in Phase 1.

## KiwiSDR off-air

| Path | What | Source / provenance | Expected |
|---|---|---|---|
| `kiwi/wspr_14095k_20261126T213600Z.wav` (+ `.json`) | 116 s USB audio, 12 kHz mono s16, WSPR dial 14.0956 MHz, from 0.5 s before the even minute | Public KiwiSDR ZL1ROT, Rotorua NZ, 2026-11-26 21:36 UTC | WSPR "W3DVX FN11 23" and "VK4ATV QH03 23"; W3DVX's licence grid (HamDB) is FN11lg |
| `kiwi/ft8_zl1rot_7074k_20261126T155545Z.cf32` (+ `.wav`, `.json`) | 15.6 s complex I/Q, 11998.8 S/s, centre 7.0755 MHz (FT8 dial 7.074 + 1.5 kHz), GPS-locked; `.wav` is the USB audio derived from it | Public KiwiSDR ZL1ROT, Rotorua NZ (sdr.rogerh.co.nz:8073, operator allows API clients, ext_api=4), via listening_post KiwiSource, slot 15:55:45 UTC 2026-11-26 | 16 FT8 decodes listed in `.json`; dt ≈ 2.2 s reflects ~1.1 s receiver+network latency plus the 0.6 s early start |

KiwiSDR notes: receivers whose operator sets `ext_api_nchans=0` (directory field `ext_api`) refuse API clients — on the API path the session never starts; on the browser path (`/kiwi/`) the server drops it after ~10 s with `too_busy=0`. listening-post always uses the API path and identifies itself; pick receivers with `ext_api > 0`.

## Local dongle, scan spectra

| Path | What | Source / provenance | Expected |
|---|---|---|---|
| `rtl/fm_band_hops_20261126.npz` | per-hop mean and max-hold PSD (512 bins, 2.4 MS/s, 0.3 s dwell) for 21 hops across 88–108 MHz, with hop centres, gains after clip back-off, clip ratios | local RTL2832U + R820T, indoor antenna, 2026-11-26 16:20 UTC, own recording | ≈36 broadcast FM stations, all on US odd-tenth channels; strong locals forced gain to 0–2.7 dB on 8 hops |
| `rtl/fm_band_hops_20261126b.npz` | same format, second recording ~20 min later | same dongle and antenna, 2026-11-26 16:40 UTC | 92.9 / 93.7 MHz HD-Radio envelopes with a weak analog 93.3 between them must stay three detections |

## Speech

| Path | What | Source / provenance | Expected |
|---|---|---|---|
| `audio/noaa_wx_162400k_20261126T2115Z.wav` | 20 s NFM-demodulated audio, 12 kHz mono s16 | NOAA Weather Radio 162.400 MHz via the local dongle, 2026-11-26 21:15 UTC (US government broadcast, public domain) | Whisper `base` transcribes wind, pressure and the local forecast |
