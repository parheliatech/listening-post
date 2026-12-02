"""Band plan, named channels and decoder hints for `identify_frequency` and the decode prior.

Allocations are ITU Region 2 / US-centric where regions differ; entries say so. This is a
prior, never evidence on its own (SPEC §4.3).
"""
from __future__ import annotations

from listening_post._vendor.omnisdr.core.bands import _STANDARD_BANDS

# (low_hz, high_hz, name, usual modes, note)
ALLOCATIONS: list[tuple[int, int, str, str, str]] = [
    (9_000, 148_500, "VLF/LF utility", "CW, FSK, time signals", "navigation, time signals (DCF77 77.5 kHz, MSF/WWVB 60 kHz)"),
    (148_500, 283_500, "LW broadcast", "AM", "Region 1"),
    (285_000, 535_000, "NDB / maritime", "CW, NAVTEX", "NAVTEX 490 / 518 kHz"),
    (530_000, 1_700_000, "MW broadcast", "AM", ""),
    (1_800_000, 2_000_000, "160 m amateur", "CW, SSB, FT8", ""),
    (2_300_000, 2_495_000, "120 m broadcast", "AM", "tropical"),
    (3_500_000, 4_000_000, "80 m amateur", "CW, LSB, FT8, RTTY", ""),
    (4_750_000, 5_060_000, "60 m broadcast", "AM", "tropical"),
    (5_330_500, 5_406_400, "60 m amateur", "USB, CW, FT8", "channelised in the US"),
    (5_900_000, 6_200_000, "49 m broadcast", "AM, DRM", ""),
    (7_000_000, 7_300_000, "40 m amateur", "CW, LSB, FT8, RTTY, PSK31", "7.2–7.3 broadcast outside Region 2"),
    (7_200_000, 7_450_000, "41 m broadcast", "AM", "Regions 1/3"),
    (9_400_000, 9_900_000, "31 m broadcast", "AM, DRM", ""),
    (10_100_000, 10_150_000, "30 m amateur", "CW, FT8, RTTY", "no phone"),
    (11_600_000, 12_100_000, "25 m broadcast", "AM", ""),
    (13_570_000, 13_870_000, "22 m broadcast", "AM", ""),
    (14_000_000, 14_350_000, "20 m amateur", "CW, USB, FT8, RTTY, PSK31", ""),
    (15_100_000, 15_800_000, "19 m broadcast", "AM", ""),
    (18_068_000, 18_168_000, "17 m amateur", "CW, USB, FT8", ""),
    (21_000_000, 21_450_000, "15 m amateur", "CW, USB, FT8", ""),
    (24_890_000, 24_990_000, "12 m amateur", "CW, USB, FT8", ""),
    (26_965_000, 27_405_000, "CB (11 m)", "AM, FM, SSB", "40 channels"),
    (28_000_000, 29_700_000, "10 m amateur", "CW, USB, FT8, FM", ""),
    (50_000_000, 54_000_000, "6 m amateur", "USB, CW, FT8, FM", ""),
    (87_500_000, 108_000_000, "FM broadcast", "WFM", "RDS subcarrier 57 kHz"),
    (108_000_000, 117_975_000, "aeronautical navigation", "VOR/ILS (AM)", ""),
    (118_000_000, 137_000_000, "aeronautical (airband)", "AM voice, ACARS, VDL2", ""),
    (137_000_000, 138_000_000, "weather satellites", "APT, LRPT", "NOAA/Meteor"),
    (144_000_000, 148_000_000, "2 m amateur", "NFM, APRS, SSB, CW", ""),
    (148_000_000, 174_000_000, "VHF land mobile / marine", "NFM, DMR, P25, POCSAG", ""),
    (156_000_000, 162_025_000, "VHF marine", "NFM, AIS, DSC", ""),
    (162_400_000, 162_550_000, "NOAA weather radio", "NFM, SAME", "US/Canada"),
    (222_000_000, 225_000_000, "1.25 m amateur", "NFM", "Region 2"),
    (380_000_000, 400_000_000, "TETRA / government", "TETRA", "Region 1"),
    (420_000_000, 450_000_000, "70 cm amateur", "NFM, D-STAR, DMR, SSB", ""),
    (433_050_000, 434_790_000, "ISM 433 MHz", "OOK/FSK devices, LoRa", "Region 1 ISM; Part 15 in the US"),
    (446_000_000, 446_200_000, "PMR446", "NFM, dPMR, DMR", "Region 1"),
    (450_000_000, 470_000_000, "UHF land mobile", "NFM, DMR, P25, NXDN", ""),
    (462_550_000, 467_725_000, "FRS / GMRS", "NFM", "US"),
    (470_000_000, 698_000_000, "UHF TV", "ATSC/DVB-T", ""),
    (863_000_000, 870_000_000, "ISM 868 MHz", "LoRa, OOK/FSK", "Region 1"),
    (902_000_000, 928_000_000, "ISM 915 MHz", "LoRa, FHSS, OOK/FSK", "Region 2"),
    (1_030_000_000, 1_030_000_001, "SSR interrogation", "", ""),
    (1_089_000_000, 1_091_000_000, "ADS-B / Mode S", "PPM", "1090 MHz"),
    (1_240_000_000, 1_300_000_000, "23 cm amateur", "FM, SSB, ATV", ""),
    (1_525_000_000, 1_559_000_000, "L-band satellite", "Inmarsat, AERO", ""),
    (1_559_000_000, 1_610_000_000, "GNSS", "", "GPS L1 1575.42"),
]

# (freq_hz, tolerance_hz, name, decoder hint or None, note)
CHANNELS: list[tuple[int, int, str, str | None, str]] = [
    (60_000, 50, "WWVB / MSF time signal", None, ""),
    (77_500, 50, "DCF77 time signal", None, ""),
    (490_000, 300, "NAVTEX (national)", "navtex", "SITOR-B; decoder is experimental (never auto-confirmed)"),
    (518_000, 300, "NAVTEX (international)", "navtex", "SITOR-B; decoder is experimental (never auto-confirmed)"),
    (2_500_000, 100, "WWV/WWVH time signal", None, "AM"),
    (5_000_000, 100, "WWV/WWVH time signal", None, "AM"),
    (10_000_000, 100, "WWV/WWVH time signal", None, "AM"),
    (15_000_000, 100, "WWV/WWVH time signal", None, "AM"),
    (20_000_000, 100, "WWV time signal", None, "AM"),
    (27_185_000, 2_000, "CB channel 19", None, "AM"),
    (121_500_000, 5_000, "aeronautical emergency", None, "AM"),
    (129_125_000, 5_000, "ACARS", "acarsdec", "AM-MSK 2400 Bd"),
    (130_025_000, 5_000, "ACARS", "acarsdec", "AM-MSK 2400 Bd"),
    (130_425_000, 5_000, "ACARS", "acarsdec", "AM-MSK 2400 Bd"),
    (130_450_000, 5_000, "ACARS", "acarsdec", "AM-MSK 2400 Bd"),
    (131_125_000, 5_000, "ACARS", "acarsdec", "AM-MSK 2400 Bd"),
    (131_450_000, 5_000, "ACARS (Asia-Pacific)", "acarsdec", "AM-MSK 2400 Bd"),
    (131_525_000, 5_000, "ACARS (Europe)", "acarsdec", "AM-MSK 2400 Bd"),
    (131_550_000, 5_000, "ACARS", "acarsdec", "AM-MSK 2400 Bd; the primary North American channel"),
    (131_725_000, 5_000, "ACARS", "acarsdec", "AM-MSK 2400 Bd; the primary European channel, busy in the US too"),
    (131_825_000, 5_000, "ACARS (Europe)", "acarsdec", "AM-MSK 2400 Bd"),
    (136_650_000, 5_000, "VDL2", "dumpvdl2", "D8PSK 10.5 kBd; ACARS, CPDLC, ADS-C"),
    (136_700_000, 5_000, "VDL2", "dumpvdl2", "D8PSK 10.5 kBd"),
    (136_725_000, 5_000, "VDL2", "dumpvdl2", "D8PSK 10.5 kBd"),
    (136_775_000, 5_000, "VDL2", "dumpvdl2", "D8PSK 10.5 kBd"),
    (136_800_000, 5_000, "VDL2", "dumpvdl2", "D8PSK 10.5 kBd"),
    (136_825_000, 5_000, "VDL2", "dumpvdl2", "D8PSK 10.5 kBd"),
    (136_875_000, 5_000, "VDL2", "dumpvdl2", "D8PSK 10.5 kBd"),
    (136_900_000, 5_000, "VDL2", "dumpvdl2", "D8PSK 10.5 kBd"),
    (136_975_000, 5_000, "VDL2", "dumpvdl2", "D8PSK 10.5 kBd; the common signalling channel worldwide"),
    (144_390_000, 5_000, "APRS (North America)", "afsk1200", ""),
    (144_800_000, 5_000, "APRS (Europe)", "afsk1200", ""),
    (145_825_000, 5_000, "ISS APRS digipeater", "afsk1200", "Doppler ±3.5 kHz"),
    (146_520_000, 5_000, "2 m national simplex calling", None, "NFM voice"),
    (156_800_000, 5_000, "marine channel 16", None, "NFM voice"),
    (161_975_000, 5_000, "AIS channel A", None, "GMSK 9600"),
    (162_025_000, 5_000, "AIS channel B", None, "GMSK 9600"),
    (162_400_000, 3_000, "NOAA weather WX2", None, ""),
    (162_425_000, 3_000, "NOAA weather WX4", None, ""),
    (162_450_000, 3_000, "NOAA weather WX5", None, ""),
    (162_475_000, 3_000, "NOAA weather WX3", None, ""),
    (162_500_000, 3_000, "NOAA weather WX6", None, ""),
    (162_525_000, 3_000, "NOAA weather WX7", None, ""),
    (162_550_000, 3_000, "NOAA weather WX1", None, ""),
    (433_920_000, 100_000, "433.92 MHz ISM devices", None, "remotes, sensors (rtl_433)"),
    (446_006_250, 6_250, "PMR446 channel 1", None, ""),
    (1_090_000_000, 1_000_000, "ADS-B", None, "readsb"),
]

# FT8 / FT4 / WSPR dial frequencies (USB); the signals sit 0–3 kHz above the dial
FT8_DIALS = [1_840_000, 3_573_000, 5_357_000, 7_074_000, 10_136_000, 14_074_000, 18_100_000, 21_074_000,
             24_915_000, 28_074_000, 50_313_000, 144_174_000]
FT4_DIALS = [3_575_000, 7_047_500, 10_140_000, 14_080_000, 18_104_000, 21_140_000, 24_919_000, 28_180_000, 50_318_000]
WSPR_DIALS = [474_200, 1_836_600, 3_568_600, 5_287_200, 7_038_600, 10_138_700, 14_095_600, 18_104_600,
              21_094_600, 24_924_600, 28_124_600, 50_293_000, 144_489_000]
# JS8Call calling frequencies (USB dial; signals 0–3.5 kHz above, most at 500–2500 Hz)
JS8_DIALS = [1_842_000, 3_578_000, 7_078_000, 10_130_000, 14_078_000, 18_104_000, 21_078_000, 24_922_000,
             28_078_000, 50_318_000, 144_178_000]
PSK31_DIALS = [3_580_000, 7_070_000, 10_142_000, 14_070_000, 18_100_000, 21_070_000, 28_120_000]


def wspr_dial_for(freq_hz: float) -> int | None:
    """Dial of the WSPR window containing `freq_hz` (signals 1400–1600 Hz above the dial)."""
    for d in WSPR_DIALS:
        if d + 1_350 <= freq_hz <= d + 1_650:
            return d
    return None


def ft8_dial_for(freq_hz: float) -> int | None:
    """Dial frequency of the FT8 sub-band containing `freq_hz` (0–3.2 kHz above the dial)."""
    for d in FT8_DIALS:
        if d - 100 <= freq_hz <= d + 3_200:
            return d
    return None


def js8_dial_for(freq_hz: float) -> int | None:
    """Dial of the JS8 window containing `freq_hz` (0–3.5 kHz above the dial)."""
    for d in JS8_DIALS:
        if d <= freq_hz <= d + 3_500:
            return d
    return None


def identify(freq_hz: float) -> dict:
    f = float(freq_hz)
    allocs = [{"name": n, "range_hz": [lo, hi], "usual_modes": m, **({"note": note} if note else {})}
              for lo, hi, n, m, note in ALLOCATIONS if lo <= f <= hi]
    chans = sorted(([abs(f - c), {"name": n, "freq_hz": c, "offset_hz": int(round(f - c)),
                                   **({"decoder": dec} if dec else {}), **({"note": note} if note else {})}]
                    for c, tol, n, dec, note in CHANNELS if abs(f - c) <= tol), key=lambda x: x[0])
    out: dict = {"freq_hz": int(round(f)), "allocations": allocs, "channels": [c for _, c in chans]}
    dial = ft8_dial_for(f)
    if dial:
        out["ft8"] = {"dial_hz": dial, "audio_hz": int(round(f - dial)), "decoder": "ft8"}
    wd = wspr_dial_for(f)
    if wd:
        out["wspr"] = {"dial_hz": wd, "audio_hz": int(round(f - wd)), "decoder": "wspr"}
    jd = js8_dial_for(f)
    if jd:
        out["js8"] = {"dial_hz": jd, "audio_hz": int(round(f - jd)), "decoder": "js8",
                      "note": "JS8Call; Normal 15 s slots (also js8-fast/-turbo/-slow); GPL plugin listening-post-js8"}
    for d in FT4_DIALS:
        if d <= f <= d + 3_200:
            out["ft4"] = {"dial_hz": d, "audio_hz": int(round(f - d)), "note": "FT4 decoder not yet available"}
    for d in PSK31_DIALS:
        if d <= f <= d + 3_000 and not dial:
            out["psk31"] = {"dial_hz": d, "audio_hz": int(round(f - d)), "decoder": "psk31"}
    std = [lbl for lbl, lo, hi, *_ in _STANDARD_BANDS if lo <= f <= hi]
    if std:
        out["band"] = std[0]
    out["prior_only"] = True
    return out


def decoder_hints(freq_hz: float, bandwidth_hz: float | None = None, specific_only: bool = False) -> list[str]:
    """Ordered decoder names worth trying at this frequency, from the band plan and bandwidth only.
    specific_only: just the hints tied to a dial or named channel (FT8 sub-band, APRS frequency…),
    not the broad by-band guesses."""
    hints: list[str] = []
    if ft8_dial_for(freq_hz):
        hints.append("ft8")
    if wspr_dial_for(freq_hz):
        hints.append("wspr")
    if js8_dial_for(freq_hz) and not ft8_dial_for(freq_hz):
        hints.append("js8")
    for c, tol, _n, dec, _note in CHANNELS:
        if dec and abs(freq_hz - c) <= tol and dec not in hints:
            hints.append(dec)
    if specific_only:
        return hints
    bw = bandwidth_hz or 0
    if freq_hz < 30e6:
        if bw and bw <= 300:
            hints += [h for h in ("cw", "psk31") if h not in hints]
        if bw and 150 <= bw <= 600:
            hints += [h for h in ("rtty",) if h not in hints]
    else:
        if 144e6 <= freq_hz <= 148e6 or 420e6 <= freq_hz <= 450e6:
            hints += [h for h in ("afsk1200",) if h not in hints]
    return hints
