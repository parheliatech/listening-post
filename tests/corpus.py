"""Labelled simulator corpus for the classifier (SPEC §10).

Each case: a SimSignal at a realistic frequency, the channel span to capture, the expected
top-level class and the signature names that count as correct. `run_case` captures through the
normal capture path and returns (features, classification).
"""
from __future__ import annotations

from dataclasses import dataclass

from listening_post.analyze import analyze
from listening_post.capture import capture_channel
from listening_post.classify import classify
from listening_post.sources.sim import SimSignal, SimSource


@dataclass
class Case:
    label: str
    sig: SimSignal
    span: float
    cls: str
    names: tuple[str, ...]
    duration_s: float = 3.0
    offset_hz: float = 0.0  # RF centre of the signal relative to sig.freq_hz (SSB-family: audio offset)


def _s(freq, kind, level=-60, content="tone:1000", **kw) -> SimSignal:
    return SimSignal(freq, kind, level, content, **kw)


CASES = [
    Case("am_broadcast", _s(9_580_000, "am", content="speech:1"), 12_000, "analog_voice", ("AM broadcast",)),
    Case("nfm_voice", _s(146_520_000, "nfm", content="speech:2"), 16_000, "analog_voice", ("NFM voice",)),
    Case("noaa_wx", _s(162_550_000, "nfm", content="speech:6"), 16_000, "analog_voice", ("NOAA weather radio", "NFM voice", "marine VHF voice")),
    Case("usb_voice", _s(14_250_000, "usb", content="speech:3"), 4_000, "analog_voice", ("USB voice",), offset_hz=1_600),
    Case("lsb_voice", _s(7_190_000, "lsb", content="speech:4"), 4_000, "analog_voice", ("LSB voice",), offset_hz=-1_600),
    Case("cw", _s(7_030_000, "cw", content="cw:CQ CQ DE W1AW W1AW K"), 1_000, "cw", ("CW",)),
    Case("carrier", _s(145_000_000, "carrier", level=-65), 1_000, "carrier", ("unmodulated carrier",)),
    Case("rtty", _s(14_082_210, "usb", content="rtty:RYRYRY CQ CQ DE W1AW W1AW K"), 3_000, "data", ("RTTY 45.45 Bd / 170 Hz",), offset_hz=2_210),
    Case("psk31", _s(14_071_000, "usb", content="psk31:cq cq de w1aw w1aw pse k"), 3_000, "data", ("BPSK31",), offset_hz=1_000),
    Case("aprs", _s(144_390_000, "nfm", content="afsk1200", deviation_hz=3000), 16_000, "data", ("APRS / AX.25 1200 Bd AFSK",)),
    Case("pocsag", _s(152_840_000, "fsk", symbol_rate=1200, levels=2, spacing_hz=9000), 20_000, "data", ("POCSAG 1200",)),
    Case("dmr", _s(441_000_000, "fsk", symbol_rate=4800, levels=4, spacing_hz=1296, period_s=0.06, on_s=0.03), 16_000,
         "digital_voice", ("DMR",)),
    Case("p25", _s(155_000_000, "fsk", symbol_rate=4800, levels=4, spacing_hz=1200), 16_000, "digital_voice",
         ("P25 phase 1 (C4FM)", "NXDN 9600 / dPMR-class 4FSK", "Yaesu System Fusion (C4FM)")),
    Case("nxdn48", _s(460_000_000, "fsk", symbol_rate=2400, levels=4, spacing_hz=600), 8_000, "digital_voice",
         ("NXDN 4800 (6.25 kHz)",)),
    Case("stanag_8psk", _s(8_000_000, "psk", symbol_rate=2400, levels=8), 6_000, "data",
         ("STANAG 4285", "MIL-STD-188-110 serial")),
    Case("tetra_qpsk", _s(390_000_000, "psk", symbol_rate=18000, levels=4), 40_000, "digital_voice", ("TETRA",)),
    Case("drm", _s(6_095_000, "ofdm", levels=200, spacing_hz=46.875), 14_000, "data", ("DRM",), 1.5),
    Case("lora", _s(915_000_000, "chirp", symbol_rate=125_000, levels=7), 180_000, "data", ("LoRa",), 1.0),
    Case("ism_ook", _s(433_920_000, "ook", period_s=0.5, on_s=0.2), 20_000, "data", ("ISM OOK device",)),
]


def run_case(case: Case, level_db: float | None = None, seed: int = 0) -> tuple[dict, dict]:
    sig = SimSignal(**{**case.sig.__dict__, **({"level_db": level_db} if level_db is not None else {}),
                       "_audio": None, "_phase": 0.0})
    rate = 240_000 if case.span < 100_000 else 960_000
    src = SimSource(scene=[sig], sample_rate=rate, spurs=False, seed=seed, center_hz=int(sig.freq_hz + 40_000))
    src.open()
    rf = sig.freq_hz + case.offset_hz
    ch = capture_channel(src, rf, case.span * 1.6, case.duration_s, min_rate=max(24_000, case.span * 2))
    feats = analyze(ch.bb, ch.rate, span_hz=case.span * 1.25)
    return feats, classify(feats, rf)


if __name__ == "__main__":
    import sys
    import time

    levels = [None if x == "none" else float(x) for x in sys.argv[1:]] or [None]
    for lv in levels:
        ok_c = ok_n = 0
        for c in CASES:
            t = time.time()
            f, r = run_case(c, lv)
            top = r["candidates"][0] if r["candidates"] else {"name": "-", "score": 0.0, "feature_score": 0.0}
            good_n = r.get("best") in c.names
            good_c = r["class"] == c.cls
            ok_c += good_c
            ok_n += good_n
            alt = ", ".join(f"{x['name']} {x['score']:.2f}" for x in r["candidates"][1:3])
            print(f"{'✓' if good_n else ('~' if good_c else '✗')} {f['spectrum'].get('snr_db') or 0:5.1f}dB {c.label:13s} {r['class']:14s} {top['name'][:28]:28s} "
                  f"{top['score']:.2f}/{top['feature_score']:.2f} | {alt[:70]} ({time.time() - t:.1f}s)")
            if not good_n and "-v" in sys.argv[0:1]:
                print("   ", f["summary"], "| ✗", top["mismatched"])
        print(f"level {lv}: class {ok_c}/{len(CASES)}, mode {ok_n}/{len(CASES)}")
