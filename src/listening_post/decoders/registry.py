"""Decoder registry (SPEC §4.4, §5).

Every decoder takes 12 kHz audio demodulated at a stated dial frequency and returns a
`DecodeResult`. `valid` is the decoder's structural check (CRC, AX.25 FCS, plausible
ITA2/varicode/Morse text with a callsign); only a valid result from a `stable` decoder may mark
an event confirmed. Subprocess decoders are listed with their install state so the agent learns
what is missing instead of getting nothing.
"""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from listening_post.errors import BadParam, DecoderMissing

AUDIO_RATE = 12_000
CALLSIGN_RE = re.compile(r"\b(?:[A-Z]{1,2}|[0-9][A-Z]|[A-Z][0-9])[0-9][A-Z0-9]{0,3}[A-Z]\b")
_QSO_WORDS = {"CQ", "DE", "TEST", "73", "5NN", "599", "RST", "QTH", "QRZ", "PSE", "TU", "GM", "GE", "OP", "NAME", "K", "KN", "BK", "SK", "AR"}


@dataclass
class DecodeResult:
    decoder: str
    messages: list[dict] = field(default_factory=list)
    text: str = ""
    valid: bool = False
    validation: str = ""
    stability: str = "stable"
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Decoder:
    name: str
    modes: list[str]
    demod: str  # mode the audio is demodulated with
    dial_offset_hz: float  # dial = signal centre − this (USB-family data modes)
    stability: str  # stable | experimental
    kind: str  # native | subprocess
    slot_s: float = 0.0  # >0 → capture aligned to this slot period
    min_duration_s: float = 2.0
    default_duration_s: float = 10.0
    bandwidth_hz: float | None = None
    run: Callable[[np.ndarray, dict], DecodeResult] | None = None
    binary: str | None = None
    install_hint: str | None = None
    notes: str = ""
    # measured character error rate by SNR (dB in 2.5 kHz) and what it was measured against
    cer: dict | None = None
    cer_reference: str | None = None
    iq_rate: float = 250_000  # demod "iq": the channel rate the tool wants (the station's rate caps it)
    fixed_dial_hz: float | None = None  # a tool that needs one fixed centre (AIS-catcher: 162.000 MHz)

    @property
    def installed(self) -> bool:
        if self.kind == "native":
            return True
        if self.kind == "plugin":
            return self.run is not None
        return self.binary is not None and shutil.which(self.binary) is not None

    def info(self) -> dict:
        return {"name": self.name, "modes": self.modes, "kind": self.kind, "stability": self.stability,
                "installed": self.installed, "runnable": self.installed and self.run is not None,
                "input": (f"I/Q {self.iq_rate / 1e3:g} kS/s" if self.demod == "iq"
                          else f"audio {AUDIO_RATE} Hz, {self.demod.upper()}"), "slot_s": self.slot_s or None,
                "install_hint": None if self.installed else self.install_hint, "notes": self.notes or None,
                **({"cer_by_snr_db": self.cer, "cer_reference": self.cer_reference} if self.cer else {}),
                **({"promotion": PROMOTION_RULE} if self.stability == "experimental" else {})}


PROMOTION_RULE = ("experimental → stable when CER ≤ 0.05 at −3 dB SNR (2.5 kHz) on an independent reference "
                  "(off-air recording labelled by a second decoder, or fldigi-generated audio), not only on audio "
                  "from our own encoder")

# --- validators -------------------------------------------------------------------------------

def text_plausibility(text: str) -> tuple[bool, str, float]:
    """Structural check for keyboard modes: mostly printable, and a callsign or QSO words present."""
    t = text.strip().upper()
    if len(t) < 4:
        return False, "too little text", 0.0
    printable = sum(c.isalnum() or c in " /?.,=-+'\n" for c in t) / len(t)
    junk = t.count("*") / len(t)
    calls = CALLSIGN_RE.findall(t)
    words = [w for w in re.split(r"\s+", t) if w in _QSO_WORDS]
    conf = float(np.clip(printable - 2 * junk, 0, 1)) * (0.6 + 0.2 * min(len(calls), 2))
    if printable < 0.85 or junk > 0.1:
        return False, f"printable {printable:.0%}, junk {junk:.0%}", conf
    if not calls:
        return False, "no callsign in text", conf * 0.5
    note = f"callsign(s) {', '.join(sorted(set(calls))[:4])}" + (f"; QSO words {len(words)}" if words else "")
    return True, note, min(conf, 1.0)


# --- native decoders --------------------------------------------------------------------------

def _run_ft8(audio: np.ndarray, ctx: dict) -> DecodeResult:
    from listening_post.decoders.ft8 import MultiPassFt8

    dial = ctx.get("dial_hz", 0)
    decs = MultiPassFt8().decode(audio)
    msgs = [{"message": d.message, "audio_hz": round(d.freq_hz, 1), "rf_hz": int(round(dial + d.freq_hz)) if dial else None,
             "dt_s": round(d.dt_s - ctx.get("lead_s", 0.0), 2), "snr_db": d.snr_db, "pass": d.pass_no} for d in decs]
    msgs.sort(key=lambda m: -m["snr_db"])
    return DecodeResult("ft8", msgs, "\n".join(m["message"] for m in msgs), bool(msgs),
                        f"{len(msgs)} message(s), each CRC-14 checked" if msgs else "no CRC-valid frames",
                        confidence=1.0 if msgs else 0.0)


def _run_stream(name: str, make, *, cw: bool = False):
    def run(audio: np.ndarray, ctx: dict) -> DecodeResult:
        dec = make(ctx)
        # the vendored stream decoders start from absolute envelope thresholds: give them a known level
        pk = float(np.percentile(np.abs(audio), 99.5)) if len(audio) else 0.0
        if pk > 0:
            audio = (audio * (0.5 / pk)).astype(np.float32)
        out = []
        blk = 1200
        for i in range(0, len(audio), blk):
            if cw:
                dec.update_tone_from_spectrum(audio[: i + blk])
            out.append(dec.process(audio[i:i + blk]))
        text = "".join(out).strip()
        ok, note, conf = text_plausibility(text)
        return DecodeResult(name, [], text, ok, note, confidence=conf)
    return run


def _run_cw(audio: np.ndarray, ctx: dict) -> DecodeResult:
    from listening_post.decoders import cw
    r = cw.decode(audio, AUDIO_RATE, pitch=ctx.get("pitch_hz"))
    ok, note, conf = text_plausibility(r["text"])
    res = DecodeResult("cw", [{"wpm": r.get("wpm"), "pitch_hz": r.get("pitch_hz")}] if r.get("wpm") else [],
                       r["text"], ok, note + (f"; {r['wpm']} WPM" if r.get("wpm") else ""), confidence=conf * r["quality"])
    return res


def _run_text(name: str, make, index: int | None = None, post=None):
    """Vendored stream decoders whose process() returns text (or a tuple holding it)."""
    def run(audio: np.ndarray, ctx: dict) -> DecodeResult:
        dec = make(ctx)
        pk = float(np.percentile(np.abs(audio), 99.5)) if len(audio) else 0.0
        if pk > 0:
            audio = (audio * (0.5 / pk)).astype(np.float32)
        audio = np.concatenate([audio, np.zeros(2 * AUDIO_RATE, dtype=np.float32)])  # flush interleavers
        out = []
        for i in range(0, len(audio), 1200):
            r = dec.process(audio[i:i + 1200])
            out.append(r[index] if index is not None else r)
        text = "".join(out).strip()
        ok, note, conf = text_plausibility(text)
        msgs = post(text) if post else []
        if msgs:
            ok, note = True, f"{len(msgs)} NAVTEX message(s) with ZCZC/NNNN framing; " + note
        return DecodeResult(name, msgs, text, ok, note, stability="experimental", confidence=conf)
    return run


def _mk_olivia(ctx):
    from listening_post._vendor.omnisdr.dsp.olivia_decoder import OliviaStreamDecoder
    d = OliviaStreamDecoder(AUDIO_RATE)
    if ctx.get("tones") and ctx.get("bandwidth"):
        d.set_variant(int(ctx["tones"]), int(ctx["bandwidth"]))
    return d


def _mk_amtor(ctx):
    from listening_post._vendor.omnisdr.dsp.amtor_decoder import AmtorStreamDecoder
    d = AmtorStreamDecoder(AUDIO_RATE)
    d.set_variant(ctx.get("variant", "FEC"))
    return d


def _mk_pactor(ctx):
    from listening_post._vendor.omnisdr.dsp.pactor_decoder import PactorStreamDecoder
    d = PactorStreamDecoder(AUDIO_RATE)
    d.set_variant("P1_100" if int(ctx.get("baud", 100)) == 100 else "P1_200")  # PACTOR II–IV are proprietary
    return d


_NAVTEX = re.compile(r"ZCZC\s*([A-Z])([A-Z])(\d\d)\s*(.*?)\s*NNNN", re.S)
NAVTEX_SUBJECTS = {"A": "navigational warning", "B": "meteorological warning", "C": "ice report",
                   "D": "search and rescue / piracy", "E": "weather forecast", "F": "pilot service",
                   "G": "AIS", "H": "LORAN", "J": "GNSS", "K": "other navaid", "L": "navigational warning (additional)",
                   "V": "special service", "W": "special service", "X": "special service", "Y": "special service",
                   "Z": "no messages on hand"}


def parse_navtex(text: str) -> list[dict]:
    """NAVTEX messages: ZCZC B1 B2 B3B4 … NNNN (B1 station, B2 subject, B3B4 serial)."""
    out = []
    for m in _NAVTEX.finditer(text.upper()):
        out.append({"station": m.group(1), "subject": m.group(2),
                    "subject_name": NAVTEX_SUBJECTS.get(m.group(2), "unknown"), "serial": m.group(3),
                    "body": m.group(4)[:2000]})
    return out


def _mk_rtty(ctx):
    from listening_post._vendor.omnisdr.dsp.digital_decoder import RttyStreamDecoder
    d = RttyStreamDecoder(AUDIO_RATE, baud=float(ctx.get("baud", 45.45)))
    shift = float(ctx.get("shift_hz", 170))
    d.configure_pair(2210 - shift / 2, 2210 + shift / 2, reversed_polarity=bool(ctx.get("reversed", False)))
    return d


def _run_rtty(audio: np.ndarray, ctx: dict) -> DecodeResult:
    """Both polarities: off-air RTTY arrives mark-high or mark-low depending on the sideband it was
    sent and received on. Keep the plausible one."""
    best = None
    for rev in (False, True):
        r = _run_stream("rtty", _mk_rtty)(audio, {**ctx, "reversed": rev})
        r.validation += f"; polarity {'reversed' if rev else 'normal'}"
        key = (r.valid, r.confidence)
        if best is None or key > best[0]:
            best = (key, r)
    return best[1]


def _mk_psk31(ctx):
    from listening_post._vendor.omnisdr.dsp.digital_decoder import Psk31StreamDecoder
    return Psk31StreamDecoder(AUDIO_RATE, carrier_hz=1000.0)


def _run_afsk1200(audio: np.ndarray, ctx: dict) -> DecodeResult:
    from listening_post._vendor.omnisdr.dsp.digital_decoder import Afsk1200Decoder

    dec = Afsk1200Decoder(AUDIO_RATE)
    frames: list[str] = []
    for i in range(0, len(audio), 4800):
        frames += dec.process(audio[i:i + 4800])
    msgs = [{"frame": f} for f in dict.fromkeys(frames)]
    return DecodeResult("afsk1200", msgs, "\n".join(m["frame"] for m in msgs), bool(msgs),
                        f"{len(msgs)} AX.25 frame(s), FCS checked" if msgs else "no FCS-valid frames",
                        confidence=1.0 if msgs else 0.0)


def _run_wspr(audio: np.ndarray, ctx: dict) -> DecodeResult:
    from listening_post.decoders import wspr
    # audio window starts `lead_s` before the even minute; transmissions start 1 s after it
    decs = wspr.decode(audio)
    dial = ctx.get("dial_hz", 0)
    for d in decs:
        d["rf_hz"] = int(round(dial + d["audio_hz"])) if dial else None
        d["dt_s"] = round(d["dt_s"] - ctx.get("lead_s", 0.0), 2)
    return DecodeResult("wspr", decs, "\n".join(d["message"] for d in decs), bool(decs),
                        f"{len(decs)} message(s): sequential decode to a zero tail, re-encoded symbols agree, "
                        "call/locator/power well formed" if decs else "no valid transmissions",
                        confidence=1.0 if decs else 0.0)


def _ext_result(name: str, msgs: list[dict], what: str) -> DecodeResult:
    checked = [m for m in msgs if m.get("checked")]
    text = "\n".join(m.get("frame") or m.get("text") or m.get("header") or m.get("raw") or json.dumps(m)[:200]
                      for m in msgs)
    note = f"{len(checked)} {what} passed the tool's integrity check" if checked else (
        f"{len(msgs)} unchecked output line(s)" if msgs else "no output")
    return DecodeResult(name, msgs[:200], text[:4000], bool(checked), note, confidence=1.0 if checked else 0.0)


def _run_multimon(audio: np.ndarray, ctx: dict) -> DecodeResult:
    from listening_post.decoders import external
    return _ext_result("multimon-ng", external.run_multimon(audio, AUDIO_RATE, ctx.get("modes")), "message(s)")


def _run_direwolf(audio: np.ndarray, ctx: dict) -> DecodeResult:
    from listening_post.decoders import external
    return _ext_result("direwolf", external.run_direwolf(audio, AUDIO_RATE), "AX.25 frame(s)")


def _run_rtl433(audio, ctx: dict) -> DecodeResult:
    from listening_post.decoders import external
    if ctx.get("iq") is None:
        raise BadParam("rtl_433 needs I/Q (this source provides none)")
    msgs = external.run_rtl433(ctx["iq"], ctx["iq_rate"], ctx["center_hz"])
    return _ext_result("rtl_433", msgs, "device message(s)")


def _need_iq(ctx: dict, name: str) -> None:
    if ctx.get("iq") is None:
        raise BadParam(f"{name} needs I/Q (this source provides none)")


def _run_readsb(audio, ctx: dict) -> DecodeResult:
    from listening_post.decoders import external
    _need_iq(ctx, "readsb")
    return _ext_result("readsb", external.run_readsb(ctx["iq"], ctx["iq_rate"]), "aircraft")


def _run_ais(audio, ctx: dict) -> DecodeResult:
    from listening_post.decoders import external
    _need_iq(ctx, "AIS-catcher")
    return _ext_result("ais-catcher", external.run_ais_catcher(ctx["iq"], ctx["iq_rate"], ctx["center_hz"]), "vessel(s)")


def _run_acarsdec(audio, ctx: dict) -> DecodeResult:
    from listening_post.decoders import external
    _need_iq(ctx, "acarsdec")
    return _ext_result("acarsdec", external.run_acarsdec(ctx["iq"], ctx["iq_rate"], ctx["center_hz"]), "ACARS message(s)")


def _run_dumpvdl2(audio, ctx: dict) -> DecodeResult:
    from listening_post.decoders import external
    _need_iq(ctx, "dumpvdl2")
    return _ext_result("dumpvdl2", external.run_dumpvdl2(ctx["iq"], ctx["iq_rate"], ctx["center_hz"]), "VDL2 frame(s)")


DSD_MODE_FLAGS = {"auto": "-fa", "dmr": "-fs", "p25": "-f1", "p25p2": "-f2", "nxdn48": "-fi", "nxdn96": "-fn",
                  "ysf": "-fy", "dstar": "-fd", "dpmr": "-fm", "m17": "-fz"}


def _run_dsd(audio, ctx: dict) -> DecodeResult:
    from listening_post.decoders import external
    _need_iq(ctx, "dsd-fme")
    flag = DSD_MODE_FLAGS.get(str(ctx.get("protocol", "auto")).lower().replace("-", ""), "-fa")
    return _ext_result("dsd-fme", external.run_dsd_fme(ctx["iq"], ctx["iq_rate"], flag), "frame(s) with decoded IDs")




def _build() -> dict[str, Decoder]:
    regs = [
        Decoder("ft8", ["FT8"], "usb", 1500, "stable", "native", slot_s=15.0, min_duration_s=15.5,
                default_duration_s=15.5, run=_run_ft8,
                notes="multi-pass with subtraction; 147/206 WSJT-X reference decodes on the ft8_lib set"),
        Decoder("wspr", ["WSPR"], "usb", 1500, "stable", "native", slot_s=120.0, min_duration_s=116,
                default_duration_s=116, run=_run_wspr,
                notes="type-1 messages; synthetic two-signal decodes to −28 dB; validated off-air (ZL1ROT, 20 m: "
                      "W3DVX FN11 matched its licence grid FN11lg); 0/30 random inputs produced a message"),
        Decoder("cw", ["CW"], "cw", 0, "stable", "native", min_duration_s=4, default_duration_s=20, bandwidth_hz=500,
                run=_run_cw, notes="offline matched-filter decoder, 5–50 WPM search",
                cer={"0": 0.0, "-6": 0.0, "-9": 0.0, "-12": 0.17}, cer_reference="synthetic Morse, 12/20/30 WPM"),
        Decoder("rtty", ["RTTY 45.45/170"], "usb", 2210, "stable", "native", min_duration_s=4, default_duration_s=15,
                run=_run_rtty, notes="dial = signal centre − 2210 Hz; both polarities tried",
                cer={"0": 0.0, "-3": 0.0, "-6": 0.15, "-9": 0.6}, cer_reference="synthetic ITA2"),
        Decoder("psk31", ["BPSK31"], "usb", 1000, "stable", "native", min_duration_s=4, default_duration_s=15,
                run=_run_stream("psk31", _mk_psk31),
                cer={"-6": 0.0, "-9": 0.0, "-12": 0.08}, cer_reference="synthetic varicode"),
        Decoder("afsk1200", ["APRS", "AX.25 1200"], "nfm", 0, "stable", "native", min_duration_s=2, default_duration_s=12,
                bandwidth_hz=12_500, run=_run_afsk1200, notes="Bell 202 + HDLC; frames FCS-checked"),
    ]
    regs += [
        Decoder("olivia", ["Olivia 8/250", "Olivia 16/500", "Olivia 32/1000"], "usb", 1500, "experimental", "native",
                min_duration_s=10, default_duration_s=30, run=_run_text("olivia", _mk_olivia, index=1),
                notes="dial = centre − 1500 Hz; variant auto-detected",
                cer={"8/250": {"-9": 0.0, "-12": 0.0, "-15": 0.12}, "16/500": {"-12": 0.0, "-15": 0.6},
                     "32/1000": {"-9": 0.0, "-12": 0.25}},
                cer_reference="audio from the vendored encoder only"),
        Decoder("navtex", ["SITOR-B", "NAVTEX", "AMTOR-B"], "usb", 1700, "experimental", "native",
                min_duration_s=10, default_duration_s=60, run=_run_text("navtex", _mk_amtor, post=parse_navtex),
                notes="dial = centre − 1700 Hz (518 kHz NAVTEX: dial 516.3 kHz); NAVTEX framing parsed",
                cer={"-3": 0.0, "-6": 0.23, "-9": 0.52}, cer_reference="audio from the vendored encoder only"),
        Decoder("pactor1", ["PACTOR I"], "usb", 1500, "experimental", "native", min_duration_s=6, default_duration_s=20,
                run=_run_text("pactor1", _mk_pactor, index=1),
                notes="PACTOR I only (II–IV are proprietary and not attempted); frames CRC-16 checked",
                cer={"-3": 0.0, "-6": 0.38, "-9": 1.0}, cer_reference="audio from the vendored encoder only"),
    ]
    regs += [
        Decoder("multimon-ng", ["POCSAG", "FLEX", "EAS/SAME", "DTMF", "APRS"], "nfm", 0, "stable", "subprocess",
                min_duration_s=5, default_duration_s=20, bandwidth_hz=12_500, run=_run_multimon, binary="multimon-ng",
                install_hint="sudo apt install multimon-ng", notes="fed 22.05 kHz NFM audio; DTMF is never 'valid'"),
        Decoder("direwolf", ["APRS", "AX.25 1200"], "nfm", 0, "stable", "subprocess", min_duration_s=5,
                default_duration_s=20, bandwidth_hz=12_500, run=_run_direwolf, binary="direwolf",
                install_hint="sudo apt install direwolf", notes="fed 22.05 kHz NFM audio"),
        Decoder("rtl_433", ["ISM OOK/FSK devices"], "iq", 0, "stable", "subprocess", min_duration_s=10,
                default_duration_s=40, bandwidth_hz=200_000, run=_run_rtl433, binary="rtl_433",
                install_hint="sudo apt install rtl-433",
                notes="fed 250 kS/s 8-bit I/Q from the station (no device hand-off); sensors often repeat every 30–60 s"),
    ]
    untested = "parser follows the tool's documented output; not yet run against the real binary here"
    from listening_post.decoders import external  # rates and fixed centres of the I/Q tools
    regs += [
        Decoder("readsb", ["ADS-B", "Mode S"], "iq", 0, "stable", "subprocess", min_duration_s=5, default_duration_s=20,
                bandwidth_hz=1_900_000, iq_rate=2_400_000, run=_run_readsb, binary="readsb",
                install_hint="build from github.com/wiedehopf/readsb (make RTLSDR=no is enough: input is a file)",
                notes="1090 MHz; fed 2.4 MS/s 8-bit I/Q on stdin (--device-type ifile); one entry per aircraft; "
                      "DF11/17/18 count as checked (CRC-24 with the address in clear). Verified live on an RTL-SDR."),
        Decoder("ais-catcher", ["AIS"], "iq", 0, "stable", "subprocess", min_duration_s=10, default_duration_s=60,
                bandwidth_hz=100_000, iq_rate=288_000, fixed_dial_hz=162_000_000, run=_run_ais, binary="AIS-catcher",
                install_hint="build from github.com/jvde-github/AIS-catcher (cmake; no SDR libraries needed for file input)",
                notes="captures both channels (161.975 / 162.025 MHz) around 162.000 MHz; 288 kS/s CU8 on stdin; "
                      "one entry per MMSI; ships report every 2–180 s. Verified with the real binary on a synthetic "
                      "GMSK burst (no vessels in range of the test station)."),
        Decoder("acarsdec", ["ACARS", "CPDLC", "ADS-C"], "iq", 0, "stable", "subprocess", min_duration_s=10,
                default_duration_s=60, bandwidth_hz=external.ACARS_SPAN_HZ, iq_rate=external.ACARS_RATE,
                fixed_dial_hz=external.ACARS_CENTER_HZ, run=_run_acarsdec, binary="acarsdec",
                install_hint="build libacars (github.com/szpajder/libacars) first, then github.com/f00b4r0/acarsdec "
                             "with libcjson (the maintained fork; TLeconte's original has no --iqfile input); without "
                             "libacars, CPDLC and ADS-C stay undecoded text",
                notes="one capture around 130.875 MHz decodes every VHF ACARS channel from 130.025 to 131.725 MHz at "
                      "once (a frequency outside that span is captured on its own with the channels near it); 1.92 MS/s "
                      "U8 I/Q via --iqfile /dev/stdin; messages reach output only after CRC. FANS-1/A CPDLC (FAA Data "
                      "Comm, oceanic clearances) and ADS-C reports carried in ACARS are decoded by libacars into an "
                      "'atc' field. Verified live on an RTL-SDR."),
        Decoder("dumpvdl2", ["VDL2", "CPDLC", "ADS-C"], "iq", 0, "stable", "subprocess", min_duration_s=10,
                default_duration_s=60, bandwidth_hz=external.VDL2_SPAN_HZ, iq_rate=external.VDL2_RATE,
                fixed_dial_hz=external.VDL2_CENTER_HZ, run=_run_dumpvdl2, binary="dumpvdl2",
                install_hint="build libacars (github.com/szpajder/libacars), then github.com/szpajder/dumpvdl2 "
                             "(needs glib2)",
                notes="one capture around 136.8125 MHz decodes every VDL2 channel from 136.650 to 136.975 MHz (136.975 "
                      "is the common signalling channel); 1.05 MS/s U8 I/Q (--oversample 10); frames pass the HDLC FCS "
                      "before output. CPDLC (FANS-1/A over ACARS, and ATN B1) and ADS-C are decoded by libacars into an "
                      "'atc' field; most US Data Comm traffic travels this way. Verified live on an RTL-SDR."),
        Decoder("dsd-fme", ["DMR", "P25", "NXDN", "D-STAR", "YSF", "dPMR", "M17"], "iq", 0, "experimental", "subprocess",
                min_duration_s=5, default_duration_s=20, bandwidth_hz=12_500, iq_rate=48_000, run=_run_dsd,
                binary="dsd-fme", install_hint="build from github.com/lwvmobile/dsd-fme (needs mbelib-forked, itpp, "
                                               "libsndfile, ncurses, pulseaudio)",
                notes="fed a 48 kHz flat FM-discriminator WAV; protocol auto-detected (-fa); decodes IDs only, "
                      "never voice audio. Experimental: console "
                      "format parsing is unverified, so it cannot confirm an event yet. " + untested),
    ]
    return {d.name: d for d in regs}


def _plugins(regs: dict[str, Decoder]) -> dict[str, Decoder]:
    """Decoders from installed plugins (entry point group `listening_post.decoders`), e.g. the
    GPL-licensed listening-post-js8. A plugin that fails to load is listed, not fatal."""
    from importlib.metadata import entry_points
    for ep in entry_points(group="listening_post.decoders"):
        try:
            for d in ep.load()():
                regs.setdefault(d.name, d)
        except Exception as e:  # noqa: BLE001
            regs.setdefault(ep.name, Decoder(ep.name, [], "usb", 0, "experimental", "plugin",
                                             notes=f"plugin failed to load: {type(e).__name__}: {e}"))
    if "js8" not in regs:
        regs["js8"] = Decoder("js8", ["JS8 (JS8Call)"], "usb", 1500, "experimental", "plugin",
                              install_hint="pip install -e plugins/listening-post-js8  (GPL-3.0 plugin)",
                              notes="JS8Call decoding lives in a separate GPL-licensed plugin")
    return regs


REGISTRY = _plugins(_build())


def get(name: str) -> Decoder:
    d = REGISTRY.get(name.lower())
    if d is None:
        raise BadParam(f"unknown decoder {name!r}", hint=f"one of {', '.join(REGISTRY)}")
    if not d.installed:
        raise DecoderMissing(f"{d.name} is not installed", hint=d.install_hint)
    if d.run is None:
        raise DecoderMissing(f"{d.name} is installed but its adapter is not implemented yet", hint=d.notes)
    return d


def status() -> list[dict]:
    return [d.info() for d in REGISTRY.values()]
