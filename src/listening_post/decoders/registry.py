"""Decoder registry (SPEC §4.4, §5).

Every decoder takes 12 kHz audio demodulated at a stated dial frequency and returns a
`DecodeResult`. `valid` is the decoder's structural check (CRC, AX.25 FCS, plausible
ITA2/varicode/Morse text with a callsign); only a valid result from a `stable` decoder may mark
an event confirmed. Subprocess decoders are listed with their install state so the agent learns
what is missing instead of getting nothing.
"""
from __future__ import annotations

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

    @property
    def installed(self) -> bool:
        if self.kind == "native":
            return True
        return self.binary is not None and shutil.which(self.binary) is not None

    def info(self) -> dict:
        return {"name": self.name, "modes": self.modes, "kind": self.kind, "stability": self.stability,
                "installed": self.installed, "runnable": self.installed and self.run is not None,
                "input": f"audio {AUDIO_RATE} Hz, {self.demod.upper()}", "slot_s": self.slot_s or None,
                "install_hint": None if self.installed else self.install_hint, "notes": self.notes or None}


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


def _mk_cw(ctx):
    from listening_post._vendor.omnisdr.dsp.digital_decoder import CwStreamDecoder
    return CwStreamDecoder(AUDIO_RATE, target_pitch_hz=700)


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


_SUB = [
    ("dsd-fme", ["DMR", "P25", "NXDN", "D-STAR", "YSF"], "nfm", "dsd-fme", "build from github.com/lwvmobile/dsd-fme"),
    ("multimon-ng", ["POCSAG", "FLEX", "EAS", "DTMF", "APRS"], "nfm", "multimon-ng", "apt install multimon-ng"),
    ("rtl_433", ["ISM OOK/FSK devices"], "iq", "rtl_433", "apt install rtl-433"),
    ("direwolf", ["APRS", "AX.25"], "nfm", "direwolf", "apt install direwolf"),
    ("readsb", ["ADS-B"], "iq", "readsb", "build from github.com/wiedehopf/readsb"),
    ("ais-catcher", ["AIS"], "iq", "AIS-catcher", "build from github.com/jvde-github/AIS-catcher"),
    ("acarsdec", ["ACARS"], "am", "acarsdec", "build from github.com/TLeconte/acarsdec"),
    ("dumpvdl2", ["VDL2"], "iq", "dumpvdl2", "build from github.com/szpajder/dumpvdl2"),
]


def _build() -> dict[str, Decoder]:
    regs = [
        Decoder("ft8", ["FT8"], "usb", 1500, "stable", "native", slot_s=15.0, min_duration_s=15.5,
                default_duration_s=15.5, run=_run_ft8,
                notes="multi-pass with subtraction; 147/206 WSJT-X reference decodes on the ft8_lib set"),
        Decoder("cw", ["CW"], "cw", 0, "stable", "native", min_duration_s=4, default_duration_s=15, bandwidth_hz=500,
                run=_run_stream("cw", _mk_cw, cw=True),
                notes="weak below about −3 dB SNR (2.5 kHz); detector rewrite planned"),
        Decoder("rtty", ["RTTY 45.45/170"], "usb", 2210, "stable", "native", min_duration_s=4, default_duration_s=15,
                run=_run_rtty, notes="dial = signal centre − 2210 Hz; both polarities tried"),
        Decoder("psk31", ["BPSK31"], "usb", 1000, "stable", "native", min_duration_s=4, default_duration_s=15,
                run=_run_stream("psk31", _mk_psk31)),
        Decoder("afsk1200", ["APRS", "AX.25 1200"], "nfm", 0, "stable", "native", min_duration_s=2, default_duration_s=12,
                bandwidth_hz=12_500, run=_run_afsk1200, notes="Bell 202 + HDLC; frames FCS-checked"),
    ]
    regs += [Decoder(n, m, d, 0, "stable", "subprocess", binary=b, install_hint=h,
                     notes="subprocess adapter arrives in Phase 3") for n, m, d, b, h in _SUB]
    return {d.name: d for d in regs}


REGISTRY = _build()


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
