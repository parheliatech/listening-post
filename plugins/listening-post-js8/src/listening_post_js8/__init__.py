"""JS8Call decoder plugin for listening-post (GPL-3.0-or-later; see LICENSE)."""
from __future__ import annotations

import numpy as np

from listening_post_js8 import modem, varicode

CER_NOTE = ("synthetic, three signals per slot: Normal 100% to −16 dB, 94% at −19, 61% at −21 dB (2.5 kHz); "
            "frame text matches JS8Call's DecodedText on 41/41 reference frames")


def decode_frames(audio: np.ndarray, submode: str, dial_hz: float = 0.0, lead_s: float = 0.0, *,
                  fmin: float = 100.0, fmax: float = 3300.0) -> list[dict]:
    """Frames in one slot window of 12 kHz USB audio (window starting lead_s before the slot)."""
    out = []
    for f in modem.decode(audio, submode, fmin=fmin, fmax=fmax):
        u = varicode.unpack(f.frame, f.i3)
        out.append({"frame": f.frame, "i3": f.i3, "first": bool(f.i3 & varicode.FIRST),
                    "last": bool(f.i3 & varicode.LAST), "text": u.text, "kind": u.kind, "callsign": u.callsign,
                    "to": u.to, "grid": u.grid, "cmd": u.cmd, "submode": submode,
                    "audio_hz": f.freq_hz, "rf_hz": int(round(dial_hz + f.freq_hz)) if dial_hz else None,
                    "dt_s": round(f.dt_s - lead_s, 2), "snr_db": f.snr_db, "message": u.text.strip()})
    out.sort(key=lambda m: m["audio_hz"])
    return out


def decoders():
    """Entry point: listening-post Decoder objects for each JS8 submode."""
    from listening_post.decoders.registry import DecodeResult, Decoder

    def runner(sub):
        def run(audio, ctx):
            msgs = decode_frames(audio, sub, ctx.get("dial_hz", 0) or 0.0, ctx.get("lead_s", 0.0))
            return DecodeResult(f"js8{'' if sub == 'normal' else '-' + sub}", msgs,
                                "\n".join(m["message"] for m in msgs), bool(msgs),
                                f"{len(msgs)} frame(s), each LDPC + CRC-12 checked" if msgs else "no CRC-valid frames",
                                stability="experimental", confidence=0.9 if msgs else 0.0)
        return run

    out = []
    for sub, sm in modem.SUBMODES.items():
        name = "js8" if sub == "normal" else f"js8-{sub}"
        dur = sm.period_s + 0.5
        out.append(Decoder(name, [f"JS8 {sub.capitalize()}"], "usb", 1500, "experimental", "native",
                           slot_s=float(sm.period_s), min_duration_s=dur, default_duration_s=dur, run=runner(sub),
                           notes=f"JS8Call {sub} ({sm.nsps / 12000 * 1000:.0f} ms symbols, {sm.period_s} s slots); "
                                 "GPL plugin listening-post-js8",
                           cer_reference=CER_NOTE if sub == "normal" else None))
    return out
