"""Join JS8 frames into messages the way JS8Call's band activity does: a transmission is a run
of frames at the same audio offset in consecutive slots, the first flagged FIRST and the last
flagged LAST (a single-frame message carries both).

GPL-3.0-or-later; see LICENSE.
"""
from __future__ import annotations

from dataclasses import dataclass, field

FREQ_TOL_HZ = 10.0


@dataclass
class Pending:
    submode: str
    audio_hz: float
    started: float
    last_slot: float
    frames: list[dict] = field(default_factory=list)


class Assembler:
    def __init__(self):
        self.open: list[Pending] = []

    def feed(self, slot_t: float, period_s: float, submode: str, frames: list[dict]) -> list[dict]:
        """Add one slot's frames of one submode; returns messages completed by them, and earlier
        ones of that submode abandoned as partial (quiet for two slots)."""
        done = []
        for f in frames:
            p = next((p for p in self.open if p.submode == f["submode"]
                      and abs(p.audio_hz - f["audio_hz"]) <= FREQ_TOL_HZ), None)
            if f["first"]:
                if p is not None:  # a new transmission replaces an unfinished one
                    done.append(self._finish(p, complete=False))
                p = Pending(f["submode"], f["audio_hz"], slot_t, slot_t)
                self.open.append(p)
            elif p is None:  # middle/last frame whose start we missed
                p = Pending(f["submode"], f["audio_hz"], slot_t, slot_t)
                p.frames.append({**f, "missing_before": True})
                self.open.append(p)
                if f["last"]:
                    done.append(self._finish(p, complete=False))
                continue
            p.frames.append(f)
            p.last_slot = slot_t
            if f["last"]:
                done.append(self._finish(p, complete=True))
        # transmissions that went quiet for two slots are reported as partial
        for p in list(self.open):
            if p.submode == submode and slot_t - p.last_slot >= 2 * period_s:
                done.append(self._finish(p, complete=False))
        return done

    def flush(self) -> list[dict]:
        return [self._finish(p, complete=False) for p in list(self.open)]

    def _finish(self, p: Pending, complete: bool) -> dict:
        if p in self.open:
            self.open.remove(p)
        fr = p.frames
        text = "".join(f["text"] for f in fr).strip()
        head = fr[0] if fr else {}
        return {"text": text, "complete": complete and not head.get("missing_before"), "submode": p.submode,
                "audio_hz": round(sum(f["audio_hz"] for f in fr) / max(1, len(fr)), 1),
                "rf_hz": head.get("rf_hz"), "t_start": p.started, "frames": len(fr),
                "snr_db": max((f["snr_db"] for f in fr), default=None),
                "callsign": next((f["callsign"] for f in fr if f.get("callsign")), None),
                "to": next((f["to"] for f in fr if f.get("to")), None),
                "grid": next((f["grid"] for f in fr if f.get("grid")), None),
                "kind": head.get("kind"), "frame_texts": [f["frame"] for f in fr]}
