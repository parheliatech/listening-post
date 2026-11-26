"""Frequency-string parsing: Hz by default, with k/M/G suffixes ('14.074M', '433.92 MHz', 7074000)."""
from __future__ import annotations

import re

from listening_post.errors import BadFreq

_UNITS = {"": 1, "hz": 1, "k": 1e3, "khz": 1e3, "m": 1e6, "mhz": 1e6, "g": 1e9, "ghz": 1e9}
_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)\s*([kKmMgG]?(?:[hH][zZ])?)\s*$")


def parse_freq(value: int | float | str, *, field: str = "freq") -> int:
    """Return integer Hz. Bare numbers are Hz; a bare number below 1 kHz with a decimal point is rejected
    because it is almost always a forgotten unit (e.g. 14.074 meaning MHz)."""
    if isinstance(value, bool):
        raise BadFreq(f"{field}: not a frequency: {value!r}")
    if isinstance(value, (int, float)):
        hz = float(value)
        text = repr(value)
        unit = ""
    else:
        m = _RE.match(str(value))
        if not m:
            raise BadFreq(f"{field}: cannot parse {value!r}", hint="use Hz (7074000) or a unit: '7.074 MHz', '7074k'")
        text, unit = m.group(1), m.group(2).lower()
        hz = float(text) * _UNITS[unit]
    if hz < 0 or hz > 300e9:
        raise BadFreq(f"{field}: {value!r} out of range", hint="0 Hz .. 300 GHz")
    # a fractional bare number below 1 kHz is almost always a forgotten unit (14.074 meaning MHz);
    # integral values (400, 400.0 after JSON coercion) and bandwidths are taken as Hz
    if unit == "" and hz < 1000 and hz != int(hz) and not field.startswith("bandwidth"):
        raise BadFreq(
            f"{field}: {value!r} looks like a value without its unit",
            hint=f"did you mean '{text} MHz' ({int(float(text) * 1e6)} Hz)?",
        )
    return int(round(hz))


def fmt_freq(hz: float) -> str:
    hz = float(hz)
    if hz >= 1e9:
        return f"{hz / 1e9:.9f}".rstrip("0").rstrip(".") + " GHz"
    if hz >= 1e6:
        return f"{hz / 1e6:.6f}".rstrip("0").rstrip(".") + " MHz"
    if hz >= 1e3:
        return f"{hz / 1e3:.3f}".rstrip("0").rstrip(".") + " kHz"
    return f"{hz:.0f} Hz"
