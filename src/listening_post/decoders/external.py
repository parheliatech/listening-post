"""Subprocess decoder adapters (SPEC §5): multimon-ng, direwolf, rtl_433.

Each adapter feeds the station's own samples to the tool on stdin (audio for multimon-ng and
direwolf, 8-bit I/Q for rtl_433), so no device hand-off is needed, and turns its output into
messages. `valid` follows the tool's own integrity checks (BCH for POCSAG/FLEX, FCS for AX.25,
per-protocol checksums in rtl_433); weakly checked outputs (DTMF) are never valid.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess

import numpy as np
from scipy import signal as sps

from listening_post.errors import DecoderMissing, UpstreamUnavailable

TIMEOUT_PAD_S = 20


def _run(argv: list[str], data: bytes, timeout_s: float) -> str:
    if shutil.which(argv[0]) is None:
        raise DecoderMissing(f"{argv[0]} is not installed")
    try:
        p = subprocess.run(argv, input=data, capture_output=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode(errors="replace")
        return out  # partial output is still useful
    if p.returncode not in (0, 1) and not p.stdout:
        raise UpstreamUnavailable(f"{argv[0]} exited with {p.returncode}",
                                  details={"stderr": p.stderr.decode(errors="replace")[-400:]})
    return p.stdout.decode(errors="replace")


def _pcm16(audio: np.ndarray, rate_in: int, rate_out: int) -> bytes:
    a = np.asarray(audio, dtype=np.float64)
    if rate_in != rate_out:
        from fractions import Fraction
        fr = Fraction(rate_out, rate_in).limit_denominator(1000)
        a = sps.resample_poly(a, fr.numerator, fr.denominator)
    pk = float(np.percentile(np.abs(a), 99.9)) if len(a) else 0.0
    if pk > 0:
        a = a * (0.7 / pk)
    return (np.clip(a, -1, 1) * 32767).astype("<i2").tobytes()


# ----------------------------------------------------------------------------------- multimon-ng

MULTIMON_MODES = ["POCSAG512", "POCSAG1200", "POCSAG2400", "FLEX", "EAS", "DTMF", "AFSK1200"]
_MM = re.compile(r"^(POCSAG\d+|FLEX(?:_NEXT)?|EAS|DTMF|AFSK1200|SAME)\s*[:|]\s*(.*)$")


def parse_multimon(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        m = _MM.match(line.strip())
        if not m:
            continue
        proto, rest = m.group(1), m.group(2).strip()
        msg: dict = {"protocol": proto, "raw": line.strip()[:500]}
        if proto.startswith("POCSAG"):
            a = re.search(r"Address:\s*(\d+)", rest)
            f = re.search(r"Function:\s*(\d+)", rest)
            t = re.search(r"(Alpha|Numeric):\s*(.*)$", rest)
            msg.update(address=int(a.group(1)) if a else None, function=int(f.group(1)) if f else None,
                       **({"format": t.group(1).lower(), "text": t.group(2).strip()} if t else {}))
            msg["checked"] = True  # multimon-ng prints only BCH-corrected codewords
        elif proto.startswith("FLEX"):
            msg.update(fields=[x.strip() for x in rest.split("|")], checked=True)
        elif proto in ("EAS", "SAME"):
            h = re.search(r"(ZCZC-[A-Z]{3}-[A-Z]{3}-[\d-]+\+\d{4}-\d{7}-[^-]{1,8}-)", rest)
            msg.update(header=h.group(1) if h else rest, checked=bool(h))
        elif proto == "DTMF":
            msg.update(digit=rest[:1], checked=False)
        elif proto == "AFSK1200":
            msg.update(text=rest, checked=True)  # AX.25 FCS checked by multimon-ng
        out.append(msg)
    return out


def run_multimon(audio: np.ndarray, rate: int, modes: list[str] | None = None, timeout_s: float | None = None) -> list[dict]:
    modes = modes or MULTIMON_MODES
    argv = ["multimon-ng", "-t", "raw", "-q"] + [x for m in modes for x in ("-a", m)] + ["-"]
    out = _run(argv, _pcm16(audio, rate, 22_050), timeout_s or len(audio) / rate + TIMEOUT_PAD_S)
    return parse_multimon(out)


# ----------------------------------------------------------------------------------- direwolf

_DW = re.compile(r"^(?:\[\d+(?:\.\d+)?\]\s*)?([A-Z0-9]{1,6}(?:-\d{1,2})?>[^:\s]+):(.*)$")


def parse_direwolf(text: str) -> list[dict]:
    out, seen = [], set()
    for line in text.splitlines():
        m = _DW.match(line.strip())
        if not m:
            continue
        frame = f"{m.group(1)}:{m.group(2)}"
        if frame in seen:
            continue
        seen.add(frame)
        out.append({"protocol": "AX.25", "frame": frame, "checked": True})
    return out


def run_direwolf(audio: np.ndarray, rate: int, timeout_s: float | None = None) -> list[dict]:
    # -r rate -n 1 channel -b 16 bit, read stdin ("-"), no colour, quiet heard lines
    argv = ["direwolf", "-r", "22050", "-n", "1", "-b", "16", "-t", "0", "-q", "hd", "-c", "/dev/null", "-"]
    out = _run(argv, _pcm16(audio, rate, 22_050), timeout_s or len(audio) / rate + TIMEOUT_PAD_S)
    return parse_direwolf(out)


# ----------------------------------------------------------------------------------- rtl_433

RTL433_RATE = 250_000


def iq_to_cu8(iq: np.ndarray) -> bytes:
    pk = float(np.percentile(np.abs(iq.view(np.float32)), 99.9)) if len(iq) else 0.0
    x = iq / pk * 0.9 if pk > 0 else iq
    inter = np.empty(2 * len(x), dtype=np.float32)
    inter[0::2], inter[1::2] = x.real, x.imag
    return np.clip(np.round(inter * 127.5 + 127.5), 0, 255).astype(np.uint8).tobytes()


def parse_rtl433(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if "model" not in d:
            continue
        d["checked"] = d.get("mic") in ("CRC", "CHECKSUM", "PARITY", "DIGEST") or "mic" not in d
        # sensors repeat each transmission several times: keep one message with a repeat count
        key = json.dumps({k: v for k, v in d.items() if k not in ("time", "rssi", "snr", "noise", "freq")}, sort_keys=True)
        prev = next((o for o in out if o.get("_key") == key), None)
        if prev is not None:
            prev["repeats"] = prev.get("repeats", 1) + 1
            continue
        d["_key"] = key
        out.append(d)
    for o in out:
        o.pop("_key", None)
    return out


def run_rtl433(iq: np.ndarray, rate: float, center_hz: float, timeout_s: float | None = None) -> list[dict]:
    if abs(rate - RTL433_RATE) > 1:
        from fractions import Fraction
        fr = Fraction(int(RTL433_RATE), int(round(rate))).limit_denominator(1000)
        iq = sps.resample_poly(iq, fr.numerator, fr.denominator).astype(np.complex64)
    argv = ["rtl_433", "-r", "cu8:-", "-s", str(RTL433_RATE), "-f", str(int(center_hz)), "-F", "json",
            "-M", "level", "-M", "protocol"]
    out = _run(argv, iq_to_cu8(iq), timeout_s or len(iq) / RTL433_RATE + TIMEOUT_PAD_S)
    return parse_rtl433(out)
