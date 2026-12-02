"""Subprocess decoder adapters (SPEC §5): multimon-ng, direwolf, rtl_433, readsb, AIS-catcher, acarsdec, dumpvdl2, dsd-fme.

Each adapter feeds the station's own samples to the tool (audio for multimon-ng and direwolf;
8-bit I/Q on stdin at the tool's fixed rate for rtl_433, readsb, AIS-catcher, acarsdec and dumpvdl2;
a 48 kHz discriminator WAV for dsd-fme), so no device hand-off is needed, and turns its output into
messages. `valid` follows the tool's own integrity checks (BCH for POCSAG/FLEX, FCS for AX.25 and
VDL2, per-protocol checksums in rtl_433, CRC-24 for Mode S, CRC for AIS and ACARS); weakly checked
outputs (DTMF, Mode S without a clear address) are never valid.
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


CU8_CHUNK = 1 << 20  # complex samples converted per step (keeps the float copies small)
CU8_MAX_GAIN = 16.0  # a weak (filtered, narrow) channel is lifted at most this much before 8-bit quantization


def iq_to_cu8(iq: np.ndarray) -> bytes:
    """Interleaved unsigned 8-bit I/Q (rtl_sdr's format) from full-scale (±1) complex samples.

    The gain comes from the true peak, never a percentile: short bursts (ADS-B pulses, AIS packets) are the
    rarest, strongest samples and must not be clipped, and the noise must keep its level relative to them.
    Full-scale input passes at unit gain; only a weak channel is lifted (up to CU8_MAX_GAIN) so it is not lost
    in the 8-bit steps.
    """
    flat = np.asarray(iq, dtype=np.complex64).view(np.float32)
    if not len(flat):
        return b""
    pk = max(float(np.max(flat)), -float(np.min(flat)))
    gain = min(0.95 / pk, CU8_MAX_GAIN) if pk > 0 else 1.0
    out = np.empty(len(flat), dtype=np.uint8)
    for s in range(0, len(flat), 2 * CU8_CHUNK):
        part = flat[s:s + 2 * CU8_CHUNK] * (gain * 127.5) + 127.5
        np.clip(np.rint(part, out=part), 0, 255, out=part)
        out[s:s + len(part)] = part
    return out.tobytes()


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


# ----------------------------------------------------------------------------------- shared I/Q helpers

def resample_iq(iq: np.ndarray, rate: float, target: float) -> np.ndarray:
    """The channel at exactly `target` S/s (the tools assume their own fixed rates)."""
    if abs(rate - target) <= 1:
        return np.asarray(iq, dtype=np.complex64)
    from fractions import Fraction
    fr = Fraction(int(round(target)), int(round(rate))).limit_denominator(1000)
    return sps.resample_poly(iq, fr.numerator, fr.denominator).astype(np.complex64)


def shift_iq(iq: np.ndarray, rate: float, shift_hz: float) -> np.ndarray:
    """Move a signal `shift_hz` up (so content at −shift lands on 0 Hz)."""
    if not shift_hz:
        return iq
    n = np.arange(len(iq))
    return (iq * np.exp(2j * np.pi * shift_hz * n / rate)).astype(np.complex64)


def _merge_by(msgs: list[dict], key: str) -> list[dict]:
    """One entry per `key` value (aircraft, vessel): first message's fields, a count, later values filled in."""
    out: dict = {}
    for m in msgs:
        k = m.get(key)
        if k is None:
            out[id(m)] = m
            continue
        prev = out.get(k)
        if prev is None:
            out[k] = {**m, "count": 1}
            continue
        prev["count"] += 1
        for f, v in m.items():
            if v not in (None, "") and prev.get(f) in (None, ""):
                prev[f] = v
    return list(out.values())


# ----------------------------------------------------------------------------------- readsb (ADS-B / Mode S)

READSB_RATE = 2_400_000
_AIS6 = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ##### ###############0123456789######"


def _modes_callsign(me: bytes) -> str:
    bits = int.from_bytes(me, "big")  # 56-bit ME field: TC(5) CA(3) then 8 × 6-bit characters
    return "".join(_AIS6[(bits >> (42 - 6 * i)) & 0x3F] for i in range(8)).replace("#", "").strip()


def parse_readsb_raw(text: str) -> list[dict]:
    """readsb --raw prints one CRC-checked message per line as `*<hex>;` (optionally after an `@<mlat>`
    timestamp). DF 11/17/18 carry the ICAO address in clear with their own parity, so they are counted as
    checked; other DFs overlay the address on the parity and are kept only as context."""
    msgs = []
    for line in text.splitlines():
        m = re.search(r"\*([0-9A-Fa-f]{14}|[0-9A-Fa-f]{28});", line)
        if not m:
            continue
        b = bytes.fromhex(m.group(1))
        df = b[0] >> 3
        msg: dict = {"protocol": "Mode S", "df": df, "hex": m.group(1).upper()}
        if df in (11, 17, 18):
            msg["icao"] = b[1:4].hex().upper()
            msg["checked"] = True
            if df in (17, 18) and len(b) == 14:
                tc = b[4] >> 3
                msg["typecode"] = tc
                if 1 <= tc <= 4:
                    msg["callsign"] = _modes_callsign(b[4:11])
        else:
            msg["checked"] = False
        msgs.append(msg)
    planes = _merge_by([m for m in msgs if m.get("icao")], "icao")
    for p in planes:
        p.pop("hex", None)
        p.pop("typecode", None)
        p["protocol"] = "ADS-B" if p.get("df") in (17, 18) else "Mode S"
        p["text"] = f"{p['icao']} {p.get('callsign') or ''} ({p['count']} msg)".replace("  ", " ")
    others = sum(1 for m in msgs if not m.get("icao"))
    if others:
        planes.append({"protocol": "Mode S", "other_messages": others, "checked": False,
                       "text": f"{others} Mode S message(s) without a clear address"})
    return planes


def run_readsb(iq: np.ndarray, rate: float, timeout_s: float | None = None) -> list[dict]:
    x = resample_iq(iq, rate, READSB_RATE)
    argv = ["readsb", "--device-type", "ifile", "--ifile", "-", "--iformat", "UC8", "--no-interactive", "--raw"]
    out = _run(argv, iq_to_cu8(x), timeout_s or len(x) / READSB_RATE + TIMEOUT_PAD_S)
    return parse_readsb_raw(out)


# ----------------------------------------------------------------------------------- AIS-catcher

AIS_RATE = 288_000
AIS_CENTER_HZ = 162_000_000  # AIS-catcher expects channels A/B at −25/+25 kHz of the centre


def parse_ais_catcher(text: str) -> list[dict]:
    """AIS-catcher -o 5 prints one JSON object per CRC-checked AIS message."""
    msgs = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if "mmsi" not in d:
            continue
        keep = {k: d.get(k) for k in ("mmsi", "type", "channel", "shipname", "callsign", "lat", "lon", "speed",
                                       "course", "heading", "status_text", "shiptype_text", "destination",
                                       "signalpower") if d.get(k) not in (None, "")}
        keep.update(protocol="AIS", checked=True, nmea=(d.get("nmea") or [None])[0])
        msgs.append(keep)
    vessels = _merge_by(msgs, "mmsi")
    for v in vessels:
        v["text"] = f"MMSI {v['mmsi']} {v.get('shipname') or ''} ({v['count']} msg)".replace("  ", " ")
    return vessels


def run_ais_catcher(iq: np.ndarray, rate: float, center_hz: float, timeout_s: float | None = None) -> list[dict]:
    x = resample_iq(shift_iq(iq, rate, center_hz - AIS_CENTER_HZ), rate, AIS_RATE)
    argv = ["AIS-catcher", "-r", "CU8", ".", "-s", str(AIS_RATE), "-o", "5"]
    out = _run(argv, iq_to_cu8(x), timeout_s or len(x) / AIS_RATE + TIMEOUT_PAD_S)
    return parse_ais_catcher(out)


# ----------------------------------------------------------------------------------- ATC data link (libacars)
# acarsdec and dumpvdl2 hand ACARS application payloads to libacars, which decodes FANS-1/A CPDLC and ADS-C
# (ARINC 622, the FAA Data Comm / oceanic path) and, in dumpvdl2, ATN B1 CPDLC (X.25/CLNP/COTP stack).  The
# decoded trees sit under "libacars" (acarsdec) or inside the AVLC frame (dumpvdl2); both are searched alike.

def _leaf_values(d, out: list, name: str | None = None, depth: int = 0) -> None:
    """Compact 'name=value' pairs from a libacars data subtree: choice tags dropped, val+unit joined, each value
    named after the nearest field above it (the generic "data" wrapper skipped)."""
    if depth > 12 or len(out) >= 24:
        return
    pre = f"{name}=" if name else ""
    if isinstance(d, dict):
        if "val" in d and "unit" in d and len(d) == 2:
            v = d["val"]
            out.append(pre + (f"{v:g} {d['unit']}".strip() if isinstance(v, (int, float)) else str(v)))
            return
        if set(d) >= {"hour", "min"} and len(d) <= 3:
            out.append(pre + f"{d['hour']:02d}:{d['min']:02d}" + (f":{d['sec']:02d}" if "sec" in d else ""))
            return
        if set(d) >= {"deg", "min", "dir"}:
            out.append(pre + f"{d['deg']}\u00b0{d['min']:g}'{str(d['dir'])[:1].upper()}")
            return
        for k, v in d.items():
            if k in ("choice", "choice_label", "err"):
                continue
            if isinstance(v, (str, int, float)) and not isinstance(v, bool):
                out.append(f"{k}={v}")
            else:
                _leaf_values(v, out, name if k == "data" else k, depth + 1)
    elif isinstance(d, list):
        for v in d:
            _leaf_values(v, out, name, depth + 1)


def _elements(d, out: list, depth: int = 0) -> None:
    """Every CPDLC message element (choice_label + its data) in a subtree, in order."""
    if depth > 16:
        return
    if isinstance(d, dict):
        if "choice_label" in d and str(d.get("choice", "")).lower().startswith(("um", "dm")):
            vals: list = []
            _leaf_values(d.get("data"), vals)
            out.append({"element": d["choice_label"], **({"values": vals} if vals else {})})
            return
        for v in d.values():
            _elements(v, out, depth + 1)
    elif isinstance(d, list):
        for v in d:
            _elements(v, out, depth + 1)


def _find_key(d, names: tuple, depth: int = 0):
    """(name, value) of the first dict key in `names`, searching depth-first."""
    if depth > 20:
        return None
    if isinstance(d, dict):
        for k, v in d.items():
            if k in names:
                return k, v
        for v in d.values():
            r = _find_key(v, names, depth + 1)
            if r:
                return r
    elif isinstance(d, list):
        for v in d:
            r = _find_key(v, names, depth + 1)
            if r:
                return r
    return None


def atc_datalink(tree) -> dict | None:
    """CPDLC / ADS-C content libacars decoded inside an ACARS or VDL2 message, as a compact summary."""
    if not isinstance(tree, (dict, list)):
        return None
    out: dict = {}
    a622 = _find_key(tree, ("arinc622",))
    if a622 and isinstance(a622[1], dict):
        a = a622[1]
        out.update(gs_addr=a.get("gs_addr"), air_addr=str(a.get("air_addr") or "").lstrip(".") or None,
                   crc_ok=a.get("crc_ok"))
        mt = str(a.get("msg_type") or "")
        if mt and mt not in ("fans1a_cpdlc_msg", "adsc_msg"):  # logon / logoff: no message elements
            out["msg_type"] = mt.removeprefix("fans1a_cpdlc_").removeprefix("fans1a_").replace("_", " ")
    found = _find_key(tree, ("cpdlc", "adsc"))
    if not found:
        return None
    kind, body = found
    if kind == "cpdlc":
        els: list = []
        _elements(body, els)
        up = _find_key(body, ("atc_uplink_msg", "atc_downlink_msg", "ATCuplinkmessage", "ATCdownlinkmessage"))
        direction = None
        if up:
            direction = "uplink" if "uplink" in up[0].lower() else "downlink"
        hdr = _find_key(body, ("header",))
        h = hdr[1] if hdr and isinstance(hdr[1], dict) else {}
        out.update(app="CPDLC", direction=direction, msg_id=h.get("msg_id"), msg_ref=h.get("msg_ref"), elements=els)
        text = "; ".join(e["element"] + (f" ({', '.join(e['values'])})" if e.get("values") else "") for e in els)
        if not text:
            text = f"CPDLC {out['msg_type']}" if out.get("msg_type") else "CPDLC message"
        out["summary"] = (text[:297] + "...") if len(text) > 300 else text
    else:
        reports = []
        tags = body.get("tags") if isinstance(body, dict) else None
        for t in tags or []:
            if not isinstance(t, dict):
                continue
            for name, v in t.items():
                if isinstance(v, dict) and "lat" in v and "lon" in v:
                    reports.append({"tag": name, "lat": v["lat"], "lon": v["lon"], "alt_ft": v.get("alt")})
                else:
                    reports.append({"tag": name})
        out.update(app="ADS-C", reports=reports)
        pos = next((r for r in reports if "lat" in r), None)
        out["summary"] = "ADS-C " + ", ".join(r["tag"] for r in reports) + (
            f" at {pos['lat']:.3f},{pos['lon']:.3f} {pos.get('alt_ft') or '?'} ft" if pos else "")
    if isinstance(body, dict) and body.get("err"):
        out["decode_error"] = True
    return {k: v for k, v in out.items() if v not in (None, "", [])}


# ----------------------------------------------------------------------------------- acarsdec (ACARS)

ACARS_RATE = 1_920_000  # an integer multiple of 12 kHz, as acarsdec prefers; wide enough for the whole band
# VHF ACARS channels (MHz): North America 129.125–131.725, Europe 131.525/131.725/131.825, Asia-Pacific 131.450
ACARS_CHANNELS_MHZ = (129.125, 130.025, 130.425, 130.450, 131.125, 131.450, 131.525, 131.550, 131.725, 131.825)
ACARS_CENTER_HZ = 130_875_000  # 130.025–131.725 MHz in one capture (the North American set)
ACARS_SPAN_HZ = 1_800_000


def channels_in_span(channels_mhz, center_hz: float, rate: float, edge_hz: float, extra_hz: float | None = None,
                     fixed_center_hz: float | None = None) -> list[float]:
    """The known channels (Hz) a capture `rate` wide around `center_hz` holds, `edge_hz` clear of its edges.
    A capture not on the tool's fixed centre was centred on a channel the caller asked for: that one is added."""
    half = rate / 2 - edge_hz
    out = [round(f * 1e6) for f in channels_mhz if abs(f * 1e6 - center_hz) <= half]
    if fixed_center_hz is None or abs(center_hz - fixed_center_hz) > 1:
        if all(abs(f - center_hz) > 2_000 for f in out):
            out.append(round(center_hz))
    return sorted(out) or [round(center_hz)]


def parse_acarsdec(text: str) -> list[dict]:
    """acarsdec --output json prints one JSON object per message; it emits only messages whose CRC
    passed (after correcting up to `error` bits)."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if "label" not in d and "text" not in d:
            continue
        m = {k: d.get(k) for k in ("freq", "level", "error", "mode", "label", "sublabel", "block_id", "ack", "tail",
                                    "flight", "msgno", "text") if d.get(k) not in (None, "")}
        if isinstance(m.get("tail"), str):
            m["tail"] = m["tail"].lstrip(".")
        m.update(protocol="ACARS", checked=True)
        atc = atc_datalink(d.get("libacars"))
        if atc:
            m["atc"] = atc
            m["protocol"] = f"ACARS/{atc['app']}"
        # aircraft resend a message until it is acknowledged: keep one, with a repeat count
        key = (m.get("freq"), m.get("tail"), m.get("label"), m.get("msgno"), m.get("text"))
        prev = next((o for o in out if o.get("_key") == key), None)
        if prev is not None:
            prev["repeats"] = prev.get("repeats", 1) + 1
            continue
        m["_key"] = key
        out.append(m)
    for o in out:
        o.pop("_key", None)
    return out


def run_acarsdec(iq: np.ndarray, rate: float, center_hz: float, timeout_s: float | None = None) -> list[dict]:
    out_rate = ACARS_RATE if rate >= ACARS_RATE else max(48_000, int(rate // 12_000) * 12_000)
    x = resample_iq(iq, rate, out_rate)
    chans = channels_in_span(ACARS_CHANNELS_MHZ, center_hz, out_rate, 15_000, fixed_center_hz=ACARS_CENTER_HZ)
    argv = ["acarsdec", "--iqfile", f"file=/dev/stdin,sr={out_rate},format=U8", "-c", f"{center_hz / 1e6:.4f}",
            "--output", "json:file", *[f"{f / 1e6:.3f}" for f in chans]]
    out = _run(argv, iq_to_cu8(x), timeout_s or len(x) / out_rate + TIMEOUT_PAD_S)
    return parse_acarsdec(out)


# ----------------------------------------------------------------------------------- dumpvdl2 (VDL Mode 2)

VDL2_RATE = 1_050_000  # 105 kS/s × oversample 10
# VDL Mode 2 channels (MHz): 136.975 is the common signalling channel worldwide; the rest are North American
# (ARINC/SITA) and European (136.725 … 136.875) data channels
VDL2_CHANNELS_MHZ = (136.650, 136.700, 136.725, 136.775, 136.800, 136.825, 136.850, 136.875, 136.900, 136.925,
                     136.975)
VDL2_CENTER_HZ = 136_812_500  # 136.650–136.975 MHz in one capture
VDL2_SPAN_HZ = 400_000


def _dig(d, *path):
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


_GS_TABLE: dict | None = None


def vdl2_ground_station(addr: str | None) -> dict | None:
    """Name and position of a VDL2 ground station from its 24-bit AVLC address, using the community
    table bundled in data/vdl2_ground_stations.json (acars-vdl2 group). Positions are the airport the
    station is listed at, not the antenna site."""
    global _GS_TABLE
    if not addr:
        return None
    if _GS_TABLE is None:
        from pathlib import Path
        try:
            raw = json.loads((Path(__file__).parent.parent / "data" / "vdl2_ground_stations.json").read_text())
            _GS_TABLE = {k: dict(zip(raw["fields"], v)) for k, v in raw["stations"].items()}
        except (OSError, ValueError, KeyError):
            _GS_TABLE = {}
    gs = _GS_TABLE.get(str(addr).upper())
    return {"addr": str(addr).upper(), **{k: v for k, v in gs.items() if v not in (None, "")}} if gs else None


def parse_dumpvdl2(text: str) -> list[dict]:
    """dumpvdl2 decoded:json prints one object per frame; frames reach output only after the HDLC FCS
    (CRC-16) check, so each is counted as checked."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        v = d.get("vdl2")
        if not isinstance(v, dict):
            continue
        avlc = v.get("avlc") or {}
        acars = avlc.get("acars") or {}
        m = {"protocol": "VDL2", "freq": v.get("freq"), "sig_level": v.get("sig_level"),
             "src": _dig(avlc, "src", "addr"), "src_type": _dig(avlc, "src", "type"),
             "dst": _dig(avlc, "dst", "addr"), "frame_type": avlc.get("frame_type"),
             "reg": str(acars.get("reg") or "").lstrip(".") or None, "flight": acars.get("flight"),
             "label": acars.get("label"), "text": acars.get("msg_text"), "checked": True}
        for end in ("src", "dst"):
            if _dig(avlc, end, "type") == "Ground station":
                gs = vdl2_ground_station(_dig(avlc, end, "addr"))
                if gs:
                    m["ground_station"] = gs
                break
        atc = atc_datalink(avlc)
        if atc:
            m["atc"] = atc
            m["protocol"] = f"VDL2/{atc['app']}"
        out.append({k: x for k, x in m.items() if x not in (None, "")})
    return out


def run_dumpvdl2(iq: np.ndarray, rate: float, center_hz: float, timeout_s: float | None = None) -> list[dict]:
    x = resample_iq(iq, rate, VDL2_RATE)
    chans = channels_in_span(VDL2_CHANNELS_MHZ, center_hz, VDL2_RATE, 15_000, fixed_center_hz=VDL2_CENTER_HZ)
    argv = ["dumpvdl2", "--iq-file", "/dev/stdin", "--sample-format", "U8", "--oversample", "10",
            "--centerfreq", str(int(round(center_hz))), "--output", "decoded:json:file:path=-",
            *[str(f) for f in chans]]
    out = _run(argv, iq_to_cu8(x), timeout_s or len(x) / VDL2_RATE + TIMEOUT_PAD_S)
    return parse_dumpvdl2(out)


# ----------------------------------------------------------------------------------- dsd-fme (digital voice)

DSD_RATE = 48_000
_DSD_SYNC = re.compile(r"Sync:\s*[+-]?(DMR|P25p1|P25p2|P25|NXDN48|NXDN96|NXDN|YSF|DSTAR|D-STAR|dPMR|M17|EDACS|ProVoice|X2-TDMA)",
                       re.I)
_DSD_FIELDS = {
    "color_code": re.compile(r"Color Code\s*=\s*(\d+)", re.I),
    "nac": re.compile(r"NAC:?\s*(?:0x)?([0-9A-F]{3})\b", re.I),
    "ran": re.compile(r"RAN:?\s*(\d+)", re.I),
    "talkgroup": re.compile(r"\b(?:TGT|TG|Target|tgt)\s*[=:]\s*(\d+)", re.I),
    "source": re.compile(r"\b(?:SRC|Source|src)\s*[=:]\s*(\d+)", re.I),
}


def fm_discriminator(iq: np.ndarray, rate: float, dev_hz: float = 3_000.0) -> np.ndarray:
    """Flat (no de-emphasis) FM discriminator audio, ±dev_hz → about ±1: the signal dsd-fme expects."""
    if len(iq) < 2:
        return np.zeros(0)
    ph = np.angle(iq[1:] * np.conj(iq[:-1]))
    return ph * rate / (2 * np.pi * dev_hz)


def _wav48(audio: np.ndarray) -> bytes:
    import io
    import wave
    a = np.clip(np.asarray(audio, dtype=np.float64) * 0.5, -1, 1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(DSD_RATE)
        w.writeframes((a * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def parse_dsd_fme(text: str) -> list[dict]:
    """dsd-fme writes sync and link-control lines to its console (stderr). A line counts as checked only
    when it carries a decoded talkgroup or source ID (link control is CRC-protected) and no error mark;
    colour code / NAC / RAN alone are kept as context but prove little. The parser is
    based on the documented console format, not yet on a run of the real tool."""
    out, seen = [], set()
    proto = None
    for line in text.splitlines():
        s = line.strip()
        sm = _DSD_SYNC.search(s)
        if sm:
            proto = sm.group(1).upper().replace("D-STAR", "DSTAR")
        fields = {k: r.search(s).group(1) for k, r in _DSD_FIELDS.items() if r.search(s)}
        if not (sm or fields):
            continue
        err = bool(re.search(r"\b(ERR|ERROR|FEC ERR|CRC ERR|BAD)\b", s, re.I))
        m = {"protocol": proto or "unknown", **fields, "raw": s[:300],
             "checked": bool(fields.get("talkgroup") or fields.get("source")) and bool(proto) and not err}
        key = (m["protocol"], tuple(sorted(fields.items())), err)
        if key in seen:
            continue
        seen.add(key)
        out.append(m)
    return out


def run_dsd_fme(iq: np.ndarray, rate: float, mode_flag: str = "-fa", timeout_s: float | None = None) -> list[dict]:
    import os
    import tempfile
    if shutil.which("dsd-fme") is None:
        raise DecoderMissing("dsd-fme is not installed")
    audio = fm_discriminator(resample_iq(iq, rate, DSD_RATE), DSD_RATE)
    with tempfile.TemporaryDirectory(prefix="lp-dsd-") as td:
        wav = os.path.join(td, "in.wav")
        with open(wav, "wb") as f:
            f.write(_wav48(audio))
        argv = ["dsd-fme", mode_flag, "-i", wav, "-o", "null"]
        try:
            p = subprocess.run(argv, capture_output=True, timeout=timeout_s or len(audio) / DSD_RATE + TIMEOUT_PAD_S)
            text = p.stderr.decode(errors="replace") + "\n" + p.stdout.decode(errors="replace")
        except subprocess.TimeoutExpired as e:
            text = (e.stderr or b"").decode(errors="replace") + "\n" + (e.stdout or b"").decode(errors="replace")
    return parse_dsd_fme(text)
