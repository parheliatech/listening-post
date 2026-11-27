"""JS8Call frame unpacking: a port of Varicode/JSC unpack paths and DecodedText's strategy order.

Copyright (C) 2018 Jordan Sherer KN4CRD (JS8Call); Python port (C) 2026 listening-post
contributors. GPL-3.0-or-later; see LICENSE.
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ALPHABET72 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-+/?."
ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ /@"

# i3 transmission flags
FIRST, LAST, DATA = 1, 2, 4
# frame types (first 3 bits of the 72)
HEARTBEAT, COMPOUND, COMPOUND_DIRECTED, DIRECTED, FRAME_DATA, FRAME_DATA_COMPRESSED = 0, 1, 2, 3, 4, 6

DIRECTED_CMDS = {
    " HEARTBEAT": -1, " HB": -1, " CQ": -1, " SNR?": 0, "?": 0, " DIT DIT": 1, " HEARING?": 3, " GRID?": 4,
    ">": 5, " STATUS?": 6, " STATUS": 7, " HEARING": 8, " MSG": 9, " MSG TO:": 10, " QUERY": 11,
    " QUERY MSGS": 12, " QUERY MSGS?": 12, " QUERY CALL": 13, " GRID": 15, " INFO?": 16, " INFO": 17,
    " FB": 18, " HW CPY?": 19, " SK": 20, " RR": 21, " QSL?": 22, " QSL": 23, " CMD": 24, " SNR": 25,
    " NO": 26, " YES": 27, " 73": 28, " NACK": 2, " ACK": 14, " HEARTBEAT SNR": 29, " AGN?": 30,
    "  ": 31, " ": 31,
}
SNR_CMDS = {25, 29}
_CMD_KEY = {}  # QMap::key(value): first key in sorted order with that value
for _k in sorted(DIRECTED_CMDS):
    _CMD_KEY.setdefault(DIRECTED_CMDS[_k], _k)

HUFF = {
    " ": "01", "E": "100", "T": "1101", "A": "0011", "O": "11111", "I": "11100", "N": "10111", "S": "10100",
    "H": "00011", "R": "00000", "D": "111011", "L": "110011", "C": "110001", "U": "101101", "M": "101011",
    "W": "001011", "F": "001001", "G": "000101", "Y": "000011", "P": "1111011", "B": "1111001", ".": "1110100",
    "V": "1100101", "K": "1100100", "-": "1100001", "+": "1100000", "?": "1011001", "!": "1011000",
    '"': "1010101", "X": "1010100", "0": "0010101", "J": "0010100", "1": "0010001", "Q": "0010000",
    "2": "0001001", "Z": "0001000", "3": "0000101", "5": "0000100", "4": "11110101", "9": "11110100",
    "8": "11110001", "6": "11110000", "7": "11101011", "/": "11101010",
}
_HUFF_DEC = {v: k for k, v in HUFF.items()}

NBASECALL = 37 * 36 * 10 * 27 * 27 * 27
NBASEGRID = 180 * 180
NUSERGRID = NBASEGRID + 10
NMAXGRID = (1 << 15) - 1
_GROUPS = ["<....>", "@ALLCALL", "@JS8NET", "@DX/NA", "@DX/SA", "@DX/EU", "@DX/AS", "@DX/AF", "@DX/OC", "@DX/AN",
           "@REGION/1", "@REGION/2", "@REGION/3"] + [f"@GROUP/{i}" for i in range(10)] + \
          ["@COMMAND", "@CONTROL", "@NET", "@NTS"] + [f"@RESERVE/{i}" for i in range(5)] + \
          ["@APRSIS", "@RAGCHEW", "@JS8", "@EMCOMM", "@ARES", "@MARS", "@AMRRON", "@RACES", "@RAYNET", "@RADAR",
           "@SKYWARN", "@CQ", "@HB", "@QSO", "@QSOPARTY", "@CONTEST", "@FIELDDAY", "@SOTA", "@IOTA", "@POTA", "@QRP",
           "@QRO"]
BASECALLS = {NBASECALL + 1 + i: g for i, g in enumerate(_GROUPS)}
CQS = {0: "CQ CQ CQ", 1: "CQ DX", 2: "CQ QRP", 3: "CQ CONTEST", 4: "CQ FIELD", 5: "CQ FD", 6: "CQ CQ", 7: "CQ"}


@lru_cache(maxsize=1)
def jsc_map() -> list[str]:
    p = Path(__file__).with_name("data") / "jsc_map.txt.gz"
    with gzip.open(p, "rt", encoding="latin-1", newline="\n") as f:
        return [ln.rstrip("\n").replace("\\n", "\n").replace("\\\\", "\\") for ln in f]


# ----------------------------------------------------------------------------- primitives

def frame_bits(frame: str) -> list[int] | None:
    if len(frame) < 12 or " " in frame:
        return None
    out = []
    for ch in frame[:12]:
        v = ALPHABET72.find(ch)
        if v < 0 or v > 63:
            return None
        out += [(v >> (5 - b)) & 1 for b in range(6)]
    return out


def _int(bits) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | b
    return v


def unpack_alnum50(packed: int) -> str:
    w = [""] * 11
    for i in (10, 9, 8):
        w[i] = ALNUM[packed % 38]; packed //= 38
    w[7] = "/" if packed % 2 else " "; packed //= 2
    for i in (6, 5, 4):
        w[i] = ALNUM[packed % 38]; packed //= 38
    w[3] = "/" if packed % 2 else " "; packed //= 2
    for i in (2, 1):
        w[i] = ALNUM[packed % 38]; packed //= 38
    w[0] = ALNUM[packed % 39]
    return "".join(w).replace(" ", "")


def unpack_callsign(value: int, portable: bool) -> str:
    if value in BASECALLS:
        return BASECALLS[value]
    w = [""] * 6
    w[5] = ALNUM[value % 27 + 10]; value //= 27
    w[4] = ALNUM[value % 27 + 10]; value //= 27
    w[3] = ALNUM[value % 27 + 10]; value //= 27
    w[2] = ALNUM[value % 10]; value //= 10
    w[1] = ALNUM[value % 36]; value //= 36
    if value >= len(ALNUM):
        return ""
    w[0] = ALNUM[value]
    call = "".join(w)
    if call.startswith("3D0"):
        call = "3DA0" + call[3:]
    if call.startswith("Q") and "A" <= call[1] <= "Z":
        call = "3X" + call[1:]
    if portable:
        call = call.strip() + "/P"
    return call.strip()


def deg2grid(dlong: float, dlat: float) -> str:
    if dlong < -180:
        dlong += 360
    if dlong > 180:
        dlong -= 360
    nlong = int(60.0 * (180.0 - dlong) / 5)
    n1, n2 = nlong // 240, (nlong - 240 * (nlong // 240)) // 24
    g0, g2 = chr(ord("A") + n1), chr(ord("0") + n2)
    nlat = int(60.0 * (dlat + 90) / 2.5)
    m1, m2 = nlat // 240, (nlat - 240 * (nlat // 240)) // 24
    return g0 + chr(ord("A") + m1) + g2 + chr(ord("0") + m2)


def unpack_grid(value: int) -> str:
    if value > NBASEGRID:
        return ""
    dlat = value % 180 - 90
    dlong = value // 180 * 2 - 180 + 2
    return deg2grid(dlong, dlat)


def format_snr(snr: int) -> str:
    if snr < -60 or snr > 60:
        return ""
    return f"+{snr:02d}" if snr >= 0 else f"-{-snr:02d}"


def unpack_cmd(value: int) -> tuple[int, int]:
    if value & (1 << 7):
        num = value & ((1 << 6) - 1)
        return (DIRECTED_CMDS[" HEARTBEAT SNR"] if value & (1 << 6) else DIRECTED_CMDS[" SNR"]), num
    return value & ((1 << 7) - 1), 0


def is_snr_cmd(cmd: str) -> bool:
    return cmd in DIRECTED_CMDS and DIRECTED_CMDS[cmd] in SNR_CMDS


def huff_decode(bits: list[int]) -> str:
    out, cur = [], ""
    for b in bits:
        cur += "1" if b else "0"
        if cur in _HUFF_DEC:
            out.append(_HUFF_DEC[cur]); cur = ""
        elif len(cur) > 8:
            break
    return "".join(out)


def jsc_decompress(bits: list[int]) -> str:
    b, s = 4, 7
    c = 2 ** b - s
    base = [0, s]
    for k in range(2, 8):
        base.append(base[-1] + s * c ** (k - 1))
    words = jsc_map()
    size = len(words)
    nbytes, seps = [], []
    i, n = 0, len(bits)
    while i < n:
        chunk = bits[i:i + 4]
        if len(chunk) != 4:
            break
        byte = _int(chunk)
        nbytes.append(byte)
        i += 4
        if byte < s:
            if n - i > 0 and bits[i]:
                seps.append(len(nbytes) - 1)
            i += 1
    out = []
    start = 0
    while start < len(nbytes):
        k = j = 0
        while start + k < len(nbytes) and nbytes[start + k] >= s:
            j = j * c + (nbytes[start + k] - s)
            k += 1
        if j >= size or start + k >= len(nbytes):
            break
        j = j * s + nbytes[start + k] + base[k]
        if j >= size:
            break
        out.append(words[j])
        if seps and seps[0] == start + k:
            out.append(" ")
            seps.pop(0)
        start += k + 1
    return "".join(out)


# ----------------------------------------------------------------------------- frame unpackers

def unpack_fast_data(frame: str) -> str:
    bits = frame_bits(frame)
    if bits is None:
        return ""
    if 0 not in bits:
        return ""
    n = len(bits) - 1 - bits[::-1].index(0)
    return jsc_decompress(bits[:n])


def unpack_data(frame: str) -> str:
    bits = frame_bits(frame)
    if bits is None or not bits[0]:
        return ""
    bits = bits[1:]
    compressed = bits[0]
    if 0 not in bits:
        return ""
    n = len(bits) - 1 - bits[::-1].index(0)
    body = bits[1:n]
    return jsc_decompress(body) if compressed else huff_decode(body)


def unpack_compound_frame(frame: str):
    bits = frame_bits(frame)
    if bits is None:
        return None
    flag = _int(bits[0:3])
    if flag in (FRAME_DATA, DIRECTED):
        return None
    call = unpack_alnum50(_int(bits[3:53]))
    p11 = _int(bits[53:64])
    p8 = _int(bits[64:72])
    num = (p11 << 5) | (p8 >> 3)
    return flag, [call, ""], num, p8 & 7


def unpack_heartbeat(frame: str):
    r = unpack_compound_frame(frame)
    if r is None or r[0] != HEARTBEAT:
        return None
    flag, parts, num, bits3 = r
    parts.append(unpack_grid(num & ((1 << 15) - 1)))
    return parts, bool(num & (1 << 15)), bits3


def unpack_compound(frame: str):
    r = unpack_compound_frame(frame)
    if r is None or r[0] not in (COMPOUND, COMPOUND_DIRECTED):
        return None
    flag, parts, extra, bits3 = r
    if extra <= NBASEGRID:
        parts.append(" " + unpack_grid(extra))
    elif NUSERGRID <= extra < NMAXGRID:
        cmd, num = unpack_cmd(extra - NUSERGRID)
        cs = _CMD_KEY.get(cmd, "")
        parts.append(cs)
        if is_snr_cmd(cs):
            parts.append(format_snr(num - 31))
    return flag, parts


def unpack_directed(frame: str):
    bits = frame_bits(frame)
    if bits is None or _int(bits[0:3]) != DIRECTED:
        return None
    frm = unpack_callsign(_int(bits[3:31]), bool(bits[64]))
    to = unpack_callsign(_int(bits[31:59]), bool(bits[65]))
    cmd = _CMD_KEY.get(_int(bits[59:64]) % 32, "")
    extra = _int(bits[66:72])
    parts = [frm, to, cmd]
    if extra:
        parts.append(format_snr(extra - 31) if is_snr_cmd(cmd) else str(extra - 31))
    return parts


@dataclass
class Unpacked:
    text: str
    kind: str  # heartbeat | cq | compound | compound_directed | directed | data | raw
    callsign: str | None = None  # sender, when the frame names one
    to: str | None = None
    grid: str | None = None
    cmd: str | None = None
    extra: list[str] = field(default_factory=list)


def _compound(parts) -> str:
    return "/".join(p for p in parts[:2] if p)


def unpack(frame: str, i3: int) -> Unpacked:
    """DecodedText's strategy order: fast data, data, heartbeat, compound, directed."""
    m = frame.strip()
    if len(m) < 12 or " " in m:
        return Unpacked(frame, "raw")
    if i3 & DATA:
        t = unpack_fast_data(m)
        if t:
            return Unpacked(t, "data")
    else:
        t = unpack_data(m)
        if t:
            return Unpacked(t, "data")
        hb = unpack_heartbeat(m)
        if hb is not None:
            parts, alt, bits3 = hb
            call = _compound(parts)
            grid = parts[2] if len(parts) > 2 else ""
            if alt:
                text = f"{call}: @ALLCALL {CQS.get(bits3, '')} {grid} "
                return Unpacked(text, "cq", call, "@ALLCALL", grid or None, CQS.get(bits3))
            return Unpacked(f"{call}: @HB HEARTBEAT {grid} ", "heartbeat", call, "@HB", grid or None, "HEARTBEAT")
        cp = unpack_compound(m)
        if cp is not None:
            flag, parts = cp
            call = _compound(parts)
            extra = parts[2:]
            if flag == COMPOUND:
                grid = extra[0].strip() if extra and extra[0].strip() and extra[0].startswith(" ") else None
                return Unpacked(f"{call}: ", "compound", call, None, grid, None, extra)
            return Unpacked(f"{call}{' '.join(extra)} ", "compound_directed", call, None, None,
                            extra[0].strip() if extra else None, extra)
        d = unpack_directed(m)
        if d is not None:
            if len(d) in (3, 4):
                text = f"{d[0]}: {d[1]}{' '.join(d[2:])} "
            else:
                text = "".join(d)
            return Unpacked(text, "directed", d[0], d[1], None, d[2].strip() or None, d[3:])
    return Unpacked(frame, "raw")
