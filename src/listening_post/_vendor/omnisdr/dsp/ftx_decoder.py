from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from listening_post._vendor.omnisdr.dsp.ftx_tables import (
    FT4_COSTAS,
    FT4_GRAY_MAP,
    FT4_XOR_SEQ,
    FT8_COSTAS,
    FT8_CRC_POLY,
    FT8_GRAY_MAP,
    JS8_ALPHABET,
    JS8_BASECALLS,
    JS8_COSTAS_1,
    JS8_COSTAS_2,
    JS8_CQ_MAP,
    JS8_CRC12_POLY,
    JS8_DIRECTED_CMDS,
    JS8_HB_MAP,
    JS8_HUFF_TABLE,
    JS8_NBASEGRID,
    JS8_NUSERGRID,
    LDPC_174_87_CHECKS,
    LDPC_174_87_COLORDER,
    LDPC_174_87_GEN_HEX,
    LDPC_174_91_CHECKS,
    LDPC_174_91_GEN_BYTES,
)

_FT8_CHAR_FULL = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ+-./?"
_FT8_CHAR_ALNUM_SPACE = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_FT8_CHAR_ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_FT8_CHAR_ALNUM_SLASH = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/"
_FT8_CHAR_LETTERS_SPACE = " ABCDEFGHIJKLMNOPQRSTUVWXYZ"

_NTOKENS = 2_063_592
_MAX22 = 4_194_304
_MAXGRID4 = 32_400

# Inversos de tablas Gray para obtener los 3 o 2 bits a partir del índice de tono
_FT8_GRAY_INV = tuple(FT8_GRAY_MAP.index(t) for t in range(8))
_FT4_GRAY_INV = tuple(FT4_GRAY_MAP.index(t) for t in range(4))


@dataclass(slots=True)
class FtxDecodeResult:
    protocol: str  # "FT8", "FT4", "JS8"
    freq_hz: float
    dt_sec: float
    snr_db: int
    message: str


def _prepare_ldpc_matrix(checks: tuple[tuple[int, ...], ...]) -> np.ndarray:
    """Construye tabla padded `(M, 7)` con índice neutro `174` para Sum-Product vectorizado."""
    m = len(checks)
    mat = np.full((m, 7), 174, dtype=np.int32)
    for j, row in enumerate(checks):
        mat[j, : len(row)] = row
    return mat


_MAT_91 = _prepare_ldpc_matrix(LDPC_174_91_CHECKS)
_MAT_87 = _prepare_ldpc_matrix(LDPC_174_87_CHECKS)

# Máscara de 77 bits de scrambling FT4
_FT4_XOR_BITS = np.array(
    [(FT4_XOR_SEQ[i // 8] >> (7 - (i % 8))) & 1 for i in range(77)],
    dtype=np.uint8,
)

# Generadores binarios preconstruidos (únicamente para validación/pruebas y resintetizado si se necesita)
def _build_gen_91() -> np.ndarray:
    g = np.zeros((83, 91), dtype=np.uint8)
    for r, row in enumerate(LDPC_174_91_GEN_BYTES):
        for c in range(91):
            g[r, c] = (row[c // 8] >> (7 - (c % 8))) & 1
    return g


def _build_gen_87() -> np.ndarray:
    g = np.zeros((87, 87), dtype=np.uint8)
    for r, hx in enumerate(LDPC_174_87_GEN_HEX):
        bs = bytes.fromhex(hx)
        for c in range(87):
            g[r, c] = (bs[c // 8] >> (7 - (c % 8))) & 1
    return g


_GEN_91 = _build_gen_91()
_GEN_87 = _build_gen_87()


def _ldpc_check_errors(hard: np.ndarray, check_mat: np.ndarray) -> int:
    # Posición neutra 174 tiene valor 0, así que no altera la paridad mod 2
    padded = np.empty(175, dtype=np.uint8)
    padded[:174] = hard
    padded[174] = 0
    synd = np.sum(padded[check_mat], axis=1) & 1
    return int(np.sum(synd))


def decode_ldpc_bp(llr: np.ndarray, check_mat: np.ndarray, max_iters: int = 24) -> Optional[np.ndarray]:
    """
    Decodificador Belief Propagation (Sum-Product en dominio tanh vectorizado en NumPy).
    Convención LLR: `llr[i] > 0` favorece bit `1` (igual que WSJT-X / `ft8_lib/bp_decode`).
    Retorna array uint8 de 174 bits si los checks de paridad dan 0 errores, o None.
    """
    m = check_mat.shape[0]
    # Posición ficticia 174 muy favorable a bit 0 (-40.0 -> tanh(-(-40)/2) = +1.0 -> elemento neutro)
    msg_v2c = np.empty((m, 7), dtype=np.float32)
    llr_ext = np.empty(175, dtype=np.float32)
    llr_ext[:174] = np.clip(llr, -20.0, 20.0)
    llr_ext[174] = -40.0
    msg_v2c[:] = llr_ext[check_mat]

    valid_mask = check_mat < 174
    # Tabla inversa rápida: suma acumulada de mensajes check->var sobre las 174 variables
    var_ids = check_mat[valid_mask]

    best_plain: Optional[np.ndarray] = None
    best_err = m + 1

    for _ in range(max_iters):
        # tanh(-x/2), recortado para evitar atanh(±1) = ±inf
        t = np.tanh(-0.5 * msg_v2c)
        # En el relleno neutro, forzamos t = 1.0 exactamente
        t[~valid_mask] = 1.0
        t = np.clip(t, -0.999999, 0.999999)

        # Producto excluyendo cada columna j mediante prefijo y sufijo en O(7)
        pref = np.ones((m, 7), dtype=np.float32)
        suff = np.ones((m, 7), dtype=np.float32)
        for j in range(1, 7):
            pref[:, j] = pref[:, j - 1] * t[:, j - 1]
        for j in range(5, -1, -1):
            suff[:, j] = suff[:, j + 1] * t[:, j + 1]
        excl = np.clip(pref * suff, -0.999999, 0.999999)
        msg_c2v = -2.0 * np.arctanh(excl)
        msg_c2v[~valid_mask] = 0.0

        total_llr = llr_ext[:174].copy()
        np.add.at(total_llr, var_ids, msg_c2v[valid_mask])
        hard = (total_llr > 0.0).astype(np.uint8)
        err = _ldpc_check_errors(hard, check_mat)
        if err < best_err:
            best_err = err
            best_plain = hard
            if err == 0:
                return best_plain

        # Actualizar mensajes variable->check restando su propio check->var anterior
        next_v2c = np.empty_like(msg_v2c)
        next_llr = np.empty(175, dtype=np.float32)
        next_llr[:174] = total_llr
        next_llr[174] = -40.0
        next_v2c[:] = next_llr[check_mat] - msg_c2v
        msg_v2c = np.clip(next_v2c, -20.0, 20.0)

    return best_plain if best_err == 0 else None


def compute_crc14_ftx(bits_77: np.ndarray) -> int:
    """Calcula CRC-14 oficial FT8/FT4 (polinomio 0x2757 sobre 82 bits: 77 bits + 5 ceros)."""
    buf = np.zeros(11, dtype=np.uint8)
    for i in range(77):
        if bits_77[i]:
            buf[i // 8] |= 1 << (7 - (i % 8))
    rem = 0
    idx_byte = 0
    topbit = 1 << 13
    for idx_bit in range(82):
        if idx_bit % 8 == 0:
            rem ^= int(buf[idx_byte]) << 6
            idx_byte += 1
        if rem & topbit:
            rem = ((rem << 1) ^ FT8_CRC_POLY) & 0x3FFF
        else:
            rem = (rem << 1) & 0x3FFF
    return rem


def check_crc14_ftx(bits_91: np.ndarray) -> bool:
    calc = compute_crc14_ftx(bits_91[:77])
    recv = 0
    for i in range(77, 91):
        recv = (recv << 1) | int(bits_91[i])
    return calc == recv


def compute_crc12_js8(bits_75: np.ndarray) -> int:
    """Calcula CRC-12 de JS8Call (polinomio 0xC06 aumentado sobre 11 bytes + XOR 42)."""
    buf = bytearray(11)
    for i in range(75):
        if bits_75[i]:
            buf[i // 8] |= 1 << (7 - (i % 8))
    # boost::augmented_crc<12, 0xC06>(data, 11) sobre bits MSB-first con últimos 12 bits a cero
    rem = 0
    topbit = 1 << 11
    for b in buf:
        for s in range(7, -1, -1):
            bit = (b >> s) & 1
            carry = rem & topbit
            rem = ((rem << 1) | bit) & 0xFFF
            if carry:
                rem ^= JS8_CRC12_POLY
    return (rem ^ 42) & 0xFFF


def check_crc12_js8(bits_87: np.ndarray) -> bool:
    calc = compute_crc12_js8(bits_87[:75])
    recv = 0
    for i in range(75, 87):
        recv = (recv << 1) | int(bits_87[i])
    return calc == recv


def encode_ft8_tones(bits_77: np.ndarray) -> np.ndarray:
    """Codifica 77 bits en 79 tonos 8-FSK FT8 (útil para tests autocontenidos)."""
    a91 = np.zeros(91, dtype=np.uint8)
    a91[:77] = bits_77
    crc = compute_crc14_ftx(bits_77)
    for k in range(14):
        a91[77 + k] = (crc >> (13 - k)) & 1
    parity = (_GEN_91 @ a91) % 2
    cw = np.concatenate([a91, parity])

    tones = np.zeros(79, dtype=np.int32)
    tones[0:7] = FT8_COSTAS
    tones[36:43] = FT8_COSTAS
    tones[72:79] = FT8_COSTAS
    data_idx = 0
    for s in range(79):
        if s < 7 or (36 <= s < 43) or s >= 72:
            continue
        val = (int(cw[3 * data_idx]) << 2) | (int(cw[3 * data_idx + 1]) << 1) | int(cw[3 * data_idx + 2])
        tones[s] = FT8_GRAY_MAP[val]
        data_idx += 1
    return tones


def encode_ft4_tones(bits_77: np.ndarray) -> np.ndarray:
    """Codifica 77 bits en 105 tonos 4-FSK FT4."""
    scrambled = bits_77 ^ _FT4_XOR_BITS
    a91 = np.zeros(91, dtype=np.uint8)
    a91[:77] = scrambled
    crc = compute_crc14_ftx(scrambled)
    for k in range(14):
        a91[77 + k] = (crc >> (13 - k)) & 1
    parity = (_GEN_91 @ a91) % 2
    cw = np.concatenate([a91, parity])

    tones = np.zeros(105, dtype=np.int32)
    tones[0] = 0
    tones[1:5] = FT4_COSTAS[0]
    tones[34:38] = FT4_COSTAS[1]
    tones[67:71] = FT4_COSTAS[2]
    tones[100:104] = FT4_COSTAS[3]
    tones[104] = 0
    data_idx = 0
    for s in range(1, 104):
        if s in range(1, 5) or s in range(34, 38) or s in range(67, 71) or s in range(100, 104):
            continue
        val = (int(cw[2 * data_idx]) << 1) | int(cw[2 * data_idx + 1])
        tones[s] = FT4_GRAY_MAP[val]
        data_idx += 1
    return tones


def encode_js8_tones(text: str, i3bit: int = 4, submode: int = 0) -> np.ndarray:
    """Codifica texto libre JS8Call vía tabla Huffman o trama 72 bits en 79 tonos 8-FSK."""
    rev_huff = {ch: bits_s for bits_s, ch in JS8_HUFF_TABLE.items()}
    bits_72: list[int] = [1, 0]  # FrameData (prefix 1) + Huffman (0)
    for ch in text.upper():
        code_s = rev_huff.get(ch)
        if code_s is None:
            continue
        if len(bits_72) + len(code_s) > 71:
            break
        bits_72.extend(int(b) for b in code_s)
    # Relleno JS8: bits finales `0` seguido de `1...` (para identificar último `0` como fin)
    if len(bits_72) < 72:
        bits_72.append(0)
        while len(bits_72) < 72:
            bits_72.append(1)

    bits = np.zeros(87, dtype=np.uint8)
    bits[:72] = bits_72[:72]
    for b in range(2, -1, -1):
        bits[72 + (2 - b)] = (i3bit >> b) & 1
    crc = compute_crc12_js8(bits[:75])
    for b in range(11, -1, -1):
        bits[75 + (11 - b)] = (crc >> b) & 1

    parity = (_GEN_87 @ bits) % 2
    itmp = np.concatenate([parity, bits])
    cw = np.zeros(174, dtype=np.uint8)
    for src_i, dst_c in enumerate(LDPC_174_87_COLORDER):
        cw[dst_c] = itmp[src_i]

    costas = JS8_COSTAS_1 if submode == 0 else JS8_COSTAS_2
    tones = np.zeros(79, dtype=np.int32)
    tones[0:7] = costas[0]
    tones[36:43] = costas[1]
    tones[72:79] = costas[2]
    d = 0
    for s in range(79):
        if s < 7 or (36 <= s < 43) or s >= 72:
            continue
        tones[s] = (int(cw[3 * d]) << 2) | (int(cw[3 * d + 1]) << 1) | int(cw[3 * d + 2])
        d += 1
    return tones


def _bits_to_bytes_77(bits_77: np.ndarray) -> bytes:
    buf = bytearray(10)
    for i in range(77):
        if bits_77[i]:
            buf[i // 8] |= 1 << (7 - (i % 8))
    return bytes(buf)


def _unpack28(n28: int, ip: int, i3: int, hash_table: dict[int, str]) -> Optional[str]:
    if n28 < _NTOKENS:
        if n28 == 0:
            return "DE"
        if n28 == 1:
            return "QRZ"
        if n28 == 2:
            return "CQ"
        if n28 <= 1002:
            return f"CQ {n28 - 3:03d}"
        if n28 <= 532443:
            n = n28 - 1003
            chars = []
            for _ in range(4):
                chars.append(_FT8_CHAR_LETTERS_SPACE[n % 27])
                n //= 27
            return "CQ " + "".join(reversed(chars)).lstrip()
        return None

    n28 -= _NTOKENS
    if n28 < _MAX22:
        return f"<{hash_table.get(n28, '...')}>"

    n = n28 - _MAX22
    c = [""] * 6
    c[5] = _FT8_CHAR_LETTERS_SPACE[n % 27]
    n //= 27
    c[4] = _FT8_CHAR_LETTERS_SPACE[n % 27]
    n //= 27
    c[3] = _FT8_CHAR_LETTERS_SPACE[n % 27]
    n //= 27
    c[2] = str(n % 10)
    n //= 10
    c[1] = _FT8_CHAR_ALNUM[n % 36]
    n //= 36
    c[0] = _FT8_CHAR_ALNUM_SPACE[n % 37]
    raw = "".join(c)
    if raw.startswith("3D0") and raw[3] != " ":
        call = "3DA0" + raw[3:].strip()
    elif raw[0] == "Q" and raw[1].isalpha():
        call = "3X" + raw[1:].strip()
    else:
        call = raw.strip()
    if len(call) < 3:
        return None
    if ip:
        if i3 == 1:
            call += "/R"
        elif i3 == 2:
            call += "/P"
        else:
            return None
    return call


def _unpackgrid(igrid4: int, ir: int) -> str:
    if igrid4 <= _MAXGRID4:
        n = igrid4
        d3 = chr(ord("0") + (n % 10))
        n //= 10
        d2 = chr(ord("0") + (n % 10))
        n //= 10
        d1 = chr(ord("A") + (n % 18))
        n //= 18
        d0 = chr(ord("A") + (n % 18))
        grid = f"{d0}{d1}{d2}{d3}"
        return f"R {grid}" if ir else grid
    irpt = igrid4 - _MAXGRID4
    if irpt == 1:
        return ""
    if irpt == 2:
        return "RRR"
    if irpt == 3:
        return "RR73"
    if irpt == 4:
        return "73"
    snr = irpt - 35
    prefix = "R" if ir else ""
    return f"{prefix}{snr:+03d}"


def _hash_callsign(call: str) -> tuple[int, int]:
    """Calcula hashes FT8 de 22 bits y 12 bits para almacenar indicativos."""
    padded = call.ljust(11)[:11]
    val = 0
    for ch in padded:
        idx = _FT8_CHAR_ALNUM_SLASH.find(ch)
        if idx < 0:
            idx = 0
        val = val * 38 + idx
    prod = (val * 47055833459) & ((1 << 64) - 1)
    return (prod >> 42) & 0x3FFFFF, (prod >> 52) & 0xFFF


def unpack_ftx_message(bits_77: np.ndarray, hash_table: dict[int, str]) -> Optional[str]:
    """Desempaqueta una carga útil de 77 bits FT8 / FT4 a texto legible."""
    p = _bits_to_bytes_77(bits_77)
    i3 = (p[9] >> 3) & 0x07

    if i3 in (1, 2):
        n29a = (p[0] << 21) | (p[1] << 13) | (p[2] << 5) | (p[3] >> 3)
        n29b = ((p[3] & 0x07) << 26) | (p[4] << 18) | (p[5] << 10) | (p[6] << 2) | (p[7] >> 6)
        ir = (p[7] >> 5) & 1
        igrid4 = ((p[7] & 0x1F) << 10) | (p[8] << 2) | (p[9] >> 6)

        c1 = _unpack28(n29a >> 1, n29a & 1, i3, hash_table)
        c2 = _unpack28(n29b >> 1, n29b & 1, i3, hash_table)
        extra = _unpackgrid(igrid4, ir)
        if c1 is None or c2 is None:
            return None
        for call in (c1, c2):
            if not call.startswith("<") and call not in ("CQ", "DE", "QRZ") and not call.startswith("CQ "):
                h22, h12 = _hash_callsign(call)
                hash_table[h22] = call
                hash_table[h12] = call
        return f"{c1} {c2} {extra}".strip()

    if i3 == 0:
        n3 = ((p[8] << 2) & 0x04) | ((p[9] >> 6) & 0x03)
        # Reconstruir entero de 71 bits alineado a la derecha
        val71 = int.from_bytes(p[:9], "big") >> 1
        if n3 == 0:
            chars = []
            tmp = val71
            for _ in range(13):
                chars.append(_FT8_CHAR_FULL[tmp % 42])
                tmp //= 42
            return "".join(reversed(chars)).strip()
        if n3 == 5:
            return f"TEL {val71:018X}"
        return None

    if i3 == 4:
        n12 = (p[0] << 4) | (p[1] >> 4)
        n58 = (
            ((p[1] & 0x0F) << 54)
            | (p[2] << 46)
            | (p[3] << 38)
            | (p[4] << 30)
            | (p[5] << 22)
            | (p[6] << 14)
            | (p[7] << 6)
            | (p[8] >> 2)
        )
        iflip = (p[8] >> 1) & 1
        nrpt = ((p[8] & 1) << 1) | (p[9] >> 7)
        icq = (p[9] >> 6) & 1
        chars = []
        tmp = n58
        for _ in range(11):
            chars.append(_FT8_CHAR_ALNUM_SLASH[tmp % 38])
            tmp //= 38
        call_58 = "".join(reversed(chars)).strip()
        if len(call_58) < 3:
            return None
        h22, h12 = _hash_callsign(call_58)
        hash_table[h22] = call_58
        hash_table[h12] = call_58
        hashed_call = f"<{hash_table.get(n12, '...')}>"
        c1, c2 = (call_58, hashed_call) if iflip else (hashed_call, call_58)
        if icq:
            return f"CQ {call_58}"
        suffix = {1: "RRR", 2: "RR73", 3: "73"}.get(nrpt, "")
        return f"{c1} {c2} {suffix}".strip()

    return None


_JS8_ALPHANUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ /@"


def _js8_unpack_alphanum50(packed: int) -> str:
    word = [""] * 11
    for i in (10, 9, 8):
        word[i] = _JS8_ALPHANUM[packed % 38]
        packed //= 38
    word[7] = "/" if (packed % 2) else " "
    packed //= 2
    for i in (6, 5, 4):
        word[i] = _JS8_ALPHANUM[packed % 38]
        packed //= 38
    word[3] = "/" if (packed % 2) else " "
    packed //= 2
    for i in (2, 1):
        word[i] = _JS8_ALPHANUM[packed % 38]
        packed //= 38
    word[0] = _JS8_ALPHANUM[packed % 39]
    return "".join(word).replace(" ", "").strip()


def _js8_unpack_callsign(value: int, portable: bool) -> str:
    if value in JS8_BASECALLS:
        return JS8_BASECALLS[value]
    w5 = _JS8_ALPHANUM[(value % 27) + 10]
    value //= 27
    w4 = _JS8_ALPHANUM[(value % 27) + 10]
    value //= 27
    w3 = _JS8_ALPHANUM[(value % 27) + 10]
    value //= 27
    w2 = _JS8_ALPHANUM[value % 10]
    value //= 10
    w1 = _JS8_ALPHANUM[value % 36]
    value //= 36
    w0 = _JS8_ALPHANUM[value % len(_JS8_ALPHANUM)]
    call = (w0 + w1 + w2 + w3 + w4 + w5).strip()
    if call.startswith("3D0"):
        call = "3DA0" + call[3:]
    elif len(call) >= 2 and call[0] == "Q" and "A" <= call[1] <= "Z":
        call = "3X" + call[1:]
    if portable and call:
        call += "/P"
    return call


def _js8_decode_huffman(bit_str: str) -> str:
    out: list[str] = []
    pos = 0
    n = len(bit_str)
    while pos < n:
        matched = False
        for ln in range(2, min(14, n - pos) + 1):
            sub = bit_str[pos : pos + ln]
            if sub in JS8_HUFF_TABLE:
                out.append(JS8_HUFF_TABLE[sub])
                pos += ln
                matched = True
                break
        if not matched:
            return ""
    return "".join(out).strip()


def unpack_js8_message(bits_75: np.ndarray) -> str:
    """Desempaqueta 75 bits JS8Call (tramas Heartbeat, Compound, Directed o texto Huffman)."""
    i3bit = (int(bits_75[72]) << 2) | (int(bits_75[73]) << 1) | int(bits_75[74])
    b_list = [int(x) for x in bits_75[:72]]
    frame_type = (b_list[0] << 2) | (b_list[1] << 1) | b_list[2]

    # 1. Trama de texto libre / datos (primer bit = 1 o i3bit == 4)
    if i3bit == 4 or b_list[0] == 1:
        bit_str = "".join("1" if v else "0" for v in b_list)
        if "0" in bit_str[2:]:
            last_zero = bit_str.rfind("0")
            payload_bits = bit_str[2:last_zero] if b_list[1] == 0 else bit_str[1:last_zero]
            txt = _js8_decode_huffman(payload_bits)
            if txt:
                return txt
        raw_chars = []
        for k in range(12):
            code = 0
            for b in range(6):
                code = (code << 1) | b_list[k * 6 + b]
            raw_chars.append(JS8_ALPHABET[code] if code < len(JS8_ALPHABET) else " ")
        return "".join(raw_chars).strip()

    # 2. Heartbeat / Compound / Compound Directed ([3][50][11][5][3])
    if frame_type in (0, 1, 2):
        packed_call = 0
        for b in b_list[3:53]:
            packed_call = (packed_call << 1) | b
        extra = 0
        for b in b_list[53:69]:
            extra = (extra << 1) | b
        bits3 = (b_list[69] << 2) | (b_list[70] << 1) | b_list[71]
        call = _js8_unpack_alphanum50(packed_call)
        if frame_type == 0:
            hb_lbl = JS8_HB_MAP.get(bits3, "HB")
            grid_val = extra & 0x7FFF
            grid = _unpackgrid(grid_val, 0) if grid_val <= JS8_NBASEGRID else ""
            return f"{call}: @{hb_lbl} {grid}".strip()
        if extra <= JS8_NBASEGRID:
            return f"{call} {_unpackgrid(extra, 0)}".strip()
        if JS8_NBASEGRID < extra < JS8_NUSERGRID:
            cq_lbl = JS8_CQ_MAP.get(bits3, "CQ")
            return f"{call}: {cq_lbl}".strip()
        return call

    # 3. Trama Directed ([3][28][28][5][1][1][6])
    if frame_type == 3:
        p_from = 0
        for b in b_list[3:31]:
            p_from = (p_from << 1) | b
        p_to = 0
        for b in b_list[31:59]:
            p_to = (p_to << 1) | b
        p_cmd = 0
        for b in b_list[59:64]:
            p_cmd = (p_cmd << 1) | b
        port_from = bool(b_list[64])
        port_to = bool(b_list[65])
        extra = 0
        for b in b_list[66:72]:
            extra = (extra << 1) | b
        c_from = _js8_unpack_callsign(p_from, port_from)
        c_to = _js8_unpack_callsign(p_to, port_to)
        cmd = JS8_DIRECTED_CMDS.get(p_cmd % 32, "").strip()
        tail = f" {extra - 31:+d}" if extra and "SNR" in cmd else (f" {extra - 31}" if extra else "")
        return f"{c_from}: {c_to} {cmd}{tail}".strip()

    return ""


class FtxDecoder:
    """
    Decodificador multi-señal nativo para FT8, FT4 y JS8Call sobre audio a 12,000 Hz.
    Realiza STFT con oversampling temporal/frecuencial, correlación Costas 2D,
    extracción LLR soft-decision y decodificación LDPC + verificación CRC.
    """

    def __init__(self) -> None:
        self._hash_table: dict[int, str] = {}

    @staticmethod
    def _compute_spectrogram(audio_12k: np.ndarray, nsps: int, time_osr: int, freq_osr: int) -> np.ndarray:
        """Calcula matriz de magnitudes dB con shape `(n_steps, time_osr, freq_osr, n_bins)`."""
        nfft = nsps * freq_osr
        step = nsps // time_osr
        win = np.hanning(nsps).astype(np.float32)
        n_frames = 1 + max(0, (len(audio_12k) - nsps) // step)
        if n_frames <= 10:
            return np.empty((0, 0, 0, 0), dtype=np.float32)

        # Vista de ventanas sin copiar hasta multiplicar por ventana Hann
        strides = (audio_12k.strides[0] * step, audio_12k.strides[0])
        frames = np.lib.stride_tricks.as_strided(audio_12k, shape=(n_frames, nsps), strides=strides)
        windowed = frames * win
        spec = np.fft.rfft(windowed, n=nfft, axis=1)
        # Reorganizar para acceso rápido [t_sym, t_sub, f_sub, tone_bin]
        mag = np.abs(spec).astype(np.float32) + 1e-9
        log_mag = 20.0 * np.log10(mag)

        n_sym_slots = n_frames // time_osr
        trimmed = log_mag[: n_sym_slots * time_osr]
        # shape: (n_sym_slots, time_osr, total_bins)
        by_time = trimmed.reshape(n_sym_slots, time_osr, -1)
        n_coarse_bins = by_time.shape[2] // freq_osr
        by_tf = by_time[:, :, : n_coarse_bins * freq_osr].reshape(n_sym_slots, time_osr, n_coarse_bins, freq_osr)
        # -> (n_sym_slots, time_osr, freq_osr, n_coarse_bins)
        return np.transpose(by_tf, (0, 1, 3, 2))

    @staticmethod
    def _normalize_llr(llr: np.ndarray) -> np.ndarray:
        var = float(np.var(llr))
        if var > 1e-6:
            llr = llr / np.sqrt(var)
        return (2.83 * llr).astype(np.float32)

    @staticmethod
    def _llr_8fsk(sym_mag_db: np.ndarray, gray_decode: bool) -> np.ndarray:
        """Extrae 174 LLRs desde `(58, 8)` energías de símbolos 8-FSK (en dB)."""
        # Pasar de dB a escala lineal suave comprimida para estabilidad frente a interferencias
        # (equivalente a log-sum / max-log sobre 8 tonos por símbolo)
        s = sym_mag_db
        if gray_decode:
            # Reordenar columnas del tono al índice binario Gray [0..7]
            s = s[:, list(FT8_GRAY_MAP)]
        llr = np.empty(174, dtype=np.float32)
        b2 = np.maximum.reduce([s[:, 4], s[:, 5], s[:, 6], s[:, 7]]) - np.maximum.reduce([s[:, 0], s[:, 1], s[:, 2], s[:, 3]])
        b1 = np.maximum.reduce([s[:, 2], s[:, 3], s[:, 6], s[:, 7]]) - np.maximum.reduce([s[:, 0], s[:, 1], s[:, 4], s[:, 5]])
        b0 = np.maximum.reduce([s[:, 1], s[:, 3], s[:, 5], s[:, 7]]) - np.maximum.reduce([s[:, 0], s[:, 2], s[:, 4], s[:, 6]])
        llr[0::3] = b2
        llr[1::3] = b1
        llr[2::3] = b0
        return llr

    @staticmethod
    def _llr_4fsk(sym_mag_db: np.ndarray) -> np.ndarray:
        """Extrae 174 LLRs desde `(87, 4)` energías de símbolos 4-FSK FT4."""
        s = sym_mag_db[:, list(FT4_GRAY_MAP)]
        llr = np.empty(174, dtype=np.float32)
        b1 = np.maximum(s[:, 2], s[:, 3]) - np.maximum(s[:, 0], s[:, 1])
        b0 = np.maximum(s[:, 1], s[:, 3]) - np.maximum(s[:, 0], s[:, 2])
        llr[0::2] = b1
        llr[1::2] = b0
        return llr

    def _find_costas_candidates_8fsk(
        self,
        wf: np.ndarray,
        costas_groups: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
        df_hz: float,
        dt_step_s: float,
        min_freq_hz: float = 200.0,
        max_freq_hz: float = 3100.0,
        max_candidates: int = 40,
    ) -> list[tuple[float, int, int, int, int]]:
        """Encuentra mejores candidatos `(score, t_off, t_sub, f_sub, f_bin)` para patrón 7-Costas x 3."""
        n_t, t_osr, f_osr, n_bins = wf.shape
        if n_t < 79:
            return []
        f_min = max(1, int(min_freq_hz / df_hz))
        f_max = min(n_bins - 9, int(max_freq_hz / df_hz))
        if f_max <= f_min:
            return []

        offsets_t = (0, 36, 72)
        max_t_off = n_t - 79
        best_map: dict[int, tuple[float, int, int, int, int]] = {}
        n_cand_cols = f_max - f_min
        k_top = min(24, n_cand_cols)

        for t_sub in range(t_osr):
            for f_sub in range(f_osr):
                plane = wf[:, t_sub, f_sub, :]  # (n_t, n_bins)
                # Suma acumulada en frecuencia para contrastar cada tono contra los otros 7 del canal
                cs_plane = np.empty((n_t, n_bins + 1), dtype=np.float32)
                cs_plane[:, 0] = 0.0
                np.cumsum(plane, axis=1, out=cs_plane[:, 1:])
                win8_all = cs_plane[:, f_min + 8 : f_max + 8] - cs_plane[:, f_min:f_max]

                for t0 in range(0, max_t_off + 1):
                    score = np.zeros(n_cand_cols, dtype=np.float32)
                    for g_idx, g_off in enumerate(offsets_t):
                        pat = costas_groups[g_idx]
                        for k, tone in enumerate(pat):
                            r_idx = t0 + g_off + k
                            sig = plane[r_idx, f_min + tone : f_max + tone]
                            alt = (win8_all[r_idx] - sig) * (1.0 / 7.0)
                            score += sig - alt
                    # Top picos locales por columna frecuencial
                    top_bins = np.argpartition(score, -k_top)[-k_top:]
                    for b_rel in top_bins:
                        sc = float(score[b_rel])
                        if sc < 6.0:
                            continue
                        f_bin = f_min + int(b_rel)
                        bucket = f_bin
                        prev = best_map.get(bucket)
                        if prev is None or sc > prev[0]:
                            best_map[bucket] = (sc, t0, t_sub, f_sub, f_bin)

        cands = sorted(best_map.values(), key=lambda x: x[0], reverse=True)
        return cands[:max_candidates]

    def decode_ft8(self, audio_12k: np.ndarray) -> list[FtxDecodeResult]:
        """Decodifica todos los mensajes FT8 presentes en una ventana de audio (~13–15 s @ 12 kHz)."""
        nsps = 1920
        t_osr, f_osr = 2, 2
        wf = self._compute_spectrogram(audio_12k, nsps=nsps, time_osr=t_osr, freq_osr=f_osr)
        if wf.size == 0:
            return []
        df_hz = 12000.0 / nsps
        cands = self._find_costas_candidates_8fsk(
            wf, (FT8_COSTAS, FT8_COSTAS, FT8_COSTAS), df_hz=df_hz, dt_step_s=nsps / 12000.0 / t_osr
        )
        results: list[FtxDecodeResult] = []
        seen_msgs: set[str] = set()
        data_slots = [s for s in range(79) if not (s < 7 or (36 <= s < 43) or s >= 72)]

        for sc, t0, t_sub, f_sub, f_bin in cands:
            plane = wf[:, t_sub, f_sub, :]
            sym_db = plane[t0 + np.array(data_slots), f_bin : f_bin + 8]
            llr = self._normalize_llr(self._llr_8fsk(sym_db, gray_decode=True))
            cw = decode_ldpc_bp(llr, _MAT_91, max_iters=22)
            if cw is None or np.sum(cw) == 0:
                continue
            a91 = cw[:91]
            if not check_crc14_ftx(a91):
                continue
            msg = unpack_ftx_message(a91[:77], self._hash_table)
            if not msg or msg in seen_msgs:
                continue
            seen_msgs.add(msg)
            snr = max(-24, min(25, int(round((sc / 21.0) - 21.0))))
            freq = (f_bin + f_sub / f_osr) * df_hz
            dt = (t0 + t_sub / t_osr) * (nsps / 12000.0)
            results.append(FtxDecodeResult("FT8", freq, dt, snr, msg))
        return results

    def decode_ft4(self, audio_12k: np.ndarray) -> list[FtxDecodeResult]:
        """Decodifica todos los mensajes FT4 presentes en una ventana (~5.5–7.5 s @ 12 kHz)."""
        nsps = 576
        t_osr, f_osr = 2, 2
        wf = self._compute_spectrogram(audio_12k, nsps=nsps, time_osr=t_osr, freq_osr=f_osr)
        n_t, _, _, n_bins = wf.shape
        if n_t < 105:
            return []
        df_hz = 12000.0 / nsps
        f_min = max(1, int(200.0 / df_hz))
        f_max = min(n_bins - 5, int(3100.0 / df_hz))
        if f_max <= f_min:
            return []

        sync_offsets = (1, 34, 67, 100)
        max_t0 = n_t - 105
        best_map: dict[int, tuple[float, int, int, int, int]] = {}
        for t_sub in range(t_osr):
            for f_sub in range(f_osr):
                plane = wf[:, t_sub, f_sub, :]
                for t0 in range(0, max_t0 + 1):
                    score = np.zeros(f_max - f_min, dtype=np.float32)
                    for g_idx, g_off in enumerate(sync_offsets):
                        pat = FT4_COSTAS[g_idx]
                        for k, tone in enumerate(pat):
                            row = plane[t0 + g_off + k]
                            sig = row[f_min + tone : f_max + tone]
                            alt = row[f_min + ((tone + 2) % 4) : f_max + ((tone + 2) % 4)]
                            score += sig - alt
                    top_bins = np.argpartition(score, -min(16, len(score)))[-min(16, len(score)) :]
                    for b_rel in top_bins:
                        sc = float(score[b_rel])
                        if sc < 6.0:
                            continue
                        f_bin = f_min + int(b_rel)
                        bucket = f_bin
                        prev = best_map.get(bucket)
                        if prev is None or sc > prev[0]:
                            best_map[bucket] = (sc, t0, t_sub, f_sub, f_bin)

        data_slots = [
            s
            for s in range(1, 104)
            if not (s in range(1, 5) or s in range(34, 38) or s in range(67, 71) or s in range(100, 104))
        ]
        results: list[FtxDecodeResult] = []
        seen_msgs: set[str] = set()
        for sc, t0, t_sub, f_sub, f_bin in sorted(best_map.values(), key=lambda x: x[0], reverse=True)[:30]:
            plane = wf[:, t_sub, f_sub, :]
            sym_db = plane[t0 + np.array(data_slots), f_bin : f_bin + 4]
            llr = self._normalize_llr(self._llr_4fsk(sym_db))
            cw = decode_ldpc_bp(llr, _MAT_91, max_iters=22)
            if cw is None or np.sum(cw) == 0:
                continue
            a91 = cw[:91]
            if not check_crc14_ftx(a91):
                continue
            plain77 = a91[:77] ^ _FT4_XOR_BITS
            msg = unpack_ftx_message(plain77, self._hash_table)
            if not msg or msg in seen_msgs:
                continue
            seen_msgs.add(msg)
            snr = max(-22, min(25, int(round((sc / 16.0) - 18.0))))
            freq = (f_bin + f_sub / f_osr) * df_hz
            dt = (t0 + t_sub / t_osr) * (nsps / 12000.0)
            results.append(FtxDecodeResult("FT4", freq, dt, snr, msg))
        return results

    def decode_js8(self, audio_12k: np.ndarray, submode: str = "Normal") -> list[FtxDecodeResult]:
        """Decodifica tramas JS8Call (Normal NSPS=1920 o Fast NSPS=1200 o Turbo NSPS=600)."""
        cfg = {
            "Normal": (1920, JS8_COSTAS_1),
            "Fast": (1200, JS8_COSTAS_2),
            "Turbo": (600, JS8_COSTAS_2),
        }
        nsps, costas = cfg.get(submode, (1920, JS8_COSTAS_1))
        t_osr, f_osr = 2, 2
        wf = self._compute_spectrogram(audio_12k, nsps=nsps, time_osr=t_osr, freq_osr=f_osr)
        if wf.size == 0:
            return []
        df_hz = 12000.0 / nsps
        cands = self._find_costas_candidates_8fsk(
            wf, costas, df_hz=df_hz, dt_step_s=nsps / 12000.0 / t_osr, max_candidates=20
        )
        data_slots = [s for s in range(79) if not (s < 7 or (36 <= s < 43) or s >= 72)]
        results: list[FtxDecodeResult] = []
        seen_msgs: set[str] = set()
        for sc, t0, t_sub, f_sub, f_bin in cands:
            plane = wf[:, t_sub, f_sub, :]
            sym_db = plane[t0 + np.array(data_slots), f_bin : f_bin + 8]
            llr = self._normalize_llr(self._llr_8fsk(sym_db, gray_decode=False))
            cw = decode_ldpc_bp(llr, _MAT_87, max_iters=24)
            if cw is None or np.sum(cw) == 0:
                continue
            # Extraer 87 bits de mensaje ordenados según LDPC_174_87_COLORDER[87:174]
            decoded87 = np.array([cw[LDPC_174_87_COLORDER[87 + k]] for k in range(87)], dtype=np.uint8)
            if not check_crc12_js8(decoded87):
                continue
            msg = unpack_js8_message(decoded87[:75])
            if not msg or msg in seen_msgs:
                continue
            seen_msgs.add(msg)
            snr = max(-26, min(25, int(round((sc / 21.0) - 22.0))))
            freq = (f_bin + f_sub / f_osr) * df_hz
            dt = (t0 + t_sub / t_osr) * (nsps / 12000.0)
            tag = "JS8" if submode == "Normal" else f"JS8-{submode[0]}"
            results.append(FtxDecodeResult(tag, freq, dt, snr, msg))
        return results
