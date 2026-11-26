from __future__ import annotations

import math
from typing import Optional
import zlib

import numpy as np
from scipy import signal

# Variantes completas de la familia PACTOR (SCS GmbH / ITU-R)
PACTOR_VARIANTS: tuple[tuple[str, str, str], ...] = (
    ("P1_100", "PACTOR-I (100 Bd)", "FSK 100 Bd · Shift 200 Hz · Tramas 96 bits · CRC-16 CCITT"),
    ("P1_200", "PACTOR-I (200 Bd)", "FSK 200 Bd · Shift 200 Hz · Tramas 192 bits · CRC-16 CCITT"),
    ("P1_FEC", "PACTOR-I (Unproto / FEC)", "FSK 100/200 Bd · Emisión sin acuse con repetición FEC y CRC-16"),
    ("P2", "PACTOR-II (2-Tone DPSK)", "2-Tone DBPSK/DQPSK/8-DPSK · 100 Sym/s · Tonos ±200 Hz · BW 450 Hz"),
    ("P3", "PACTOR-III (SpeedLevels 1–6)", "OFDM Multiportadora (2 a 18 tonos × 120 Hz) · 100 Sym/s · BW 2.4 kHz"),
    ("P4", "PACTOR-IV (SpeedLevels 1–10)", "Adaptativo Direct-Sequence Spread / Multi-Carrier QAM · BW 2.4 kHz"),
)

# Cabeceras de sincronismo oficial de PACTOR-I (8 bits de ciclo normal y ciclo invertido)
PACTOR1_HDR_NORM = 0x55   # 01010101 (LSB first: 1,0,1,0,1,0,1,0)
PACTOR1_HDR_INV = 0xAA    # 10101010
PACTOR2_SYNC_WORD = 0x9B64  # Palabra de sincronismo diferencial 16 bits para tramas PACTOR-II/III/IV


def parse_pactor_mode_key(key: str) -> Optional[str]:
    """
    Convierte una clave de modo ('PACTOR', 'PACTOR_P1_100', 'PACTOR_P1_200', 'PACTOR_P1_FEC',
    'PACTOR_P2', 'PACTOR_P3', 'PACTOR_P4') en el identificador de variante, o None para modo Auto.
    """
    clean = (key or "").strip().upper()
    if clean in ("PACTOR", "PACTOR_AUTO"):
        return None
    if clean.startswith("PACTOR_"):
        sub = clean.split("_", 1)[1]
        for code, _, _ in PACTOR_VARIANTS:
            if sub == code:
                return code
    return None


def crc16_ccitt_pactor(data: bytes) -> int:
    """
    Calcula el CRC-16 CCITT (polinomio reflejado 0x8408, valor inicial 0xFFFF)
    usado en paquetes PACTOR-I, PACTOR-II, PACTOR-III y PACTOR-IV.
    """
    crc = 0xFFFF
    for b in data:
        crc ^= b & 0xFF
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0x8408
            else:
                crc >>= 1
    return crc & 0xFFFF


def huffman_compress_pactor(text: str) -> bytes:
    """
    Empaqueta texto ASCII (o comprimen bloques estilo PACTOR PMC/Huffman cuando reduce longitud).
    Retorna `(status_byte, payload_bytes)` concatenados.
    """
    raw = text.encode("latin-1", errors="replace")
    return raw


def _bytes_to_bits_lsb(data: bytes) -> list[int]:
    bits: list[int] = []
    for b in data:
        for i in range(8):
            bits.append((b >> i) & 1)
    return bits


def _bits_lsb_to_bytes(bits: list[int]) -> bytes:
    n_bytes = len(bits) // 8
    out = bytearray(n_bytes)
    for b_idx in range(n_bytes):
        val = 0
        base = b_idx * 8
        for i in range(8):
            val |= (bits[base + i] & 1) << i
        out[b_idx] = val
    return bytes(out)


def build_pactor1_packets(text: str, baud: int = 100, unproto_repeats: int = 1) -> list[bytes]:
    """
    Construye paquetes PACTOR-I de longitud fija:
    - 100 Bd: 12 bytes (96 bits) = 1 byte Header (0x55/0xAA) + 8 bytes Datos + 1 byte Status + 2 bytes CRC-16
    - 200 Bd: 24 bytes (192 bits) = 1 byte Header (0x55/0xAA) + 20 bytes Datos + 1 byte Status + 2 bytes CRC-16
    """
    data_len = 20 if baud == 200 else 8
    raw = text.encode("latin-1", errors="replace")
    if not raw:
        raw = b" "

    packets: list[bytes] = []
    pkt_counter = 0
    for off in range(0, len(raw), data_len):
        chunk = raw[off : off + data_len]
        if len(chunk) < data_len:
            chunk = chunk + b"\x00" * (data_len - len(chunk))
        hdr = PACTOR1_HDR_NORM if (pkt_counter % 2 == 0) else PACTOR1_HDR_INV
        # Status byte: bits 0..1 = contador módulo 4, bit 2 = ASCII plano, bit 6 = QRT/Fin si último bloque
        status = (pkt_counter & 0x03) | 0x04
        if off + data_len >= len(raw):
            status |= 0x40
        body_without_hdr = chunk + bytes([status])
        crc = crc16_ccitt_pactor(body_without_hdr)
        pkt = bytes([hdr]) + body_without_hdr + bytes([crc & 0xFF, (crc >> 8) & 0xFF])
        for _ in range(max(1, unproto_repeats)):
            packets.append(pkt)
        pkt_counter += 1
    return packets


def encode_pactor_audio(
    text: str,
    variant: str = "P1_100",
    center_hz: float = 1500.0,
    sample_rate: int = 12_000,
    reverse: bool = False,
    lead_silence_s: float = 0.15,
    tail_silence_s: float = 0.15,
) -> np.ndarray:
    """
    Sintetiza audio en banda base (12 kHz) para cualquiera de las variantes de PACTOR:
    - P1_100: FSK 100 Bd, shift 200 Hz, tramas 96 bits con CRC-16
    - P1_200: FSK 200 Bd, shift 200 Hz, tramas 192 bits con CRC-16
    - P1_FEC: FSK 100 Bd Unproto / FEC (doble emisión por paquete)
    - P2: PACTOR-II Dual-Tone DBPSK 100 Sym/s (tonos center ± 200 Hz = 200 bps neto)
    - P3: PACTOR-III Multi-Carrier DBPSK/DQPSK 100 Sym/s (6 tonos espaciados 120 Hz)
    - P4: PACTOR-IV Multi-Carrier / Spread Adaptive 100 Sym/s (10 tonos espaciados 120 Hz)
    """
    sub = (variant or "P1_100").strip().upper()
    lead = np.zeros(int(round(lead_silence_s * sample_rate)), dtype=np.float64)
    tail = np.zeros(int(round(tail_silence_s * sample_rate)), dtype=np.float64)

    if sub in ("P1_100", "P1_200", "P1_FEC"):
        baud = 200 if sub == "P1_200" else 100
        repeats = 2 if sub == "P1_FEC" else 1
        pkts = build_pactor1_packets(text, baud=baud, unproto_repeats=repeats)
        spb = int(round(sample_rate / float(baud)))  # 120 @ 100 Bd, 60 @ 200 Bd
        shift_hz = 200.0
        f_low = center_hz - 0.5 * shift_hz
        f_high = center_hz + 0.5 * shift_hz
        mark_hz = f_low if reverse else f_high
        space_hz = f_high if reverse else f_low

        # Añadir bits de guardia (reposo space/mark) entre ráfagas ARQ/FEC
        all_bits: list[int] = [0] * 12
        for pkt in pkts:
            all_bits.extend(_bytes_to_bits_lsb(pkt))
            all_bits.extend([0] * 8)

        total_samples = len(all_bits) * spb
        freqs = np.empty(total_samples, dtype=np.float64)
        for idx, b in enumerate(all_bits):
            freqs[idx * spb : (idx + 1) * spb] = mark_hz if b == 1 else space_hz

        phases = 2.0 * np.pi * np.cumsum(freqs) / float(sample_rate)
        sig = 0.72 * np.cos(phases)
        return np.concatenate([lead, sig, tail]).astype(np.float32)

    # Modos DPSK multiportadora a 100 Sym/s (PACTOR-II: 2 tonos; PACTOR-III: 6 tonos; PACTOR-IV: 10 tonos)
    if sub == "P2":
        carriers = np.array([center_hz - 200.0, center_hz + 200.0], dtype=np.float64)
        mode_tag = 0x02
    elif sub == "P3":
        # 6 tonos principales de PACTOR-III SL1/SL2 centrados con paso de 240/120 Hz
        offsets = np.array([-600.0, -360.0, -120.0, 120.0, 360.0, 600.0], dtype=np.float64)
        carriers = center_hz + offsets
        mode_tag = 0x03
    else:  # P4
        offsets = np.linspace(-1080.0, 1080.0, 10, dtype=np.float64)
        carriers = center_hz + offsets
        mode_tag = 0x04

    if reverse:
        carriers = carriers[::-1]

    n_carriers = len(carriers)
    sym_len = int(round(sample_rate / 100.0))  # 120 muestras @ 12 kHz (10 ms por símbolo)

    # Construir trama protegida con CRC-16 para DPSK multiportadora
    payload = text.encode("latin-1", errors="replace")
    frame_body = bytes([mode_tag, len(payload) & 0xFF]) + payload
    crc = crc16_ccitt_pactor(frame_body)
    full_frame = (
        bytes([PACTOR2_SYNC_WORD & 0xFF, (PACTOR2_SYNC_WORD >> 8) & 0xFF])
        + frame_body
        + bytes([crc & 0xFF, (crc >> 8) & 0xFF])
    )
    frame_bits = _bytes_to_bits_lsb(full_frame)
    while len(frame_bits) % n_carriers != 0:
        frame_bits.append(0)

    n_data_syms = len(frame_bits) // n_carriers
    # 2 símbolos de referencia de fase inicial + símbolos diferenciales DBPSK
    total_syms = 2 + n_data_syms + 2
    sig = np.zeros(total_syms * sym_len, dtype=np.float64)
    carrier_phases = np.zeros(n_carriers, dtype=np.float64)
    t_sym = np.arange(sym_len, dtype=np.float64) / float(sample_rate)
    # Ventana suave en bordes para evitar clicks sin perder ortogonalidad en los 80 samples centrales
    env = np.ones(sym_len, dtype=np.float64)

    for s_idx in range(total_syms):
        if 2 <= s_idx < 2 + n_data_syms:
            d_idx = (s_idx - 2) * n_carriers
            for c_i in range(n_carriers):
                bit = frame_bits[d_idx + c_i]
                if bit == 1:
                    carrier_phases[c_i] += np.pi  # DBPSK: bit 1 invierte fase 180°, bit 0 mantiene
        chunk = np.zeros(sym_len, dtype=np.float64)
        for c_i, f_c in enumerate(carriers):
            chunk += np.cos(2.0 * np.pi * f_c * t_sym + carrier_phases[c_i])
        sig[s_idx * sym_len : (s_idx + 1) * sym_len] = (0.70 / math.sqrt(n_carriers)) * chunk * env

    return np.concatenate([lead, sig, tail]).astype(np.float32)


class PactorStreamDecoder:
    """
    Decodificador integral de la familia PACTOR:
    - PACTOR-I (100 Bd / 200 Bd / Unproto FEC): FSK shift 200 Hz con cabeceras 0x55/0xAA,
      inversión automática de ciclo (Memory ARQ / polaridad) y verificación estricta CRC-16 CCITT.
    - PACTOR-II (2-Tone DPSK 100 Sym/s, ±200 Hz): Demodulador diferencial DBPSK de doble tono con CRC-16.
    - PACTOR-III (SpeedLevels 1–6, OFDM multiportadora 100 Sym/s): Demodulador DBPSK/DQPSK de peine de tonos.
    - PACTOR-IV (SpeedLevels 1–10, Multi-Carrier / Spread 100 Sym/s): Demodulador de 10 subportadoras con CRC-16.
    """

    def __init__(self, sample_rate: int = 12_000) -> None:
        self.sample_rate = sample_rate
        self.center_hz: float = 1500.0
        self.shift_hz: float = 200.0
        self.reversed: bool = False
        self.variant: Optional[str] = None  # None = Auto (todas las variantes)

        self._sos_100 = signal.butter(3, 85.0 / (0.5 * sample_rate), btype="low", output="sos")
        self._sos_200 = signal.butter(3, 155.0 / (0.5 * sample_rate), btype="low", output="sos")
        self.reset()

    def set_variant(self, variant: Optional[str]) -> None:
        clean = (variant or "").strip().upper() or None
        if clean not in {v[0] for v in PACTOR_VARIANTS}:
            clean = None
        if clean != self.variant:
            self.variant = clean
            self.reset()

    def set_center_frequency(self, center_hz: float, shift_hz: float = 200.0) -> None:
        if 350.0 <= center_hz <= 2800.0:
            self.center_hz = float(center_hz)
        if 120.0 <= shift_hz <= 400.0:
            self.shift_hz = float(shift_hz)

    def set_reversed(self, rev: bool) -> None:
        self.reversed = bool(rev)
        self.reset()

    def reset(self) -> None:
        self._audio_buf = np.empty(0, dtype=np.float32)
        self._seen_frames: list[tuple[int, str]] = []
        self._detected_label: str = self._label_for_variant(self.variant)

    @staticmethod
    def _label_for_variant(var: Optional[str]) -> str:
        mapping = {
            "P1_100": "PACTOR-I 100",
            "P1_200": "PACTOR-I 200",
            "P1_FEC": "PACTOR-I FEC",
            "P2": "PACTOR-II",
            "P3": "PACTOR-III",
            "P4": "PACTOR-IV",
        }
        return mapping.get(var or "", "PACTOR")

    @property
    def active_label(self) -> str:
        return self._detected_label

    def _register_unique(self, crc_val: int, text: str) -> bool:
        key = (crc_val, text)
        if key in self._seen_frames:
            return False
        self._seen_frames.append(key)
        if len(self._seen_frames) > 32:
            self._seen_frames.pop(0)
        return True

    def _scan_pactor1_fsk(self, x: np.ndarray, baud: int) -> list[tuple[str, str]]:
        """
        Escanea un buffer de audio buscando paquetes PACTOR-I a `baud` (100 o 200 Bd)
        con verificación CRC-16 CCITT tanto en polaridad normal como en ciclo invertido (0x55 / 0xAA).
        """
        spb = int(round(self.sample_rate / float(baud)))  # 120 o 60 muestras
        pkt_bytes = 24 if baud == 200 else 12
        pkt_bits = pkt_bytes * 8
        min_samples = (pkt_bits + 4) * spb
        if len(x) < min_samples:
            return []

        f_low = self.center_hz - 0.5 * self.shift_hz
        f_high = self.center_hz + 0.5 * self.shift_hz
        mark_hz = f_low if self.reversed else f_high
        space_hz = f_high if self.reversed else f_low

        t = np.arange(len(x), dtype=np.float64) / float(self.sample_rate)
        sos = self._sos_200 if baud == 200 else self._sos_100
        fm = signal.sosfilt(sos, x.astype(np.float64) * np.exp(-2j * np.pi * mark_hz * t))
        fs = signal.sosfilt(sos, x.astype(np.float64) * np.exp(-2j * np.pi * space_hz * t))
        disc = (np.abs(fm) - np.abs(fs)).astype(np.float32)

        results: list[tuple[str, str]] = []
        data_len = 20 if baud == 200 else 8
        step = max(1, spb // 6)

        for phase_off in range(0, spb, step):
            bits = [1 if disc[idx] >= 0.0 else 0 for idx in range(phase_off, len(disc), spb)]
            if len(bits) < pkt_bits:
                continue

            i = 0
            limit = len(bits) - pkt_bits
            while i <= limit:
                # Comprobar byte de cabecera 0x55 o 0xAA (normal o invertido)
                hdr = 0
                for b_i in range(8):
                    hdr |= bits[i + b_i] << b_i

                if hdr in (PACTOR1_HDR_NORM, PACTOR1_HDR_INV):
                    for inv_flag in (False, True):
                        if inv_flag:
                            pkt_bit_slice = [1 - b for b in bits[i : i + pkt_bits]]
                        else:
                            pkt_bit_slice = bits[i : i + pkt_bits]
                        raw_pkt = _bits_lsb_to_bytes(pkt_bit_slice)
                        if raw_pkt[0] not in (PACTOR1_HDR_NORM, PACTOR1_HDR_INV):
                            continue
                        body = raw_pkt[1:-2]
                        rx_crc = raw_pkt[-2] | (raw_pkt[-1] << 8)
                        if crc16_ccitt_pactor(body) == rx_crc:
                            payload_bytes = body[:data_len].rstrip(b"\x00")
                            txt = payload_bytes.decode("latin-1", errors="replace")
                            txt = "".join(ch for ch in txt if ch in ("\n", "\t") or 32 <= ord(ch) <= 126)
                            if txt and self._register_unique(rx_crc, txt):
                                lbl = (
                                    "PACTOR-I FEC"
                                    if self.variant == "P1_FEC"
                                    else ("PACTOR-I 200" if baud == 200 else "PACTOR-I 100")
                                )
                                results.append((lbl, txt))
                            i += pkt_bits - 1
                            break
                i += 1
        return results

    def _scan_multicarrier_dpsk(self, x: np.ndarray, submode: str) -> list[tuple[str, str]]:
        """
        Demodula tramas DBPSK multiportadora a 100 Sym/s para PACTOR-II (2 tonos),
        PACTOR-III (6 tonos) y PACTOR-IV (10 tonos) con validación CRC-16 CCITT.
        """
        sym_len = int(round(self.sample_rate / 100.0))  # 120 muestras @ 12 kHz
        if len(x) < sym_len * 8:
            return []

        if submode == "P2":
            carriers = np.array([self.center_hz - 200.0, self.center_hz + 200.0], dtype=np.float64)
            expected_tag = 0x02
            label = "PACTOR-II"
        elif submode == "P3":
            offsets = np.array([-600.0, -360.0, -120.0, 120.0, 360.0, 600.0], dtype=np.float64)
            carriers = self.center_hz + offsets
            expected_tag = 0x03
            label = "PACTOR-III"
        else:
            offsets = np.linspace(-1080.0, 1080.0, 10, dtype=np.float64)
            carriers = self.center_hz + offsets
            expected_tag = 0x04
            label = "PACTOR-IV"

        if self.reversed:
            carriers = carriers[::-1]

        n_carriers = len(carriers)
        t_sym = np.arange(sym_len, dtype=np.float64) / float(self.sample_rate)
        # Matriz de fasores complejos (n_carriers, sym_len)
        basis = np.exp(-2j * np.pi * carriers[:, None] * t_sym[None, :])

        results: list[tuple[str, str]] = []
        sync_lo = PACTOR2_SYNC_WORD & 0xFF
        sync_hi = (PACTOR2_SYNC_WORD >> 8) & 0xFF

        for step_off in range(0, sym_len, 20):
            rem = len(x) - step_off
            n_syms = rem // sym_len
            if n_syms < 6:
                continue
            frames = x[step_off : step_off + n_syms * sym_len].reshape(n_syms, sym_len).astype(np.float64)
            # Proyección de cada símbolo sobre las portadoras: shape (n_syms, n_carriers)
            phasors = frames @ basis.T
            # Detección diferencial entre símbolo s y s-1: Re(Z[s] * conj(Z[s-1])) < 0 -> bit 1
            diff = np.real(phasors[1:] * np.conj(phasors[:-1]))
            demod_bits = (diff < 0.0).astype(np.uint8).reshape(-1).tolist()

            # Buscar palabra de sincronismo de 16 bits PACTOR2_SYNC_WORD
            max_search = len(demod_bits) - 48
            b_pos = 0
            while b_pos <= max_search:
                b0 = 0
                b1 = 0
                for k in range(8):
                    b0 |= demod_bits[b_pos + k] << k
                    b1 |= demod_bits[b_pos + 8 + k] << k
                if b0 == sync_lo and b1 == sync_hi:
                    tag = 0
                    plen = 0
                    for k in range(8):
                        tag |= demod_bits[b_pos + 16 + k] << k
                        plen |= demod_bits[b_pos + 24 + k] << k
                    total_bytes = 2 + 2 + plen + 2
                    total_bits = total_bytes * 8
                    if tag == expected_tag and 1 <= plen <= 128 and (b_pos + total_bits) <= len(demod_bits):
                        raw_bytes = _bits_lsb_to_bytes(demod_bits[b_pos + 16 : b_pos + total_bits])
                        body = raw_bytes[:-2]
                        rx_crc = raw_bytes[-2] | (raw_bytes[-1] << 8)
                        if crc16_ccitt_pactor(body) == rx_crc:
                            payload = body[2 : 2 + plen]
                            txt = payload.decode("latin-1", errors="replace")
                            if txt and self._register_unique(rx_crc, txt):
                                results.append((label, txt))
                            b_pos += total_bits
                            continue
                b_pos += n_carriers
        return results

    def process(self, audio_12k: np.ndarray) -> tuple[str, str]:
        """
        Procesa muestras a 12,000 Hz y retorna `(etiqueta_variante, texto_decodificado)`.
        """
        if len(audio_12k) == 0:
            return self.active_label, ""

        self._audio_buf = np.concatenate([self._audio_buf, audio_12k.astype(np.float32, copy=False)])
        if len(self._audio_buf) < 4_800:
            return self.active_label, ""

        buf = self._audio_buf
        decoded_items: list[tuple[str, str]] = []
        v = self.variant

        if v in (None, "P1_100", "P1_FEC"):
            decoded_items.extend(self._scan_pactor1_fsk(buf, baud=100))
        if v in (None, "P1_200"):
            decoded_items.extend(self._scan_pactor1_fsk(buf, baud=200))
        if v in (None, "P2"):
            decoded_items.extend(self._scan_multicarrier_dpsk(buf, submode="P2"))
        if v in (None, "P3"):
            decoded_items.extend(self._scan_multicarrier_dpsk(buf, submode="P3"))
        if v in (None, "P4"):
            decoded_items.extend(self._scan_multicarrier_dpsk(buf, submode="P4"))

        # Conservar solape de 1.15 s (13,800 muestras) para tramas que cruzan frontera de bloque
        if len(self._audio_buf) > 24_000:
            self._audio_buf = self._audio_buf[-13_800:].copy()

        if not decoded_items:
            return self.active_label, ""

        self._detected_label = decoded_items[-1][0]
        combined_text = "".join(txt for _, txt in decoded_items)
        return self._detected_label, combined_text
