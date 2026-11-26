from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy import signal

# Variantes oficiales de AMTOR (Amateur Teleprinting Over Radio — ITU-R M.476 / M.625 / SITOR)
AMTOR_VARIANTS: tuple[tuple[str, str, str], ...] = (
    ("ARQ", "AMTOR-A (ARQ / SITOR-A)", "ARQ Síncrono 100 Bd · Ciclos 450 ms · 4B/3Y"),
    ("FEC", "AMTOR-B (FEC / SITOR-B / NAVTEX)", "FEC Broadcast 100 Bd · Diversidad temporal DX/RX (350 ms)"),
    ("SELFEC", "AMTOR-B (SELFEC Selectivo)", "FEC Selectivo 100 Bd · Cabecera 4/7 + polaridad invertida"),
    ("CCIR625", "AMTOR-625 (ITU-R M.625 / 7-car)", "ARQ/FEC extendido ITU-R M.625 (Selcall 7 letras)"),
)

# Tabla de correspondencia entre código Baudot ITA2 de 5 bits (0..31) y código Moore CCIR 476 de 7 bits
# (peso de Hamming constante: exactamente 4 unos ("B") y 3 ceros ("Y") en cada carácter de 7 bits).
# Bit 0 = LSB, Bit 6 = MSB (4 bits de marca = 1, 3 bits de espacio = 0).
_ITA2_TO_CCIR476: dict[int, int] = {
    0x00: 0x6A,  # Blank / NUL (1101010)
    0x01: 0x35,  # E / 3       (0110101)
    0x02: 0x6C,  # LF          (1101100)
    0x03: 0x47,  # A / -       (1000111)
    0x04: 0x5C,  # Space       (1011100)
    0x05: 0x59,  # S / '       (1011001)
    0x06: 0x4E,  # I / 8       (1001110)
    0x07: 0x4D,  # U / 7       (1001101)
    0x08: 0x78,  # CR          (1111000)
    0x09: 0x53,  # D / ENQ($)  (1010011)
    0x0A: 0x56,  # R / 4       (1010110)
    0x0B: 0x17,  # J / BELL    (0010111)
    0x0C: 0x5A,  # N / ,       (1011010)
    0x0D: 0x33,  # F / !       (0110011)
    0x0E: 0x36,  # C / :       (0110110)
    0x0F: 0x1D,  # K / (       (0011101)
    0x10: 0x74,  # T / 5       (1110100)
    0x11: 0x63,  # Z / +(")    (1100011)
    0x12: 0x66,  # L / )       (1100110)
    0x13: 0x39,  # W / 2       (0111001)
    0x14: 0x69,  # H / #       (1101001)
    0x15: 0x65,  # Y / 6       (1100101)
    0x16: 0x2D,  # P / 0       (0101101)
    0x17: 0x2E,  # Q / 1       (0101110)
    0x18: 0x71,  # O / 9       (1110001)
    0x19: 0x27,  # B / ?       (0100111)
    0x1A: 0x3A,  # G / &       (0111010)
    0x1B: 0x3C,  # FIGS        (0111100)
    0x1C: 0x4B,  # M / .       (1001011)
    0x1D: 0x2B,  # X / /       (0101011)
    0x1E: 0x1E,  # V / =       (0011110)
    0x1F: 0x55,  # LTRS        (1010101)
}

# Caracteres especiales de control y sincronismo CCIR 476 / ITU-R M.625 (también de peso 4 unos / 3 ceros,
# disjuntos de los 32 caracteres de tráfico Baudot ITA2)
CCIR476_ALPHA = 0x72   # 1110010 - Idle / Phasing 1 (Alpha - exclusivo de control)
CCIR476_BETA = 0x0F    # 0001111 - Idle / Repetición (Beta - exclusivo de control)
CCIR476_RQ = 0x1B      # 0011011 - Request / Phasing 2 (RQ - exclusivo de sincronismo)
CCIR476_CS1 = 0x0F     # 0001111 - Control Signal 1 (ACK / Petición bloque siguiente)
CCIR476_CS2 = 0x1B     # 0011011 - Control Signal 2 (ACK / Petición bloque siguiente alterno)
CCIR476_CS3 = 0x72     # 1110010 - Control Signal 3 (Cambio de sentido / IRS->ISS)

_CCIR476_TO_ITA2: dict[int, int] = {code7: ita5 for ita5, code7 in _ITA2_TO_CCIR476.items()}

_ITA2_LETTERS: tuple[str, ...] = (
    "", "E", "\n", "A", " ", "S", "I", "U",
    "\r", "D", "R", "J", "N", "F", "C", "K",
    "T", "Z", "L", "W", "H", "Y", "P", "Q",
    "O", "B", "G", "", "M", "X", "V", "",
)

_ITA2_FIGURES: tuple[str, ...] = (
    "", "3", "\n", "-", " ", "'", "8", "7",
    "\r", "$", "4", "", ",", "!", ":", "(",
    "5", "+", ")", "2", "#", "6", "0", "1",
    "9", "?", "&", "", ".", "/", "=", "",
)

_CHAR_TO_ITA2_LTRS: dict[str, int] = {
    ch: idx for idx, ch in enumerate(_ITA2_LETTERS) if ch and idx not in (0x1B, 0x1F)
}
_CHAR_TO_ITA2_FIGS: dict[str, int] = {
    ch: idx for idx, ch in enumerate(_ITA2_FIGURES) if ch and idx not in (0x1B, 0x1F)
}


def is_valid_ccir476(code7: int) -> bool:
    """Verifica la condición 4B/3Y del código CCIR 476 (exactamente 4 bits a '1' de 7 bits)."""
    return (code7 & 0x7F).bit_count() == 4


def parse_amtor_mode_key(key: str) -> Optional[str]:
    """
    Convierte una clave de modo ('AMTOR', 'AMTOR_ARQ', 'AMTOR_FEC', 'AMTOR_SELFEC', 'AMTOR_CCIR625')
    en la subvariante activa, o None si es modo automático ('AMTOR' / 'AMTOR_AUTO').
    """
    clean = (key or "").strip().upper()
    if clean in ("AMTOR", "AMTOR_AUTO"):
        return None
    if clean.startswith("AMTOR_"):
        sub = clean.split("_", 1)[1]
        for code, _, _ in AMTOR_VARIANTS:
            if sub == code:
                return code
    return None


def text_to_ccir476_stream(text: str, mode: str = "FEC") -> list[int]:
    """
    Codifica una cadena ASCII a palabras CCIR 476 de 7 bits (4B/3Y),
    aplicando ya sea entrelazado FEC con diversidad temporal DX/RX (separación de 5 caracteres = 350 ms)
    o bloques síncronos ARQ de 3 caracteres.
    """
    words: list[int] = []
    in_figs = False
    for ch in text.upper():
        if ch in (" ", "\r", "\n"):
            words.append(_ITA2_TO_CCIR476[_CHAR_TO_ITA2_LTRS[ch]])
        elif ch in _CHAR_TO_ITA2_LTRS:
            if in_figs:
                words.append(_ITA2_TO_CCIR476[0x1F])  # LTRS
                in_figs = False
            words.append(_ITA2_TO_CCIR476[_CHAR_TO_ITA2_LTRS[ch]])
        elif ch in _CHAR_TO_ITA2_FIGS:
            if not in_figs:
                words.append(_ITA2_TO_CCIR476[0x1B])  # FIGS
                in_figs = True
            words.append(_ITA2_TO_CCIR476[_CHAR_TO_ITA2_FIGS[ch]])

    sub = (mode or "FEC").upper()
    if sub == "ARQ" or sub == "CCIR625":
        # Preámbulo de sincronismo + bloques ARQ de 3 caracteres
        out: list[int] = [CCIR476_ALPHA, CCIR476_CS1] * 4
        while len(words) % 3 != 0:
            words.append(_ITA2_TO_CCIR476[0x1F])
        out.extend(words)
        out.extend([CCIR476_ALPHA] * 4)
        return out

    # Modo B (FEC / SELFEC / NAVTEX): Phasing (RQ, Alpha) + flujo entrelazado DX / RX (offset 5 posiciones)
    phasing = [CCIR476_RQ, CCIR476_ALPHA] * 6
    raw_dx_words = list(words)
    if sub == "SELFEC":
        # En SELFEC las palabras de mensaje se transmiten con bits invertidos (3B/4Y -> detectadas por receptor)
        dx_words = [(~w) & 0x7F for w in raw_dx_words]
    else:
        dx_words = raw_dx_words

    # Buffer DX/RX: cada posición par es DX(n) y cada posición impar es RX(n-5)
    # Separación entre DX(n) y su repetición RX(n) = 5 ranuras completas (10 caracteres = 700 ms; 5 pares = 350 ms)
    dx_stream = [CCIR476_ALPHA] * 5 + dx_words + [CCIR476_ALPHA] * 5
    fec_stream: list[int] = list(phasing)
    for i in range(5, len(dx_stream)):
        dx_char = dx_stream[i]
        rx_char = dx_stream[i - 5]
        fec_stream.append(dx_char)
        fec_stream.append(rx_char)
    return fec_stream


def encode_amtor_audio(
    text: str,
    variant: str = "FEC",
    center_hz: float = 1700.0,
    shift_hz: float = 170.0,
    sample_rate: int = 12_000,
    reverse: bool = False,
    lead_silence_s: float = 0.15,
    tail_silence_s: float = 0.15,
) -> np.ndarray:
    """
    Genera audio FSK continuo de fase (CPFSK) a 100.0 baudios para cualquiera de las
    variantes de AMTOR (ARQ, FEC, SELFEC, CCIR625).
    """
    words = text_to_ccir476_stream(text, mode=variant)
    # Añadir bits de guardia antes y después para absorber bordes del filtro acoplado
    bits: list[int] = [1] * 7
    for w in words:
        for b_idx in range(7):
            bits.append((w >> b_idx) & 1)
    bits.extend([1] * 7)

    spb = int(round(sample_rate / 100.0))  # 120 muestras @ 12 kHz
    f_low = center_hz - 0.5 * shift_hz
    f_high = center_hz + 0.5 * shift_hz
    mark_hz = f_low if reverse else f_high
    space_hz = f_high if reverse else f_low

    total_samples = len(bits) * spb
    freqs = np.empty(total_samples, dtype=np.float64)
    for idx, bit in enumerate(bits):
        freqs[idx * spb : (idx + 1) * spb] = mark_hz if bit == 1 else space_hz

    phases = 2.0 * np.pi * np.cumsum(freqs) / float(sample_rate)
    sig = 0.72 * np.cos(phases)

    lead = np.zeros(int(round(lead_silence_s * sample_rate)), dtype=np.float64)
    tail = np.zeros(int(round(tail_silence_s * sample_rate)), dtype=np.float64)
    return np.concatenate([lead, sig, tail]).astype(np.float32)


class AmtorStreamDecoder:
    """
    Decodificador nativo de AMTOR / SITOR / NAVTEX (ITU-R M.476 y M.625) a 100 Baudios FSK.
    Soporta todas las variantes:
    - AMTOR-A (ARQ / SITOR-A): Bloques síncronos de 3 caracteres con validación 4B/3Y
    - AMTOR-B (FEC / SITOR-B / NAVTEX): Emisión continua con diversidad temporal DX/RX (350 ms)
    - AMTOR-B SELFEC: Modo FEC selectivo con inversión de polaridad 3B/4Y tras cabecera
    - AMTOR-625 (ITU-R M.625): Extensión de bloques e identificadores de llamada de 7 caracteres
    """

    def __init__(self, sample_rate: int = 12_000) -> None:
        self.sample_rate = sample_rate
        self.baud: float = 100.0
        self.spb: int = int(round(sample_rate / self.baud))  # 120 muestras @ 12 kHz
        self.mark_hz: float = 1785.0
        self.space_hz: float = 1615.0
        self.reversed: bool = False
        self.variant: Optional[str] = None  # None = Auto (ARQ + FEC + SELFEC + CCIR625)

        self._phase_m: float = 0.0
        self._phase_s: float = 0.0
        self._kernel = np.ones(self.spb, dtype=np.float64) / float(self.spb)
        self._x_tail = np.empty(0, dtype=np.float32)

        self.reset()

    def set_variant(self, variant: Optional[str]) -> None:
        clean = (variant or "").strip().upper() or None
        if clean not in {v[0] for v in AMTOR_VARIANTS}:
            clean = None
        if clean != self.variant:
            self.variant = clean
            self.reset()

    def configure_pair(self, f_low: float, f_high: float, reversed_polarity: Optional[bool] = None) -> None:
        if reversed_polarity is not None:
            self.reversed = bool(reversed_polarity)
        lo = min(float(f_low), float(f_high))
        hi = max(float(f_low), float(f_high))
        if hi - lo < 60.0:
            mid = 0.5 * (lo + hi)
            lo, hi = mid - 85.0, mid + 85.0
        if self.reversed:
            self.mark_hz, self.space_hz = lo, hi
        else:
            self.mark_hz, self.space_hz = hi, lo

    def set_reversed(self, rev: bool) -> None:
        lo = min(self.mark_hz, self.space_hz)
        hi = max(self.mark_hz, self.space_hz)
        self.configure_pair(lo, hi, reversed_polarity=rev)
        self.reset()

    def reset(self) -> None:
        self._x_tail = np.empty(0, dtype=np.float32)
        self._disc_buf = np.empty(0, dtype=np.float32)
        self._bit_offset: Optional[int] = None
        self._bit_history: list[int] = []
        self._aligned_phase: Optional[int] = None
        self._phase_scores = [0] * 7
        self._word_count: int = 0
        self._figs: bool = False
        self._detected_submode: str = self.variant or "FEC"
        # Cola de diversidad temporal FEC: guarda los últimos 5 caracteres DX para combinar con RX
        self._fec_dx_queue: list[Optional[int]] = [None] * 5
        self._fec_is_dx_slot: bool = True
        self._fec_phase_locked: bool = False
        self._prev_word: int = 0

    @property
    def active_label(self) -> str:
        sub = self.variant or self._detected_submode or "FEC"
        return f"AMTOR-{sub}"

    def _decode_ccir476_word(self, code7: int) -> str:
        if code7 in (CCIR476_ALPHA, CCIR476_RQ, CCIR476_CS1, CCIR476_CS2, CCIR476_CS3):
            return ""
        ita = _CCIR476_TO_ITA2.get(code7)
        if ita is None:
            return ""
        if ita == 0x1B:  # FIGS
            self._figs = True
            return ""
        if ita == 0x1F:  # LTRS
            self._figs = False
            return ""
        if ita == 0x00:
            return ""
        table = _ITA2_FIGURES if self._figs else _ITA2_LETTERS
        ch = table[ita]
        return ch if (ch and ch != "\a") else ""

    def _consume_word(self, raw7: int) -> str:
        """
        Procesa una palabra de 7 bits alineada según la variante AMTOR activa o auto-detectada.
        """
        ones = (raw7 & 0x7F).bit_count()
        valid_4b3y = ones == 4
        valid_selfec_inv = ones == 3  # En SELFEC los caracteres de tráfico tienen 3B/4Y (invertidos)

        if self.variant not in (None, "SELFEC") and ones == 3:
            # En modos fijos no-SELFEC (ARQ, FEC, CCIR625) toda palabra válida tiene peso 4B/3Y; rechazar 3B/4Y
            return ""
        allow_selfec = self.variant in (None, "SELFEC")
        code7 = raw7 & 0x7F
        if not valid_4b3y:
            if allow_selfec and valid_selfec_inv:
                inv7 = (~code7) & 0x7F
                if inv7 in _CCIR476_TO_ITA2:
                    code7 = inv7
                    valid_4b3y = True
                    if self.variant is None:
                        self._detected_submode = "SELFEC"

        # Detectar secuencias de sincronismo FEC (RQ + Alpha) vs ARQ
        if ones == 4:
            if self._prev_word == CCIR476_RQ and (raw7 & 0x7F) == CCIR476_ALPHA:
                # Sincronismo de fase FEC: el siguiente carácter tras (RQ, Alpha) es una ranura DX
                self._fec_is_dx_slot = True
                self._fec_phase_locked = True
                self._fec_phasing_active = True
                if self.variant is None and self._detected_submode != "SELFEC":
                    self._detected_submode = "FEC"
                self._prev_word = raw7 & 0x7F
                return ""
            if (raw7 & 0x7F) == CCIR476_RQ and (self._prev_word == CCIR476_ALPHA or getattr(self, "_fec_phasing_active", False)):
                self._prev_word = raw7 & 0x7F
                return ""
            self._fec_phasing_active = False
            self._prev_word = raw7 & 0x7F
        else:
            self._fec_phasing_active = False
            self._prev_word = raw7 & 0x7F

        active_mode = self.variant or self._detected_submode

        # Si estamos en modo FEC / SELFEC con fase DX/RX bloqueada, aprovechar diversidad temporal
        if active_mode in ("FEC", "SELFEC") and self._fec_phase_locked:
            if self._fec_is_dx_slot:
                self._fec_dx_queue.append(code7 if valid_4b3y else None)
                if len(self._fec_dx_queue) > 5:
                    self._fec_dx_queue.pop(0)
                self._fec_is_dx_slot = False
                return ""
            else:
                self._fec_is_dx_slot = True
                dx_cand = self._fec_dx_queue[0] if self._fec_dx_queue else None
                chosen = dx_cand if dx_cand is not None else (code7 if valid_4b3y else None)
                if chosen is None:
                    return ""
                return self._decode_ccir476_word(chosen)

        # Modo ARQ / CCIR625 o flujo directo 4B/3Y sin duplicación DX/RX
        if valid_4b3y:
            if self.variant is None and not self._fec_phase_locked:
                self._detected_submode = "ARQ"
            return self._decode_ccir476_word(code7)
        return ""

    def process(self, audio_12k: np.ndarray) -> str:
        if len(audio_12k) == 0:
            return ""

        spb = self.spb
        prev_tail_len = len(self._x_tail)
        x = np.concatenate([self._x_tail, audio_12k.astype(np.float32, copy=False)])
        if len(x) <= 2 * spb:
            self._x_tail = x.copy()
            return ""

        t = np.arange(len(x), dtype=np.float64) / float(self.sample_rate)
        cm = x * np.exp(-2j * np.pi * self.mark_hz * t)
        cs = x * np.exp(-2j * np.pi * self.space_hz * t)
        em = np.abs(np.convolve(cm, self._kernel, mode="same"))
        es = np.abs(np.convolve(cs, self._kernel, mode="same"))
        disc = (em - es).astype(np.float32)

        start_i = max(0, prev_tail_len - spb)
        end_i = len(disc) - spb
        self._x_tail = x[-(2 * spb) :].copy()
        if end_i > start_i:
            self._disc_buf = np.concatenate([self._disc_buf, disc[start_i:end_i]])

        if len(self._disc_buf) < spb * 21:
            return ""

        # Evaluar las 6 sub-fases de símbolo y las 7 fases de palabra buscando el preámbulo de sincronismo CCIR 476
        if self._bit_offset is None or self._aligned_phase is None:
            best_sub = 0
            best_p = 0
            best_joint_score = -1e9
            for sub_off in range(0, spb, spb // 6):
                cand_samples = [float(self._disc_buf[idx]) for idx in range(sub_off, len(self._disc_buf), spb)]
                cand_bits = [1 if s >= 0.0 else 0 for s in cand_samples]
                for p in range(7):
                    words: list[int] = []
                    mags: list[float] = []
                    for idx in range(p, len(cand_bits) - 6, 7):
                        w = 0
                        m_acc = 0.0
                        for b_i in range(7):
                            w |= cand_bits[idx + b_i] << b_i
                            m_acc += abs(cand_samples[idx + b_i])
                        words.append(w)
                        mags.append(m_acc / 7.0)

                    sync_indices = [i for i, w in enumerate(words) if w in (CCIR476_ALPHA, CCIR476_RQ, CCIR476_CS1)]
                    if not sync_indices:
                        continue
                    s_start = sync_indices[0]
                    s_end = sync_indices[-1] + 1
                    active_words = words[s_start:s_end]
                    active_mags = mags[s_start:s_end]
                    if len(active_words) < 6:
                        continue

                    score_p = 0.0
                    prev_w = -1
                    for w in active_words:
                        bc = w.bit_count()
                        if bc == 4:
                            score_p += 8.0
                            if (prev_w in (CCIR476_RQ, CCIR476_CS1) and w == CCIR476_ALPHA) or (
                                prev_w == CCIR476_ALPHA and w in (CCIR476_RQ, CCIR476_CS1)
                            ):
                                score_p += 25.0
                        elif self.variant in (None, "SELFEC") and bc == 3:
                            score_p += 6.0
                        else:
                            score_p -= 20.0
                        prev_w = w
                    mean_active_mag = float(np.mean(active_mags))
                    total_score = score_p + 20.0 * mean_active_mag
                    if total_score > best_joint_score:
                        best_joint_score = total_score
                        best_sub = sub_off
                        best_p = p

            if best_joint_score < 20.0:
                if len(self._disc_buf) > spb * 280:
                    self._disc_buf = self._disc_buf[-(spb * 140) :]
                return ""

            # Descartar de una sola vez `best_sub + best_p * spb` muestras para quedar alineados al inicio de palabra
            drop_samples = best_sub + best_p * spb
            self._disc_buf = self._disc_buf[drop_samples:]
            self._bit_offset = 0
            self._aligned_phase = 0

        # Extraer bits completos desde _disc_buf con paso fijo exacto `spb`
        n_bits = len(self._disc_buf) // spb
        if n_bits == 0:
            return ""
        new_bits = [1 if self._disc_buf[i * spb] >= 0.0 else 0 for i in range(n_bits)]
        self._disc_buf = self._disc_buf[n_bits * spb :]
        self._bit_history.extend(new_bits)

        out_chars: list[str] = []
        invalid_streak = 0
        valid_cnt = getattr(self, "_valid_word_cnt", 0)
        while len(self._bit_history) >= 7:
            w = 0
            for b_i in range(7):
                w |= self._bit_history[b_i] << b_i
            del self._bit_history[:7]
            bc = w.bit_count()
            if bc == 4 or (self.variant in (None, "SELFEC") and bc == 3):
                valid_cnt += 1
                invalid_streak = 0
                ch = self._consume_word(w)
                if ch:
                    out_chars.append(ch)
            elif valid_cnt >= 3:
                invalid_streak += 1
                if invalid_streak >= 10:
                    self._aligned_phase = None
                    self._bit_offset = None
                    self._fec_phase_locked = False
                    break
        self._valid_word_cnt = valid_cnt
        return "".join(out_chars)
