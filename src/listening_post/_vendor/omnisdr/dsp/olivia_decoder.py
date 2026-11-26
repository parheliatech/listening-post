from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
from scipy import signal

SAMPLE_RATE_8K = 8000
SYMBOLS_PER_BLOCK = 64
SCRAMBLE_CODE_OLIVIA = 0xE257E6D0291574EC
SCRAMBLE_SHIFT = 13

# Las 18 variantes oficiales de Olivia (Tonos, Ancho de banda Hz) según fldigi / SP9VRC
OLIVIA_VARIANTS: tuple[tuple[int, int], ...] = (
    (4, 125),
    (4, 250),
    (4, 500),
    (4, 1000),
    (4, 2000),
    (8, 125),
    (8, 250),
    (8, 500),
    (8, 1000),
    (8, 2000),
    (16, 500),
    (16, 1000),
    (16, 2000),
    (32, 1000),
    (32, 2000),
    (64, 500),
    (64, 1000),
    (64, 2000),
)

# Variantes más frecuentes en bandas HF para escaneo automático ligero
OLIVIA_AUTO_VARIANTS: tuple[tuple[int, int], ...] = (
    (8, 250),
    (8, 500),
    (16, 500),
    (16, 1000),
    (32, 1000),
    (4, 125),
    (4, 250),
)


def parse_olivia_mode_key(key: str) -> Optional[tuple[int, int]]:
    """Convierte 'OLIVIA_8_250' en (8, 250), o None para modo automático ('OLIVIA' / 'OLIVIA_AUTO')."""
    clean = (key or "").strip().upper()
    if clean in ("OLIVIA", "OLIVIA_AUTO"):
        return None
    if clean.startswith("OLIVIA_"):
        parts = clean.split("_")
        if len(parts) == 3:
            try:
                tones = int(parts[1])
                bw = int(parts[2])
                if (tones, bw) in OLIVIA_VARIANTS:
                    return tones, bw
            except ValueError:
                pass
    return None


def _gray_encode(val: int) -> int:
    return val ^ (val >> 1)


def _gray_decode(gray: int) -> int:
    gray ^= gray >> 4
    gray ^= gray >> 2
    gray ^= gray >> 1
    return gray


def fht_jalocha(data: np.ndarray) -> np.ndarray:
    """Transformada Rápida de Hadamard exacta de Pawel Jalocha (pj_fht.h)."""
    arr = np.array(data, dtype=np.float64, copy=True)
    n = len(arr)
    step = 1
    while step < n:
        for ptr in range(0, n, 2 * step):
            b1 = arr[ptr : ptr + step].copy()
            b2 = arr[ptr + step : ptr + 2 * step].copy()
            arr[ptr : ptr + step] = b2 + b1
            arr[ptr + step : ptr + 2 * step] = b2 - b1
        step *= 2
    return arr


def ifht_jalocha(data: np.ndarray) -> np.ndarray:
    """Transformada Inversa Rápida de Hadamard exacta de Pawel Jalocha (pj_fht.h)."""
    arr = np.array(data, dtype=np.float64, copy=True)
    n = len(arr)
    step = n // 2
    while step >= 1:
        for ptr in range(0, n, 2 * step):
            b1 = arr[ptr : ptr + step].copy()
            b2 = arr[ptr + step : ptr + 2 * step].copy()
            arr[ptr : ptr + step] = b1 - b2
            arr[ptr + step : ptr + 2 * step] = b1 + b2
        step //= 2
    return arr


def _build_fht_matrix_64() -> np.ndarray:
    eye = np.eye(SYMBOLS_PER_BLOCK, dtype=np.float64)
    mat = np.column_stack([fht_jalocha(eye[:, col]) for col in range(SYMBOLS_PER_BLOCK)])
    return mat.astype(np.float32)


_FHT_MATRIX_64 = _build_fht_matrix_64()


def _build_scramble_signs(bits_per_symbol: int) -> np.ndarray:
    """Matriz (bits_per_symbol, 64) de signos (+1.0 / -1.0) para descrambling."""
    signs = np.ones((bits_per_symbol, SYMBOLS_PER_BLOCK), dtype=np.float32)
    for freq_bit in range(bits_per_symbol):
        offset = freq_bit * SCRAMBLE_SHIFT
        for t in range(SYMBOLS_PER_BLOCK):
            code_bit = (offset + t) & 63
            if (SCRAMBLE_CODE_OLIVIA >> code_bit) & 1:
                signs[freq_bit, t] = -1.0
    return signs


def _build_soft_bit_signs(tones: int, bits_per_symbol: int) -> np.ndarray:
    """Matriz (tones, bits_per_symbol) para proyectar energías de tonos a LLRs suaves."""
    signs = np.empty((tones, bits_per_symbol), dtype=np.float32)
    for idx in range(tones):
        sym_idx = _gray_decode(idx)
        for bit in range(bits_per_symbol):
            signs[idx, bit] = -1.0 if ((sym_idx >> bit) & 1) else 1.0
    return signs


def _olivia_params(tones: int, bandwidth: int) -> tuple[int, int, int, int]:
    bits_per_symbol = int(round(math.log2(tones)))
    bw_log = int(round(math.log2(bandwidth // 125)))
    symbol_len = 1 << (bits_per_symbol + 7 - bw_log)
    symbol_separ = symbol_len // 2
    slice_step = symbol_separ // 2
    return bits_per_symbol, symbol_len, symbol_separ, slice_step


def _symbol_window(symbol_len: int) -> np.ndarray:
    """Ventana coseno alzado exacta de MFSK_SymbolFreqShape = {1.0, 1.0}."""
    idx = np.arange(symbol_len, dtype=np.float64)
    return (0.25 * (1.0 - np.cos(2.0 * np.pi * idx / symbol_len))).astype(np.float32)


def encode_olivia_audio(
    text: str,
    tones: int = 32,
    bandwidth: int = 1000,
    center_hz: float = 1500.0,
    sample_rate: int = 12_000,
    reverse: bool = False,
    lead_silence_s: float = 0.25,
    tail_silence_s: float = 0.25,
) -> np.ndarray:
    """
    Genera audio Olivia MFSK conforme a la especificación de SP9VRC / fldigi
    para pruebas y verificación de todas las variantes.
    """
    bits_per_symbol, symbol_len, symbol_separ, _ = _olivia_params(tones, bandwidth)
    win = _symbol_window(symbol_len).astype(np.float64)
    carrier_separ = 2
    df_8k = float(SAMPLE_RATE_8K) / symbol_len
    span_hz = (tones - 1) * carrier_separ * df_8k
    first_hz = center_hz - 0.5 * span_hz
    first_bin = max(1, int(round(first_hz / df_8k)))

    raw_bytes = [b & 0x7F for b in text.encode("ascii", errors="replace")]
    while len(raw_bytes) % bits_per_symbol != 0:
        raw_bytes.append(0)

    scramble_signs = _build_scramble_signs(bits_per_symbol)
    symbols: list[int] = []
    for blk_start in range(0, len(raw_bytes), bits_per_symbol):
        block_chars = raw_bytes[blk_start : blk_start + bits_per_symbol]
        out_block = [0] * SYMBOLS_PER_BLOCK
        for freq_bit, ch in enumerate(block_chars):
            fht_buf = np.zeros(SYMBOLS_PER_BLOCK, dtype=np.float64)
            if ch < SYMBOLS_PER_BLOCK:
                fht_buf[ch] = 1.0
            else:
                fht_buf[ch - SYMBOLS_PER_BLOCK] = -1.0
            enc = ifht_jalocha(fht_buf) * scramble_signs[freq_bit]
            for t in range(SYMBOLS_PER_BLOCK):
                if enc[t] < 0:
                    bit = (freq_bit + t) % bits_per_symbol
                    out_block[t] |= 1 << bit
        symbols.extend(out_block)

    total_8k = len(symbols) * symbol_separ + symbol_len
    out_8k = np.zeros(total_8k, dtype=np.float64)
    sym_phase = 0
    wrap_mask = symbol_len - 1
    phase_differ = symbol_len // 4
    cos_tbl = np.cos(2.0 * np.pi * np.arange(symbol_len, dtype=np.float64) / symbol_len)

    for s_idx, sym in enumerate(symbols):
        gray_sym = _gray_encode(sym)
        if reverse:
            sym_freq = first_bin + carrier_separ * (tones - 1 - gray_sym)
        else:
            sym_freq = first_bin + carrier_separ * gray_sym

        time_shift_pre = symbol_separ // 2 - symbol_len // 2
        sym_phase = (sym_phase + sym_freq * time_shift_pre) & wrap_mask

        phases = (sym_phase + sym_freq * np.arange(symbol_len, dtype=np.int64)) & wrap_mask
        pos = s_idx * symbol_separ
        out_8k[pos : pos + symbol_len] += cos_tbl[phases] * win

        time_shift_post = symbol_separ // 2 + symbol_len // 2
        sym_phase = (sym_phase + sym_freq * time_shift_post + phase_differ) & wrap_mask

    lead_n = int(round(lead_silence_s * SAMPLE_RATE_8K))
    tail_n = int(round(tail_silence_s * SAMPLE_RATE_8K))
    full_8k = np.concatenate([np.zeros(lead_n), out_8k, np.zeros(tail_n)])
    pk = float(np.max(np.abs(full_8k)))
    if pk > 1e-9:
        full_8k = full_8k * (0.7 / pk)

    if sample_rate == SAMPLE_RATE_8K:
        return full_8k.astype(np.float32)
    g = math.gcd(sample_rate, SAMPLE_RATE_8K)
    return signal.resample_poly(full_8k, sample_rate // g, SAMPLE_RATE_8K // g).astype(np.float32)


class OliviaVariantDecoder:
    """
    Decodificador vectorial para una variante concreta de Olivia (M tonos / BW Hz).
    Escanea simultáneamente todo el ancho de banda de audio (200–3100 Hz).
    """

    def __init__(
        self,
        tones: int = 32,
        bandwidth: int = 1000,
        sync_threshold: float = 4.6,
        reverse: bool = False,
    ) -> None:
        self.tones = tones
        self.bandwidth = bandwidth
        self.sync_threshold = float(sync_threshold)
        self.reverse = bool(reverse)
        self.label = f"Olivia {tones}/{bandwidth}"

        bits, sym_len, sym_sep, slice_step = _olivia_params(tones, bandwidth)
        self.bits_per_symbol = bits
        self.symbol_len = sym_len
        self.symbol_separ = sym_sep
        self.slice_step = slice_step
        self.carrier_separ = 2
        self.slices_per_symbol = 2
        self.block_phases = self.slices_per_symbol * SYMBOLS_PER_BLOCK  # 128

        self.df_hz = float(SAMPLE_RATE_8K) / self.symbol_len
        self.win = _symbol_window(self.symbol_len)

        span_bins = (self.tones - 1) * self.carrier_separ
        min_bin = max(2, int(round(160.0 / self.df_hz)))
        max_bin = min(
            self.symbol_len // 2 - span_bins - 1,
            int(round(3200.0 / self.df_hz)) - span_bins,
        )
        if max_bin < min_bin:
            min_bin = max(1, (self.symbol_len // 2 - span_bins) // 2)
            max_bin = min_bin
        self.first_bins = np.arange(min_bin, max_bin + 1, dtype=np.int32)
        self.n_offsets = len(self.first_bins)

        tone_offsets = np.arange(self.tones, dtype=np.int32) * self.carrier_separ
        # shape (n_offsets, tones)
        self._bin_map = self.first_bins[:, None] + tone_offsets[None, :]
        self._soft_signs = _build_soft_bit_signs(self.tones, self.bits_per_symbol)
        self._scramble_signs = _build_scramble_signs(self.bits_per_symbol)

        # Precalcular índices de desentrelazado para cada freq_bit en 0..bits-1
        t_idx = np.arange(SYMBOLS_PER_BLOCK, dtype=np.int32)
        self._deinterleave_t = t_idx
        self._deinterleave_b = [(fb + t_idx) % self.bits_per_symbol for fb in range(self.bits_per_symbol)]

        self.reset()

    def set_reversed(self, rev: bool) -> None:
        self.reverse = bool(rev)

    def reset(self) -> None:
        self._audio_buf = np.empty(0, dtype=np.float32)
        self._slice_idx: int = 0
        self._block_phase: int = 0

        # Ring buffers por cada slice (2): (64, n_offsets, bits_per_symbol)
        self._sym_rings = [
            np.zeros((SYMBOLS_PER_BLOCK, self.n_offsets, self.bits_per_symbol), dtype=np.float32)
            for _ in range(self.slices_per_symbol)
        ]
        self._sym_ptr = [0, 0]

        # Integradores de sincronización por fase de bloque
        self._sync_signal = np.zeros((self.block_phases, self.n_offsets), dtype=np.float32)
        self._sync_noise = np.ones((self.block_phases, self.n_offsets), dtype=np.float32)
        self._sync_alpha = 0.45

        # Últimos caracteres decodificados por cada fase (block_phases, n_offsets, bits_per_symbol)
        self._last_chars = np.zeros((self.block_phases, self.n_offsets, self.bits_per_symbol), dtype=np.uint8)

        self._sync_best_phase: int = 0
        self._sync_best_signal: float = 0.0
        self._sync_best_offset: int = 0
        self.last_snr: float = 0.0
        self.last_center_hz: int = 0
        self.locked: bool = False
        self._last_lock_t: float = 0.0

    def process_8k(self, audio_8k: np.ndarray) -> str:
        """Procesa muestras a 8 kHz y devuelve el texto decodificado en este lote."""
        if len(audio_8k) == 0:
            return ""
        self._audio_buf = np.concatenate([self._audio_buf, audio_8k.astype(np.float32, copy=False)])
        if len(self._audio_buf) < self.symbol_len:
            return ""

        out_chars: list[str] = []
        pos = 0
        max_pos = len(self._audio_buf) - self.symbol_len

        while pos <= max_pos:
            frame = self._audio_buf[pos : pos + self.symbol_len] * self.win
            spec = np.fft.rfft(frame)
            mag = np.abs(spec).astype(np.float32)
            decoded = self._process_spectrum_slice(mag)
            if decoded:
                out_chars.append(decoded)
            pos += self.slice_step

        self._audio_buf = self._audio_buf[pos:].copy()
        if not out_chars and (time.monotonic() - self._last_lock_t) > 8.0:
            self.locked = False
        return "".join(out_chars)

    def _process_spectrum_slice(self, mag: np.ndarray) -> str:
        sl = self._slice_idx
        self._slice_idx = (sl + 1) % self.slices_per_symbol

        # Energías por tono y offset: shape (n_offsets, tones)
        energies = mag[self._bin_map]
        if self.reverse:
            energies = energies[:, ::-1]
        e2 = energies * energies
        tot = np.sum(e2, axis=1, keepdims=True)
        tot_safe = np.maximum(tot, 1e-18)
        soft_sym = (e2 @ self._soft_signs) / tot_safe
        soft_sym[tot[:, 0] <= 1e-16] = 0.0

        ptr = self._sym_ptr[sl]
        ring = self._sym_rings[sl]
        ring[ptr] = soft_sym
        next_ptr = (ptr + 1) % SYMBOLS_PER_BLOCK
        self._sym_ptr[sl] = next_ptr

        # Orden cronológico 0..63 (el más antiguo en next_ptr)
        if next_ptr == 0:
            ordered = ring
        else:
            ordered = np.concatenate([ring[next_ptr:], ring[:next_ptr]], axis=0)

        bp = self._block_phase
        sig_acc = np.zeros(self.n_offsets, dtype=np.float32)
        noise_acc = np.zeros(self.n_offsets, dtype=np.float32)

        for fb in range(self.bits_per_symbol):
            vec = ordered[self._deinterleave_t, :, self._deinterleave_b[fb]]  # (64, n_offsets)
            descr = vec * self._scramble_signs[fb, :, None]
            fht = _FHT_MATRIX_64 @ descr  # (64, n_offsets)

            abs_fht = np.abs(fht)
            peak_pos = np.argmax(abs_fht, axis=0)
            col_idx = np.arange(self.n_offsets)
            peak_val = fht[peak_pos, col_idx]
            abs_peak = np.abs(peak_val)

            sqr_sum = np.sum(fht * fht, axis=0) - peak_val * peak_val
            noise_e = np.maximum(0.0, sqr_sum) / float(SYMBOLS_PER_BLOCK - 1)

            ch_arr = peak_pos.astype(np.uint8)
            ch_arr[peak_val < 0.0] += SYMBOLS_PER_BLOCK
            self._last_chars[bp, :, fb] = ch_arr

            sig_acc += abs_peak
            noise_acc += noise_e

        inv_bits = 1.0 / float(self.bits_per_symbol)
        sig_mean = sig_acc * inv_bits
        noise_mean = noise_acc * inv_bits

        a = self._sync_alpha
        self._sync_signal[bp] = (1.0 - a) * self._sync_signal[bp] + a * sig_mean
        self._sync_noise[bp] = (1.0 - a) * self._sync_noise[bp] + a * noise_mean

        best_off = int(np.argmax(self._sync_signal[bp]))
        best_sig = float(self._sync_signal[bp, best_off])

        if bp == self._sync_best_phase:
            self._sync_best_signal = best_sig
            self._sync_best_offset = best_off
        elif best_sig > self._sync_best_signal:
            self._sync_best_signal = best_sig
            self._sync_best_phase = bp
            self._sync_best_offset = best_off

        emitted = ""
        dist = (bp - self._sync_best_phase) % self.block_phases
        if dist == (self.block_phases // 2):
            best_p = self._sync_best_phase
            best_o = self._sync_best_offset
            noise_est = math.sqrt(max(1e-12, float(self._sync_noise[best_p, best_o])))
            snr = float(self._sync_best_signal) / noise_est
            self.last_snr = snr
            if self._sync_best_signal >= 2.0 and snr >= self.sync_threshold:
                raw_block = self._last_chars[best_p, best_o]
                chars: list[str] = []
                for code in raw_block:
                    c = int(code) & 0x7F
                    if c == 0:
                        continue
                    if c == 13:
                        chars.append("\n")
                    elif c == 10 or c == 9 or 32 <= c <= 126:
                        chars.append(chr(c))
                emitted = "".join(chars)
                if emitted:
                    first_bin = int(self.first_bins[best_o])
                    span_bins = (self.tones - 1) * self.carrier_separ
                    self.last_center_hz = int(round((first_bin + 0.5 * span_bins) * self.df_hz))
                    self.locked = True
                    self._last_lock_t = time.monotonic()

        self._block_phase = (bp + 1) % self.block_phases
        return emitted


class OliviaStreamDecoder:
    """
    Decodificador Olivia unificado con soporte para cualquier variante específica (M/BW)
    o detección automática entre variantes estándar.
    """

    def __init__(self, sample_rate: int = 12_000) -> None:
        self.sample_rate = sample_rate
        self.reversed: bool = False
        self._fixed_variant: Optional[tuple[int, int]] = None
        self._decoders: dict[tuple[int, int], OliviaVariantDecoder] = {}
        self._locked_variant: Optional[tuple[int, int]] = None
        self._locked_at: float = 0.0
        self._build_decoders()

    def _build_decoders(self) -> None:
        self._decoders.clear()
        if self._fixed_variant is not None:
            tones, bw = self._fixed_variant
            self._decoders[(tones, bw)] = OliviaVariantDecoder(
                tones=tones,
                bandwidth=bw,
                sync_threshold=4.5,
                reverse=self.reversed,
            )
        else:
            for tones, bw in OLIVIA_AUTO_VARIANTS:
                self._decoders[(tones, bw)] = OliviaVariantDecoder(
                    tones=tones,
                    bandwidth=bw,
                    sync_threshold=5.0,
                    reverse=self.reversed,
                )

    def set_variant(self, tones: Optional[int], bandwidth: Optional[int]) -> None:
        target = (int(tones), int(bandwidth)) if (tones and bandwidth) else None
        if target != self._fixed_variant:
            self._fixed_variant = target
            self._locked_variant = None
            self._build_decoders()

    def set_reversed(self, rev: bool) -> None:
        self.reversed = bool(rev)
        for dec in self._decoders.values():
            dec.set_reversed(self.reversed)

    def reset(self) -> None:
        self._locked_variant = None
        self._locked_at = 0.0
        for dec in self._decoders.values():
            dec.reset()

    def process(self, audio_12k: np.ndarray) -> tuple[str, str, float, int]:
        """
        Procesa un bloque de audio a 12,000 Hz y retorna
        `(etiqueta_modo, texto_decodificado, snr, freq_centro_hz)`.
        """
        if len(audio_12k) == 0:
            return "Olivia", "", 0.0, 0

        if self.sample_rate == SAMPLE_RATE_8K:
            audio_8k = audio_12k.astype(np.float32, copy=False)
        elif self.sample_rate == 12_000 and len(audio_12k) >= 3:
            audio_8k = signal.resample_poly(audio_12k, 2, 3).astype(np.float32)
        else:
            g = math.gcd(SAMPLE_RATE_8K, self.sample_rate)
            audio_8k = signal.resample_poly(
                audio_12k,
                SAMPLE_RATE_8K // g,
                self.sample_rate // g,
            ).astype(np.float32)

        now = time.monotonic()
        if self._fixed_variant is not None:
            dec = self._decoders[self._fixed_variant]
            txt = dec.process_8k(audio_8k)
            return dec.label, txt, dec.last_snr, dec.last_center_hz

        if self._locked_variant is not None:
            dec = self._decoders[self._locked_variant]
            txt = dec.process_8k(audio_8k)
            if txt:
                self._locked_at = now
                return dec.label, txt, dec.last_snr, dec.last_center_hz
            if (now - self._locked_at) > 10.0:
                self._locked_variant = None
            else:
                return dec.label, "", dec.last_snr, dec.last_center_hz

        best_label = "Olivia"
        best_txt = ""
        best_snr = 0.0
        best_freq = 0
        best_var: Optional[tuple[int, int]] = None

        for var, dec in self._decoders.items():
            txt = dec.process_8k(audio_8k)
            if txt and dec.last_snr > best_snr:
                best_txt = txt
                best_snr = dec.last_snr
                best_label = dec.label
                best_freq = dec.last_center_hz
                best_var = var

        if best_var is not None:
            self._locked_variant = best_var
            self._locked_at = now
        return best_label, best_txt, best_snr, best_freq
