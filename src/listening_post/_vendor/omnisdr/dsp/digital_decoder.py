from __future__ import annotations

import collections
from dataclasses import dataclass
import threading
import time
from typing import Callable, Optional

import numpy as np
from scipy import signal

from listening_post._vendor.omnisdr.core.i18n import tr
from listening_post._vendor.omnisdr.core.realtime import boost_current_thread
from listening_post._vendor.omnisdr.dsp.amtor_decoder import AmtorStreamDecoder, parse_amtor_mode_key
from listening_post._vendor.omnisdr.dsp.ftx_decoder import FtxDecodeResult, FtxDecoder
from listening_post._vendor.omnisdr.dsp.olivia_decoder import OliviaStreamDecoder, parse_olivia_mode_key
from listening_post._vendor.omnisdr.dsp.pactor_decoder import PactorStreamDecoder, parse_pactor_mode_key

# Tabla completa ITU Morse Internacional
_MORSE_TABLE: dict[str, str] = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E",
    "..-.": "F", "--.": "G", "....": "H", "..": "I", ".---": "J",
    "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O",
    ".--.": "P", "--.-": "Q", ".-.": "R", "...": "S", "-": "T",
    "..-": "U", "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y",
    "--..": "Z",
    "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
    ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9",
    ".-.-.-": ".", "--..--": ",", "..--..": "?", ".----.": "'", "-.-.--": "!",
    "-..-.": "/", "-.--.": "(", "-.--.-": ")", ".-...": "&", "---...": ":",
    "-.-.-.": ";", "-...-": "=", ".-.-.": "+", "-....-": "-", "..--.-": "_",
    ".-..-.": '"', "...-..-": "$", ".--.-.": "@",
    "...-.-": " <SK> ", "-.--.": " <KN> ", "-...-.-": " <BK> ",
}

# Tabla ITA2 (Baudot US TTY) para RTTY 5 bits
_ITA2_LETTERS = (
    "\0", "E", "\n", "A", " ", "S", "I", "U",
    "\r", "D", "R", "J", "N", "F", "C", "K",
    "T", "Z", "L", "W", "H", "Y", "P", "Q",
    "O", "B", "G", "", "M", "X", "V", "",
)
_ITA2_FIGURES = (
    "\0", "3", "\n", "-", " ", "\a", "8", "7",
    "\r", "$", "4", "'", ",", "!", ":", "(",
    "5", '"', ")", "2", "#", "6", "0", "1",
    "9", "?", "&", "", ".", "/", "=", "",
)

# Tabla Varicode oficial para PSK31 (código binario sin "00" -> carácter ASCII)
_PSK31_VARICODE: dict[str, str] = {'11101': '\n', '11111': '\n', '1': ' ', '111111111': '!', '101011111': '"', '111110101': '#', '111011011': '$', '1011010101': '%', '1010111011': '&', '101111111': "'", '11111011': '(', '11110111': ')', '101101111': '*', '111011111': '+', '1110101': ',', '110101': '-', '1010111': '.', '110101111': '/', '10110111': '0', '10111101': '1', '11101101': '2', '11111111': '3', '101110111': '4', '101011011': '5', '101101011': '6', '110101101': '7', '110101011': '8', '110110111': '9', '11110101': ':', '110111101': ';', '111101101': '<', '1010101': '=', '111010111': '>', '1010101111': '?', '1010111101': '@', '1111101': 'A', '11101011': 'B', '10101101': 'C', '10110101': 'D', '1110111': 'E', '11011011': 'F', '11111101': 'G', '101010101': 'H', '1111111': 'I', '111111101': 'J', '101111101': 'K', '11010111': 'L', '10111011': 'M', '11011101': 'N', '10101011': 'O', '11010101': 'P', '111011101': 'Q', '10101111': 'R', '1101111': 'S', '1101101': 'T', '101010111': 'U', '110110101': 'V', '101011101': 'W', '101110101': 'X', '101111011': 'Y', '1010101101': 'Z', '111110111': '[', '111101111': '\\', '111111011': ']', '1010111111': '^', '101101101': '_', '1011011111': '`', '1011': 'a', '1011111': 'b', '101111': 'c', '101101': 'd', '11': 'e', '111101': 'f', '1011011': 'g', '101011': 'h', '1101': 'i', '111101011': 'j', '10111111': 'k', '11011': 'l', '111011': 'm', '1111': 'n', '111': 'o', '111111': 'p', '110111111': 'q', '10101': 'r', '10111': 's', '101': 't', '110111': 'u', '1111011': 'v', '1101011': 'w', '11011111': 'x', '1011101': 'y', '111010101': 'z', '1010110111': '{', '110111011': '|', '1010110101': '}', '1011010111': '~'}


@dataclass(slots=True)
class ModeDetection:
    """Resultado en tiempo real del identificador automático de modos digitales."""
    mode: str
    confidence: int  # 0..100
    freq_hz: int = 0
    bandwidth_hz: int = 0
    details: str = ""


class DigitalModeClassifier:
    """
    Identificador espectral-temporal de modos digitales sobre audio demodulado a 12,000 Hz.
    Combina firma espectral (tonos, ancho de banda, correlación FSK) con contexto de dial RF.
    """

    # Frecuencias digitales habituales en kHz (USB/CW/FM) para desambiguación fina
    _FT8_KHZ = (1840, 3573, 5357, 7074, 10136, 14074, 18100, 21074, 24915, 28074, 50313, 144174, 432174)
    _FT4_KHZ = (3575, 7047, 10140, 14080, 18104, 21140, 24919, 28180, 50318)
    _JS8_KHZ = (1842, 3578, 7078, 10130, 14078, 18104, 21078, 24922, 28078)
    _WSPR_KHZ = (136, 474, 1836, 3568, 5287, 7038, 10138, 14095, 18104, 21094, 24924, 28124)
    _SSTV_KHZ = (3730, 7165, 7171, 14230, 21340, 28680, 145800)
    _APRS_KHZ = (10147, 14103, 144390, 144800)
    _OLIVIA_KHZ = (1838, 3581, 3583, 7041, 7071, 7072, 10141, 14071, 14072, 14106, 18102, 21072, 24921, 28121)
    _AMTOR_KHZ = (490, 518, 3588, 3637, 7045, 7087, 10143, 14075, 14097, 18107, 21087, 28087)
    _PACTOR_KHZ = (3590, 3615, 7049, 7052, 10145, 14098, 14109, 18108, 21098, 28098)

    def __init__(self, sample_rate: int = 12_000) -> None:
        self.sample_rate = sample_rate
        self._last_ftx_hint: tuple[str, float] = ("", 0.0)

    def notify_verified_decode(self, mode: str) -> None:
        self._last_ftx_hint = (mode, time.monotonic())

    def classify(self, audio_12k: np.ndarray, rf_freq_hz: int = 0) -> ModeDetection:
        if len(audio_12k) < 12_000:
            return ModeDetection(tr("digital.cls.analyzing"), 0, details=tr("digital.cls.waiting_audio"))

        x = audio_12k[-36_000:].astype(np.float32, copy=False)
        x = x - float(np.mean(x))
        rms = float(np.sqrt(np.mean(x * x)))
        if rms < 1e-5:
            return ModeDetection(tr("digital.cls.no_signal"), 0, details=tr("digital.cls.silent_audio"))

        # Espectro promediado Welch de alta resolución (~2.93 Hz/bin)
        freqs, psd = signal.welch(
            x,
            fs=self.sample_rate,
            window="hann",
            nperseg=4096,
            noverlap=2048,
            scaling="spectrum",
        )
        mask = (freqs >= 220.0) & (freqs <= 3200.0)
        f_sub = freqs[mask]
        p_sub = psd[mask] + 1e-18
        p_db = 10.0 * np.log10(p_sub)
        noise_db = float(np.median(p_db))
        snr_db = p_db - noise_db
        max_snr = float(np.max(snr_db))
        peak_idx = int(np.argmax(snr_db))
        peak_freq = int(round(float(f_sub[peak_idx])))
        df = float(f_sub[1] - f_sub[0])

        rf_khz = rf_freq_hz // 1000 if rf_freq_hz > 0 else 0
        recent_mode, recent_t = self._last_ftx_hint
        if recent_mode and (time.monotonic() - recent_t) < 22.0:
            if recent_mode.startswith("Olivia"):
                detail_msg = tr("digital.cls.fec_walsh")
            elif recent_mode.startswith("AMTOR"):
                detail_msg = tr("digital.cls.ccir476")
            elif recent_mode.startswith("PACTOR"):
                detail_msg = tr("digital.cls.pactor_crc")
            else:
                detail_msg = tr("digital.cls.crc_ok")
            return ModeDetection(recent_mode, 98, freq_hz=peak_freq, bandwidth_hz=200, details=detail_msg)

        if max_snr < 5.5:
            if any(abs(rf_khz - k) <= 2 for k in self._FT8_KHZ):
                return ModeDetection(tr("digital.cls.band_suffix", mode="FT8"), 40, details=tr("digital.cls.subband_cycle", mode="FT8"))
            if any(abs(rf_khz - k) <= 2 for k in self._JS8_KHZ):
                return ModeDetection(tr("digital.cls.band_suffix", mode="JS8Call"), 40, details=tr("digital.cls.subband_cycle", mode="JS8Call"))
            if any(abs(rf_khz - k) <= 2 for k in self._FT4_KHZ):
                return ModeDetection(tr("digital.cls.band_suffix", mode="FT4"), 40, details=tr("digital.cls.subband_cycle", mode="FT4"))
            if any(abs(rf_khz - k) <= 2 for k in self._OLIVIA_KHZ):
                return ModeDetection(tr("digital.cls.band_suffix", mode="Olivia"), 40, details=tr("digital.cls.subband_signal", mode="Olivia"))
            if any(abs(rf_khz - k) <= 2 for k in self._AMTOR_KHZ):
                return ModeDetection(tr("digital.cls.band_suffix", mode="AMTOR"), 40, details=tr("digital.cls.subband_signal", mode="AMTOR/NAVTEX"))
            if any(abs(rf_khz - k) <= 2 for k in self._PACTOR_KHZ):
                return ModeDetection(tr("digital.cls.band_suffix", mode="PACTOR"), 40, details=tr("digital.cls.subband_signal", mode="PACTOR"))
            return ModeDetection(tr("digital.cls.noise_voice"), 15, details=tr("digital.cls.no_carrier"))

        on_ftx_band = (
            any(abs(rf_khz - k) <= 3 for k in self._FT8_KHZ)
            or any(abs(rf_khz - k) <= 2 for k in self._FT4_KHZ)
            or any(abs(rf_khz - k) <= 2 for k in self._JS8_KHZ)
        )

        # 1. Comprobar pares FSK de banda estrecha/media (RTTY 45.45 Bd, AMTOR 100 Bd, PACTOR-I 100/200 Bd)
        best_rtty = self._detect_rtty_signature(x, f_sub, snr_db)
        if best_rtty is not None:
            shift_hz, f_mid, conf, est_baud = best_rtty
            if not on_ftx_band or conf >= 84:
                on_amtor = any(abs(rf_khz - k) <= 2 for k in self._AMTOR_KHZ)
                on_pactor = any(abs(rf_khz - k) <= 2 for k in self._PACTOR_KHZ)
                if est_baud >= 145:
                    return ModeDetection(
                        "PACTOR",
                        conf,
                        freq_hz=f_mid,
                        bandwidth_hz=shift_hz + 120,
                        details=tr("digital.cls.fsk_shift_baud", shift=shift_hz, baud=200),
                    )
                if on_amtor and not on_pactor:
                    return ModeDetection(
                        "AMTOR",
                        conf,
                        freq_hz=f_mid,
                        bandwidth_hz=170 + 80,
                        details=tr("digital.cls.fsk_shift_100_4b3y", shift=170),
                    )
                if shift_hz == 200 or on_pactor:
                    return ModeDetection(
                        "PACTOR",
                        conf,
                        freq_hz=f_mid,
                        bandwidth_hz=shift_hz + 100,
                        details=tr("digital.cls.fsk_shift_baud", shift=shift_hz, baud=100),
                    )
                if est_baud >= 78:
                    return ModeDetection(
                        "AMTOR",
                        conf,
                        freq_hz=f_mid,
                        bandwidth_hz=shift_hz + 80,
                        details=tr("digital.cls.fsk_shift_100_4b3y", shift=shift_hz),
                    )
                return ModeDetection(
                    "RTTY",
                    conf,
                    freq_hz=f_mid,
                    bandwidth_hz=shift_hz + 60,
                    details=tr("digital.cls.fsk_shift_baud", shift=shift_hz, baud=45),
                )

        # 2. Comprobar Bell 202 APRS / Packet 1200 Bd / SSTV (requiere banda ancha real 1000+ Hz, no FSK de 170/200 Hz)
        e_1200 = float(np.max(snr_db[(f_sub >= 1120) & (f_sub <= 1280)]))
        e_2200 = float(np.max(snr_db[(f_sub >= 2120) & (f_sub <= 2280)]))
        occ_wide = float(np.mean(snr_db[(f_sub >= 1050) & (f_sub <= 2350)] > 6.0))
        min_occ = 0.45 if on_ftx_band else 0.32
        if e_1200 > 10.0 and e_2200 > 10.0 and (occ_wide >= min_occ or rf_khz in self._APRS_KHZ or any(abs(rf_khz - k) <= 8 for k in self._SSTV_KHZ)):
            e_1900 = float(np.max(snr_db[(f_sub >= 1820) & (f_sub <= 1980)]))
            if any(abs(rf_khz - k) <= 8 for k in self._SSTV_KHZ) or (e_1900 > e_2200 and rf_khz not in self._APRS_KHZ):
                return ModeDetection("SSTV / FAX", 78, freq_hz=1900, bandwidth_hz=1100, details=tr("digital.cls.sstv_tones"))
            return ModeDetection("APRS / Packet", 84, freq_hz=1700, bandwidth_hz=1000, details="AFSK Bell 202 (1200 Bd)")

        # 3. Analizar anchura (-9 dB desde el pico) y multiplicidad de señales estrechas
        clusters = self._count_spectral_clusters(f_sub, snr_db, thresh_db=6.5)
        main_cluster_bw = clusters[0][1] if clusters else 30.0
        cw_score, psk_score = self._discriminate_cw_vs_psk(x, peak_freq)

        # Un único pico estrecho con envolvente ON-OFF clara es Morse CW
        if len(clusters) == 1 and cw_score >= 0.40 and cw_score >= psk_score and main_cluster_bw <= 65.0:
            return ModeDetection("CW", min(95, int(62 + cw_score * 32)), freq_hz=peak_freq, bandwidth_hz=int(max(20, main_cluster_bw)), details=tr("digital.cls.cw_ook"))

        # Si hay múltiples subportadoras o clusters estrechos compatibles con MFSK / banda FTx
        on_ft8 = any(abs(rf_khz - k) <= 3 for k in self._FT8_KHZ)
        on_ft4 = any(abs(rf_khz - k) <= 2 for k in self._FT4_KHZ)
        on_js8 = any(abs(rf_khz - k) <= 2 for k in self._JS8_KHZ)
        on_olivia = any(abs(rf_khz - k) <= 2 for k in self._OLIVIA_KHZ)
        on_pactor = any(abs(rf_khz - k) <= 2 for k in self._PACTOR_KHZ)
        on_amtor = any(abs(rf_khz - k) <= 2 for k in self._AMTOR_KHZ)
        cluster_span = (
            max(c[0] for c in clusters) - min(c[0] for c in clusters)
            if len(clusters) >= 2
            else 0.0
        )
        if on_pactor and not on_ftx_band and (len(clusters) >= 2 or main_cluster_bw >= 120.0):
            bw_pac = int(max([bw for _, bw, _ in clusters] + [cluster_span, 400.0]))
            c_mid = int(round(0.5 * (min(c[0] for c in clusters) + max(c[0] for c in clusters)))) if clusters else peak_freq
            sub_lbl = "PACTOR-III/IV" if bw_pac >= 950 else "PACTOR-II"
            return ModeDetection("PACTOR", 84, freq_hz=c_mid, bandwidth_hz=bw_pac, details=f"{sub_lbl} Multi-Carrier · {bw_pac} Hz")
        if on_amtor and not on_ftx_band and (len(clusters) >= 2 or main_cluster_bw >= 100.0):
            c_mid = int(round(0.5 * (min(c[0] for c in clusters) + max(c[0] for c in clusters)))) if clusters else peak_freq
            return ModeDetection("AMTOR", 82, freq_hz=c_mid, bandwidth_hz=250, details="FSK 100 Bd (CCIR 476 4B/3Y)")
        wide_olivia_cluster = any(110.0 <= bw <= 2150.0 for _, bw, _ in clusters)
        mfsk_comb_olivia = (
            not on_ftx_band
            and len(clusters) >= 4
            and 115.0 <= cluster_span <= 2150.0
            and all(bw <= 80.0 for _, bw, _ in clusters)
        )
        if wide_olivia_cluster or mfsk_comb_olivia or (on_olivia and not on_ftx_band and len(clusters) >= 2):
            bw_ol = int(max([bw for _, bw, _ in clusters] + [cluster_span]))
            c_mid = int(round(0.5 * (min(c[0] for c in clusters) + max(c[0] for c in clusters)))) if clusters else peak_freq
            conf_ol = 82 if on_olivia else 74
            return ModeDetection("Olivia", conf_ol, freq_hz=c_mid, bandwidth_hz=bw_ol, details=f"MFSK Walsh · {bw_ol} Hz")

        if (
            len(clusters) >= 2
            or (38.0 <= main_cluster_bw <= 125.0)
            or ((on_ft8 or on_ft4 or on_js8) and cw_score < 0.55 and main_cluster_bw >= 22.0)
        ):
            if on_ft4:
                return ModeDetection("FT4", 86, freq_hz=peak_freq, bandwidth_hz=90, details="4-GFSK 7.5s")
            if on_js8:
                return ModeDetection("JS8Call", 86, freq_hz=peak_freq, bandwidth_hz=50, details="8-GFSK JS8")
            if main_cluster_bw <= 16.0 and any(abs(rf_khz - k) <= 2 for k in self._WSPR_KHZ):
                return ModeDetection("WSPR", 80, freq_hz=peak_freq, bandwidth_hz=6, details="4-FSK ~1.46 Bd")
            if on_ft8:
                return ModeDetection("FT8", 88, freq_hz=peak_freq, bandwidth_hz=50, details="8-GFSK 15s (6.25 Hz)")
            if len(clusters) >= 2 and all(32.0 <= bw <= 115.0 for _, bw, _ in clusters[:3]):
                return ModeDetection("FT8 / JS8", 76, freq_hz=peak_freq, bandwidth_hz=int(main_cluster_bw), details=tr("digital.cls.mfsk_signals", n=len(clusters)))

        # 4. Señal única estrecha (< 80 Hz): distinguir CW vs PSK31
        if cw_score >= psk_score:
            return ModeDetection("CW", min(95, int(62 + cw_score * 32)), freq_hz=peak_freq, bandwidth_hz=int(max(25, main_cluster_bw)), details=tr("digital.cls.cw_ook"))
        return ModeDetection("PSK31", min(94, int(60 + psk_score * 32)), freq_hz=peak_freq, bandwidth_hz=int(max(31, main_cluster_bw)), details="BPSK 31.25 Bd")

    def _detect_rtty_signature(self, x: np.ndarray, f_sub: np.ndarray, snr_db: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        best: Optional[tuple[int, int, int, int]] = None
        best_score: float = -1e9
        for shift_hz in (170, 200, 425, 850):
            # Buscar picos locales de SNR separados por shift_hz ± 14 Hz
            candidates = np.where(snr_db > 6.0)[0]
            if len(candidates) < 2:
                continue
            # Muestrear máximos alrededor de cada pico posible
            top_i = candidates[np.argmax(snr_db[candidates])]
            f1 = float(f_sub[top_i])
            for sign in (-1.0, 1.0):
                f2_exp = f1 + sign * shift_hz
                if f2_exp < 250.0 or f2_exp > 3150.0:
                    continue
                mask_near = (f_sub >= f2_exp - 14.0) & (f_sub <= f2_exp + 14.0)
                near = snr_db[mask_near]
                if len(near) == 0 or float(np.max(near)) < 5.5:
                    continue
                # Comprobar anti-correlación entre los dos tonos (exclusivo FSK!)
                f2 = float(f_sub[mask_near][np.argmax(near)])
                corr, est_baud = self._tone_pair_anticorr(x, f1, f2)
                if corr < -0.15:
                    conf = min(96, int(70 + (-corr) * 30))
                    f_mid = int(round(0.5 * (f1 + f2)))
                    measured_shift = abs(f2 - f1)
                    shift_err = abs(measured_shift - shift_hz)
                    cand_score = float(conf) + 0.4 * float(np.max(near)) - 0.5 * shift_err
                    if cand_score > best_score:
                        best_score = cand_score
                        best = (shift_hz, f_mid, conf, est_baud)
        return best

    def _tone_pair_anticorr(self, x: np.ndarray, f1: float, f2: float) -> tuple[float, int]:
        t = np.arange(len(x), dtype=np.float64) / self.sample_rate
        # Diezmar bloques de 5 ms (60 muestras @ 12 kHz) para capturar transiciones de 45.45, 100 y 200 Bd
        blk = 60
        n_blk = len(x) // blk
        if n_blk < 20:
            return 0.0, 45
        xb = x[: n_blk * blk].reshape(n_blk, blk)
        tb = t[: n_blk * blk].reshape(n_blk, blk)
        e1_raw = np.abs(np.mean(xb * np.exp(-2j * np.pi * f1 * tb), axis=1))
        e2_raw = np.abs(np.mean(xb * np.exp(-2j * np.pi * f2 * tb), axis=1))
        disc = e1_raw - e2_raw
        # Estimar velocidad de modulación a partir de la tasa de cruces por cero de la envolvente diferencial
        signs = disc >= 0.0
        transitions = int(np.sum(signs[1:] != signs[:-1]))
        dur_s = (n_blk * blk) / float(self.sample_rate)
        # En datos aleatorios la tasa media de transiciones es ~0.5 * baud
        est_baud = int(round((transitions / max(0.1, dur_s)) * 1.85))
        e1 = e1_raw - np.mean(e1_raw)
        e2 = e2_raw - np.mean(e2_raw)
        den = float(np.sqrt(np.sum(e1 * e1) * np.sum(e2 * e2)))
        if den <= 1e-12:
            return 0.0, est_baud
        return float(np.sum(e1 * e2) / den), est_baud

    @staticmethod
    def _count_spectral_clusters(f_sub: np.ndarray, snr_db: np.ndarray, thresh_db: float = 6.5) -> list[tuple[float, float, float]]:
        above = snr_db > thresh_db
        clusters: list[tuple[float, float, float]] = []
        in_seg = False
        s_idx = 0
        df = float(f_sub[1] - f_sub[0])

        def _append_cluster(lo: int, hi: int) -> None:
            seg = snr_db[lo:hi]
            pk = float(np.max(seg))
            f_c = float(f_sub[lo + int(np.argmax(seg))])
            # Ancho real a -9 dB respecto al pico del cluster (inmune a lóbulos de señales S9+30)
            core = seg >= max(thresh_db, pk - 9.0)
            idx_core = np.where(core)[0]
            bw = (int(idx_core[-1]) - int(idx_core[0]) + 1) * df if len(idx_core) > 0 else df
            clusters.append((f_c, max(df, bw), pk))

        for i, flag in enumerate(above):
            if flag and not in_seg:
                in_seg = True
                s_idx = i
            elif not flag and in_seg:
                in_seg = False
                _append_cluster(s_idx, i)
        if in_seg:
            _append_cluster(s_idx, len(above))
        clusters.sort(key=lambda c: c[2], reverse=True)
        return clusters

    def _discriminate_cw_vs_psk(self, x: np.ndarray, f_hz: float) -> tuple[float, float]:
        t = np.arange(len(x), dtype=np.float64) / self.sample_rate
        bb = x * np.exp(-2j * np.pi * f_hz * t)
        b, a = signal.butter(3, 55.0 / (0.5 * self.sample_rate), btype="low")
        filt = signal.lfilter(b, a, bb)
        env = np.abs(filt)
        pk = float(np.percentile(env, 95))
        if pk <= 1e-9:
            return 0.5, 0.0
        norm_env = env / pk
        # En CW hay pausas largas reales debajo de 0.15; en PSK31 continua rara vez baja salvo cruces 0
        off_frac = float(np.mean(norm_env < 0.18))
        hi_frac = float(np.mean(norm_env > 0.55))
        cw_score = 0.0
        if 0.18 <= off_frac <= 0.85 and hi_frac >= 0.08:
            cw_score = min(1.0, off_frac * 1.4)
        # En PSK31 hay inversiones de fase de 180 grados separadas 32 ms (~384 muestras @ 12 kHz)
        lag = int(round(self.sample_rate / 31.25))
        psk_score = 0.0
        if len(filt) > lag + 100:
            prod = np.real(filt[lag:] * np.conj(filt[:-lag]))
            # En PSK31 las inversiones cambian signo en un % apreciable manteniendo |env| > 0.35
            neg_ratio = float(np.mean(prod < -0.15 * (pk * pk)))
            if off_frac < 0.22:
                psk_score = min(1.0, 0.4 + neg_ratio * 1.8)
            else:
                psk_score = min(0.6, neg_ratio)
        return cw_score, psk_score


class CwStreamDecoder:
    """Decodificador continuo de CW (Morse ITU) con auto-tracking de tono y WPM adaptativo."""

    def __init__(self, sample_rate: int = 12_000, target_pitch_hz: int = 700) -> None:
        self.sample_rate = sample_rate
        self.target_pitch_hz = float(target_pitch_hz)
        self._tracked_hz: float = float(target_pitch_hz)
        self._phase: float = 0.0
        self._sos = signal.butter(4, 90.0 / (0.5 * sample_rate), btype="low", output="sos")
        self._zi = signal.sosfilt_zi(self._sos) * 0j
        self._env_inited: bool = False
        self._warmup_blocks: int = 10  # ~40 ms para estabilizar transitorio del filtro LPF IIR
        self._env_peak: float = 0.02
        self._env_floor: float = 0.005
        self._env_rem: np.ndarray = np.empty(0, dtype=np.float64)
        self._key_down: bool = False
        self._state_dur: float = 0.0
        self._dit_sec: float = 0.065  # ~18 WPM inicial
        self._pulses: collections.deque[float] = collections.deque(maxlen=40)
        self._morse_buf: list[str] = []
        self._word_gap_emitted: bool = True
        self.current_wpm: int = 18

    def reset(self) -> None:
        self._morse_buf.clear()
        self._pulses.clear()
        self._key_down = False
        self._state_dur = 0.0
        self._word_gap_emitted = True
        self._env_inited = False
        self._warmup_blocks = 10
        self._env_peak = 0.02
        self._env_floor = 0.005
        self._env_rem = np.empty(0, dtype=np.float64)
        self._dit_sec = 0.065
        self.current_wpm = 18

    def update_tone_from_spectrum(self, audio_12k: np.ndarray, force_hz: Optional[float] = None) -> None:
        if force_hz is not None and 250.0 <= force_hz <= 2500.0:
            self._tracked_hz = 0.6 * self._tracked_hz + 0.4 * float(force_hz)
            return
        if len(audio_12k) < 4096:
            return
        freqs, psd = signal.welch(audio_12k[-16_384:], fs=self.sample_rate, nperseg=2048)
        m = (freqs >= 300.0) & (freqs <= 2200.0)
        if np.any(m):
            f_sub = freqs[m]
            p_sub = psd[m]
            pk = float(f_sub[int(np.argmax(p_sub))])
            if abs(pk - self._tracked_hz) > 35.0:
                self._tracked_hz = pk

    def process(self, audio_12k: np.ndarray) -> str:
        if len(audio_12k) == 0:
            return ""
        n = np.arange(len(audio_12k), dtype=np.float64)
        step = -2.0 * np.pi * (self._tracked_hz / self.sample_rate)
        phases = self._phase + step * n
        self._phase = float(np.mod(phases[-1] + step, 2.0 * np.pi))
        bb = audio_12k.astype(np.float64) * np.exp(1j * phases)
        filt, self._zi = signal.sosfilt(self._sos, bb, zi=self._zi)
        env = np.abs(filt)
        if len(self._env_rem) > 0:
            env = np.concatenate([self._env_rem, env])

        # Diezmar a pasos exactos de 4 ms (48 muestras @ 12 kHz) preservando sobrante entre chunks
        blk = 48
        dt_blk = blk / self.sample_rate
        n_blk = len(env) // blk
        rem = len(env) % blk
        self._env_rem = env[n_blk * blk :] if rem else np.empty(0, dtype=np.float64)
        if n_blk == 0:
            return ""
        blk_env = np.mean(env[: n_blk * blk].reshape(n_blk, blk), axis=1)

        out: list[str] = []
        for val_f in blk_env:
            val = float(val_f)
            if self._warmup_blocks > 0:
                self._warmup_blocks -= 1
                if self._warmup_blocks == 0:
                    self._env_floor = max(1e-4, val)
                    self._env_peak = val * 1.1
                    self._env_inited = True
                continue
            if not self._env_inited:
                self._env_floor = max(1e-4, val)
                self._env_peak = val * 1.1
                self._env_inited = True

            if val > self._env_peak:
                self._env_peak = 0.45 * self._env_peak + 0.55 * val
            else:
                self._env_peak = 0.9985 * self._env_peak + 0.0015 * val
            # Rastreo simétrico del ruido medio fuera de pulsación (evita enganche en mínimos Rayleigh)
            if not self._key_down and val < self._env_peak * 0.65:
                self._env_floor = 0.90 * self._env_floor + 0.10 * val
            elif val < self._env_floor:
                self._env_floor = 0.92 * self._env_floor + 0.08 * val

            span = max(1e-5, self._env_peak - self._env_floor)
            snr_ok = span > 0.004 and (self._env_peak / max(1e-6, self._env_floor)) > 3.2
            th_hi = self._env_floor + 0.45 * span
            th_lo = self._env_floor + 0.28 * span

            new_down = self._key_down
            if not self._key_down and snr_ok and val >= th_hi:
                new_down = True
            elif self._key_down and (not snr_ok or val <= th_lo):
                new_down = False

            if new_down != self._key_down:
                dur = self._state_dur
                self._state_dur = dt_blk
                if self._key_down:
                    # Fin de pulso ON (dit o dah)
                    if 0.018 <= dur <= 0.45:
                        self._pulses.append(dur)
                        if len(self._pulses) >= 5:
                            arr = sorted(self._pulses)
                            dit_est = arr[max(0, len(arr) // 4)]
                            self._dit_sec = max(0.028, min(0.16, 0.72 * self._dit_sec + 0.28 * dit_est))
                            self.current_wpm = int(round(1.2 / self._dit_sec))
                        self._morse_buf.append("-" if dur >= 1.9 * self._dit_sec else ".")
                        self._word_gap_emitted = False
                self._key_down = new_down
            else:
                self._state_dur += dt_blk
                if not self._key_down:
                    if self._morse_buf and self._state_dur >= 2.2 * self._dit_sec:
                        code = "".join(self._morse_buf)
                        self._morse_buf.clear()
                        out.append(_MORSE_TABLE.get(code, "*"))
                    elif not self._morse_buf and not self._word_gap_emitted and self._state_dur >= 5.2 * self._dit_sec:
                        out.append(" ")
                        self._word_gap_emitted = True
        return "".join(out)


class RttyStreamDecoder:
    """Decodificador continuo RTTY (Baudot ITA2, 45.45/50/75 Bd, Shift auto 170/425/850 Hz)."""

    def __init__(self, sample_rate: int = 12_000, baud: float = 45.45) -> None:
        self.sample_rate = sample_rate
        self.baud = baud
        self.mark_hz: float = 2125.0
        self.space_hz: float = 2295.0
        self.reversed: bool = False
        self._phase_m: float = 0.0
        self._phase_s: float = 0.0
        self._sos = signal.butter(3, 55.0 / (0.5 * sample_rate), btype="low", output="sos")
        self._zi_m = signal.sosfilt_zi(self._sos) * 0j
        self._zi_s = signal.sosfilt_zi(self._sos) * 0j

        self._bit_len: float = sample_rate / baud
        self._state: str = "IDLE"
        self._sample_pos: float = 0.0
        self._next_sample_at: float = 0.0
        self._bits: list[int] = []
        self._figs: bool = False
        self._prev_mark_high: bool = True

    def configure_pair(self, f_low: float, f_high: float, reversed_polarity: Optional[bool] = None) -> None:
        if reversed_polarity is not None:
            self.reversed = reversed_polarity
        if self.reversed:
            self.mark_hz, self.space_hz = float(f_low), float(f_high)
        else:
            self.mark_hz, self.space_hz = float(f_high), float(f_low)

    def reset(self) -> None:
        self._state = "IDLE"
        self._bits.clear()
        self._figs = False

    def process(self, audio_12k: np.ndarray) -> str:
        if len(audio_12k) == 0:
            return ""
        n = np.arange(len(audio_12k), dtype=np.float64)
        wm = -2.0 * np.pi * (self.mark_hz / self.sample_rate)
        ws = -2.0 * np.pi * (self.space_hz / self.sample_rate)
        pm = self._phase_m + wm * n
        ps = self._phase_s + ws * n
        self._phase_m = float(np.mod(pm[-1] + wm, 2.0 * np.pi))
        self._phase_s = float(np.mod(ps[-1] + ws, 2.0 * np.pi))

        x64 = audio_12k.astype(np.float64)
        fm, self._zi_m = signal.sosfilt(self._sos, x64 * np.exp(1j * pm), zi=self._zi_m)
        fs, self._zi_s = signal.sosfilt(self._sos, x64 * np.exp(1j * ps), zi=self._zi_s)
        disc = np.abs(fm) - np.abs(fs)

        out: list[str] = []
        bl = self._bit_len
        for d in disc:
            is_mark = bool(d >= 0.0)
            if self._state == "IDLE":
                # Detectar flanco bajada Mark -> Space (inicio bit de arranque)
                if self._prev_mark_high and not is_mark:
                    self._state = "START"
                    self._sample_pos = 0.0
                    self._bits.clear()
                self._prev_mark_high = is_mark
                continue

            self._sample_pos += 1.0
            if self._state == "START":
                if self._sample_pos >= 0.5 * bl:
                    if not is_mark:
                        self._state = "DATA"
                        self._next_sample_at = self._sample_pos + bl
                    else:
                        self._state = "IDLE"
            elif self._state == "DATA":
                if self._sample_pos >= self._next_sample_at:
                    self._bits.append(1 if is_mark else 0)
                    self._next_sample_at += bl
                    if len(self._bits) >= 5:
                        self._state = "STOP"
            elif self._state == "STOP":
                if self._sample_pos >= self._next_sample_at:
                    if is_mark:
                        code = sum((b << i) for i, b in enumerate(self._bits))
                        if code == 27:
                            self._figs = True
                        elif code == 31:
                            self._figs = False
                        elif code in (0,):
                            pass
                        else:
                            table = _ITA2_FIGURES if self._figs else _ITA2_LETTERS
                            ch = table[code]
                            if ch and ch != "\a":
                                out.append(ch)
                    self._state = "IDLE"
                    self._prev_mark_high = is_mark
        return "".join(out)


class Psk31StreamDecoder:
    """Decodificador continuo PSK31 (DBPSK 31.25 Bd + Varicode)."""

    def __init__(self, sample_rate: int = 12_000, carrier_hz: float = 1000.0) -> None:
        self.sample_rate = sample_rate
        self.carrier_hz = float(carrier_hz)
        self._phase: float = 0.0
        self._sos = signal.butter(3, 38.0 / (0.5 * sample_rate), btype="low", output="sos")
        self._zi = signal.sosfilt_zi(self._sos) * 0j
        self._sym_len: int = int(round(sample_rate / 31.25))  # 384 muestras @ 12 kHz
        self._buf: np.ndarray = np.empty(0, dtype=np.complex128)
        self._prev_sym: complex = 1.0 + 0j
        self._bit_acc: list[str] = []
        self._last_bit: str = "1"

    def set_carrier(self, hz: float) -> None:
        if 250.0 <= hz <= 3000.0 and abs(hz - self.carrier_hz) > 12.0:
            self.carrier_hz = float(hz)

    def reset(self) -> None:
        self._buf = np.empty(0, dtype=np.complex128)
        self._bit_acc.clear()
        self._last_bit = "1"

    def process(self, audio_12k: np.ndarray) -> str:
        if len(audio_12k) == 0:
            return ""
        n = np.arange(len(audio_12k), dtype=np.float64)
        step = -2.0 * np.pi * (self.carrier_hz / self.sample_rate)
        ph = self._phase + step * n
        self._phase = float(np.mod(ph[-1] + step, 2.0 * np.pi))
        bb = audio_12k.astype(np.float64) * np.exp(1j * ph)
        filt, self._zi = signal.sosfilt(self._sos, bb, zi=self._zi)

        self._buf = np.concatenate([self._buf, filt])
        out: list[str] = []
        sl = self._sym_len
        if len(self._buf) < sl * 6:
            return ""

        # Detector continuo de fase óptima de símbolo (máxima amplitud = centro del bit, fuera de cruces por cero)
        if not hasattr(self, "_sync_off"):
            self._sync_off = sl // 2
        check_span = min(len(self._buf) - sl, sl * 8)
        best_off = self._sync_off
        best_eng = -1.0
        for cand in range(max(0, self._sync_off - 48), min(sl, self._sync_off + 49), 8):
            vals = self._buf[cand : cand + check_span : sl]
            eng = float(np.mean(np.abs(vals)))
            if eng > best_eng:
                best_eng = eng
                best_off = cand
        # Si todavía no hay energía bloqueada, escanear todo el periodo una vez
        if best_eng < 1e-4 or abs(best_off - self._sync_off) == 48:
            for cand in range(0, sl, 16):
                vals = self._buf[cand : cand + check_span : sl]
                eng = float(np.mean(np.abs(vals)))
                if eng > best_eng:
                    best_eng = eng
                    best_off = cand

        # Desplazamiento suave (±16 muestras máx tras bloqueo) para no perder ni duplicar bits entre bloques
        delta_off = best_off - self._sync_off
        if delta_off > sl // 2:
            delta_off -= sl
        elif delta_off < -sl // 2:
            delta_off += sl
        step_off = self._sync_off + int(np.clip(delta_off, -16, 16))
        if step_off < 0:
            step_off += sl
        elif step_off >= sl:
            step_off -= sl

        pos = step_off
        last_consumed = 0
        syms = []
        while pos < len(self._buf) - sl // 2:
            syms.append(self._buf[pos])
            last_consumed = pos
            pos += sl
        if not syms:
            return ""
        next_pos = pos - len(self._buf)
        # Mantener la ventana sincronizada para que `next_pos` respecto al nuevo inicio sea `_sync_off`
        keep_from = max(0, last_consumed + sl // 2)
        self._sync_off = max(0, min(sl - 1, (last_consumed + sl) - keep_from))
        self._buf = self._buf[keep_from:]

        for sym in syms:
            if abs(sym) < 1e-6:
                continue
            prod = float(np.real(sym * np.conj(self._prev_sym)))
            self._prev_sym = sym
            bit = "1" if prod >= 0.0 else "0"
            # En Varicode "00" delimita caracteres
            if bit == "0" and self._last_bit == "0":
                if self._bit_acc and self._bit_acc[-1] == "0":
                    self._bit_acc.pop()
                code = "".join(self._bit_acc)
                self._bit_acc.clear()
                if code:
                    ch = _PSK31_VARICODE.get(code)
                    if ch:
                        out.append(ch)
            else:
                self._bit_acc.append(bit)
                if len(self._bit_acc) > 12:
                    self._bit_acc.clear()
            self._last_bit = bit
        return "".join(out)


class Afsk1200Decoder:
    """Decodificador continuo de paquetes AX.25 / APRS Bell 202 (1200 Bd, tonos 1200/2200 Hz) con FCS CRC-16."""

    def __init__(self, sample_rate: int = 12_000) -> None:
        self.sample_rate = sample_rate
        self._spb = sample_rate / 1200.0  # 10.0 @ 12 kHz
        self._bp = signal.butter(4, [900.0 / (0.5 * sample_rate), 2550.0 / (0.5 * sample_rate)], btype="band", output="sos")
        self._zi = signal.sosfilt_zi(self._bp) * 0.0
        self._x_tail = np.empty(0, dtype=np.float32)
        self._disc_buf = np.empty(0, dtype=np.float32)
        # Estados HDLC persistentes para 2 fases de muestreo (permite tramas partidas entre bloques)
        self._hdlc_states: list[dict] = [
            {"prev": 1, "cur_byte": 0, "bit_cnt": 0, "ones": 0, "in_frame": False, "frame": bytearray()}
            for _ in range(2)
        ]

    @staticmethod
    def _crc16_ccitt(frame: bytes) -> bool:
        if len(frame) < 17:
            return False
        fcs = 0xFFFF
        for b in frame[:-2]:
            fcs ^= b
            for _ in range(8):
                fcs = (fcs >> 1) ^ 0x8408 if (fcs & 1) else (fcs >> 1)
        fcs ^= 0xFFFF
        rx_fcs = frame[-2] | (frame[-1] << 8)
        return fcs == rx_fcs

    @staticmethod
    def _parse_ax25(frame: bytes) -> Optional[str]:
        if len(frame) < 18:
            return None
        def dec_addr(chunk: bytes) -> tuple[str, int, bool]:
            call = "".join(chr((b >> 1) & 0x7F) for b in chunk[:6]).strip()
            ssid = (chunk[6] >> 1) & 0x0F
            last = bool(chunk[6] & 1)
            return (f"{call}-{ssid}" if ssid else call), ssid, last

        dst, _, _ = dec_addr(frame[0:7])
        src, _, is_last = dec_addr(frame[7:14])
        idx = 14
        via: list[str] = []
        while not is_last and idx + 7 <= len(frame) - 2:
            v, _, is_last = dec_addr(frame[idx : idx + 7])
            if v:
                via.append(v)
            idx += 7
        if idx + 2 >= len(frame) - 2:
            return None
        info_bytes = frame[idx + 2 : -2]
        info = info_bytes.decode("ascii", errors="replace").strip()
        path = ",".join(via)
        head = f"{src}>{dst}" + (f",{path}" if path else "")
        return f"{head}:{info}" if info else None

    def process(self, audio_12k: np.ndarray) -> list[str]:
        if len(audio_12k) == 0:
            return []
        xf, self._zi = signal.sosfilt(self._bp, audio_12k.astype(np.float64), zi=self._zi)
        win_n = int(round(self._spb))
        prev_tail_len = len(self._x_tail)
        x = np.concatenate([self._x_tail, xf.astype(np.float32)])
        if len(x) <= 2 * win_n:
            self._x_tail = x.copy()
            return []

        t = np.arange(len(x), dtype=np.float64) / self.sample_rate
        c12 = x * np.exp(-2j * np.pi * 1200.0 * t)
        c22 = x * np.exp(-2j * np.pi * 2200.0 * t)
        kernel = np.ones(win_n, dtype=np.float64) / win_n
        e12 = np.abs(np.convolve(c12, kernel, mode="same"))
        e22 = np.abs(np.convolve(c22, kernel, mode="same"))
        disc = (e12 - e22).astype(np.float32)

        start_i = max(0, prev_tail_len - win_n)
        end_i = len(disc) - win_n
        self._x_tail = x[-(2 * win_n) :].copy()
        if end_i > start_i:
            self._disc_buf = np.concatenate([self._disc_buf, disc[start_i:end_i]])

        n_syms = len(self._disc_buf) // win_n
        if n_syms == 0:
            return []
        consumed = n_syms * win_n
        chunk_disc = self._disc_buf[:consumed]
        self._disc_buf = self._disc_buf[consumed:]

        packets: list[str] = []
        seen: set[str] = set()
        for phase_idx, off in enumerate((0, max(1, win_n // 2))):
            st = self._hdlc_states[phase_idx]
            syms = chunk_disc[off::win_n]
            for val in syms:
                cur_sym = 1 if val >= 0.0 else 0
                b = 1 if cur_sym == st["prev"] else 0  # NRZI
                st["prev"] = cur_sym
                if b == 1:
                    st["ones"] += 1
                    if st["ones"] > 6:
                        st["in_frame"] = False
                        st["frame"].clear()
                        st["bit_cnt"] = 0
                        st["cur_byte"] = 0
                        continue
                    st["cur_byte"] = (st["cur_byte"] >> 1) | 0x80
                    st["bit_cnt"] += 1
                else:
                    if st["ones"] == 5:
                        st["ones"] = 0
                        continue
                    if st["ones"] == 6:
                        frame = st["frame"]
                        if st["in_frame"] and len(frame) >= 17 and self._crc16_ccitt(bytes(frame)):
                            parsed = self._parse_ax25(bytes(frame))
                            if parsed and parsed not in seen:
                                seen.add(parsed)
                                packets.append(parsed)
                        frame.clear()
                        st["in_frame"] = True
                        st["ones"] = 0
                        st["bit_cnt"] = 0
                        st["cur_byte"] = 0
                        continue
                    st["ones"] = 0
                    st["cur_byte"] = st["cur_byte"] >> 1
                    st["bit_cnt"] += 1

                if st["bit_cnt"] == 8:
                    if st["in_frame"]:
                        st["frame"].append(st["cur_byte"] & 0xFF)
                        if len(st["frame"]) > 350:
                            st["in_frame"] = False
                            st["frame"].clear()
                    st["bit_cnt"] = 0
                    st["cur_byte"] = 0
        return packets


class DigitalDecoderEngine:
    """
    Motor en segundo plano que identifica modos digitales automáticamente
    y ejecuta los decodificadores nativos (CW, RTTY, PSK31, FT8, FT4, JS8Call, APRS)
    a partir del audio demodulado a 48,000 Hz.
    """

    def __init__(
        self,
        sample_rate_in: int = 48_000,
        on_detection: Optional[Callable[[ModeDetection], None]] = None,
        on_stream_text: Optional[Callable[[str, str], None]] = None,
        on_frame_decoded: Optional[Callable[[str, str, int, int], None]] = None,
    ) -> None:
        self.sample_rate_in = sample_rate_in
        self.on_detection = on_detection
        self.on_stream_text = on_stream_text
        self.on_frame_decoded = on_frame_decoded

        self.enabled: bool = False
        self.requested_mode: str = "AUTO"  # AUTO, FT8, FT4, JS8, OLIVIA[_T_BW], CW, RTTY, PSK31, APRS
        self.rf_freq_hz: int = 7_100_000
        self.cw_pitch_hz: int = 700
        self.rtty_reversed: bool = False

        self._queue: collections.deque[np.ndarray] = collections.deque(maxlen=64)
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self.classifier = DigitalModeClassifier(12_000)
        self.cw = CwStreamDecoder(12_000)
        self.rtty = RttyStreamDecoder(12_000)
        self.psk31 = Psk31StreamDecoder(12_000)
        self.aprs = Afsk1200Decoder(12_000)
        self.ftx = FtxDecoder()
        self.olivia = OliviaStreamDecoder(12_000)
        self.amtor = AmtorStreamDecoder(12_000)
        self.pactor = PactorStreamDecoder(12_000)

        # Historial deslizable @ 12 kHz: 20 segundos (240,000 muestras) para ciclos FT8/JS8/FT4
        self._ring_12k = np.zeros(240_000, dtype=np.float32)
        self._ring_filled: int = 0
        self._last_det = ModeDetection("Analizando", 0)
        self._last_cls_t: float = 0.0
        self._last_ft8_t: float = 0.0
        self._last_ft4_t: float = 0.0
        self._last_js8_t: float = 0.0
        self._recent_frames: collections.deque[tuple[float, str, str]] = collections.deque(maxlen=80)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="DigitalDecoderThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def set_mode(self, mode: str) -> None:
        self.requested_mode = mode
        if mode == "CW":
            self.cw.reset()
        elif mode == "RTTY":
            self.rtty.reset()
        elif mode == "PSK31":
            self.psk31.reset()
        elif mode == "OLIVIA" or mode.startswith("OLIVIA_"):
            variant = parse_olivia_mode_key(mode)
            if variant is not None:
                self.olivia.set_variant(variant[0], variant[1])
            else:
                self.olivia.set_variant(None, None)
            self.olivia.reset()
        elif mode == "AMTOR" or mode.startswith("AMTOR_"):
            self.amtor.set_variant(parse_amtor_mode_key(mode))
            self.amtor.reset()
        elif mode == "PACTOR" or mode.startswith("PACTOR_"):
            self.pactor.set_variant(parse_pactor_mode_key(mode))
            self.pactor.reset()
        elif mode == "AUTO":
            self.olivia.set_variant(None, None)
            self.olivia.reset()
            self.amtor.set_variant(None)
            self.amtor.reset()
            self.pactor.set_variant(None)
            self.pactor.reset()

    def set_rtty_reversed(self, rev: bool) -> None:
        self.rtty_reversed = rev
        lo = min(self.rtty.mark_hz, self.rtty.space_hz)
        hi = max(self.rtty.mark_hz, self.rtty.space_hz)
        self.rtty.configure_pair(lo, hi, reversed_polarity=rev)
        self.rtty.reset()
        self.olivia.set_reversed(rev)
        self.olivia.reset()
        self.amtor.set_reversed(rev)
        self.pactor.set_reversed(rev)

    def reset_buffers(self) -> None:
        with self._lock:
            self._queue.clear()
        self._ring_12k.fill(0.0)
        self._ring_filled = 0
        self.cw.reset()
        self.rtty.reset()
        self.psk31.reset()
        self.olivia.reset()
        self.amtor.reset()
        self.pactor.reset()
        self._recent_frames.clear()

    def push_audio_48k(self, audio: np.ndarray) -> None:
        if not self.enabled or len(audio) == 0:
            return
        with self._lock:
            self._queue.append(audio.astype(np.float32, copy=True))

    def _emit_ftx_results(self, results: list[FtxDecodeResult]) -> None:
        now = time.monotonic()
        # Limpiar dedupe antigua (> 22 s, cubre solape deslizante de 19 s sin ocultar repeticiones)
        while self._recent_frames and (now - self._recent_frames[0][0]) > 22.0:
            self._recent_frames.popleft()
        existing = {(m, txt) for _, m, txt in self._recent_frames}
        for res in results:
            key = (res.protocol, res.message)
            if key in existing:
                continue
            existing.add(key)
            self._recent_frames.append((now, res.protocol, res.message))
            self.classifier.notify_verified_decode(res.protocol)
            if self.on_frame_decoded is not None:
                self.on_frame_decoded(res.protocol, res.message, res.snr_db, int(round(res.freq_hz)))

    def _loop(self) -> None:
        boost_current_thread()
        while self._running:
            chunks: list[np.ndarray] = []
            with self._lock:
                while self._queue:
                    chunks.append(self._queue.popleft())

            if not chunks or not self.enabled:
                time.sleep(0.04)
                continue

            audio_48k = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
            if self.sample_rate_in == 48_000 and len(audio_48k) >= 4:
                audio_12k = signal.resample_poly(audio_48k, 1, 4).astype(np.float32)
            else:
                audio_12k = audio_48k

            n12 = len(audio_12k)
            if n12 == 0:
                continue

            # Actualizar ventana deslizante 18 s @ 12 kHz
            if n12 >= len(self._ring_12k):
                self._ring_12k[:] = audio_12k[-len(self._ring_12k) :]
                self._ring_filled = len(self._ring_12k)
            else:
                self._ring_12k[:-n12] = self._ring_12k[n12:]
                self._ring_12k[-n12:] = audio_12k
                self._ring_filled = min(len(self._ring_12k), self._ring_filled + n12)

            now = time.monotonic()
            # 1. Clasificación espectral cada 0.85 s
            if (now - self._last_cls_t) >= 0.85 and self._ring_filled >= 18_000:
                self._last_cls_t = now
                det = self.classifier.classify(self._ring_12k[-min(self._ring_filled, 48_000) :], self.rf_freq_hz)
                if det.mode == "CW" and det.freq_hz > 0:
                    det.details = tr("digital.cls.cw_ook_wpm", wpm=self.cw.current_wpm)
                    self.cw.update_tone_from_spectrum(self._ring_12k[-16_384:], force_hz=det.freq_hz)
                elif det.mode == "RTTY" and det.freq_hz > 0:
                    # Extraer par exacto para tracking de Mark/Space
                    shift = max(170, det.bandwidth_hz - 60)
                    self.rtty.configure_pair(det.freq_hz - shift * 0.5, det.freq_hz + shift * 0.5)
                elif det.mode.startswith("AMTOR") and det.freq_hz > 0:
                    shift = max(170, det.bandwidth_hz - 80)
                    self.amtor.configure_pair(det.freq_hz - shift * 0.5, det.freq_hz + shift * 0.5)
                elif det.mode.startswith("PACTOR") and det.freq_hz > 0:
                    self.pactor.set_center_frequency(det.freq_hz, shift_hz=200.0)
                elif det.mode == "PSK31" and det.freq_hz > 0:
                    self.psk31.set_carrier(det.freq_hz)
                self._last_det = det
                if self.on_detection is not None:
                    self.on_detection(det)

            req = self.requested_mode
            det_name = self._last_det.mode

            # 2. Decodificadores continuos (CW / RTTY / AMTOR / PACTOR / PSK31 / APRS)
            if req == "CW" or (req == "AUTO" and det_name == "CW"):
                txt = self.cw.process(audio_12k)
                if txt and self.on_stream_text is not None:
                    self.on_stream_text("CW", txt)

            if req == "RTTY" or (req == "AUTO" and det_name == "RTTY"):
                if req == "RTTY" and self._ring_filled >= 16_384:
                    # Asegurar enganche de frecuencia incluso forzado
                    det_r = self.classifier.classify(self._ring_12k[-36_000:], self.rf_freq_hz)
                    if det_r.mode == "RTTY" and det_r.freq_hz > 0:
                        shift = max(170, det_r.bandwidth_hz - 60)
                        self.rtty.configure_pair(det_r.freq_hz - shift * 0.5, det_r.freq_hz + shift * 0.5)
                txt = self.rtty.process(audio_12k)
                if txt and self.on_stream_text is not None:
                    self.on_stream_text("RTTY", txt)

            if req == "AMTOR" or req.startswith("AMTOR_") or (req == "AUTO" and det_name.startswith("AMTOR")):
                if (req == "AMTOR" or req.startswith("AMTOR_")) and self._ring_filled >= 16_384:
                    det_a = self.classifier.classify(self._ring_12k[-36_000:], self.rf_freq_hz)
                    if det_a.freq_hz > 0 and det_a.mode in ("AMTOR", "RTTY", "PACTOR"):
                        self.amtor.configure_pair(det_a.freq_hz - 85.0, det_a.freq_hz + 85.0)
                am_txt = self.amtor.process(audio_12k)
                if am_txt:
                    am_lbl = self.amtor.active_label
                    self.classifier.notify_verified_decode(am_lbl)
                    if self.on_stream_text is not None:
                        self.on_stream_text(am_lbl, am_txt)

            if req == "PACTOR" or req.startswith("PACTOR_") or (req == "AUTO" and det_name.startswith("PACTOR")):
                if (req == "PACTOR" or req.startswith("PACTOR_")) and self._ring_filled >= 16_384:
                    det_p = self.classifier.classify(self._ring_12k[-36_000:], self.rf_freq_hz)
                    if det_p.freq_hz > 0 and det_p.mode in ("PACTOR", "RTTY", "AMTOR"):
                        self.pactor.set_center_frequency(det_p.freq_hz, shift_hz=200.0)
                pac_lbl, pac_txt = self.pactor.process(audio_12k)
                if pac_txt:
                    self.classifier.notify_verified_decode(pac_lbl)
                    if self.on_stream_text is not None:
                        self.on_stream_text(pac_lbl, pac_txt)

            if req == "PSK31" or (req == "AUTO" and det_name == "PSK31"):
                if req == "PSK31" and self._last_det.freq_hz > 0:
                    self.psk31.set_carrier(self._last_det.freq_hz)
                txt = self.psk31.process(audio_12k)
                if txt and self.on_stream_text is not None:
                    self.on_stream_text("PSK31", txt)

            if req == "APRS" or (req == "AUTO" and "APRS" in det_name):
                pkts = self.aprs.process(audio_12k)
                for p in pkts:
                    if self.on_frame_decoded is not None:
                        self.on_frame_decoded("APRS", p, 0, 1700)

            if req == "OLIVIA" or req.startswith("OLIVIA_") or (req == "AUTO" and "Olivia" in det_name):
                ol_label, ol_txt, _ol_snr, _ol_freq = self.olivia.process(audio_12k)
                if ol_txt:
                    self.classifier.notify_verified_decode(ol_label)
                    if self.on_stream_text is not None:
                        self.on_stream_text(ol_label, ol_txt)

            # 3. Decodificadores MFSK por bloques temporales (FT8 / FT4 / JS8Call)
            want_ft8 = req == "FT8" or (req == "AUTO" and "FT8" in det_name)
            want_js8 = req == "JS8" or (req == "AUTO" and "JS8" in det_name)
            want_ft4 = req == "FT4" or (req == "AUTO" and "FT4" in det_name)

            if want_ft8 and self._ring_filled >= 162_000 and (now - self._last_ft8_t) >= 2.5:
                self._last_ft8_t = now
                n_win = min(self._ring_filled, 228_000)
                res = self.ftx.decode_ft8(self._ring_12k[-n_win:])
                if res:
                    self._emit_ftx_results(res)

            if want_js8 and self._ring_filled >= 162_000 and (now - self._last_js8_t) >= 2.5:
                self._last_js8_t = now
                n_win = min(self._ring_filled, 228_000)
                res = self.ftx.decode_js8(self._ring_12k[-n_win:], submode="Normal")
                if not res:
                    res = self.ftx.decode_js8(self._ring_12k[-min(self._ring_filled, 132_000) :], submode="Fast")
                if res:
                    self._emit_ftx_results(res)

            if want_ft4 and self._ring_filled >= 78_000 and (now - self._last_ft4_t) >= 1.8:
                self._last_ft4_t = now
                res = self.ftx.decode_ft4(self._ring_12k[-min(self._ring_filled, 120_000) :])
                if res:
                    self._emit_ftx_results(res)
