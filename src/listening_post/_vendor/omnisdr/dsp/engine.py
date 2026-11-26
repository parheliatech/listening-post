from __future__ import annotations

import threading
import time
from math import gcd
from typing import Optional

import numpy as np
from scipy import signal

from listening_post._vendor.omnisdr.core.models import BandOption, DSPConfig, DXMarker, DemodMode, SDRCapabilities
from listening_post._vendor.omnisdr.core.realtime import boost_current_thread
from listening_post._vendor.omnisdr.core.ring_buffer import LockFreeRingBuffer
from listening_post._vendor.omnisdr.dsp.demodulators import DemodulatorBank
from listening_post._vendor.omnisdr.dsp.filters import (
    AGCProcessor,
    AutoNotchFilter,
    ComplexBandpassFilter,
    NoiseBlanker,
    SpectralDNR,
)


class DSPEngine:
    """
    Hilo dedicado de Procesamiento Digital de Señales (DSP).

    Consume muestras I/Q crudas del RingBuffer de entrada, calcula el espectro
    FFT para el Panadapter/Waterfall, realiza el desplazamiento de frecuencia (DDC),
    diezmado, filtrado paso banda, demodulación y post-procesado de audio.
    """

    def __init__(
        self,
        iq_buffer: LockFreeRingBuffer,
        audio_buffer: LockFreeRingBuffer,
        audio_rate: int = 48_000,
        fft_size: int = 2048,
    ) -> None:
        self.iq_buffer = iq_buffer
        self.audio_buffer = audio_buffer
        self.audio_rate = audio_rate
        self.fft_size = fft_size

        self.config = DSPConfig()
        self.capabilities = SDRCapabilities()
        self.center_freq_hz: int = 100_000_000
        self.vfo_freq_hz: int = 100_000_000

        # Estado de filtros y demoduladores
        self._bp_filter = ComplexBandpassFilter(audio_rate)
        self._demod = DemodulatorBank(audio_rate)
        self._agc = AGCProcessor(audio_rate)
        self._nb = NoiseBlanker()
        self._dnr = SpectralDNR()
        self._notch = AutoNotchFilter()

        # Oscilador local NCO para DDC
        self._nco_phase: float = 0.0

        # Estado FFT para UI (snapshot lock-free por reemplazo de referencia)
        self._window = np.blackman(self.fft_size).astype(np.float32)
        self._win_norm = float(np.sum(self._window))
        self.latest_fft_db: np.ndarray = np.full(self.fft_size, -110.0, dtype=np.float32)
        self.latest_peak_db: np.ndarray = np.full(self.fft_size, -110.0, dtype=np.float32)
        self.smeter_dbm: float = -115.0
        self.fft_seq: int = 0
        self.remote_markers: list[DXMarker] = []
        self.remote_bands: list[BandOption] = []
        self.remote_bands_subtitle: str = ""
        self.active_band_key: str = ""
        self.bands_seq: int = 0
        self._remote_resamp_tail: np.ndarray = np.empty(0, dtype=np.float32)
        self._remote_resamp_rate: int = 0
        self._remote_resamp_phase: float = 0.0

        # Grabador, decodificador digital y ramas de voz (altavoz y STT paralelo) opcionales
        self.on_iq_block = None
        self.on_audio_block = None
        self.on_digital_audio = None
        self.on_voice_audio = None
        self.on_stt_audio = None

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._filter_dirty = True

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, name="DSPThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def set_capabilities(self, caps: SDRCapabilities) -> None:
        self.capabilities = caps
        self.fft_seq = 0
        self._remote_resamp_tail = np.empty(0, dtype=np.float32)
        self._filter_dirty = True

    def update_config(self, cfg: DSPConfig) -> None:
        self.config = cfg
        self._filter_dirty = True

    def reset_peak_hold(self) -> None:
        self.latest_peak_db = self.latest_fft_db.copy()

    def reset_spectrum(self) -> None:
        """Reinicia trazas de espectro, peak hold y S-Meter al cambiar o desconectar servidor."""
        self.latest_fft_db = np.full(self.fft_size, -110.0, dtype=np.float32)
        self.latest_peak_db = np.full(self.fft_size, -110.0, dtype=np.float32)
        self.smeter_dbm = -115.0
        self.fft_seq = 0
        self.remote_markers = []
        self._remote_resamp_tail = np.empty(0, dtype=np.float32)
        self._remote_resamp_rate = 0

    def set_remote_bands(
        self,
        bands: list[BandOption],
        subtitle: str = "",
        active_key: Optional[str] = None,
    ) -> None:
        """Actualiza de forma atómica el catálogo de bandas disponibles del receptor activo."""
        self.remote_bands = list(bands)
        if subtitle:
            self.remote_bands_subtitle = subtitle
        if active_key is not None:
            self.active_band_key = active_key
        self.bands_seq += 1

    def set_active_band_key(self, key: str) -> None:
        """Actualiza la banda/perfil actualmente activa sin reconstruir la lista."""
        if key != self.active_band_key:
            self.active_band_key = key
            self.bands_seq += 1

    def clear_remote_bands(self) -> None:
        """Limpia el catálogo de bandas al desconectar del servidor."""
        self.remote_bands = []
        self.remote_bands_subtitle = ""
        self.active_band_key = ""
        self.bands_seq += 1

    def push_remote_fft(self, bins_db: np.ndarray, update_smeter: bool = True) -> None:
        """Inyecta un espectro FFT ya calculado por el servidor (KiwiSDR / OpenWebRX / WebSDR)."""
        if len(bins_db) == 0:
            return
        if len(bins_db) != len(self.latest_fft_db):
            x_old = np.linspace(0.0, 1.0, len(bins_db))
            x_new = np.linspace(0.0, 1.0, len(self.latest_fft_db))
            bins_db = np.interp(x_new, x_old, bins_db).astype(np.float32)
        else:
            bins_db = bins_db.astype(np.float32, copy=False)

        if self.fft_seq == 0:
            self.latest_fft_db = bins_db.copy()
            self.latest_peak_db = bins_db.copy()
        else:
            self.latest_fft_db = 0.55 * self.latest_fft_db + 0.45 * bins_db
            self.latest_peak_db = np.maximum(self.latest_peak_db * 0.998 + bins_db * 0.002, self.latest_fft_db)
        if update_smeter:
            n_bins = len(bins_db)
            mid = n_bins // 2
            span_hz = float(self.capabilities.sample_rate or 0)
            if span_hz > 0.0 and self.center_freq_hz > 0:
                rel = (self.vfo_freq_hz - (self.center_freq_hz - 0.5 * span_hz)) / span_hz
                vfo_idx = int(round(rel * (n_bins - 1)))
                if 0 <= vfo_idx < n_bins:
                    mid = vfo_idx
            half_w = max(8, n_bins // 64)
            self.smeter_dbm = float(np.max(bins_db[max(0, mid - half_w) : min(n_bins, mid + half_w + 1)]))
        self.fft_seq += 1

    def push_remote_audio(self, audio: np.ndarray, src_rate: int = 12_000) -> None:
        """Aplica remuestreo continuo sin discontinuidades y post-procesado DSP."""
        if len(audio) == 0:
            return
        if src_rate != self.audio_rate and src_rate > 0:
            if src_rate != self._remote_resamp_rate:
                self._remote_resamp_tail = np.empty(0, dtype=np.float32)
                self._remote_resamp_rate = src_rate
                self._remote_resamp_phase = 0.0

            g = gcd(self.audio_rate, src_rate)
            up = self.audio_rate // g
            down = src_rate // g

            if up > 64:
                # Tasas coprimas (p. ej. 7119 Hz de Twente): interpolación lineal continua O(N)
                src = np.concatenate([self._remote_resamp_tail, audio]) if len(self._remote_resamp_tail) > 0 else audio
                if len(src) < 2:
                    self._remote_resamp_tail = src.copy()
                    return
                step = float(src_rate) / float(self.audio_rate)
                limit = len(src) - 1
                n_out = int(np.floor((limit - self._remote_resamp_phase) / step))
                if n_out <= 0:
                    self._remote_resamp_tail = src.copy()
                    return
                pos = self._remote_resamp_phase + step * np.arange(n_out, dtype=np.float64)
                idx0 = np.floor(pos).astype(np.intp)
                frac = (pos - idx0).astype(np.float32)
                audio = (src[idx0] * (1.0 - frac) + src[idx0 + 1] * frac).astype(np.float32, copy=False)
                next_pos = float(self._remote_resamp_phase + step * n_out)
                consume = int(np.floor(next_pos))
                self._remote_resamp_phase = next_pos - consume
                self._remote_resamp_tail = src[consume:].copy()
            else:
                # Contexto bilateral continuo sin solapes ni huecos entre paquetes
                left_n = ((16 + down - 1) // down) * down
                right_n = 8
                if len(self._remote_resamp_tail) == 0:
                    combined = np.concatenate([np.zeros(left_n, dtype=np.float32), audio])
                else:
                    combined = np.concatenate([self._remote_resamp_tail, audio])

                avail_in = len(combined) - left_n - right_n
                emit_in = (max(0, avail_in) // down) * down
                if emit_in <= 0:
                    self._remote_resamp_tail = combined
                    return

                resamp = signal.resample_poly(combined, up, down).astype(np.float32)
                start_idx = (left_n * up) // down
                out_len = (emit_in * up) // down
                self._remote_resamp_tail = combined[emit_in:].copy()
                audio = resamp[start_idx : start_idx + out_len]

        if self.on_digital_audio is not None:
            self.on_digital_audio(audio)

        # Evita silenciar audio remoto antes de recibir la primera traza FFT (-115 dBm inicial)
        sig_db = self.smeter_dbm if self.fft_seq > 0 else max(self.smeter_dbm, self.config.squelch_db)
        processed = self._post_process_audio(audio, signal_power_db=sig_db)
        self.audio_buffer.write(processed)
        if self.on_stt_audio is not None:
            stt_audio = np.zeros(len(audio), dtype=np.float32) if sig_db < self.config.squelch_db else audio
            self.on_stt_audio(stt_audio)
        if self.on_voice_audio is not None:
            self.on_voice_audio(processed)
        if self.on_audio_block is not None:
            self.on_audio_block(processed)

    def _run_loop(self) -> None:
        boost_current_thread()
        block_size = 16_384
        while self._running:
            if not self.capabilities.provides_iq:
                time.sleep(0.01)
                continue

            iq = self.iq_buffer.read(block_size)
            if iq is None:
                time.sleep(0.002)
                continue

            if self.on_iq_block is not None:
                self.on_iq_block(iq)

            if self._filter_dirty:
                self._bp_filter.design(self.config.filter_low_hz, self.config.filter_high_hz, self.audio_rate)
                self._filter_dirty = False

            # 1. Calcular FFT para Panadapter y Waterfall
            self._compute_fft(iq)

            # 2. Noise Blanker en I/Q ancho
            if self.config.nb_enabled:
                iq = self._nb.process(iq, self.config.nb_threshold)

            # 3. Digital Down-Converter (DDC): desplazar VFO a banda base
            fs = max(48_000, self.capabilities.sample_rate)
            offset_hz = float(self.vfo_freq_hz - self.center_freq_hz)
            if abs(offset_hz) > 1.0:
                n = np.arange(len(iq), dtype=np.float64)
                step = -2.0 * np.pi * (offset_hz / fs)
                phases = self._nco_phase + step * n
                self._nco_phase = float(np.mod(phases[-1] + step, 2.0 * np.pi))
                iq_bb = iq * np.exp(1j * phases).astype(np.complex64)
            else:
                iq_bb = iq

            # 4. Diezmado a audio_rate (48 kHz)
            if fs != self.audio_rate:
                g = gcd(self.audio_rate, fs)
                up = self.audio_rate // g
                down = fs // g
                # Limitar factor de resample_poly si es muy grande usando diezmado previo
                if down > 64:
                    pre = down // 16
                    iq_bb = signal.decimate(iq_bb, pre, ftype="fir", zero_phase=False).astype(np.complex64)
                    fs_mid = fs // pre
                    g2 = gcd(self.audio_rate, fs_mid)
                    iq_audio = signal.resample_poly(iq_bb, self.audio_rate // g2, fs_mid // g2).astype(np.complex64)
                else:
                    iq_audio = signal.resample_poly(iq_bb, up, down).astype(np.complex64)
            else:
                iq_audio = iq_bb

            # 5. Filtro paso banda complejo (arrastrable desde el espectro)
            iq_filt = self._bp_filter.process(iq_audio)

            # Potencia en canal para S-Meter y Squelch
            pwr = float(np.mean(np.abs(iq_filt) ** 2)) + 1e-12
            channel_dbm = 10.0 * np.log10(pwr) - 10.0
            self.smeter_dbm = 0.7 * self.smeter_dbm + 0.3 * channel_dbm

            # 6. Demodulación
            audio = self._demod.demodulate(iq_filt, self.config.mode, self.config.cw_pitch_hz)
            if self.on_digital_audio is not None:
                self.on_digital_audio(audio)

            # 7. Rama paralela STT (pre-AGC/DNR del altavoz, respetando squelch) y post-procesado altavoz
            stt_audio = np.zeros(len(audio), dtype=np.float32) if self.smeter_dbm < self.config.squelch_db else audio
            audio = self._post_process_audio(audio, signal_power_db=self.smeter_dbm)
            self.audio_buffer.write(audio)
            if self.on_stt_audio is not None:
                self.on_stt_audio(stt_audio)
            if self.on_voice_audio is not None:
                self.on_voice_audio(audio)

            if self.on_audio_block is not None:
                self.on_audio_block(audio)

    def _compute_fft(self, iq: np.ndarray) -> None:
        n = min(len(iq), self.fft_size)
        if n < self.fft_size:
            return
        seg = iq[: self.fft_size] * self._window
        spec = np.fft.fftshift(np.fft.fft(seg))
        mag = np.abs(spec) / self._win_norm
        db = 20.0 * np.log10(mag + 1e-9) - 10.0
        db = db.astype(np.float32)

        self.latest_fft_db = 0.55 * self.latest_fft_db + 0.45 * db
        self.latest_peak_db = np.maximum(self.latest_peak_db * 0.996 + db * 0.004, self.latest_fft_db)
        self.fft_seq += 1

    def _post_process_audio(self, audio: np.ndarray, signal_power_db: float) -> np.ndarray:
        if signal_power_db < self.config.squelch_db:
            return np.zeros(len(audio), dtype=np.float32)
        if self.config.dnr_enabled:
            audio = self._dnr.process(audio, self.config.dnr_strength)
        if self.config.auto_notch_enabled:
            audio = self._notch.process(audio)
        return self._agc.process(audio, self.config.agc_mode, self.config.manual_gain_db)
