from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np

from listening_post._vendor.omnisdr.core.i18n import tr
from listening_post._vendor.omnisdr.core.models import DemodMode, NetworkStats, SDRCapabilities, ServerInfo
from listening_post._vendor.omnisdr.core.realtime import boost_current_thread
from listening_post._vendor.omnisdr.network.base_client import BaseSDRClient


class SimulatorSDRClient(BaseSDRClient):
    """
    Receptor I/Q sintético local para pruebas inmediatas de DSP, Panadapter,
    Waterfall, S-Meter y Audio sin requerir hardware ni red externa.
    """

    def __init__(self, iq_buffer, dsp_engine, on_status=None, on_stats=None) -> None:
        super().__init__(iq_buffer, dsp_engine, on_status, on_stats)
        self.capabilities = SDRCapabilities(
            provides_iq=True,
            provides_remote_fft=False,
            provides_remote_audio=False,
            sample_rate=256_000,
            audio_rate=48_000,
            min_freq_hz=100_000,
            max_freq_hz=1_700_000_000,
            supports_gain=True,
            fft_bins=2048,
        )
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._center_hz = 7_100_000
        self._t = 0

    def connect(self, server: ServerInfo) -> None:
        self.disconnect()
        self.server_info = server
        self.dsp_engine.set_capabilities(self.capabilities)
        self.dsp_engine.center_freq_hz = self._center_hz
        self.dsp_engine.vfo_freq_hz = self._center_hz
        self._running = True
        self.connected = True
        self._thread = threading.Thread(target=self._loop, name="SimSDRThread", daemon=True)
        self._thread.start()
        self.emit_status(tr("net.sim.active"))

    def disconnect(self) -> None:
        self._running = False
        self.connected = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def set_frequency(self, freq_hz: int) -> None:
        # Si el VFO sale del ancho de banda visible, recentrar el simulador
        half_bw = self.capabilities.sample_rate // 2
        if abs(freq_hz - self._center_hz) > half_bw * 0.85:
            self._center_hz = freq_hz
            self.dsp_engine.center_freq_hz = freq_hz
        self.dsp_engine.vfo_freq_hz = freq_hz

    def set_mode(self, mode: DemodMode, low_hz: int, high_hz: int) -> None:
        _ = (mode, low_hz, high_hz)

    def _loop(self) -> None:
        boost_current_thread()
        fs = self.capabilities.sample_rate
        block = 8192
        dt = block / fs
        rng = np.random.default_rng(42)
        next_t = time.perf_counter()

        while self._running:
            n = np.arange(self._t, self._t + block, dtype=np.float64) / fs
            self._t += block

            # Piso de ruido térmico
            iq = (rng.normal(0, 0.008, block) + 1j * rng.normal(0, 0.008, block)).astype(np.complex64)

            # Señal 1: Baliza CW en el centro (+0 kHz) con manipulación On-Off (QRS)
            cw_gate = 1.0 if ((self._t // block) % 8) < 5 else 0.0
            iq += (0.18 * cw_gate * np.exp(1j * 2.0 * np.pi * 0.0 * n)).astype(np.complex64)

            # Señal 2: Portadora AM modulada con tono de 1 kHz en +25 kHz
            am_mod = 1.0 + 0.65 * np.sin(2.0 * np.pi * 1000.0 * n)
            iq += (0.28 * am_mod * np.exp(1j * 2.0 * np.pi * 25_000.0 * n)).astype(np.complex64)

            # Señal 3: Baliza USB multi-tono en -38 kHz
            usb_bb = 0.14 * np.exp(1j * 2.0 * np.pi * 800.0 * n) + 0.10 * np.exp(1j * 2.0 * np.pi * 1450.0 * n)
            iq += (usb_bb * np.exp(1j * 2.0 * np.pi * (-38_000.0) * n)).astype(np.complex64)

            # Señal 4: NFM modulada en +62 kHz
            fm_phase = 3.0 * np.sin(2.0 * np.pi * 650.0 * n)
            iq += (0.20 * np.exp(1j * (2.0 * np.pi * 62_000.0 * n + fm_phase))).astype(np.complex64)

            self.iq_buffer.write(iq)

            self.emit_stats(
                NetworkStats(
                    connected=True,
                    protocol="SIMULATOR",
                    endpoint="local://iq-synth",
                    latency_ms=0.2,
                    rx_kbps=(block * 8 * 8) / (dt * 1000.0),
                    packets_lost=0,
                    iq_buffer_pct=self.iq_buffer.fill_ratio() * 100.0,
                    audio_buffer_pct=self.dsp_engine.audio_buffer.fill_ratio() * 100.0,
                )
            )

            next_t += dt
            now = time.perf_counter()
            if now - next_t > 0.25:
                next_t = now
            sleep_for = next_t - now
            if sleep_for > 0:
                time.sleep(sleep_for)
