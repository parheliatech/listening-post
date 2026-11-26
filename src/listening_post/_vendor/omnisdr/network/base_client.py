from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Optional

from listening_post._vendor.omnisdr.core.models import BandOption, DemodMode, NetworkStats, SDRCapabilities, ServerInfo
from listening_post._vendor.omnisdr.core.ring_buffer import LockFreeRingBuffer
from listening_post._vendor.omnisdr.dsp.engine import DSPEngine


class BaseSDRClient(ABC):
    """
    Interfaz común (Adapter / Strategy) para cualquier protocolo SDR en red.
    """

    def __init__(
        self,
        iq_buffer: LockFreeRingBuffer,
        dsp_engine: DSPEngine,
        on_status: Optional[Callable[[str], None]] = None,
        on_stats: Optional[Callable[[NetworkStats], None]] = None,
    ) -> None:
        self.iq_buffer = iq_buffer
        self.dsp_engine = dsp_engine
        self.on_status = on_status
        self.on_stats = on_stats
        self.capabilities = SDRCapabilities()
        self.connected = False
        self.server_info: Optional[ServerInfo] = None

    def emit_status(self, msg: str) -> None:
        if self.on_status is not None:
            self.on_status(msg)

    def emit_stats(self, stats: NetworkStats) -> None:
        if self.on_stats is not None:
            self.on_stats(stats)

    @abstractmethod
    def connect(self, server: ServerInfo) -> None:
        """Inicia la conexión asíncrona o en hilo dedicado al servidor SDR."""

    @abstractmethod
    def disconnect(self) -> None:
        """Cierra ordenadamente la conexión y detiene los hilos de red."""

    @abstractmethod
    def set_frequency(self, freq_hz: int) -> None:
        """Sintoniza el receptor remoto (o desplaza el VFO local si hay I/Q ancho)."""

    @abstractmethod
    def set_mode(self, mode: DemodMode, low_hz: int, high_hz: int) -> None:
        """Actualiza modo de demodulación y filtro paso banda."""

    def set_gain(self, gain_db: float, agc: bool = True) -> None:
        """Ajusta ganancia RF en el servidor si el protocolo lo soporta."""
        _ = (gain_db, agc)

    def select_band(self, band: BandOption) -> None:
        """Cambia a una banda o perfil específico reportado para el receptor activo."""
        self.set_frequency(band.freq_hz)
