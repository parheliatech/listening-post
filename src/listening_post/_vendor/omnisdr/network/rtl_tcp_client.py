from __future__ import annotations

import socket
import struct
import threading
import time
from typing import Optional

import numpy as np

from listening_post._vendor.omnisdr.core.i18n import tr
from listening_post._vendor.omnisdr.core.models import DemodMode, NetworkStats, SDRCapabilities, ServerInfo
from listening_post._vendor.omnisdr.core.realtime import boost_current_thread
from listening_post._vendor.omnisdr.network.base_client import BaseSDRClient


class RtlTcpClient(BaseSDRClient):
    """
    Cliente nativo del protocolo binario rtl_tcp.
    Recibe muestras I/Q uint8 intercaladas (I, Q) y ejecuta toda la cadena DSP localmente.
    """

    CMD_SET_FREQ = 0x01
    CMD_SET_SAMPLE_RATE = 0x02
    CMD_SET_GAIN_MODE = 0x03
    CMD_SET_GAIN = 0x04
    CMD_SET_AGC_MODE = 0x08

    def __init__(self, iq_buffer, dsp_engine, on_status=None, on_stats=None) -> None:
        super().__init__(iq_buffer, dsp_engine, on_status, on_stats)
        self.capabilities = SDRCapabilities(
            provides_iq=True,
            provides_remote_fft=False,
            provides_remote_audio=False,
            sample_rate=2_048_000,
            audio_rate=48_000,
            min_freq_hz=24_000_000,
            max_freq_hz=1_766_000_000,
            supports_gain=True,
            fft_bins=2048,
        )
        self._sock: Optional[socket.socket] = None
        self._send_lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._center_hz = 100_000_000

    def connect(self, server: ServerInfo) -> None:
        self.disconnect()
        self.server_info = server
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, args=(server,), name="RtlTcpThread", daemon=True)
        self._thread.start()

    def disconnect(self) -> None:
        self._running = False
        self.connected = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def set_frequency(self, freq_hz: int) -> None:
        half_bw = self.capabilities.sample_rate // 2
        if abs(freq_hz - self._center_hz) > half_bw * 0.8 or not self.connected:
            self._center_hz = freq_hz
            self.dsp_engine.center_freq_hz = freq_hz
            self._send_cmd(self.CMD_SET_FREQ, freq_hz)
        self.dsp_engine.vfo_freq_hz = freq_hz

    def set_mode(self, mode: DemodMode, low_hz: int, high_hz: int) -> None:
        _ = (mode, low_hz, high_hz)

    def set_gain(self, gain_db: float, agc: bool = True) -> None:
        self._send_cmd(self.CMD_SET_GAIN_MODE, 0 if agc else 1)
        self._send_cmd(self.CMD_SET_AGC_MODE, 1 if agc else 0)
        if not agc:
            self._send_cmd(self.CMD_SET_GAIN, int(gain_db * 10))

    def _send_cmd(self, cmd_id: int, param: int) -> None:
        if self._sock is None:
            return
        pkt = struct.pack(">BI", cmd_id, int(param) & 0xFFFFFFFF)
        with self._send_lock:
            try:
                self._sock.sendall(pkt)
            except OSError:
                pass

    def _run_loop(self, server: ServerInfo) -> None:
        boost_current_thread()
        host = server.host or "127.0.0.1"
        port = server.port or 1234
        self.emit_status(tr("net.rtltcp.connecting", host=host, port=port))

        try:
            sock = socket.create_connection((host, port), timeout=5.0)
            sock.settimeout(2.0)
            self._sock = sock

            # Leer cabecera RTL0 (12 bytes: magic[4], tuner_type[4], gain_count[4])
            header = sock.recv(12)
            if len(header) < 12 or header[:4] != b"RTL0":
                self.emit_status(tr("net.rtltcp.bad_hdr"))
                self.disconnect()
                return

            tuner_type, gain_count = struct.unpack(">II", header[4:12])
            self.connected = True
            self.dsp_engine.set_capabilities(self.capabilities)
            self.dsp_engine.center_freq_hz = self._center_hz
            self.dsp_engine.vfo_freq_hz = self._center_hz

            self._send_cmd(self.CMD_SET_SAMPLE_RATE, self.capabilities.sample_rate)
            self._send_cmd(self.CMD_SET_FREQ, self._center_hz)
            self.set_gain(20.0, agc=True)
            self.emit_status(tr("net.rtltcp.connected", tuner=tuner_type, gains=gain_count))

            bytes_acc = 0
            last_stat = time.perf_counter()
            chunk_size = 32_768  # 16,384 muestras I/Q

            while self._running:
                try:
                    raw = sock.recv(chunk_size)
                except socket.timeout:
                    continue
                if not raw:
                    break

                # Asegurar longitud par para pares I/Q
                if len(raw) % 2 != 0:
                    raw = raw[:-1]
                if not raw:
                    continue

                bytes_acc += len(raw)
                u8 = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
                norm = (u8 - 127.5) * (1.0 / 127.5)
                iq = (norm[0::2] + 1j * norm[1::2]).astype(np.complex64)
                self.iq_buffer.write(iq)

                now = time.perf_counter()
                if now - last_stat >= 0.5:
                    dt = now - last_stat
                    kbps = (bytes_acc * 8.0) / (dt * 1000.0)
                    bytes_acc = 0
                    last_stat = now
                    self.emit_stats(
                        NetworkStats(
                            connected=True,
                            protocol="rtl_tcp",
                            endpoint=f"{host}:{port}",
                            latency_ms=server.ping_ms or 0.0,
                            rx_kbps=kbps,
                            packets_lost=0,
                            iq_buffer_pct=self.iq_buffer.fill_ratio() * 100.0,
                            audio_buffer_pct=self.dsp_engine.audio_buffer.fill_ratio() * 100.0,
                        )
                    )
        except OSError as exc:
            self.emit_status(tr("net.rtltcp.conn_err", exc=exc))
        finally:
            self.connected = False
            self.emit_status(tr("net.rtltcp.disconnected"))
