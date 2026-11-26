from __future__ import annotations

import asyncio
import json
import struct
import threading
import time
from typing import Optional
from urllib.parse import unquote, urlparse

import numpy as np
import websockets

from listening_post._vendor.omnisdr.core.i18n import tr
from listening_post._vendor.omnisdr.core.models import DXMarker, DemodMode, NetworkStats, SDRCapabilities, ServerInfo
from listening_post._vendor.omnisdr.core.realtime import boost_current_thread
from listening_post._vendor.omnisdr.dsp.decoders import ImaAdpcmDecoder
from listening_post._vendor.omnisdr.network.base_client import BaseSDRClient


class KiwiSDRClient(BaseSDRClient):
    """
    Cliente WebSocket nativo para servidores KiwiSDR con reconexión automática,
    watchdog de flujo, S-Meter real, conteo de paquetes perdidos y cascada continua.
    """

    _MODE_MAP = {
        DemodMode.AM: "am",
        DemodMode.SAM: "sam",
        DemodMode.NFM: "nbfm",
        DemodMode.WFM: "nbfm",
        DemodMode.USB: "usb",
        DemodMode.LSB: "lsb",
        DemodMode.CW: "cw",
        DemodMode.RAW: "iq",
    }

    def __init__(self, iq_buffer, dsp_engine, on_status=None, on_stats=None) -> None:
        super().__init__(iq_buffer, dsp_engine, on_status, on_stats)
        self._wf_zoom = 7  # ~234 kHz span (ideal para ver toda la banda HF como en Radio Andorra)
        self.capabilities = SDRCapabilities(
            provides_iq=False,
            provides_remote_fft=True,
            provides_remote_audio=True,
            sample_rate=int(30_000_000 / (2 ** self._wf_zoom)),
            audio_rate=48_000,
            min_freq_hz=10_000,
            max_freq_hz=30_000_000,
            supports_gain=False,
            fft_bins=1024,
        )
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._should_run = False
        self._snd_ws = None
        self._wf_ws = None
        self._adpcm = ImaAdpcmDecoder()
        self._freq_hz = 7_100_000
        self._wf_center_hz = 7_100_000
        self._mode = DemodMode.LSB
        self._low_hz = -2700
        self._high_hz = -300
        self._rx_bytes = 0
        self._packets_lost = 0
        self._last_seq: Optional[int] = None

    def connect(self, server: ServerInfo) -> None:
        self.disconnect()
        self.server_info = server
        self._freq_hz = max(10_000, min(30_000_000, int(self.dsp_engine.vfo_freq_hz or 7_100_000)))
        self._mode = self.dsp_engine.config.mode
        self._low_hz = int(self.dsp_engine.config.filter_low_hz)
        self._high_hz = int(self.dsp_engine.config.filter_high_hz)
        self._wf_center_hz = self._freq_hz
        self.dsp_engine.remote_markers = []
        self.dsp_engine.set_capabilities(self.capabilities)
        self.dsp_engine.center_freq_hz = self._wf_center_hz
        self.dsp_engine.vfo_freq_hz = self._freq_hz

        self._should_run = True
        self._packets_lost = 0
        self._last_seq = None
        self._thread = threading.Thread(target=self._run_async, args=(server,), name="KiwiSDRThread", daemon=True)
        self._thread.start()

    def disconnect(self) -> None:
        self._should_run = False
        self.connected = False
        if self._loop is not None and self._loop.is_running():
            for ws in (self._snd_ws, self._wf_ws):
                if ws is not None:
                    try:
                        asyncio.run_coroutine_threadsafe(ws.close(), self._loop)
                    except Exception:
                        pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def set_frequency(self, freq_hz: int) -> None:
        self._freq_hz = max(10_000, min(30_000_000, int(freq_hz)))
        self.dsp_engine.vfo_freq_hz = self._freq_hz

        # Solo recentrar cascada W/F si el VFO sale del tramo visible actual (evita saltos en cascada)
        span_hz = self.capabilities.sample_rate
        recenter_wf = abs(self._freq_hz - self._wf_center_hz) > (span_hz * 0.44)
        if recenter_wf:
            self._wf_center_hz = self._freq_hz
            self.dsp_engine.center_freq_hz = self._wf_center_hz
        self._send_tune_cmd(recenter_wf=recenter_wf)

    def set_mode(self, mode: DemodMode, low_hz: int, high_hz: int) -> None:
        self._mode = mode
        self._low_hz = low_hz
        self._high_hz = high_hz
        self._send_tune_cmd(recenter_wf=False)

    def _send_tune_cmd(self, recenter_wf: bool = False) -> None:
        if not self.connected or self._loop is None:
            return
        mod = self._MODE_MAP.get(self._mode, "usb")
        freq_khz = self._freq_hz / 1000.0
        if self._snd_ws is not None:
            cmd = f"SET mod={mod} low_cut={self._low_hz} high_cut={self._high_hz} freq={freq_khz:.3f}"
            asyncio.run_coroutine_threadsafe(self._snd_ws.send(cmd), self._loop)
        if recenter_wf and self._wf_ws is not None:
            cf_khz = self._wf_center_hz / 1000.0
            wf_cmd = f"SET zoom={self._wf_zoom} cf={cf_khz:.3f}"
            asyncio.run_coroutine_threadsafe(self._wf_ws.send(wf_cmd), self._loop)

    def _build_ws_base(self, server: ServerInfo) -> str:
        if server.url:
            p = urlparse(server.url)
            scheme = "wss" if p.scheme == "https" else "ws"
            netloc = p.netloc or f"{server.host}:{server.port or 8073}"
            base_path = p.path.rstrip("/")
            return f"{scheme}://{netloc}{base_path}"
        scheme = "wss" if server.port == 443 else "ws"
        return f"{scheme}://{server.host}:{server.port or 8073}"

    def _run_async(self, server: ServerInfo) -> None:
        boost_current_thread()
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._reconnect_loop(server))
        finally:
            self.connected = False
            self._loop.close()
            self._loop = None

    async def _reconnect_loop(self, server: ServerInfo) -> None:
        backoff = 1.5
        while self._should_run:
            try:
                await self._session(server)
                backoff = 1.5
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self.connected = False
                if not self._should_run:
                    break
                self.emit_status(tr("net.kiwi.cut", exc=exc, backoff=backoff))
                await asyncio.sleep(backoff)
                backoff = min(6.0, backoff * 1.5)
        self.emit_status(tr("net.kiwi.disconnected"))

    async def _session(self, server: ServerInfo) -> None:
        ws_base = self._build_ws_base(server)
        ts = int(time.time() * 1000)
        snd_url = f"{ws_base}/kiwi/{ts}/SND"
        wf_url = f"{ws_base}/kiwi/{ts}/W/F"
        self.emit_status(tr("net.kiwi.connecting", host=server.host, port=server.port))

        async with websockets.connect(
            snd_url,
            open_timeout=8,
            ping_interval=15,
            ping_timeout=10,
            close_timeout=2,
            max_queue=64,
        ) as snd_ws:
            self._snd_ws = snd_ws
            self._adpcm.reset()
            self._last_seq = None

            await snd_ws.send("SET auth t=kiwi p=#")
            await snd_ws.send("SET AR OK in=12000 out=48000")
            await snd_ws.send("SET agc=1 hang=0 thresh=-100 slope=6 decay=1000 manGain=50")
            await snd_ws.send("SET squelch=0 max=0")
            await snd_ws.send("SET gen=0 mix=-1")
            await snd_ws.send("SET ident_user=OmniSDR")

            self.connected = True
            self._send_tune_cmd(recenter_wf=False)
            self.emit_status(tr("net.kiwi.connected", name=server.name or server.host))

            async def wf_task() -> None:
                while self._should_run and self.connected:
                    try:
                        async with websockets.connect(
                            wf_url,
                            open_timeout=8,
                            ping_interval=15,
                            ping_timeout=10,
                            close_timeout=2,
                            max_queue=32,
                        ) as wf_ws:
                            self._wf_ws = wf_ws
                            await wf_ws.send("SET auth t=kiwi p=#")
                            await wf_ws.send("SET wf_comp=0")
                            await wf_ws.send(f"SET zoom={self._wf_zoom} cf={self._wf_center_hz / 1000.0:.3f}")
                            await wf_ws.send("SET maxdb=0 mindb=-120")
                            await wf_ws.send("SET wf_speed=4")
                            while self._should_run and self.connected:
                                msg = await asyncio.wait_for(wf_ws.recv(), timeout=8.0)
                                if isinstance(msg, bytes) and msg.startswith(b"W/F"):
                                    self._rx_bytes += len(msg)
                                    if len(msg) > 16:
                                        raw_bins = np.frombuffer(msg[16:], dtype=np.uint8).astype(np.float32)
                                        # Mapeo real de KiwiSDR: mindb=-120, maxdb=0 sobre 0..255
                                        db_bins = -120.0 + (raw_bins / 255.0) * 120.0
                                        self.dsp_engine.push_remote_fft(db_bins, update_smeter=False)
                    except asyncio.CancelledError:
                        break
                    except Exception:
                        self._wf_ws = None
                        if self._should_run and self.connected:
                            await asyncio.sleep(1.5)
                self._wf_ws = None

            async def keepalive_task() -> None:
                last_t = time.perf_counter()
                while self._should_run and self.connected:
                    await asyncio.sleep(1.0)
                    try:
                        await snd_ws.send("SET keepalive")
                    except Exception:
                        break
                    now = time.perf_counter()
                    dt = max(0.1, now - last_t)
                    kbps = (self._rx_bytes * 8.0) / (dt * 1000.0)
                    self._rx_bytes = 0
                    last_t = now
                    self.emit_stats(
                        NetworkStats(
                            connected=True,
                            protocol="KiwiSDR",
                            endpoint=f"{server.host}:{server.port}",
                            latency_ms=server.ping_ms or 0.0,
                            rx_kbps=kbps,
                            packets_lost=self._packets_lost,
                            iq_buffer_pct=0.0,
                            audio_buffer_pct=self.dsp_engine.audio_buffer.fill_ratio() * 100.0,
                        )
                    )

            wf_fut = asyncio.create_task(wf_task())
            ka_fut = asyncio.create_task(keepalive_task())
            try:
                while self._should_run and self.connected:
                    msg = await asyncio.wait_for(snd_ws.recv(), timeout=8.0)
                    if isinstance(msg, bytes):
                        if msg.startswith(b"SND") and len(msg) > 10:
                            self._rx_bytes += len(msg)
                            flags = msg[3]
                            seq = struct.unpack("<I", msg[4:8])[0]
                            if self._last_seq is not None and seq > self._last_seq + 1:
                                self._packets_lost += seq - self._last_seq - 1
                            self._last_seq = seq

                            # S-Meter en bytes 8..10 (big-endian uint16, 0.1 dBm offset -127)
                            smeter_raw = struct.unpack(">H", msg[8:10])[0]
                            self.dsp_engine.smeter_dbm = (smeter_raw / 10.0) - 127.0

                            payload = msg[10:]
                            if flags & 0x10:
                                audio = self._adpcm.decode(payload)
                            else:
                                dtype = "<i2" if (flags & 0x04) else ">i2"
                                pcm = np.frombuffer(payload, dtype=dtype).astype(np.float32)
                                audio = pcm / 32768.0
                            self.dsp_engine.push_remote_audio(audio, src_rate=12_000)
                        elif msg.startswith(b"MSG load_dx="):
                            self._parse_dx_labels(msg[len(b"MSG load_dx="):])
            finally:
                wf_fut.cancel()
                ka_fut.cancel()
                await asyncio.gather(wf_fut, ka_fut, return_exceptions=True)
                self._snd_ws = None
                self._wf_ws = None

    def _parse_dx_labels(self, raw: bytes) -> None:
        try:
            items = json.loads(unquote(raw.decode("utf-8", errors="ignore")))
            markers: list[DXMarker] = []
            for entry in items:
                if isinstance(entry, list) and len(entry) >= 3:
                    freq_hz = int(float(entry[0]) * 1000.0)
                    label = str(entry[2]).strip()
                    if label:
                        markers.append(DXMarker(freq_hz=freq_hz, label=label[:24], category="dx"))
            if markers:
                self.dsp_engine.remote_markers = markers
        except Exception:
            pass
