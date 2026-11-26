from __future__ import annotations

import asyncio
import threading
from typing import Callable, Optional
from urllib.parse import urlparse

import numpy as np
import websockets

from listening_post._vendor.omnisdr.core.realtime import boost_current_thread

# Tabla mu-law de websdr-sound.js (PA3FWM)
_WEBSDR_MULAW_TABLE = np.array(
    [
        -5504, -5248, -6016, -5760, -4480, -4224, -4992, -4736, -7552, -7296, -8064, -7808, -6528, -6272, -7040, -6784,
        -2752, -2624, -3008, -2880, -2240, -2112, -2496, -2368, -3776, -3648, -4032, -3904, -3264, -3136, -3520, -3392,
        -22016, -20992, -24064, -23040, -17920, -16896, -19968, -18944, -30208, -29184, -32256, -31232, -26112, -25088, -28160, -27136,
        -11008, -10496, -12032, -11520, -8960, -8448, -9984, -9472, -15104, -14592, -16128, -15616, -13056, -12544, -14080, -13568,
        -344, -328, -376, -360, -280, -264, -312, -296, -472, -456, -504, -488, -408, -392, -440, -424,
        -88, -72, -120, -104, -24, -8, -56, -40, -216, -200, -248, -232, -152, -136, -184, -168,
        -1376, -1312, -1504, -1440, -1120, -1056, -1248, -1184, -1888, -1824, -2016, -1952, -1632, -1568, -1760, -1696,
        -688, -656, -752, -720, -560, -528, -624, -592, -944, -912, -1008, -976, -816, -784, -880, -848,
        5504, 5248, 6016, 5760, 4480, 4224, 4992, 4736, 7552, 7296, 8064, 7808, 6528, 6272, 7040, 6784,
        2752, 2624, 3008, 2880, 2240, 2112, 2496, 2368, 3776, 3648, 4032, 3904, 3264, 3136, 3520, 3392,
        22016, 20992, 24064, 23040, 17920, 16896, 19968, 18944, 30208, 29184, 32256, 31232, 26112, 25088, 28160, 27136,
        11008, 10496, 12032, 11520, 8960, 8448, 9984, 9472, 15104, 14592, 16128, 15616, 13056, 12544, 14080, 13568,
        344, 328, 376, 360, 280, 264, 312, 296, 472, 456, 504, 488, 408, 392, 440, 424,
        88, 72, 120, 104, 24, 8, 56, 40, 216, 200, 248, 232, 152, 136, 184, 168,
        1376, 1312, 1504, 1440, 1120, 1056, 1248, 1184, 1888, 1824, 2016, 1952, 1632, 1568, 1760, 1696,
        688, 656, 752, 720, 560, 528, 624, 592, 944, 912, 1008, 976, 816, 784, 880, 848,
    ],
    dtype=np.int32,
)


class WebSDRSoundDecoder:
    """Decodificador binario nativo del stream de audio WebSDR (/~~stream?v=11)."""

    def __init__(self) -> None:
        self.sample_rate: int = 8000
        self.step_ia: int = 0
        self.flags: int = 0
        self.smeter: int = 0
        self._v: int = 0
        self._j: list[int] = [0] * 20
        self._a: list[int] = [0] * 20
        self._m: int = 0

    def reset(self) -> None:
        self.step_ia = 0
        self.flags = 0
        self._v = 0
        self._j = [0] * 20
        self._a = [0] * 20
        self._m = 0

    def decode(self, data: bytes) -> np.ndarray:
        n = len(data)
        if n == 0:
            return np.empty(0, dtype=np.float32)

        b = data + b"\x00\x00\x00\x00"
        out: list[int] = []
        c = 0
        s_tbl = (999, 999, 8, 4, 2, 1, 99, 99)

        while c < n:
            e = 0
            h = 0
            bc = b[c]

            if (bc & 0xF0) == 0xF0:
                self.smeter = 256 * (bc & 15) + b[c + 1]
                c += 2
                continue
            if bc == 128:
                if c + 128 < n:
                    idx = np.frombuffer(b, dtype=np.uint8, count=128, offset=c + 1)
                    out.extend(_WEBSDR_MULAW_TABLE[idx].tolist())
                c += 129
                self._j = [0] * 20
                self._a = [0] * 20
                self._m = 0
                continue
            if 144 <= bc <= 223:
                h = 4
                e = 2
                self._v = 14 - (bc >> 4)
            elif (bc & 128) == 0:
                h = 1
                e = 2
            elif bc == 129:
                self.sample_rate = 256 * b[c + 1] + b[c + 2]
                c += 3
                continue
            elif bc == 130:
                self.step_ia = 256 * b[c + 1] + b[c + 2]
                c += 3
                continue
            elif bc == 131:
                self.flags = b[c + 1]
                c += 2
                continue
            elif bc == 132:
                out.extend([0] * 128)
                c += 1
                self._j = [0] * 20
                self._a = [0] * 20
                self._m = 0
                continue
            else:
                c += 1
                continue

            if e == 2:
                cnt = 0
                f_shift = 12 if (self.flags & 16) == 16 else 14
                v = self._v
                ia = self.step_ia
                j_vec = self._j
                a_vec = self._a
                m_val = self._m
                if v <= 0 or v > 14:
                    c += 1
                    continue

                while cnt < 128 and c < n:
                    d_val = (
                        (b[c + 3] & 255)
                        | ((b[c + 2] & 255) << 8)
                        | ((b[c + 1] & 255) << 16)
                        | ((b[c] & 255) << 24)
                    )
                    d_val = (d_val << h) & 0xFFFFFFFF
                    p = 0
                    j = 15 - v
                    if d_val != 0:
                        while (d_val & 0x80000000) == 0 and p < j:
                            d_val = (d_val << 1) & 0xFFFFFFFF
                            p += 1
                    if p < j:
                        j = p
                        p += 1
                        d_val = (d_val << 1) & 0xFFFFFFFF
                    else:
                        j = (d_val >> 24) & 255
                        p += 8
                        d_val = (d_val << 8) & 0xFFFFFFFF

                    nn = 0
                    if j >= s_tbl[v]:
                        nn += 1
                    if j >= s_tbl[v - 1]:
                        nn += 1
                    if nn > v - 1:
                        nn = v - 1

                    s_val = ((d_val >> 16) & 65535) >> (17 - v)
                    s_val &= (-1 << nn) & 0xFFFFFFFF
                    s_val += j << (v - 1)
                    if (d_val & (1 << (32 - v + nn))) != 0:
                        s_val |= (1 << nn) - 1
                        s_val = ~s_val
                    if s_val >= 0x80000000:
                        s_val -= 0x100000000

                    h += p + v - nn
                    while h >= 8:
                        c += 1
                        h -= 8

                    pred = 0
                    for idx in range(20):
                        pred += j_vec[idx] * a_vec[idx]
                    pred = pred >> 12 if pred >= 0 else (pred + 4095) >> 12

                    k_val = s_val * ia + (ia // 2)
                    s_step = k_val >> 4
                    for idx in range(19, 0, -1):
                        j_vec[idx] += -(j_vec[idx] >> 7) + ((a_vec[idx] * s_step) >> f_shift)
                        a_vec[idx] = a_vec[idx - 1]
                    j_vec[0] += -(j_vec[0] >> 7) + ((a_vec[0] * s_step) >> f_shift)
                    a_vec[0] = pred + k_val
                    k_out = a_vec[0] + (m_val >> 4)
                    m_val = 0 if (self.flags & 16) == 16 else m_val + ((a_vec[0] << 4) >> 3)
                    out.append(k_out)
                    cnt += 1

                self._m = m_val
                if h == 0 and cnt == 128:
                    c -= 1
                elif cnt < 128:
                    break
                c += 1

        if not out:
            return np.empty(0, dtype=np.float32)
        return np.clip(np.asarray(out, dtype=np.float32) * 2e-5, -1.0, 1.0)


class WebSDRNativeAudioStream:
    """
    Cliente WebSocket binario nativo (/~~stream?v=11) equivalente al sistema
    HTML5 websdr-sound.js, ejecutado en un hilo Python de alta prioridad.
    """

    def __init__(
        self,
        base_url: str,
        on_audio: Callable[[np.ndarray, int], None],
        on_active: Optional[Callable[[], None]] = None,
        on_bytes: Optional[Callable[[int], None]] = None,
    ) -> None:
        self.base_url = base_url
        self.on_audio = on_audio
        self.on_active = on_active
        self.on_bytes = on_bytes

        self._ws_url, self._origin = self._build_ws_endpoint(base_url)
        self._decoder = WebSDRSoundDecoder()
        self._running = False
        self._active = False
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws = None
        self._freq_khz: float = 7100.0
        self._band: int = 0
        self._lo_khz: float = -2.7
        self._hi_khz: float = -0.3
        self._mode: int | str = 0

    @property
    def is_active(self) -> bool:
        return self._active

    @staticmethod
    def _build_ws_endpoint(base_url: str) -> tuple[str, str]:
        parsed = urlparse(base_url)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        path = parsed.path or "/"
        if not path.endswith("/"):
            path = path.rsplit("/", 1)[0] + "/"
        ws_url = f"{ws_scheme}://{parsed.netloc}{path}~~stream?v=11"
        origin = f"{parsed.scheme}://{parsed.netloc}"
        return ws_url, origin

    def start(self, freq_khz: float, band: int, lo_khz: float, hi_khz: float, mode: int | str) -> None:
        self.stop()
        self._freq_khz = float(freq_khz)
        self._band = int(band)
        self._lo_khz = float(lo_khz)
        self._hi_khz = float(hi_khz)
        self._mode = mode
        self._running = True
        self._active = False
        self._decoder.reset()
        self._thread = threading.Thread(target=self._thread_main, name="WebSDRNativeWS", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._active = False
        loop = self._loop
        ws = self._ws
        if loop is not None and ws is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(ws.close(), loop)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.2)
            self._thread = None

    def send_params(
        self,
        freq_khz: Optional[float] = None,
        band: Optional[int] = None,
        lo_khz: Optional[float] = None,
        hi_khz: Optional[float] = None,
        mode: Optional[int | str] = None,
    ) -> None:
        if freq_khz is not None:
            self._freq_khz = float(freq_khz)
        if band is not None:
            self._band = int(band)
        if lo_khz is not None:
            self._lo_khz = float(lo_khz)
        if hi_khz is not None:
            self._hi_khz = float(hi_khz)
        if mode is not None:
            self._mode = mode
        cmd = self._format_param(freq_khz=freq_khz, band=band, lo_khz=lo_khz, hi_khz=hi_khz, mode=mode)
        if not cmd:
            return
        loop = self._loop
        ws = self._ws
        if loop is not None and ws is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(ws.send(cmd), loop)
            except Exception:
                pass

    @staticmethod
    def _format_param(
        freq_khz: Optional[float] = None,
        band: Optional[int] = None,
        lo_khz: Optional[float] = None,
        hi_khz: Optional[float] = None,
        mode: Optional[int | str] = None,
    ) -> str:
        parts: list[str] = []
        if freq_khz is not None:
            parts.append(f"f={freq_khz:.3f}")
        if band is not None:
            parts.append(f"band={int(band)}")
        if lo_khz is not None:
            parts.append(f"lo={lo_khz:.3f}")
        if hi_khz is not None:
            parts.append(f"hi={hi_khz:.3f}")
        if mode is not None:
            parts.append(f"mode={mode}")
        if not parts:
            return ""
        return "GET /~~param?" + "&".join(parts)

    def _thread_main(self) -> None:
        boost_current_thread()
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._ws_loop())
        finally:
            try:
                loop.close()
            except Exception:
                pass
            self._loop = None
            self._ws = None

    async def _ws_loop(self) -> None:
        consecutive_failures = 0
        while self._running:
            try:
                # ping_interval=None es obligatorio: el servidor WebSDR (PA3FWM) no implementa
                # frames PING/PONG RFC6455, igual que los clientes WebSocket HTML5 de navegador.
                async with websockets.connect(
                    self._ws_url,
                    origin=self._origin,
                    open_timeout=6,
                    close_timeout=2,
                    ping_interval=None,
                    ping_timeout=None,
                    max_size=None,
                ) as ws:
                    self._ws = ws
                    self._decoder.reset()
                    init_cmd = self._format_param(
                        freq_khz=self._freq_khz,
                        band=self._band,
                        lo_khz=self._lo_khz,
                        hi_khz=self._hi_khz,
                        mode=self._mode,
                    )
                    # listening-post: identify as the configured client (was a fixed "OmniSDR")
                    await ws.send(f"{init_cmd}&squelch=0&mute=0&name={getattr(self, 'client_name', 'OmniSDR')}")
                    while self._running:
                        msg = await asyncio.wait_for(ws.recv(), timeout=6.0)
                        if isinstance(msg, bytes):
                            consecutive_failures = 0
                            if self.on_bytes is not None:
                                self.on_bytes(len(msg))
                            samples = self._decoder.decode(msg)
                            sr = self._decoder.sample_rate
                            if sr > 0 and len(samples) > 0:
                                if not self._active:
                                    self._active = True
                                    if self.on_active is not None:
                                        self.on_active()
                                self.on_audio(samples, sr)
            except Exception:
                self._ws = None
                self._active = False
                if not self._running:
                    break
                consecutive_failures += 1
                # listening-post: give up after a few failures instead of reconnecting forever (rapid
                # reconnects to volunteer servers look like a bot)
                if consecutive_failures >= getattr(self, "max_failures", 10**9):
                    self._running = False
                    self.failed = True
                    break
                delay = 0.25 if consecutive_failures == 1 else min(2.0, 0.5 * consecutive_failures)
                await asyncio.sleep(delay)
            finally:
                self._ws = None
