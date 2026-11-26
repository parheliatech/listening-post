"""A SpyServer speaking protocol 2.0.1700 over TCP, streaming int16 I/Q rendered by a SimSource at the
I/Q frequency the client sets. Records the settings it received."""
from __future__ import annotations

import socket
import struct
import threading

import numpy as np

from listening_post.sources import spyserver as ss
from listening_post.sources.sim import SimSource


class FakeSpyServer:
    def __init__(self, scene, *, device_rate=2_400_000, decimation_stages=4, center=145_000_000, span=1_200_000,
                 can_control=0):
        self.scene, self.rate, self.stages = scene, device_rate, decimation_stages
        self.center, self.span, self.can_control = center, span, can_control
        self.settings: list[tuple[int, tuple]] = []
        self.hello: tuple | None = None
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(2)
        self.port = self.srv.getsockname()[1]
        self._stop = False
        threading.Thread(target=self._serve, daemon=True).start()

    def close(self):
        self._stop = True
        self.srv.close()

    def _msg(self, c, mtype, body, stype=0, seq=0):
        c.sendall(ss.HEADER.pack(ss.PROTOCOL_VERSION, mtype, stype, seq, len(body)) + body)

    def _serve(self):
        try:
            c, _ = self.srv.accept()
        except OSError:
            return
        c.settimeout(0.05)
        state = {"freq": self.center, "dec": 0, "on": False, "fmt": ss.FMT_INT16}
        sim = None
        buf, seq = b"", 0
        while not self._stop:
            try:
                d = c.recv(4096)
                if not d:
                    break
                buf += d
            except socket.timeout:
                pass
            except OSError:
                break
            while len(buf) >= 8:
                cmd, size = struct.unpack("<2I", buf[:8])
                if len(buf) < 8 + size:
                    break
                body, buf = buf[8:8 + size], buf[8 + size:]
                if cmd == ss.CMD_HELLO:
                    self.hello = (struct.unpack("<I", body[:4])[0], body[4:].decode())
                    self._msg(c, ss.MSG_DEVICE_INFO, ss.DEVICE_INFO.pack(1, 1234, self.rate, self.rate, self.stages, 1, 21,
                                                                          24_000_000, 1_800_000_000, 12, 0, 0))
                    h = self.span // 2
                    self._msg(c, ss.MSG_CLIENT_SYNC, ss.CLIENT_SYNC.pack(self.can_control, 10, self.center, self.center,
                                                                          self.center, self.center - h, self.center + h,
                                                                          self.center - h, self.center + h))
                elif cmd == ss.CMD_SET_SETTING:
                    vals = struct.unpack(f"<{size // 4}I", body)
                    self.settings.append((vals[0], vals[1:]))
                    if vals[0] == ss.SET_IQ_FREQUENCY:
                        state["freq"] = vals[1]
                    elif vals[0] == ss.SET_IQ_DECIMATION:
                        state["dec"] = vals[1]
                    elif vals[0] == ss.SET_STREAMING_ENABLED:
                        state["on"] = bool(vals[1])
            if state["on"]:
                rate = self.rate >> state["dec"]
                if sim is None or sim.fs != rate:
                    sim = SimSource(scene=self.scene, sample_rate=rate, spurs=False, center_hz=state["freq"])
                    sim.caps.has_dc_spike = False
                sim.tune(state["freq"])
                sim.gain_db = 0.0
                x = sim.capture_iq(int(rate * 0.02))
                iq = np.empty(2 * len(x), dtype=np.float32)
                iq[0::2], iq[1::2] = x.real, x.imag
                try:
                    self._msg(c, ss.MSG_INT16_IQ, (np.clip(iq, -1, 1) * 32767).astype("<i2").tobytes(), ss.STREAM_TYPE_IQ, seq)
                except OSError:
                    break
                seq += 1
