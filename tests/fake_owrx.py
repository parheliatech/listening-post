"""A minimal OpenWebRX websocket server for tests: config, profiles, FFT rows (float32 dB) and
server-demodulated audio (int16 or SYNC-framed IMA-ADPCM) from a generator, sent faster than real time."""
from __future__ import annotations

import json
import struct
import threading
import time

import numpy as np

from listening_post.sim import generators as gen

_STEP = [7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97,
         107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
         876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871,
         5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623,
         27086, 29794, 32767]
_IDX = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8]


def adpcm_encode(x: np.ndarray, pred: int = 0, idx: int = 0) -> tuple[bytes, int, int]:
    out = bytearray()
    nibs = []
    for s in np.clip(np.round(x * 32767), -32768, 32767).astype(int):
        step = _STEP[idx]
        diff = s - pred
        nib = 8 if diff < 0 else 0
        diff = abs(diff)
        delta = step >> 3
        if diff >= step:
            nib |= 4; diff -= step; delta += step
        if diff >= step >> 1:
            nib |= 2; diff -= step >> 1; delta += step >> 1
        if diff >= step >> 2:
            nib |= 1; delta += step >> 2
        pred = max(-32768, min(32767, pred - delta if nib & 8 else pred + delta))
        idx = max(0, min(88, idx + _IDX[nib]))
        nibs.append(nib)
    if len(nibs) % 2:
        nibs.append(0)
    for a, b in zip(nibs[0::2], nibs[1::2]):
        out.append(a | (b << 4))
    return bytes(out), pred, idx


def adpcm_sync_stream(x: np.ndarray, block: int = 1000) -> bytes:
    """Audio as OpenWebRX frames it: SYNC + step index + predictor before every `block` bytes."""
    out, pred, idx = bytearray(), 0, 0
    for i in range(0, len(x), block * 2):
        out += b"SYNC" + struct.pack("<hh", idx, pred)
        data, pred, idx = adpcm_encode(x[i:i + block * 2], pred, idx)
        out += data
    return bytes(out)


class FakeOpenWebRX:
    def __init__(self, center=14_100_000, samp_rate=250_000, clients=1, audio_compression="none", speed=4.0,
                 audio=None, peaks=((14_083_000, 30.0), (14_120_000, 20.0))):
        from websockets.sync.server import serve
        self.center, self.sr, self.clients, self.ac, self.speed = center, samp_rate, clients, audio_compression, speed
        if audio is None:  # random traffic, like real RTTY: a short looped text puts lines at its repeat rates
            rng = np.random.default_rng(7)
            words = ["".join(rng.choice(list("ABCDEFGHIJKLMNOPRSTUVWXYZ"), rng.integers(2, 7))) for _ in range(60)]
            # random words with the callsign every few words, so any 15 s window carries one
            text = " ".join(w + (" DE W1AW" if i % 4 == 3 else "") for i, w in enumerate(words))
            audio = gen.rtty(text) * 1.5
        self.audio = audio
        self.peaks = peaks
        self.dsp: list[dict] = []
        self._srv = serve(self._handler, "127.0.0.1", 0, max_size=2**23)
        self.port = self._srv.socket.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def close(self):
        self._srv.shutdown()

    def _fft_row(self, rng):
        n = 1024
        f = self.center - self.sr / 2 + (np.arange(n) + 0.5) * self.sr / n
        row = -110 + 2 * rng.standard_normal(n)
        for pf, snr in self.peaks:
            row = np.maximum(row, -110 + snr - 0.5 * ((f - pf) / 600) ** 2)
        return row.astype("<f4")

    def _handler(self, ws):
        rng = np.random.default_rng(0)
        ws.recv()  # SERVER DE CLIENT
        ws.send("CLIENT DE SERVER server=openwebrx version=v1.2.131")
        ws.send(json.dumps({"type": "config", "value": {"audio_compression": self.ac, "fft_compression": "none",
                                                        "max_clients": 5, "fft_size": 1024}}))
        ws.send(json.dumps({"type": "profiles", "value": [{"id": "sdr|20m", "name": "20m"}, {"id": "sdr|40m", "name": "40m"}]}))
        ws.send(json.dumps({"type": "clients", "value": self.clients}))
        ws.send(json.dumps({"type": "config", "value": {"center_freq": self.center, "samp_rate": self.sr,
                                                        "start_freq": self.center, "start_mod": "usb"}}))
        pos, chunk = 0, 1200  # 0.1 s of audio per frame
        stream = adpcm_sync_stream(np.tile(self.audio, 8)) if self.ac == "adpcm" else None
        bpos = 0
        try:
            while True:
                try:
                    m = ws.recv(timeout=0.1 / self.speed)
                    if isinstance(m, str) and m.startswith("{"):
                        d = json.loads(m)
                        if d.get("type") == "dspcontrol" and d.get("params"):
                            self.dsp.append(d["params"])
                except TimeoutError:
                    pass
                ws.send(b"\x01" + self._fft_row(rng).tobytes())
                if stream is not None:
                    ws.send(b"\x02" + stream[bpos:bpos + chunk // 2])
                    bpos = (bpos + chunk // 2) % (len(stream) - chunk)
                else:
                    a = self.audio[np.arange(pos, pos + chunk) % len(self.audio)]
                    ws.send(b"\x02" + (np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())
                    pos += chunk
                ws.send(json.dumps({"type": "smeter", "value": 1e-7}))
        except Exception:
            return
