from __future__ import annotations

import numpy as np

# Tablas estándar IMA-ADPCM usadas por KiwiSDR y OpenWebRX
_INDEX_TABLE = (-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8)
_STEP_TABLE = (
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17,
    19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
    130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
    337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
    876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
    5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
)


class ImaAdpcmDecoder:
    """Decodificador IMA-ADPCM con estado persistente entre paquetes."""

    def __init__(self) -> None:
        self.predictor: int = 0
        self.step_index: int = 0

    def reset(self, predictor: int = 0, step_index: int = 0) -> None:
        self.predictor = max(-32768, min(32767, int(predictor)))
        self.step_index = max(0, min(88, int(step_index)))

    def decode(self, payload: bytes) -> np.ndarray:
        """Decodifica bytes ADPCM (2 muestras por byte) a float32 [-1.0, 1.0]."""
        out = np.empty(len(payload) * 2, dtype=np.float32)
        pred = self.predictor
        idx = self.step_index
        step_table = _STEP_TABLE
        idx_table = _INDEX_TABLE

        pos = 0
        for byte in payload:
            for nibble in (byte & 0x0F, (byte >> 4) & 0x0F):
                step = step_table[idx]
                diff = step >> 3
                if nibble & 1:
                    diff += step >> 2
                if nibble & 2:
                    diff += step >> 1
                if nibble & 4:
                    diff += step
                if nibble & 8:
                    pred -= diff
                else:
                    pred += diff

                if pred > 32767:
                    pred = 32767
                elif pred < -32768:
                    pred = -32768

                idx += idx_table[nibble]
                if idx < 0:
                    idx = 0
                elif idx > 88:
                    idx = 88

                out[pos] = pred / 32768.0
                pos += 1

        self.predictor = pred
        self.step_index = idx
        return out
