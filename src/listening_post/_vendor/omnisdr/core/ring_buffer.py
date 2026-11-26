from __future__ import annotations

import numpy as np


class LockFreeRingBuffer:
    """
    Buffer circular SPSC (Single-Producer, Single-Consumer) sin locks.

    Diseñado para transferir bloques NumPy (I/Q complex64 o audio float32)
    entre los hilos de Red -> DSP -> Audio sin contención de mutex.
    """

    def __init__(self, capacity: int, dtype: np.dtype = np.complex64) -> None:
        self._capacity = int(capacity)
        self._buffer = np.zeros(self._capacity, dtype=dtype)
        self._dtype = np.dtype(dtype)
        # Índices monótonos; en CPython la asignación de int es atómica.
        self._write_idx = 0
        self._read_idx = 0
        self.dropped_samples = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    def available_read(self) -> int:
        return max(0, self._write_idx - self._read_idx)

    def available_write(self) -> int:
        return max(0, self._capacity - (self._write_idx - self._read_idx))

    def fill_ratio(self) -> float:
        return min(1.0, self.available_read() / max(1, self._capacity))

    def clear(self) -> None:
        self._read_idx = self._write_idx

    def write(self, data: np.ndarray) -> int:
        """Escribe muestras en el buffer. Si no caben todas, descarta las más viejas."""
        n = len(data)
        if n == 0:
            return 0
        if n >= self._capacity:
            data = data[-self._capacity :]
            n = self._capacity

        free = self.available_write()
        if n > free:
            overflow = n - free
            self._read_idx += overflow
            self.dropped_samples += overflow

        w_pos = self._write_idx % self._capacity
        first = min(n, self._capacity - w_pos)
        self._buffer[w_pos : w_pos + first] = data[:first]
        rem = n - first
        if rem > 0:
            self._buffer[:rem] = data[first:]

        self._write_idx += n
        return n

    def read(self, count: int) -> np.ndarray | None:
        """Lee exactamente `count` muestras si están disponibles; si no, retorna None."""
        if self.available_read() < count:
            return None
        return self._read_unchecked(count)

    def read_up_to(self, max_count: int) -> np.ndarray:
        """Lee hasta `max_count` muestras disponibles sin bloquear."""
        avail = min(self.available_read(), max_count)
        if avail <= 0:
            return np.empty(0, dtype=self._dtype)
        return self._read_unchecked(avail)

    def _read_unchecked(self, count: int) -> np.ndarray:
        r_pos = self._read_idx % self._capacity
        first = min(count, self._capacity - r_pos)
        out = np.empty(count, dtype=self._dtype)
        out[:first] = self._buffer[r_pos : r_pos + first]
        rem = count - first
        if rem > 0:
            out[first:] = self._buffer[:rem]
        self._read_idx += count
        return out
