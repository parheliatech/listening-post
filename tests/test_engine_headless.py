"""Simulator client → DSPEngine runs headless and the spectrum shows the simulator's signals."""
import time

import numpy as np

from listening_post._vendor.omnisdr.core.models import DemodMode, ServerInfo, SDRProtocol
from listening_post._vendor.omnisdr.core.ring_buffer import LockFreeRingBuffer
from listening_post._vendor.omnisdr.dsp.engine import DSPEngine
from listening_post._vendor.omnisdr.network import create_sdr_client

FFT = 2048
RATE = 256_000


def test_simulator_through_engine_produces_audio_and_expected_peaks():
    iq_buf = LockFreeRingBuffer(capacity=1 << 20, dtype=np.complex64)
    audio_buf = LockFreeRingBuffer(capacity=192_000, dtype=np.float32)
    engine = DSPEngine(iq_buf, audio_buf, audio_rate=48_000, fft_size=FFT)
    engine.config.mode = DemodMode.AM
    client = create_sdr_client(SDRProtocol.SIMULATOR, iq_buf, engine)
    client.connect(ServerInfo(name="sim", protocol=SDRProtocol.SIMULATOR))
    engine.start()
    try:
        client.set_frequency(7_125_000)  # VFO on the AM carrier at +25 kHz
        deadline = time.monotonic() + 10
        while engine.fft_seq < 40 and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.5)
        spec = engine.latest_fft_db.copy()
        audio = audio_buf.read_up_to(10**9)
    finally:
        engine.stop()
        client.disconnect()

    assert engine.fft_seq >= 40
    assert len(audio) > 0 and np.isfinite(audio).all()

    hz_per_bin = RATE / FFT
    floor = np.median(spec)

    def level(offset_hz, half_width_bins=4):
        i = FFT // 2 + int(round(offset_hz / hz_per_bin))
        return float(spec[i - half_width_bins : i + half_width_bins + 1].max() - floor)

    for name, off in [("AM carrier", 25_000), ("NFM", 62_000), ("USB tone", -38_000 + 800)]:
        assert level(off) > 15, f"{name} at {off:+} Hz not above floor: {level(off):.1f} dB"
    assert level(-90_000) < 6, "unexpected energy in an empty part of the simulator spectrum"
