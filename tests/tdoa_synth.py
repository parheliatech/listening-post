"""Synthetic multi-receiver captures for the TDoA solver: one transmitter, exact propagation delays."""
import numpy as np

from listening_post import tdoa
from listening_post.geo import distance_km


def make(tx, rxs, *, freq_hz=7_850_000, seconds=12.0, snr_db=15.0, seed=0, model_jitter_s=0.0):
    rng = np.random.default_rng(seed)
    rate = 12_000.0
    n = int(seconds * rate) + 4000
    # AM-like source: noisy envelope band-limited to ~3 kHz (voice/ticks-like), with a carrier
    mod = np.convolve(rng.standard_normal(n), np.hanning(9) / 4, mode="same")
    src = (1 + 0.6 * mod / np.std(mod)).astype(np.complex128)
    caps = []
    t_tx = 1000.0  # GPS time of src[0]
    for k, (lat, lon) in enumerate(rxs):
        d = distance_km(tx, (lat, lon))
        delay = float(tdoa.path_delay_s(np.array([d]), freq_hz < 30e6)[0]) + rng.normal(0, model_jitter_s)
        r_rate = rate * (1 + rng.normal(0, 3e-5))  # each Kiwi's own ADC-derived rate
        t0 = t_tx + 0.1 + rng.uniform(0, 0.05)  # receivers start at slightly different times
        m = int(seconds * r_rate)
        t = t0 + np.arange(m) / r_rate - delay - t_tx  # source time seen at each sample
        x = np.interp(t * rate, np.arange(n), src.real) + 0j
        x = x * np.exp(1j * rng.uniform(0, 6.28))
        noise = (rng.standard_normal(m) + 1j * rng.standard_normal(m)) * np.std(x) * 10 ** (-snr_db / 20) / np.sqrt(2)
        caps.append(tdoa.RxCapture(f"http://rx{k}.example:8073", lat, lon, (x + noise).astype(np.complex64), t0, r_rate,
                                   0.03, 1.0, 1, f"rx{k}"))
    return caps
