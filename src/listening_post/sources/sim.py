"""Synthetic wideband I/Q source with a labelled scene, 8-bit ADC model, tuner gain and spurs.

Deterministic: virtual time advances only with samples generated, noise uses a fixed seed.
The scene doubles as ground truth for scan/classify tests (SPEC §10).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal as sps

from listening_post.sim import generators as gen
from listening_post.sources.base import Capabilities, Source

AUDIO_RATE = gen.RATE
RTL_GAINS = [0.0, 0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7, 16.6, 19.7, 20.7, 22.9, 25.4, 28.0, 29.7,
             32.8, 33.8, 36.4, 37.2, 38.6, 40.2, 42.1, 43.4, 43.9, 44.5, 48.0, 49.6]


@dataclass
class SimSignal:
    freq_hz: float
    kind: str  # carrier | cw | am | nfm | wfm | usb | lsb | ook | fsk | psk | ofdm | chirp
    level_db: float  # antenna-referred power, dB (0 dB tuner gain → dBFS)
    content: str = "tone:1000"  # audio content: tone:<hz> | speech | cw:<text> | rtty:<text> | psk31:<text> | afsk1200 | aprs:SRC>DST:info | wav:<path> | silence
    period_s: float = 0.0  # 0 = continuous
    on_s: float = 0.0
    deviation_hz: float = 2500.0  # FM deviation (nfm); wfm uses 75 kHz
    label: str = ""  # ground-truth label for tests
    # direct digital modulation (kind fsk / psk / ofdm / chirp)
    symbol_rate: float = 0.0  # fsk/psk symbols per second; chirp: bandwidth Hz
    levels: int = 2  # fsk tones or psk order; ofdm subcarriers; chirp spreading factor
    spacing_hz: float = 0.0  # fsk: tone spacing; ofdm: subcarrier spacing
    cp: float = 0.25  # ofdm cyclic prefix fraction
    seed: int = 1
    _audio: np.ndarray | None = field(default=None, repr=False)
    _phase: float = field(default=0.0, repr=False)

    def audio(self) -> np.ndarray:
        if self._audio is None:
            self._audio = _make_audio(self.content)
        return self._audio


def _make_audio(content: str) -> np.ndarray:
    kind, _, arg = content.partition(":")
    if kind == "tone":
        f = float(arg or 1000)
        return np.sin(2 * np.pi * f * np.arange(AUDIO_RATE) / AUDIO_RATE).astype(np.float32) * 0.8
    if kind == "speech":
        return gen.pseudo_speech(8.0, seed=int(arg or 0))
    if kind == "cw":
        return gen.cw(arg or "CQ CQ DE N0CALL K", 20) * 1.6
    if kind == "rtty":
        return gen.rtty(arg or "RYRYRY CQ DE N0CALL K") * 1.6
    if kind == "psk31":
        return gen.psk31(arg or "cq cq de n0call k") * 1.6
    if kind == "aprs":  # aprs:SRC>DST:info  → one valid AX.25 UI frame per loop
        head, _, info = arg.partition(":")
        src_call, _, dst = head.partition(">")
        return gen.afsk1200_packet(gen.ax25_frame(src_call or "N0CALL", dst or "APRS", info or "!4000.00N/10500.00W-test"))
    if kind == "afsk1200":
        return gen.afsk1200_bits(seed=int(arg or 0)) * 0.8
    if kind == "wav":
        import wave
        with wave.open(arg) as w:
            assert w.getframerate() == AUDIO_RATE and w.getsampwidth() == 2
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
        return x / max(1e-6, float(np.max(np.abs(x)))) * 0.8
    if kind == "silence":
        return np.zeros(AUDIO_RATE, dtype=np.float32)
    raise ValueError(f"unknown sim content {content!r}")


def _sample_audio(a: np.ndarray, t: np.ndarray) -> np.ndarray:
    pos = (t * AUDIO_RATE) % len(a)
    i0 = np.floor(pos).astype(np.int64)
    frac = pos - i0
    return a[i0] * (1 - frac) + a[(i0 + 1) % len(a)] * frac


def default_scene() -> list[SimSignal]:
    fix = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "ft8" / "191111_110130.wav"
    scene = [
        SimSignal(99_500_000, "wfm", -9, "speech:3", label="broadcast_fm"),
        SimSignal(98_100_000, "wfm", -48, "speech:4", label="broadcast_fm"),
        SimSignal(146_520_000, "nfm", -62, "speech:1", period_s=20, on_s=9, label="analog_voice"),
        SimSignal(144_390_000, "nfm", -64, "aprs:W1AW-9>APRS:!4140.00N/07240.00W>sim beacon", deviation_hz=3000, label="aprs"),
        SimSignal(145_000_000, "carrier", -70, label="carrier"),
        SimSignal(162_550_000, "nfm", -60, "speech:2", label="analog_voice"),
        SimSignal(433_920_000, "ook", -58, period_s=4, on_s=0.4, label="ism_ook"),
        SimSignal(7_030_000, "cw", -78, "cw:CQ CQ DE W1AW W1AW K", label="cw"),
        SimSignal(7_043_000, "usb", -80, "rtty:RYRYRY CQ DE W1AW K", label="rtty"),
        SimSignal(7_200_000, "lsb", -76, "speech:5", label="analog_voice"),
    ]
    if fix.exists():
        scene.append(SimSignal(7_074_000, "usb", -74, f"wav:{fix}", label="ft8"))
    return scene


class SimSource(Source):
    """Simulated RTL-SDR-like receiver."""

    def __init__(self, scene: list[SimSignal] | None = None, sample_rate: int = 2_400_000, seed: int = 0,
                 noise_db: float = -62.0, spurs: bool = True, adc_bits: int = 8, center_hz: int = 100_000_000,
                 start_s: float = 1.0):
        super().__init__()
        self.scene = default_scene() if scene is None else scene
        self.fs = sample_rate
        self.noise_db = noise_db
        self.spurs = spurs
        self.adc_bits = adc_bits
        self._rng = np.random.default_rng(seed)
        # virtual sample clock; starts past the scene's lead-in silences so short captures see content
        self._t = int(start_s * sample_rate)
        self.center_hz = center_hz
        self.gain_db = 29.7
        self.caps = Capabilities(kind="sim", provides_iq=True, provides_audio=False, provides_wideband_fft=False,
                                 sample_rate=sample_rate, min_hz=0, max_hz=1_766_000_000,
                                 gain_steps_db=RTL_GAINS, has_dc_spike=True,
                                 notes=["synthetic scene; levels antenna-referred; 8-bit ADC model"])

    def open(self) -> None:
        import time
        self.opened_at = time.time()

    def close(self) -> None:
        pass

    def tune(self, center_hz: int) -> int:
        self.center_hz = int(center_hz)
        return self.center_hz

    def set_gain(self, gain_db: float | None) -> float | None:
        self.gain_db = None if gain_db is None else self.nearest_gain(gain_db)
        return self.gain_db

    def clock(self) -> float:
        return self._t / self.fs

    def wait_until(self, t: float) -> None:
        self._t = max(self._t, int(round(t * self.fs)))  # virtual time: skip ahead without rendering

    @property
    def realtime(self) -> bool:
        return False

    def spur_freqs(self) -> list[float]:
        return [k * 28_800_000 for k in range(1, 62)] if self.spurs else []

    def capture_iq(self, n: int, timeout_s: float = 10.0) -> np.ndarray:
        fs, fc = self.fs, self.center_hz
        t = (self._t + np.arange(n)) / fs
        self._t += n
        x = np.zeros(n, dtype=np.complex128)
        half = fs / 2
        for s in self.scene:
            off = s.freq_hz - fc
            bw = 120_000 if s.kind == "wfm" else 10_000
            if abs(off) > half + bw:
                continue
            x += self._render(s, t, off)
        # noise_db is total power over 2.4 MHz; keep the density fixed when the sample rate differs
        noise_amp = 10 ** (self.noise_db / 20) * np.sqrt(fs / 2_400_000) / np.sqrt(2)
        x += noise_amp * (self._rng.standard_normal(n) + 1j * self._rng.standard_normal(n))
        g = 10 ** ((self.gain_db if self.gain_db is not None else 29.7) / 20)
        x *= g
        for f in self.spur_freqs():
            if abs(f - fc) < half:
                x += 10 ** (-48 / 20) * np.exp(2j * np.pi * (f - fc) * t)
        if self.caps.has_dc_spike:
            x += 10 ** (-40 / 20) * (1 + 0.5j)
        if self.adc_bits:
            q = 2 ** (self.adc_bits - 1) - 0.5
            i = np.clip(np.round(x.real * q + 127.5), 0, 255)
            qq = np.clip(np.round(x.imag * q + 127.5), 0, 255)
            self.last_clip_ratio = float(np.mean((i <= 0) | (i >= 255) | (qq <= 0) | (qq >= 255)))
            x = ((i - 127.5) + 1j * (qq - 127.5)) / q
        return x.astype(np.complex64)

    def _render(self, s: SimSignal, t: np.ndarray, off: float) -> np.ndarray:
        amp = 10 ** (s.level_db / 20)
        gate = np.ones_like(t)
        if s.period_s > 0:
            gate = (np.mod(t, s.period_s) < s.on_s).astype(np.float64)
            if not gate.any():
                return np.zeros(len(t), dtype=np.complex128)
        lo = np.exp(2j * np.pi * off * t)
        if s.kind == "carrier":
            return amp * gate * lo
        if s.kind == "ook":
            bits = (np.mod(np.floor(t * 2000), 3) != 0).astype(np.float64)  # 500 µs pulses
            return amp * gate * bits * lo
        a = _sample_audio(s.audio(), t)
        if s.kind == "cw":
            env_a = s.__dict__.get("_env")
            if env_a is None:
                env_a = np.abs(sps.hilbert(s.audio())).astype(np.float32)
                s.__dict__["_env"] = env_a
            env = _sample_audio(env_a, t)
            return amp * gate * np.clip(env / 0.8, 0, 1) * lo
        if s.kind == "am":
            return amp * gate * (1 + 0.7 * a) * lo
        if s.kind in ("nfm", "wfm"):
            dev = 75_000 if s.kind == "wfm" else s.deviation_hz
            dphi = 2 * np.pi * dev * a / self.fs
            ph = s._phase + np.cumsum(dphi)
            s._phase = float(ph[-1] % (2 * np.pi))
            return amp * gate * np.exp(1j * ph) * lo
        if s.kind in ("usb", "lsb"):
            an = s.__dict__.get("_analytic")
            if an is None:
                an = sps.hilbert(s.audio()).astype(np.complex64)
                s.__dict__["_analytic"] = an
            c = _sample_audio(an.real, t) + 1j * _sample_audio(an.imag, t)
            if s.kind == "lsb":
                c = np.conj(c)
            return amp * gate * c * lo
        if s.kind in ("fsk", "psk", "ofdm", "chirp"):
            return amp * gate * _digital(s, t, self.fs) * lo
        raise ValueError(f"unknown sim signal kind {s.kind}")


_SYMS: dict[int, np.ndarray] = {}


def _symbols(seed: int, idx: np.ndarray, m: int) -> np.ndarray:
    """Deterministic pseudo-random symbols 0..m-1 for absolute symbol indices."""
    tab = _SYMS.get(seed)
    if tab is None:
        tab = _SYMS[seed] = np.random.default_rng(1000 + seed).integers(0, 1 << 30, 1 << 16)
    return tab[np.asarray(idx, dtype=np.int64) % len(tab)] % m


def _rc_pulse(tau: np.ndarray, alpha: float) -> np.ndarray:
    """Raised-cosine pulse, tau in symbol periods."""
    den = 1 - (2 * alpha * tau) ** 2
    safe = np.abs(den) > 1e-8
    out = np.sinc(tau) * np.where(safe, np.cos(np.pi * alpha * tau) / np.where(safe, den, 1), np.pi / 4)
    return out


def _digital(s: SimSignal, t: np.ndarray, fs: float) -> np.ndarray:
    """Complex baseband for direct digital modulations, continuous across captures."""
    if s.kind == "fsk":
        # m-level CPFSK; levels symmetric around 0, adjacent tones spacing_hz apart; light smoothing
        rate, m = s.symbol_rate, s.levels
        k = np.floor(t * rate).astype(np.int64)
        lv = _symbols(s.seed, k, m) - (m - 1) / 2
        f = lv * s.spacing_hz
        n = max(1, int(fs / rate / 4))
        if n > 1:
            f = np.convolve(np.concatenate([np.full(n, f[0]), f]), np.ones(n) / n, mode="same")[n:]
        ph = s._phase + np.cumsum(2 * np.pi * f / fs)
        s._phase = float(ph[-1] % (2 * np.pi))
        return np.exp(1j * ph)
    if s.kind == "psk":
        # raised-cosine pulses (α = 0.35) summed over ±4 neighbouring symbols: realistic occupied bandwidth
        rate, m = s.symbol_rate, s.levels
        x = t * rate
        k = np.floor(x).astype(np.int64)
        frac = x - k
        rot = np.pi / m if m == 4 else 0.0
        out = np.zeros(len(t), dtype=np.complex128)
        for j in range(-4, 5):
            c = np.exp(1j * (2 * np.pi * _symbols(s.seed, k + j, m) / m + rot))
            out += c * _rc_pulse(frac - j, 0.35)
        return out
    if s.kind == "ofdm":
        n, df = s.levels, s.spacing_hz
        tu = 1 / df
        tsym = tu * (1 + s.cp)
        k = np.floor(t / tsym).astype(np.int64)
        tau = t - k * tsym - s.cp * tu  # negative inside the cyclic prefix: periodic extension
        out = np.zeros(len(t), dtype=np.complex128)
        for c in range(n):
            fc = (c - (n - 1) / 2) * df
            d = np.exp(1j * (np.pi / 2 * _symbols(s.seed + c, k, 4) + np.pi / 4))
            out += d * np.exp(2j * np.pi * fc * tau)
        return out / np.sqrt(n)
    if s.kind == "chirp":
        bw, sf = s.symbol_rate, s.levels
        T = (1 << sf) / bw
        k = np.floor(t / T).astype(np.int64)
        v = _symbols(s.seed, k, 1 << sf) / (1 << sf)
        f = -bw / 2 + bw * np.mod((t - k * T) / T + v, 1.0)
        ph = s._phase + np.cumsum(2 * np.pi * f / fs)
        s._phase = float(ph[-1] % (2 * np.pi))
        return np.exp(1j * ph)
    raise ValueError(s.kind)
