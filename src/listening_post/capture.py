"""Turning a station into a channel: pick a centre, stream I/Q without gaps, decimate on the fly,
demodulate to audio. Long captures (an FT8 slot at 2.4 MS/s is ~290 MB of I/Q) never exist at
the full rate; each chunk is mixed and decimated as it arrives."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import signal as sps

from listening_post import dsp
from listening_post.errors import BadParam, CapabilityMissing
from listening_post.sources.base import Source

DC_OFFSET_HZ = 200_000  # keep wanted signals off the RTL DC spike


class StreamDecimator:
    """Mix `offset_hz` to DC and decimate by an integer factor, chunk by chunk, with no seams.

    Overlap-discard around `resample_poly`: each step filters [carry | chunk] and emits only the
    outputs whose filter support lies inside the buffer; the tail becomes the next carry. The
    mixer phase follows the absolute sample index, so it is continuous across chunks."""

    HALF = 10  # resample_poly's default half-length, in output samples

    def __init__(self, fs: float, offset_hz: float, min_out_rate: float):
        self.fs = float(fs)
        self.offset = float(offset_hz)
        self.D = max(1, int(fs // min_out_rate))
        self.out_rate = self.fs / self.D
        self._n = 0
        self._pending = np.zeros(0, dtype=np.complex64)
        self._carry = np.zeros(2 * self.HALF * self.D, dtype=np.complex64)

    def feed(self, x: np.ndarray) -> np.ndarray:
        n = np.arange(self._n, self._n + len(x), dtype=np.float64)
        self._n += len(x)
        mixed = (x * np.exp(-2j * np.pi * self.offset / self.fs * n)).astype(np.complex64)
        if self.D == 1:
            return mixed
        mixed = np.concatenate([self._pending, mixed])
        usable = len(mixed) - len(mixed) % self.D
        self._pending = mixed[usable:]
        if usable == 0:
            return np.zeros(0, dtype=np.complex64)
        buf = np.concatenate([self._carry, mixed[:usable]])
        y = sps.resample_poly(buf, 1, self.D)
        self._carry = buf[-2 * self.HALF * self.D:]
        return y[self.HALF:len(y) - self.HALF].astype(np.complex64)

    def flush(self) -> np.ndarray:
        if self.D == 1:
            return np.zeros(0, dtype=np.complex64)
        pad = np.zeros(2 * self.HALF * self.D - len(self._pending) % self.D, dtype=np.complex64)
        # feed() mixes its input; zeros stay zero, so the phase bookkeeping does not matter here
        return self.feed(pad)


@dataclass
class Channel:
    bb: np.ndarray  # complex baseband, wanted frequency at 0 Hz
    rate: float
    rf_hz: int  # RF frequency at baseband 0 Hz
    center_hz: int  # source centre during the capture
    t_start: float  # source clock at the first sample
    clip_ratio: float
    gain_db: float | None


def choose_center(src: Source, lo_hz: float, hi_hz: float) -> int:
    """Centre to use for a channel spanning [lo, hi]. Keeps the current centre when it already
    covers the channel (away from the DC spike); otherwise retunes."""
    fs = src.caps.sample_rate
    half = fs * src.caps.usable_fraction / 2
    mid = (lo_hz + hi_hz) / 2
    guard = max(2_000, 0.15 * (hi_hz - lo_hz)) if src.caps.has_dc_spike else 0  # DC spike + filter skirt

    def covers(c: float) -> bool:
        return c - half <= lo_hz and hi_hz <= c + half and not (lo_hz - guard <= c <= hi_hz + guard)

    if covers(src.center_hz) or not src.caps.retunable:
        if not src.caps.retunable and not (src.center_hz - fs / 2 <= lo_hz and hi_hz <= src.center_hz + fs / 2):
            raise BadParam(f"{lo_hz:.0f}–{hi_hz:.0f} Hz is outside this fixed-centre source "
                           f"({src.center_hz - fs / 2:.0f}–{src.center_hz + fs / 2:.0f} Hz)")
        return src.center_hz
    if src.caps.has_dc_spike:
        off = min(DC_OFFSET_HZ, half - (hi_hz - lo_hz) / 2 - 1_000) if half > 50_000 else (hi_hz - lo_hz)
        return int(round(mid + max(off, (hi_hz - lo_hz) / 2 + guard)))
    return int(round(mid))


def capture_channel(src: Source, rf_hz: float, span_hz: float, duration_s: float, *,
                    min_rate: float = 24_000, job=None) -> Channel:
    """Capture `duration_s` of a channel centred on `rf_hz`, at least `span_hz` wide."""
    if not src.caps.provides_iq:
        raise CapabilityMissing(f"{src.caps.kind} does not provide I/Q")
    if duration_s <= 0 or duration_s > 120:
        raise BadParam("duration must be in (0, 120] s")
    lo, hi = rf_hz - span_hz / 2, rf_hz + span_hz / 2
    if not (src.caps.min_hz <= lo and hi <= src.caps.max_hz):
        raise BadParam(f"{rf_hz:.0f} Hz is outside this source's coverage ({src.caps.min_hz}–{src.caps.max_hz} Hz)")
    center = choose_center(src, lo, hi)
    if center != src.center_hz:
        src.tune(center)
    fs = src.caps.sample_rate
    dec = StreamDecimator(fs, rf_hz - src.center_hz, max(min_rate, span_hz * 1.25))
    total = int(round(duration_s * fs))
    chunk = max(dec.D * 256, int(fs * 0.25) // dec.D * dec.D)
    t0 = src.clock()
    parts, clips, got = [], [], 0
    for x in src.stream_iq(total, chunk):
        parts.append(dec.feed(x))
        clips.append(src.last_clip_ratio)
        got += len(x)
        if job is not None:
            job.report(got / total * 0.9, f"capturing {got / fs:.1f}/{duration_s:.1f} s")
    parts.append(dec.flush())
    bb = np.concatenate(parts)[: int(round(got / dec.D))]
    return Channel(bb, dec.out_rate, int(round(rf_hz)), src.center_hz, t0, float(max(clips) if clips else 0.0),
                   src.gain_db)


def channel_audio(ch: Channel, mode: str, bw_hz: float | None = None, out_rate: int = dsp.AUDIO_RATE) -> np.ndarray:
    """Demodulate a channel captured at its dial/carrier frequency."""
    return dsp.to_audio(ch.bb, ch.rate, 0.0, mode, bw_hz=bw_hz, out_rate=out_rate)


def audio_span(mode: str, bw_hz: float | None) -> tuple[float, float]:
    """RF span of interest relative to the dial for a mode: (low, high) Hz."""
    mode = mode.lower()
    bw = bw_hz or dsp.DEFAULT_BW.get(mode, 10_000)
    if mode == "usb":
        return 0.0, bw + 300
    if mode == "lsb":
        return -(bw + 300), 0.0
    return -bw / 2, bw / 2


def capture_audio(src: Source, dial_hz: float, mode: str, duration_s: float, *, bw_hz: float | None = None,
                  job=None) -> tuple[np.ndarray, Channel | None]:
    """Demodulated 12 kHz audio for `mode` at `dial_hz`; uses the source's own audio if it has no I/Q."""
    if not src.caps.provides_iq:
        if not src.caps.provides_audio:
            raise CapabilityMissing(f"{src.caps.kind} provides neither I/Q nor audio")
        # the server demodulates: tell it the mode/passband, then the dial
        lo, hi = audio_span(mode, bw_hz)
        src.set_mode(mode, int(lo if mode.lower() != "usb" else 0), int(hi))
        if src.caps.retunable:
            src.tune(int(round(dial_hz)))
        n = int(duration_s * src.caps.sample_rate)
        a = src.capture_audio(n, timeout_s=duration_s + 10)
        if src.caps.sample_rate != dsp.AUDIO_RATE:
            a = sps.resample_poly(a, *dsp._ratio(dsp.AUDIO_RATE, src.caps.sample_rate)).astype(np.float32)
        return a, None
    lo, hi = audio_span(mode, bw_hz)
    # capture centred on the dial with room for the passband on both sides; demod picks the sideband
    span = 2 * max(abs(lo), abs(hi)) + 1_000
    min_rate = 240_000 if mode.lower() == "wfm" else 24_000
    ch = capture_channel(src, dial_hz, span, duration_s, min_rate=min_rate, job=job)
    return channel_audio(ch, mode, bw_hz), ch


def next_slot(src: Source, period_s: float, lead_s: float = 0.5) -> float:
    """Start time (source clock) for a capture that covers the next whole slot of `period_s`."""
    now = src.clock()
    start = math.ceil((now + lead_s) / period_s) * period_s - lead_s
    return start


# ----------------------------------------------------------------------------------- several channels at once

def usable_span(src: Source) -> float:
    return src.caps.sample_rate * src.caps.usable_fraction


def center_for_group(src: Source, ranges: list[tuple[float, float]]) -> int | None:
    """A source centre that covers every [lo, hi] range at once with the DC spike outside all of them,
    or None if the group does not fit. Tries the current centre, then gaps between channels, then
    just outside either end."""
    half = usable_span(src) / 2
    lo, hi = min(r[0] for r in ranges), max(r[1] for r in ranges)
    guard = 2_000 if src.caps.has_dc_spike else 0

    def ok(c: float) -> bool:
        if c - half > lo or c + half < hi:
            return False
        return not guard or all(not (a - guard <= c <= b + guard) for a, b in ranges)

    if not src.caps.retunable:
        return src.center_hz if ok(src.center_hz) else None
    cands = [src.center_hz, (lo + hi) / 2]
    srt = sorted(ranges)
    for (a0, a1), (b0, b1) in zip(srt, srt[1:]):
        if b0 - a1 > 2 * guard:
            cands.append((a1 + b0) / 2)  # DC spike in the gap between two channels
    cands += [lo - guard - 1_000, hi + guard + 1_000, (lo + hi) / 2 + DC_OFFSET_HZ, (lo + hi) / 2 - DC_OFFSET_HZ]
    # prefer the centre closest to the middle (least filter roll-off at the edges)
    for c in sorted(cands, key=lambda c: abs(c - (lo + hi) / 2)):
        if ok(c):
            return int(round(c))
    return None


def capture_channels(src: Source, chans: list[tuple[float, float, float]], duration_s: float, *, center: int,
                     job=None) -> list[Channel]:
    """One I/Q stream, many channels: chans = [(rf_hz, span_hz, min_rate)]. Every channel gets its
    own seam-free decimator fed from the same samples, so N signals cost one capture."""
    if not src.caps.provides_iq:
        raise CapabilityMissing(f"{src.caps.kind} does not provide I/Q")
    if center != src.center_hz:
        src.tune(center)
    fs = src.caps.sample_rate
    decs = [StreamDecimator(fs, rf - src.center_hz, max(mr, sp * 1.25)) for rf, sp, mr in chans]
    total = int(round(duration_s * fs))
    dmax = max(d.D for d in decs)
    chunk = max(dmax * 256, int(fs * 0.25) // dmax * dmax)
    t0 = src.clock()
    parts: list[list[np.ndarray]] = [[] for _ in decs]
    clips, got = [], 0
    for x in src.stream_iq(total, chunk):
        for d, pl in zip(decs, parts):
            pl.append(d.feed(x))
        clips.append(src.last_clip_ratio)
        got += len(x)
        if job is not None:
            job.report(got / total * 0.8, f"capturing {len(chans)} channel(s): {got / fs:.1f}/{duration_s:.1f} s")
    out = []
    for (rf, _sp, _mr), d, pl in zip(chans, decs, parts):
        pl.append(d.flush())
        bb = np.concatenate(pl)[: int(round(got / d.D))]
        out.append(Channel(bb, d.out_rate, int(round(rf)), src.center_hz, t0, float(max(clips) if clips else 0.0),
                           src.gain_db))
    return out
