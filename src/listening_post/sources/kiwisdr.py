"""KiwiSDR source: WebSocket SND stream in I/Q mode with GPS timestamps, plus the W/F waterfall stream.

Written from the KiwiSDR client protocol (as used by jks-prv/kiwiclient), not from
OmniSDR's audio-only client. One SND connection per station; the waterfall is opened
on demand with the same session timestamp so it shares the station's channel.
"""
from __future__ import annotations

import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from urllib.parse import urlparse

import numpy as np

from listening_post.errors import BadParam, EtiquetteLimit, UpstreamUnavailable
from listening_post.sources.base import Capabilities, SampleRing, Source

IQ_RATE_NOMINAL = 12_000
WF_BINS = 1024
FULL_SPAN_HZ = 30_000_000


@dataclass
class GpsStamp:
    write_index: int  # ring write index of the first sample in this frame
    n: int  # samples in frame
    gpssec: int
    gpsnsec: int
    last_solution: int  # seconds since the last GPS fix (255 = never)

    @property
    def time(self) -> float:
        return self.gpssec + self.gpsnsec * 1e-9


def parse_endpoint(url: str | None, host: str | None, port: int | None) -> tuple[str, int, bool]:
    if url:
        u = urlparse(url if "://" in url else f"http://{url}")
        secure = u.scheme in ("https", "wss")
        # proxy.kiwisdr.com redirects HTTP :80 to :8073; websockets are served on 8073 directly
        hostname = u.hostname or ""
        port = u.port if u.port and not (hostname.endswith("proxy.kiwisdr.com") and u.port == 80) else 8073
        return hostname, (443 if secure and not u.port else port), secure
    if not host:
        raise BadParam("kiwisdr needs url or host")
    return host, int(port or 8073), False


class _KiwiSocket:
    """One KiwiSDR websocket (SND or W/F) with message parsing and keepalive."""

    def __init__(self, host: str, port: int, secure: bool, stream: str, ts: int, password: str, ident: str):
        from websockets.sync.client import connect

        self.host, self.port, self.stream = host, port, stream
        scheme = "wss" if secure else "ws"
        last = None
        self.ws = None
        # Always the API path used by kiwirecorder. The /kiwi/ path is the browser UI's; using it from a
        # program misrepresents the client, and the server then enforces the operator's API-client limit
        # (ext_api_nchans) anyway by dropping the session with "too_busy=<limit>" after ~10 s.
        for path in (f"/{ts}/{stream}",):
            try:
                self.ws = connect(f"{scheme}://{host}:{port}{path}", open_timeout=8, close_timeout=2,
                                  max_size=2**22, user_agent_header=ident).__enter__()
                break
            except Exception as e:  # websockets raises several types; try the legacy path
                last = e
        if self.ws is None:
            raise UpstreamUnavailable(f"cannot open KiwiSDR {stream} at {host}:{port}: {last}")
        self.msgs: dict[str, str] = {}
        self.send(f"SET auth t=kiwi p={password}")
        self._last_keepalive = time.monotonic()

    def send(self, text: str) -> None:
        self.ws.send(text)

    def keepalive(self) -> None:
        # the server drops clients that do not send a keepalive about once per second
        if time.monotonic() - self._last_keepalive >= 1.0:
            self.send("SET keepalive")
            self._last_keepalive = time.monotonic()

    def recv(self, timeout: float) -> tuple[str, bytes] | None:
        try:
            m = self.ws.recv(timeout=timeout)
        except TimeoutError:
            return None
        if isinstance(m, str):
            m = m.encode()
        return m[:3].decode(errors="replace"), m[3:]

    def parse_msg(self, body: bytes) -> dict[str, str]:
        text = body[1:].decode(errors="replace") if body[:1] == b" " else body.decode(errors="replace")
        out = {}
        for tok in text.split(" "):
            k, _, v = tok.partition("=")
            if k:
                out[k] = v
        self.msgs.update(out)
        return out

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:
            pass


def _flag(kv: dict[str, str], key: str) -> bool:
    v = kv.get(key)
    if v is None:
        return False
    try:
        return int(v or 1) != 0
    except ValueError:
        return True


def _check_refusal(kv: dict[str, str]) -> None:
    # Any too_busy is a refusal; its value is the channel limit that was hit (0 = API clients not allowed)
    if "too_busy" in kv:
        if kv["too_busy"] in ("0", ""):
            raise EtiquetteLimit("this KiwiSDR's operator does not allow API (non-browser) clients",
                                 hint="choose a receiver whose directory entry has ext_api > 0")
        raise EtiquetteLimit(f"KiwiSDR has no free channel for this client (limit {kv['too_busy']})",
                             hint="pick another receiver from the directory")
    if kv.get("badp") == "1":
        raise UpstreamUnavailable("KiwiSDR refused the connection (password required or IP blocked)")
    if _flag(kv, "down"):
        raise UpstreamUnavailable("KiwiSDR is down for maintenance")
    if _flag(kv, "inactivity_timeout") or _flag(kv, "exit"):
        raise UpstreamUnavailable("KiwiSDR closed the session", details=kv)


class ConnectionBudget:
    """Public KiwiSDRs share an IP blocklist for abusive clients, and many short connections look like a
    bot. Every new SND/W/F connection is counted per host and in total over a sliding hour."""

    def __init__(self, per_host: int = 12, total: int = 40, window_s: float = 3600.0):
        self.per_host, self.total, self.window = per_host, total, window_s
        self._log: list[tuple[float, str]] = []
        self._lock = threading.Lock()

    def take(self, host: str) -> None:
        now = time.time()
        with self._lock:
            self._log = [(t, h) for t, h in self._log if now - t < self.window]
            n_host = sum(1 for _, h in self._log if h == host)
            if n_host >= self.per_host:
                raise EtiquetteLimit(f"{n_host} connections to {host} in the last hour",
                                     hint="keep one station open and reuse it instead of reconnecting")
            if len(self._log) >= self.total:
                raise EtiquetteLimit(f"{len(self._log)} public-receiver connections in the last hour",
                                     hint="slow down: rapid reconnects get clients blocklisted by KiwiSDR operators")
            self._log.append((now, host))


BUDGET = ConnectionBudget()


class KiwiSource(Source):
    def __init__(self, url: str | None = None, host: str | None = None, port: int | None = None,
                 password: str = "", client_name: str = "listening-post", passband_hz: int = 5000):
        super().__init__()
        self.host, self.port, self.secure = parse_endpoint(url, host, port)
        self.password = password
        self.ident = client_name
        self.passband = int(passband_hz)
        self.ts = int(time.time() * 1000) & 0x7FFFFFFF
        self._snd: _KiwiSocket | None = None
        self._ring = SampleRing(IQ_RATE_NOMINAL * 60)
        self._stamps: deque[GpsStamp] = deque(maxlen=4000)
        self._running = False
        self._reader: threading.Thread | None = None
        self._err: Exception | None = None
        self.sample_rate = float(IQ_RATE_NOMINAL)
        self.rssi_dbm: float | None = None
        self.info: dict[str, str] = {}
        self.caps = Capabilities(kind="kiwisdr", provides_iq=True, provides_audio=True, provides_wideband_fft=True,
                                 sample_rate=IQ_RATE_NOMINAL, min_hz=0, max_hz=FULL_SPAN_HZ, usable_fraction=0.8,
                                 public=True, gps_timestamps=True,
                                 notes=["remote public receiver: I/Q is a 12 kHz channel around the tuned frequency",
                                        "wideband view comes from the 1024-bin waterfall stream (0–30 MHz, zoomable); "
                                        "a scan briefly holds a second receiver slot for it"])

    # lifecycle -------------------------------------------------------------
    def open(self) -> None:
        BUDGET.take(self.host)
        self._snd = _KiwiSocket(self.host, self.port, self.secure, "SND", self.ts, self.password, self.ident)
        snd = self._snd
        # Handshake as kiwiclient does it: answer `sample_rate` with the rx setup, answer
        # `audio_rate` with "SET AR OK", keep sending keepalives throughout.
        sent_setup = sent_ar = False
        deadline = time.monotonic() + 12
        while not (sent_setup and sent_ar) and time.monotonic() < deadline:
            snd.keepalive()
            r = snd.recv(0.5)
            if not r or r[0] != "MSG":
                continue
            kv = snd.parse_msg(r[1])
            _check_refusal(kv)
            if "sample_rate" in kv and not sent_setup:
                self.sample_rate = float(kv["sample_rate"])
                for cmd in ("SET squelch=0 max=0", "SET genattn=0", "SET gen=0 mix=-1",
                            f"SET mod=iq low_cut={-self.passband} high_cut={self.passband} freq={10_000:.3f}",
                            "SET agc=1 hang=0 thresh=-100 slope=6 decay=1000 manGain=50",
                            "SET compression=0", f"SET ident_user={self.ident}", "SET keepalive"):
                    snd.send(cmd)
                sent_setup = True
            if "audio_rate" in kv and not sent_ar:
                snd.send(f"SET AR OK in={int(float(kv['audio_rate']))} out=44100")
                sent_ar = True
        if not (sent_setup and sent_ar):
            snd.close()
            if not snd.msgs:
                raise EtiquetteLimit(
                    "KiwiSDR accepted the connection but never started a session: its API-client slots may be "
                    "full, it may not allow API clients, or this address may be on its blocklist",
                    hint="do not retry this receiver soon; choose another one from find_receivers")
            raise UpstreamUnavailable("KiwiSDR handshake incomplete (no sample_rate/audio_rate)",
                                      received={k: v for k, v in snd.msgs.items() if len(v) < 80})
        self.center_hz = 10_000_000
        self.tune(self.center_hz)
        self._running = True
        self._reader = threading.Thread(target=self._read_loop, name=f"kiwi-{self.host}", daemon=True)
        self._reader.start()
        self.opened_at = time.time()

    def close(self) -> None:
        self._running = False
        if self._reader is not None:
            self._reader.join(timeout=3)
            self._reader = None
        if self._snd is not None:
            self._snd.close()
            self._snd = None

    # control ---------------------------------------------------------------
    def tune(self, center_hz: int) -> int:
        if not 0 <= center_hz <= FULL_SPAN_HZ:
            raise BadParam(f"KiwiSDR covers 0–30 MHz; {center_hz} Hz is outside")
        with self._lock:
            self.center_hz = int(center_hz)
            if self._snd is not None:
                self._snd.send(f"SET mod=iq low_cut={-self.passband} high_cut={self.passband} freq={center_hz / 1e3:.3f}")
            self._retuned_at = self._ring.written
        return self.center_hz

    def set_gain(self, gain_db: float | None) -> float | None:
        with self._lock:
            if gain_db is None:
                self._snd.send("SET agc=1 hang=0 thresh=-100 slope=6 decay=1000 manGain=50")
            else:
                self._snd.send(f"SET agc=0 hang=0 thresh=-100 slope=6 decay=1000 manGain={int(np.clip(gain_db, 0, 120))}")
            self.gain_db = gain_db
            return gain_db

    def settle_samples(self) -> int:
        return int(self.sample_rate * 0.4)  # retune round trip + server pipeline

    # data ------------------------------------------------------------------
    def _read_loop(self) -> None:
        snd = self._snd
        try:
            while self._running and snd is not None:
                snd.keepalive()
                r = snd.recv(1.0)
                if r is None:
                    continue
                tag, body = r
                if tag == "MSG":
                    kv = snd.parse_msg(body)
                    self.info.update({k: v for k, v in kv.items() if len(v) < 200})
                    _check_refusal(kv)
                    if "sample_rate" in kv:
                        self.sample_rate = float(kv["sample_rate"])
                elif tag == "SND":
                    self._on_snd(body)
        except Exception as e:  # surface to any waiting capture, and to the next one, as a typed error
            if not hasattr(e, "to_dict"):
                e = UpstreamUnavailable(f"KiwiSDR stream ended: {type(e).__name__}: {e}",
                                        hint="close and reopen the station; the receiver may have dropped the session")
            self._err = e
            self._ring.fail(e)
        finally:
            self._running = False

    def _on_snd(self, body: bytes) -> None:
        if len(body) < 7:
            return
        flags, seq = struct.unpack("<BI", body[0:5])
        (smeter,) = struct.unpack(">H", body[5:7])
        self.rssi_dbm = 0.1 * smeter - 127
        data = body[7:]
        if len(data) >= 10:
            last_sol, _dummy, gpssec, gpsnsec = struct.unpack("<BBII", data[0:10])
            samples = np.frombuffer(data[10:], dtype=">i2").astype(np.float32) / 32768
            iq = (samples[0::2] + 1j * samples[1::2]).astype(np.complex64)
            self._stamps.append(GpsStamp(self._ring.written, len(iq), gpssec, gpsnsec, last_sol))
            self._ring.write(iq)

    def _check_alive(self) -> None:
        if self._err is not None:
            e, self._err = self._err, None
            raise e if hasattr(e, "to_dict") else UpstreamUnavailable(f"KiwiSDR stream failed: {e}")
        if not self._running:
            raise UpstreamUnavailable("KiwiSDR stream is not running", hint="close and reopen the station")

    def capture_iq(self, n: int, timeout_s: float = 10.0) -> np.ndarray:
        self._check_alive()
        skip = 0
        since = self._ring.written - getattr(self, "_retuned_at", -10**12)
        if since < self.settle_samples():
            skip = self.settle_samples() - since
        return self._ring.capture(n, timeout_s + (n + skip) / self.sample_rate, skip=skip)

    def gps_stamps(self, last: int = 50) -> list[GpsStamp]:
        return list(self._stamps)[-last:]

    def gps_status(self) -> dict:
        s = self._stamps[-1] if self._stamps else None
        if s is None:
            return {"gps": "no frames yet"}
        return {"gps_time": round(s.time, 6), "last_fix_age_s": s.last_solution,
                "gps_locked": s.last_solution < 255 and s.gpssec > 0}

    def wideband_spectrum(self, start_hz: int, stop_hz: int, frames: int = 20, timeout_s: float = 20.0):
        """Average `frames` waterfall rows covering [start, stop]. Returns (freqs_hz, rows_db[frames, bins])."""
        span_needed = max(1, stop_hz - start_hz)
        zoom = 0
        while zoom < 14 and FULL_SPAN_HZ / 2 ** (zoom + 1) >= span_needed:
            zoom += 1
        span = FULL_SPAN_HZ / 2**zoom
        cf = (start_hz + stop_hz) / 2
        cf = min(max(cf, span / 2), FULL_SPAN_HZ - span / 2)
        # own session id: a W/F socket sharing the SND id takes the SND stream down with it when closed
        BUDGET.take(self.host)
        wf = _KiwiSocket(self.host, self.port, self.secure, "W/F", (self.ts + 1 + int(time.time() * 10) % 100_000) & 0x7FFFFFFF,
                         self.password, self.ident)
        try:
            for cmd in (f"SET zoom={zoom} cf={cf / 1e3:.3f}", "SET maxdb=0 mindb=-100", "SET wf_speed=4",
                        "SET wf_comp=0", f"SET ident_user={self.ident}"):
                wf.send(cmd)
            rows = []
            deadline = time.monotonic() + timeout_s
            skip = 2  # first rows may predate the zoom change
            while len(rows) < frames and time.monotonic() < deadline:
                wf.keepalive()
                r = wf.recv(1.0)
                if r is None:
                    continue
                tag, body = r
                if tag == "MSG":
                    _check_refusal(wf.parse_msg(body))
                elif tag == "W/F":
                    body = body[1:]
                    if len(body) < 12 + WF_BINS:
                        continue
                    _xbin, _flags_zoom, _seq = struct.unpack("<3I", body[0:12])
                    row = np.frombuffer(body[12:12 + WF_BINS], dtype=np.uint8).astype(np.float32) - 255.0
                    if skip:
                        skip -= 1
                        continue
                    rows.append(row)
            if not rows:
                raise UpstreamUnavailable("KiwiSDR waterfall delivered no frames")
        finally:
            wf.close()
        freqs = cf - span / 2 + (np.arange(WF_BINS) + 0.5) * span / WF_BINS
        return freqs, np.array(rows), {"zoom": zoom, "span_hz": span, "rbw_hz": span / WF_BINS}

    def status(self) -> dict:
        d = super().status()
        d.update(host=self.host, port=self.port, sample_rate=round(self.sample_rate, 3), rssi_dbm=self.rssi_dbm,
                 stream_alive=bool(self._running), dropped=self._ring.dropped, **self.gps_status())
        return d
