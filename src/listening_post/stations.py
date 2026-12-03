"""Stations (SPEC §2): a source plus tuning, task tag and etiquette bookkeeping, addressed by handle."""
from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from listening_post.config import Config
from listening_post.errors import BadParam, DeviceBusy, EtiquetteLimit, NotFound, SourceUnsupported
from listening_post.events import EventStore
from listening_post.sources.base import Source

KINDS = ("sim", "file", "rtl_tcp", "kiwisdr", "openwebrx", "spyserver", "websdr")


def rtl_dongle_key(params: dict) -> str:
    """Name a physical RTL-SDR for per-dongle settings: 'local:<device_index>' for a dongle on this
    machine (managed rtl_tcp), '<host>:<port>' for a remote rtl_tcp server."""
    if params.get("managed", True):
        return f"local:{int(params.get('device_index', 0))}"
    return f"{params.get('host', '127.0.0.1')}:{int(params.get('port') or 1234)}"


def make_source(kind: str, params: dict[str, Any], cfg: Config) -> Source:
    p = dict(params or {})
    if kind == "sim":
        from listening_post.sources.sim import SimSource
        allowed = {"sample_rate", "seed", "noise_db", "spurs", "center_hz", "start_s"}
        return SimSource(**{k: v for k, v in p.items() if k in allowed})
    if kind == "file":
        from listening_post.sources.file import FileSource
        if "path" not in p:
            raise BadParam("file station needs params.path")
        meta = Path(p["path"]).expanduser().with_suffix(".json")
        if meta.exists() and ("center_hz" not in p or "sample_rate" not in p):  # fixture sidecar
            import json
            m = json.loads(meta.read_text())
            p.setdefault("center_hz", m.get("iq_center_hz") or m.get("center_hz"))
            if m.get("iq_rate"):
                p.setdefault("sample_rate", round(m["iq_rate"]))
        return FileSource(p["path"], center_hz=p.get("center_hz"), sample_rate=p.get("sample_rate"),
                          fmt=p.get("fmt"), loop=bool(p.get("loop", True)))
    if kind == "rtl_tcp":
        from listening_post.sources.rtl_tcp import RtlTcpSource
        allowed = {"host", "port", "managed", "device_index", "sample_rate", "ppm", "gain_db", "hf"}
        key = rtl_dongle_key(p)
        if "ppm" in p:
            ppm_from = "params"
        else:
            p["ppm"], ppm_from = cfg.ppm_for(key)
        src = RtlTcpSource(rtl_tcp_bin=cfg.rtl_tcp_bin, **{k: v for k, v in p.items() if k in allowed})
        src.dongle_key, src.ppm_from = key, ppm_from
        return src
    if kind == "kiwisdr":
        from listening_post.sources.kiwisdr import KiwiSource
        allowed = {"url", "host", "port", "password", "passband_hz"}
        return KiwiSource(client_name=cfg.client_name, **{k: v for k, v in p.items() if k in allowed})
    if kind == "websdr":
        from listening_post.sources.websdr import WebSDRSource
        return WebSDRSource(p.get("url", ""), client_name=cfg.client_name)
    if kind == "spyserver":
        from listening_post.sources.spyserver import SpyServerSource
        if "host" not in p:
            raise BadParam("spyserver station needs params.host (and port, default 5555)")
        return SpyServerSource(p["host"], int(p.get("port", 5555)), client_name=cfg.client_name,
                               min_rate=int(p.get("min_rate", 240_000)))
    if kind == "openwebrx":
        from listening_post.sources.openwebrx import OpenWebRXSource
        return OpenWebRXSource(p.get("url", ""), client_name=cfg.client_name)
    raise SourceUnsupported(f"unknown station kind {kind!r}", hint=f"one of {', '.join(KINDS)}")


@dataclass
class Station:
    handle: str
    kind: str
    params: dict
    task: str | None
    source: Source
    opened_at: float = field(default_factory=time.time)
    last_touch: float = field(default_factory=time.time)
    freq_hz: int | None = None
    mode: str | None = None
    bandwidth_hz: int | None = None
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    closed_reason: str | None = None

    def touch(self) -> None:
        self.last_touch = time.time()

    @property
    def public(self) -> bool:
        return self.source.caps.public

    def device_key(self) -> str | None:
        if self.kind == "rtl_tcp" and self.params.get("managed", True):
            return f"rtl:{self.params.get('device_index', 0)}"
        return None


class StationManager:
    def __init__(self, cfg: Config, events: EventStore, reaper_interval_s: float = 15.0):
        self.cfg = cfg
        self.events = events
        self._stations: dict[str, Station] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._reaper = threading.Thread(target=self._reap_loop, args=(reaper_interval_s,), name="station-reaper",
                                        daemon=True)
        self._reaper.start()

    # lifecycle -----------------------------------------------------------------
    def open(self, kind: str, params: dict | None = None, task: str | None = None) -> Station:
        params = dict(params or {})
        src = make_source(kind, params, self.cfg)
        with self._lock:
            live = list(self._stations.values())
            if len(live) >= self.cfg.max_stations:
                raise EtiquetteLimit(f"at most {self.cfg.max_stations} stations at once",
                                     hint="close one with station_close")
            if src.caps.public and sum(s.public for s in live) >= self.cfg.max_public_stations:
                raise EtiquetteLimit(f"at most {self.cfg.max_public_stations} public-receiver stations at once",
                                     hint="public receivers are shared volunteer resources; close one first")
            handle = f"st-{next(self._ids)}"
            st = Station(handle, kind, params, task, src)
            key = st.device_key()
            if key and any(s.device_key() == key for s in live):
                raise DeviceBusy(f"device {key} is already owned by another station",
                                 hint="share that station, or close it first")
            self._stations[handle] = st  # reserve before the (slow) open
        try:
            src.open()
        except Exception:
            with self._lock:
                self._stations.pop(handle, None)
            raise
        st.freq_hz = src.center_hz or None
        self.events.add("station_open", station=handle, task=task, summary=f"{kind} opened",
                        payload={"params": _public_params(params), "caps": src.caps.to_dict()})
        return st

    def close(self, handle: str, reason: str = "closed by request") -> dict:
        with self._lock:
            st = self._stations.pop(handle, None)
        if st is None:
            raise NotFound(f"no such station {handle}", hint="station_list shows open stations")
        st.closed_reason = reason
        with st.lock:
            try:
                st.source.close()
            finally:
                self.events.add("station_close", station=handle, task=st.task, summary=reason,
                                payload={"session_s": round(time.time() - st.opened_at, 1)})
        return {"station": handle, "closed": True, "reason": reason}

    def close_all(self) -> None:
        self._stop.set()
        for h in list(self._stations):
            try:
                self.close(h, "server shutdown")
            except Exception:
                pass

    def get(self, handle: str) -> Station:
        st = self._stations.get(handle)
        if st is None:
            raise NotFound(f"no such station {handle}", hint="station_list shows open stations; it may have been "
                                                             "closed for idleness or the session cap")
        st.touch()
        return st

    def list(self) -> list[dict]:
        return [self.summary(s) for s in self._stations.values()]

    # reporting -----------------------------------------------------------------
    def summary(self, st: Station) -> dict:
        now = time.time()
        d = {"station": st.handle, "kind": st.kind, "task": st.task, "freq_hz": st.freq_hz, "mode": st.mode,
             "public": st.public, "open_s": round(now - st.opened_at, 1)}
        if st.public:
            d["session_left_s"] = round(max(0.0, self.cfg.public_session_cap_s - (now - st.opened_at)), 1)
        return d

    def status(self, st: Station) -> dict:
        now = time.time()
        d = self.summary(st)
        d.update(bandwidth_hz=st.bandwidth_hz, capabilities=st.source.caps.to_dict(), source=st.source.status(),
                 idle_s=round(now - st.last_touch, 1))
        if st.public:
            d["idle_disconnect_in_s"] = round(max(0.0, self.cfg.public_idle_disconnect_s - (now - st.last_touch)), 1)
        gps = getattr(st.source, "gps_status", None)
        if callable(gps):
            d["gps"] = gps()
        return d

    # etiquette -----------------------------------------------------------------
    def reap(self, now: float | None = None) -> list[dict]:
        now = time.time() if now is None else now
        closed = []
        for st in list(self._stations.values()):
            if not st.public:
                continue
            if now - st.opened_at > self.cfg.public_session_cap_s:
                reason = f"public session cap ({self.cfg.public_session_cap_s / 60:.0f} min) reached"
            elif now - st.last_touch > self.cfg.public_idle_disconnect_s:
                reason = f"idle for {self.cfg.public_idle_disconnect_s / 60:.0f} min"
            else:
                continue
            if st.lock.acquire(blocking=False):  # never yank a source from under a running capture
                try:
                    closed.append(self.close(st.handle, reason))
                except NotFound:
                    pass
                finally:
                    st.lock.release()
        return closed

    def _reap_loop(self, interval: float) -> None:
        while not self._stop.wait(interval):
            try:
                self.reap()
            except Exception:
                pass


def _public_params(p: dict) -> dict:
    return {k: ("***" if k == "password" else v) for k, v in p.items()}
