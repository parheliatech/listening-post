"""Public receiver directory (SPEC §8): KiwiSDR list (with GPS/TDoA/API flags) + receiverbook.de.

Fetched on demand, cached in SQLite for an hour, served stale (with its age) when the network is
down. Status pings are rate-limited and cached too: these are volunteer services.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import urllib.request
from pathlib import Path

from listening_post.errors import UpstreamUnavailable
from listening_post.geo import bearing_deg, distance_km, latlon_to_locator

KIWI_LIST_URL = "http://rx.linkfanel.net/kiwisdr_com.js"
RECEIVERBOOK_URL = "https://www.receiverbook.de/map"
TTL_S = 3600
PING_TTL_S = 3600
PING_MIN_INTERVAL_S = 0.2  # ≤ 5 pings per second

_SCHEMA = """
CREATE TABLE IF NOT EXISTS receivers (
    url TEXT PRIMARY KEY, kind TEXT, name TEXT, source TEXT, lat REAL, lon REAL, grid TEXT,
    lo_hz REAL, hi_hz REAL, users INTEGER, users_max INTEGER, ext_api INTEGER, gps_good INTEGER,
    fixes_min INTEGER, tdoa INTEGER, snr TEXT, antenna TEXT, offline INTEGER, updated REAL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS pings (url TEXT PRIMARY KEY, t REAL, ok INTEGER, latency_ms REAL, status TEXT);
"""


def _get(url: str, client: str, timeout: float = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": client})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def _js_array(text: str, var: str) -> list:
    m = re.search(rf"var\s+{re.escape(var)}\s*=\s*(\[)", text)
    if not m:
        raise UpstreamUnavailable(f"directory format changed: no '{var}' array")
    # decode the JSON array starting at the bracket; tolerate trailing commas
    start = m.start(1)
    dec = json.JSONDecoder()
    body = re.sub(r",\s*([\]}])", r"\1", text[start:])
    arr, _ = dec.raw_decode(body)
    return arr


def _int(v, default=None):
    try:
        return int(str(v).strip() or default)
    except (TypeError, ValueError):
        return default


def parse_kiwi_list(text: str) -> list[dict]:
    out = []
    for e in _js_array(text, "kiwisdr_com"):
        gps = re.match(r"\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)", e.get("gps", ""))
        bands = re.match(r"(\d+)\s*-\s*(\d+)", e.get("bands", ""))
        url = (e.get("url") or "").rstrip("/")
        if not url:
            continue
        out.append({"url": url, "kind": "kiwisdr", "name": e.get("name", "")[:200], "source": "kiwisdr.com",
                    "lat": float(gps.group(1)) if gps else None, "lon": float(gps.group(2)) if gps else None,
                    "grid": e.get("grid") or None,
                    "lo_hz": float(bands.group(1)) if bands else 0.0, "hi_hz": float(bands.group(2)) if bands else 30e6,
                    "users": _int(e.get("users"), 0), "users_max": _int(e.get("users_max"), 0),
                    "ext_api": _int(e.get("ext_api"), 0), "gps_good": _int(e.get("gps_good"), 0),
                    "fixes_min": _int(e.get("fixes_min"), 0), "tdoa": 1 if (e.get("tdoa_id") or "").strip() else 0,
                    "snr": e.get("snr"), "antenna": (e.get("antenna") or "")[:200],
                    "offline": 1 if e.get("offline") == "yes" or e.get("status") != "active" else 0})
    return out


def parse_receiverbook(text: str) -> list[dict]:
    kinds = {"KiwiSDR": "kiwisdr", "OpenWebRX": "openwebrx", "WebSDR": "websdr", "SpyServer": "spyserver"}
    out = []
    for site in _js_array(text, "receivers"):
        coords = (site.get("location") or {}).get("coordinates") or [None, None]
        for r in site.get("receivers", []):
            url = (r.get("url") or "").rstrip("/")
            if not url:
                continue
            out.append({"url": url, "kind": kinds.get(r.get("type"), (r.get("type") or "other").lower()),
                        "name": re.sub(r"<[^>]+>", " ", r.get("label") or site.get("label") or "")[:200],
                        "source": "receiverbook.de", "lat": coords[1], "lon": coords[0], "grid": None,
                        "lo_hz": None, "hi_hz": None, "users": None, "users_max": None, "ext_api": None,
                        "gps_good": None, "fixes_min": None, "tdoa": None, "snr": None, "antenna": None, "offline": 0})
    return out


class Directory:
    def __init__(self, path: Path | str, client_name: str = "listening-post", fetch=None):
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)
        self._lock = threading.Lock()
        self.client = client_name
        self._fetch = fetch or (lambda url: _get(url, self.client))
        self._last_ping = 0.0

    # ------------------------------------------------------------------ refresh
    def age_s(self) -> float | None:
        row = self._db.execute("SELECT value FROM meta WHERE key='refreshed'").fetchone()
        return time.time() - float(row["value"]) if row else None

    def refresh(self, force: bool = False) -> dict:
        age = self.age_s()
        if not force and age is not None and age < TTL_S:
            return {"refreshed": False, "age_s": round(age)}
        got, errors = [], {}
        for name, url, parser in (("kiwisdr.com", KIWI_LIST_URL, parse_kiwi_list),
                                  ("receiverbook.de", RECEIVERBOOK_URL, parse_receiverbook)):
            try:
                got += parser(self._fetch(url))
            except Exception as e:
                errors[name] = f"{type(e).__name__}: {e}"
        if not got:
            if age is not None:
                return {"refreshed": False, "age_s": round(age), "stale": True, "errors": errors}
            raise UpstreamUnavailable("receiver directory unavailable and nothing cached", details=errors)
        now = time.time()
        with self._lock:
            # KiwiSDR.com rows carry more detail than receiverbook's for the same URL: insert those last
            got.sort(key=lambda r: r["source"] == "kiwisdr.com")
            for r in got:
                r = {**r, "updated": now}
                self._db.execute(f"INSERT OR REPLACE INTO receivers ({','.join(r)}) VALUES ({','.join('?' * len(r))})",
                                 list(r.values()))
            self._db.execute("INSERT OR REPLACE INTO meta VALUES ('refreshed', ?)", (str(now),))
            self._db.commit()
        return {"refreshed": True, "receivers": len(got), **({"errors": errors} if errors else {})}

    # ------------------------------------------------------------------ query
    def find(self, *, near: tuple[float, float] | None = None, freq_hz: float | None = None, kind: str | None = None,
             api_only: bool = True, gps: bool = False, tdoa: bool = False, free: bool = False,
             text: str | None = None, limit: int = 10) -> list[dict]:
        sql, args = ["SELECT * FROM receivers WHERE offline = 0"], []
        if kind:
            sql.append("AND kind = ?")
            args.append(kind)
        if freq_hz is not None:
            sql.append("AND (lo_hz IS NULL OR (lo_hz <= ? AND hi_hz >= ?))")
            args += [freq_hz, freq_hz]
        if api_only:
            sql.append("AND (kind != 'kiwisdr' OR ext_api > 0)")
        if gps:
            sql.append("AND gps_good > 0 AND fixes_min > 0")
        if tdoa:
            sql.append("AND tdoa = 1")
        if free:
            sql.append("AND (users IS NULL OR users < users_max)")
        if text:
            sql.append("AND (name LIKE ? OR antenna LIKE ?)")
            args += [f"%{text}%", f"%{text}%"]
        rows = [dict(r) for r in self._db.execute(" ".join(sql), args).fetchall()]
        for r in rows:
            if near and r["lat"] is not None:
                r["distance_km"] = round(distance_km(near, (r["lat"], r["lon"])), 0)
                r["bearing_deg"] = round(bearing_deg(near, (r["lat"], r["lon"])), 0)
            if r["lat"] is not None and not r["grid"]:
                r["grid"] = latlon_to_locator(r["lat"], r["lon"])
            if r["kind"] == "kiwisdr":
                r["free_slots"] = max(0, (r["users_max"] or 0) - (r["users"] or 0))
                r["gps_locked"] = bool(r["gps_good"] and r["fixes_min"])
                r["tdoa"] = bool(r["tdoa"])
                r["api_allowed"] = bool(r["ext_api"])
            for k in ("gps_good", "fixes_min", "ext_api", "offline", "updated", "lo_hz", "hi_hz"):
                r.pop(k, None)
        rows = [{k: v for k, v in r.items() if v is not None} for r in rows]
        rows.sort(key=lambda r: (r.get("distance_km", 1e9), -(r.get("free_slots") or 0)))
        return rows[:max(1, min(limit, 100))]

    # ------------------------------------------------------------------ ping
    def ping(self, url: str) -> dict:
        row = self._db.execute("SELECT * FROM pings WHERE url=?", (url,)).fetchone()
        if row and time.time() - row["t"] < PING_TTL_S:
            return {"url": url, "ok": bool(row["ok"]), "latency_ms": row["latency_ms"], "status": json.loads(row["status"] or "{}"),
                    "cached_s": round(time.time() - row["t"])}
        wait = PING_MIN_INTERVAL_S - (time.time() - self._last_ping)
        if wait > 0:
            time.sleep(wait)
        self._last_ping = time.time()
        t0 = time.time()
        status: dict = {}
        try:
            text = self._fetch(url.rstrip("/") + "/status")
            ok = True
            for line in text.splitlines()[:60]:
                k, _, v = line.partition("=")
                if k in ("status", "offline", "users", "users_max", "gps", "fixes_min", "uptime", "name", "antenna"):
                    status[k] = v[:120]
        except Exception as e:
            ok = False
            status = {"error": f"{type(e).__name__}: {e}"[:200]}
        lat = round((time.time() - t0) * 1000, 0)
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO pings VALUES (?,?,?,?,?)", (url, time.time(), int(ok), lat, json.dumps(status)))
            self._db.commit()
        return {"url": url, "ok": ok, "latency_ms": lat, "status": status}
