"""Callsign lookups (SPEC §8): offline prefix/DXCC engine (AD1C cty.dat) + HamDB + Callook, merged,
with the answering source stated and results cached.

Street addresses from licence databases are deliberately dropped: grid, coordinates, city/state
and licence class are what the agent needs.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from listening_post.errors import BadParam, UpstreamUnavailable

CTY_URL = "https://www.country-files.com/cty/cty.dat"
CTY_MAX_AGE_S = 30 * 86400
CACHE_TTL_S = 7 * 86400
_CALL = re.compile(r"^[A-Z0-9]{1,4}/?[A-Z0-9]{1,8}(/[A-Z0-9]{1,5})?$")
_SUFFIXES = {"P", "M", "MM", "AM", "QRP", "A", "B", "LH", "R", "BCN", "J"}


@dataclass
class Entity:
    name: str
    cq: int
    itu: int
    continent: str
    lat: float
    lon: float  # east positive
    tz: float
    primary: str


@dataclass
class Match:
    entity: Entity
    cq: int
    itu: int
    continent: str
    lat: float
    lon: float
    exact: bool


class CtyDat:
    """Longest-prefix (and exact-call) matcher over cty.dat."""

    def __init__(self, text: str):
        self.prefix: dict[str, tuple[Entity, dict]] = {}
        self.exact: dict[str, tuple[Entity, dict]] = {}
        for block in text.split(";"):
            block = block.strip()
            if not block:
                continue
            head, _, rest = block.partition("\n")
            parts = [p.strip() for p in head.split(":")]
            if len(parts) < 8:
                continue
            ent = Entity(parts[0], int(parts[1]), int(parts[2]), parts[3], float(parts[4]), -float(parts[5]),
                         float(parts[6]), parts[7].lstrip("*"))
            for tok in re.split(r"[,\s]+", rest):
                if not tok:
                    continue
                exact = tok.startswith("=")
                tok = tok.lstrip("=")
                ov: dict = {}
                for pat, key in ((r"\((\d+)\)", "cq"), (r"\[(\d+)\]", "itu")):
                    m = re.search(pat, tok)
                    if m:
                        ov[key] = int(m.group(1))
                m = re.search(r"<(-?[\d.]+)/(-?[\d.]+)>", tok)
                if m:
                    ov["lat"], ov["lon"] = float(m.group(1)), -float(m.group(2))
                m = re.search(r"\{(\w+)\}", tok)
                if m:
                    ov["continent"] = m.group(1)
                key = re.sub(r"[\(\[<{~].*$", "", tok).upper()
                (self.exact if exact else self.prefix)[key] = (ent, ov)

    def lookup(self, call: str) -> Match | None:
        c = call.upper()
        hit = self.exact.get(c)
        exact = hit is not None
        if hit is None:
            for n in range(len(c), 0, -1):
                hit = self.prefix.get(c[:n])
                if hit:
                    break
        if hit is None:
            return None
        ent, ov = hit
        return Match(ent, ov.get("cq", ent.cq), ov.get("itu", ent.itu), ov.get("continent", ent.continent),
                     ov.get("lat", ent.lat), ov.get("lon", ent.lon), exact)


def base_call(call: str) -> tuple[str, str]:
    """(call used for the licence lookup, call used for the prefix lookup) after portable indicators.
    'VK2/W1AW' → ('W1AW', 'VK2'); 'W1AW/P' → ('W1AW', 'W1AW'); 'W1AW/4' → ('W1AW', 'W4')."""
    c = call.strip().upper()
    if not _CALL.match(c):
        raise BadParam(f"not a callsign: {call!r}")
    parts = c.split("/")
    if len(parts) == 1:
        return c, c
    if len(parts) == 2:
        a, b = parts
        if b in _SUFFIXES:
            return a, a
        if b.isdigit() and len(b) == 1:  # W1AW/4: same entity, call area 4
            m = re.match(r"^([A-Z0-9]*?[A-Z])\d", a)
            return a, (m.group(1) + b) if m else a
        # the shorter part is the location prefix
        return (b, a) if len(a) < len(b) else (a, b)
    return parts[1], parts[0]


class Lookups:
    def __init__(self, data_dir: Path, client_name: str = "listening-post", fetch=None, cty_text: str | None = None,
                 qrz_user: str | None = None, qrz_key: str | None = None):
        self.dir = Path(data_dir)
        self.client = client_name
        self._fetch = fetch or self._http
        self._cty: CtyDat | None = CtyDat(cty_text) if cty_text else None
        self._db = sqlite3.connect(str(self.dir / "lookups.sqlite"), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, t REAL, value TEXT)")
        self._lock = threading.Lock()
        self._qrz_user, self._qrz_key = qrz_user, qrz_key
        self._qrz_session: str | None = None

    # ------------------------------------------------------------------ QRZ XML (subscription; optional)
    QRZ_URL = "https://xmldata.qrz.com/xml/current/"

    def _qrz_get(self, params: dict) -> ET.Element:
        root = ET.fromstring(self._fetch(self.QRZ_URL + "?" + urllib.parse.urlencode(params)))
        for el in root.iter():  # drop the XML namespace
            el.tag = el.tag.split("}", 1)[-1]
        return root

    def _qrz_login(self) -> str:
        root = self._qrz_get({"username": self._qrz_user, "password": self._qrz_key, "agent": self.client})
        sess = root.find("Session")
        key = sess.findtext("Key") if sess is not None else None
        if not key:
            err = (sess.findtext("Error") if sess is not None else None) or "no session key"
            # never echo credentials: only QRZ's own error text
            raise UpstreamUnavailable(f"QRZ login failed: {err}", hint="check QRZ_USER / QRZ_KEY (XML subscription)")
        self._qrz_session = key
        return key

    def qrz(self, call: str) -> dict | None:
        if not (self._qrz_user and self._qrz_key):
            return None

        def go():
            for attempt in (0, 1):
                key = self._qrz_session or self._qrz_login()
                root = self._qrz_get({"s": key, "callsign": call})
                err = root.findtext("Session/Error") or ""
                if "session" in err.lower():  # "Session Timeout", "Invalid session key"
                    self._qrz_session = None  # expired: log in again once
                    continue
                c = root.find("Callsign")
                if c is None:
                    return None
                g = lambda k: (c.findtext(k) or "").strip() or None  # noqa: E731
                name = " ".join(x for x in (g("fname"), g("name")) if x) or None
                return {"callsign": g("call"), "name": name, "class": g("class"), "expires": g("expdate"),
                        "grid": g("grid"), "lat": _f(g("lat")), "lon": _f(g("lon")), "city": g("addr2"),
                        "state": g("state"), "country": g("country") or g("land"), "dxcc": g("dxcc"),
                        "cq_zone": g("cqzone"), "itu_zone": g("ituzone")}
            return None
        return self._cached(f"qrz:{call}", go)[0]

    def _http(self, url: str) -> str:
        req = urllib.request.Request(url, headers={"User-Agent": self.client})
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.read().decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ prefix engine
    def cty(self) -> CtyDat:
        if self._cty is not None:
            return self._cty
        p = self.dir / "cty.dat"
        if not p.exists() or time.time() - p.stat().st_mtime > CTY_MAX_AGE_S:
            try:
                text = self._fetch(CTY_URL)
                if "Monaco" not in text:
                    raise UpstreamUnavailable("cty.dat download looks wrong")
                p.write_text(text)
            except Exception as e:
                if not p.exists():
                    raise UpstreamUnavailable(f"no offline prefix table yet and download failed: {e}",
                                              hint=f"place AD1C's cty.dat in {self.dir}") from None
        self._cty = CtyDat(p.read_text())
        return self._cty

    def prefix(self, call: str) -> dict | None:
        _, pfx_call = base_call(call)
        m = self.cty().lookup(pfx_call)
        if not m:
            return None
        return {"entity": m.entity.name, "primary_prefix": m.entity.primary, "continent": m.continent,
                "cq_zone": m.cq, "itu_zone": m.itu, "lat": m.lat, "lon": m.lon, "utc_offset_h": -m.entity.tz,
                "exact_call_entry": m.exact}

    # ------------------------------------------------------------------ online
    def _cached(self, key: str, fn):
        row = self._db.execute("SELECT t, value FROM cache WHERE key=?", (key,)).fetchone()
        if row and time.time() - row[0] < CACHE_TTL_S:
            return json.loads(row[1]), True
        val = fn()
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)", (key, time.time(), json.dumps(val)))
            self._db.commit()
        return val, False

    def hamdb(self, call: str) -> dict | None:
        def go():
            d = json.loads(self._fetch(f"https://api.hamdb.org/v1/{urllib.parse.quote(call)}/json/{self.client}"))
            c = (d.get("hamdb") or {}).get("callsign") or {}
            if (d.get("hamdb") or {}).get("messages", {}).get("status") != "OK" or c.get("call") in (None, "", "NOT_FOUND"):
                return None
            name = " ".join(x for x in (c.get("fname"), c.get("mi"), c.get("name"), c.get("suffix")) if x).strip()
            return {"callsign": c.get("call"), "name": name or None, "class": c.get("class") or None,
                    "status": c.get("status") or None, "expires": c.get("expires") or None,
                    "grid": c.get("grid") or None, "lat": _f(c.get("lat")), "lon": _f(c.get("lon")),
                    "city": c.get("addr2") or None, "state": c.get("state") or None, "country": c.get("country") or None}
        return self._cached(f"hamdb:{call}", go)[0]

    def callook(self, call: str) -> dict | None:
        def go():
            d = json.loads(self._fetch(f"https://callook.info/{urllib.parse.quote(call)}/json"))
            if d.get("status") != "VALID":
                return None
            loc = d.get("location") or {}
            line2 = (d.get("address") or {}).get("line2") or ""
            return {"callsign": (d.get("current") or {}).get("callsign"), "name": d.get("name"),
                    "type": d.get("type"), "class": (d.get("current") or {}).get("operClass") or None,
                    "grid": loc.get("gridsquare"), "lat": _f(loc.get("latitude")), "lon": _f(loc.get("longitude")),
                    "city": line2.split(",")[0].strip() or None, "country": "United States",
                    "trustee": (d.get("trustee") or {}).get("callsign") or None}
        return self._cached(f"callook:{call}", go)[0]

    def lookup(self, call: str, online: bool = True) -> dict:
        lic_call, _ = base_call(call)
        out: dict = {"callsign": call.strip().upper(), "sources": []}
        try:
            px = self.prefix(call)
        except UpstreamUnavailable as e:
            px, out["prefix_error"] = None, e.message
        if px:
            out["dxcc"] = px
            out["sources"].append("cty.dat (offline prefix table)")
        record, errors = None, {}
        if online:
            chain = ([("QRZ", self.qrz)] if self._qrz_user and self._qrz_key else []) + \
                [("HamDB", self.hamdb), ("Callook", self.callook)]
            for name, fn in chain:
                try:
                    record = fn(lic_call)
                except Exception as e:  # a down service must not hide the others
                    errors[name] = f"{type(e).__name__}: {e}"[:160]
                    continue
                if record:
                    out["licence"] = {k: v for k, v in record.items() if v is not None}
                    out["sources"].insert(0, name)
                    break
        if errors:
            out["lookup_errors"] = errors
        if not px and not record:
            out["found"] = False
        else:
            out["found"] = True
            out["answered_by"] = out["sources"][0]
        return out


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
