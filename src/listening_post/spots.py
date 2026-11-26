"""Read-only spot feeds (SPEC §8): DX Summit (cluster spots, JSON, no login) and PSKReporter
(automatic reception reports). Both are community services: DX Summit is cached 60 s and
PSKReporter 5 minutes per query, as its operators ask of automated clients."""
from __future__ import annotations

import json
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from listening_post.errors import BadParam, UpstreamUnavailable

DXSUMMIT = "http://www.dxsummit.fi/api/v1/spots"
PSKREPORTER = "https://retrieve.pskreporter.info/query"
BANDS_KHZ = {"160m": (1800, 2000), "80m": (3500, 4000), "60m": (5330, 5410), "40m": (7000, 7300), "30m": (10100, 10150),
             "20m": (14000, 14350), "17m": (18068, 18168), "15m": (21000, 21450), "12m": (24890, 24990),
             "10m": (28000, 29700), "6m": (50000, 54000), "2m": (144000, 148000)}


class Spots:
    def __init__(self, client_name: str = "listening-post", fetch=None):
        self.client = client_name
        self._fetch = fetch or self._http
        self._cache: dict[str, tuple[float, object]] = {}
        self._lock = threading.Lock()

    def _http(self, url: str) -> str:
        req = urllib.request.Request(url, headers={"User-Agent": self.client})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode("utf-8", errors="replace")

    def _get(self, url: str, ttl: float):
        with self._lock:
            hit = self._cache.get(url)
            if hit and time.time() - hit[0] < ttl:
                return hit[1], round(time.time() - hit[0])
        try:
            body = self._fetch(url)
        except Exception as e:
            if hit:  # serve stale rather than nothing
                return hit[1], round(time.time() - hit[0])
            raise UpstreamUnavailable(f"{urllib.parse.urlparse(url).netloc} unavailable: {e}") from None
        with self._lock:
            self._cache[url] = (time.time(), body)
        return body, 0

    # ------------------------------------------------------------------ DX Summit
    def dx_spots(self, *, band: str | None = None, call: str | None = None, mode: str | None = None,
                 limit: int = 50) -> dict:
        if band and band not in BANDS_KHZ:
            raise BadParam(f"unknown band {band!r}", hint=", ".join(BANDS_KHZ))
        q = {"limit_spots": 200}
        if call:
            q["dx_calls"] = call.upper()
        body, age = self._get(f"{DXSUMMIT}?{urllib.parse.urlencode(q)}", 60)
        rows = []
        for s in json.loads(body):
            khz = float(s.get("frequency") or 0)
            if band and not (BANDS_KHZ[band][0] <= khz <= BANDS_KHZ[band][1]):
                continue
            info = (s.get("info") or "").strip()
            if call and (s.get("dx_call") or "").upper() != call.upper():  # server-side filter not relied on
                continue
            if mode and mode.upper() not in info.upper():
                continue
            rows.append({"time_utc": s.get("time"), "dx_call": s.get("dx_call"), "freq_hz": int(round(khz * 1000)),
                         "spotter": (s.get("de_call") or "").split("-@")[0], "info": info[:120],
                         "dx_country": s.get("dx_country"),
                         **({"dx_lat": s["dx_latitude"], "dx_lon": -float(s["dx_longitude"])}  # west-positive upstream
                            if s.get("dx_latitude") is not None and s.get("dx_longitude") is not None else {})})
            if len(rows) >= limit:
                break
        return {"source": "dxsummit.fi", "cache_age_s": age, "spots": rows, "count": len(rows)}

    # ------------------------------------------------------------------ PSKReporter
    def psk_reports(self, callsign: str, *, role: str = "sender", minutes: int = 15, mode: str | None = None,
                    limit: int = 100) -> dict:
        if role not in ("sender", "receiver", "either"):
            raise BadParam("role must be sender, receiver or either")
        minutes = max(1, min(int(minutes), 1440))
        key = {"sender": "senderCallsign", "receiver": "receiverCallsign", "either": "callsign"}[role]
        q = {key: callsign.upper(), "flowStartSeconds": -60 * minutes, "rronly": 1, "appcontact": self.client}
        if mode:
            q["mode"] = mode.upper()
        body, age = self._get(f"{PSKREPORTER}?{urllib.parse.urlencode(q)}", 300)
        try:
            root = ET.fromstring(body)
        except ET.ParseError:
            raise UpstreamUnavailable("PSKReporter returned something that is not XML (rate limited?)",
                                      hint="queries are cached 5 minutes; try again later") from None
        rows = []
        for r in root.iter("receptionReport"):
            a = r.attrib
            rows.append({"sender": a.get("senderCallsign"), "sender_grid": a.get("senderLocator"),
                         "receiver": a.get("receiverCallsign"), "receiver_grid": a.get("receiverLocator"),
                         "freq_hz": int(a["frequency"]) if a.get("frequency", "").isdigit() else None,
                         "mode": a.get("mode"), "snr_db": int(a["sNR"]) if a.get("sNR", "").lstrip("-").isdigit() else None,
                         "time": int(a["flowStartSeconds"]) if a.get("flowStartSeconds", "").isdigit() else None})
        rows.sort(key=lambda x: -(x["time"] or 0))
        return {"source": "pskreporter.info", "cache_age_s": age, "callsign": callsign.upper(), "role": role,
                "minutes": minutes, "reports": rows[:limit], "count": len(rows)}


def consensus(events, spots: Spots, callsign: str, minutes: int = 30, band: str | None = None) -> dict:
    """Is this station on the air, and who agrees? Our own confirmed decodes mentioning the call, cluster
    spots of it, and PSKReporter reports of it, side by side."""
    call = callsign.upper()
    t_min = time.time() - minutes * 60
    ours = []
    for ev in events.query(kind="decode", confirmed=True, t_min=t_min, text=call, limit=200):
        for m in ev["payload"].get("messages", []) or [{"message": ev["payload"].get("text", "")}]:
            txt = m.get("message") or m.get("frame") or m.get("text") or ""
            if call in txt.split() or f"{call}>" in txt or f" {call}" in f" {txt}":
                f = m.get("rf_hz") or ev["f_center"]
                if band and f and not (BANDS_KHZ[band][0] * 1000 <= f <= BANDS_KHZ[band][1] * 1000):
                    continue
                ours.append({"event": ev["handle"], "station": ev["station"], "decoder": ev["payload"].get("decoder"),
                             "text": txt[:120], "freq_hz": f, "snr_db": m.get("snr_db"), "t": ev["t_start"]})
    out = {"callsign": call, "minutes": minutes, "ours": ours, "sources": {}}
    for name, fn in (("dx_cluster", lambda: spots.dx_spots(call=call, band=band, limit=20)),
                     ("pskreporter", lambda: spots.psk_reports(call, role="sender", minutes=minutes, limit=50))):
        try:
            out["sources"][name] = fn()
        except Exception as e:  # one service down should not hide the other
            out["sources"][name] = {"error": getattr(e, "message", str(e))}
    n_cluster = out["sources"]["dx_cluster"].get("count", 0)
    n_psk = out["sources"]["pskreporter"].get("count", 0)
    agree = sum(bool(x) for x in (ours, n_cluster, n_psk))
    out["summary"] = (f"{call}: {len(ours)} own confirmed decode(s), {n_cluster} cluster spot(s), "
                      f"{n_psk} PSKReporter report(s) in the last {minutes} min — {agree}/3 sources agree it is active")
    out["agreeing_sources"] = agree
    return out
