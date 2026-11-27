"""Satellite passes and Doppler-tracked captures (SPEC §8, Phase 4d).

TLEs from Celestrak (amateur + weather groups), cached and refreshed at most daily as Celestrak
asks. Passes with skyfield from the station position (LP_QTH). A capture runs from AOS to LOS in
short chunks, each retuned to the Doppler-corrected downlink f·(1 − ṙ/c), and decodes each chunk.
"""
from __future__ import annotations

import threading
import time
import urllib.request
from pathlib import Path

from listening_post.errors import BadParam, UpstreamUnavailable

CELESTRAK = "https://celestrak.org/NORAD/elements/gp.php?GROUP={group}&FORMAT=TLE"
GROUPS = ("amateur", "weather", "stations")
TLE_MAX_AGE_S = 24 * 3600
C_M_S = 299_792_458.0

# downlinks worth listening to with an RTL-SDR (name match is case-insensitive substring of the TLE name)
KNOWN = [
    {"key": "iss-aprs", "match": "ISS (ZARYA)", "freq_hz": 145_825_000, "mode": "nfm", "decoder": "afsk1200",
     "what": "ISS APRS digipeater, VHF (AX.25 1200 Bd; the traditional frequency)"},
    {"key": "iss-aprs-uhf", "match": "ISS (ZARYA)", "freq_hz": 437_825_000, "mode": "nfm", "decoder": "afsk1200",
     "what": "ISS APRS, UHF (RS0ISS, Zvezda; reported in use from mid-2026, beacon ~3 min)"},
    {"key": "iss-voice", "match": "ISS (ZARYA)", "freq_hz": 145_800_000, "mode": "nfm", "decoder": None,
     "what": "ISS voice / SSTV downlink"},
    {"key": "so-50", "match": "SAUDISAT 1C", "freq_hz": 436_795_000, "mode": "nfm", "decoder": None, "what": "SO-50 FM repeater"},
    {"key": "noaa-15", "match": "NOAA 15", "freq_hz": 137_620_000, "mode": "wfm", "decoder": None, "what": "NOAA-15 APT images"},
    {"key": "noaa-18", "match": "NOAA 18", "freq_hz": 137_912_500, "mode": "wfm", "decoder": None, "what": "NOAA-18 APT images"},
    {"key": "noaa-19", "match": "NOAA 19", "freq_hz": 137_100_000, "mode": "wfm", "decoder": None, "what": "NOAA-19 APT images"},
    {"key": "meteor-m2-3", "match": "METEOR-M2 3", "freq_hz": 137_900_000, "mode": "iq", "decoder": None,
     "what": "Meteor-M2-3 LRPT (QPSK 72 kS/s)"},
]


def _skyfield():
    try:
        from skyfield.api import EarthSatellite, load, wgs84
    except ImportError:
        raise BadParam("satellite support needs skyfield", hint="pip install skyfield") from None
    return EarthSatellite, load, wgs84


def parse_tles(text: str) -> dict[str, tuple[str, str]]:
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    out = {}
    for i in range(len(lines) - 2):
        if lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            out[lines[i].strip()] = (lines[i + 1], lines[i + 2])
    return out


class Satellites:
    def __init__(self, data_dir: Path, client_name: str = "listening-post", fetch=None, tle_text: str | None = None):
        self.dir = Path(data_dir)
        self.client = client_name
        self._fetch = fetch or self._http
        self._tles: dict[str, tuple[str, str]] | None = parse_tles(tle_text) if tle_text else None
        self._lock = threading.Lock()
        EarthSatellite, load, wgs84 = _skyfield()
        self.ts = load.timescale(builtin=True)  # no network for time scales

    def _http(self, url: str) -> str:
        req = urllib.request.Request(url, headers={"User-Agent": self.client})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode("utf-8", errors="replace")

    def tles(self) -> dict[str, tuple[str, str]]:
        with self._lock:
            if self._tles is not None:
                return self._tles
            p = self.dir / "tle.txt"
            if not p.exists() or time.time() - p.stat().st_mtime > TLE_MAX_AGE_S:
                try:
                    text = "\n".join(self._fetch(CELESTRAK.format(group=g)) for g in GROUPS)
                    if len(parse_tles(text)) < 10:
                        raise UpstreamUnavailable("Celestrak returned too few TLEs")
                    p.write_text(text)
                except Exception as e:
                    if not p.exists():
                        raise UpstreamUnavailable(f"no TLEs cached and Celestrak unavailable: {e}") from None
            self._tles = parse_tles(p.read_text())
            return self._tles

    def satellite(self, name: str):
        EarthSatellite, _load, _wgs = _skyfield()
        tl = self.tles()
        key = next((k for k in tl if k.upper() == name.upper()), None) or \
            next((k for k in tl if name.upper() in k.upper()), None)
        if key is None:
            raise BadParam(f"no TLE for {name!r}", hint="names as in Celestrak, e.g. 'ISS (ZARYA)', 'NOAA 19'")
        l1, l2 = tl[key]
        return EarthSatellite(l1, l2, key, self.ts)

    def downlink(self, key_or_name: str) -> dict:
        k = key_or_name.lower()
        hit = next((d for d in KNOWN if d["key"] == k), None) or \
            next((d for d in KNOWN if d["match"].lower() in k or k in d["match"].lower()), None)
        if hit is None:
            raise BadParam(f"unknown downlink {key_or_name!r}", hint=", ".join(d["key"] for d in KNOWN))
        return hit

    # ------------------------------------------------------------------ passes / Doppler
    def passes(self, sat_name: str, qth: tuple[float, float], *, hours: float = 24, min_elev_deg: float = 10,
               start: float | None = None) -> list[dict]:
        _E, _load, wgs84 = _skyfield()
        sat = self.satellite(sat_name)
        here = wgs84.latlon(*qth)
        t0 = self.ts.from_datetime(_dt(start or time.time()))
        t1 = self.ts.from_datetime(_dt((start or time.time()) + hours * 3600))
        times, events = sat.find_events(here, t0, t1, altitude_degrees=min_elev_deg)
        out, cur = [], {}
        for t, e in zip(times, events):
            if e == 0:
                cur = {"aos": t.utc_datetime().timestamp()}
            elif e == 1 and cur:
                alt, az, _ = (sat - here).at(t).altaz()
                cur.update(tca=t.utc_datetime().timestamp(), max_elev_deg=round(float(alt.degrees), 1),
                           az_at_max=int(round(float(az.degrees))))
            elif e == 2 and cur.get("tca"):
                cur["los"] = t.utc_datetime().timestamp()
                cur["duration_s"] = round(cur["los"] - cur["aos"])
                cur["aos_utc"] = time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime(cur["aos"]))
                out.append(cur)
                cur = {}
        return [{"satellite": sat.name, **p} for p in out]

    def doppler(self, sat_name: str, qth: tuple[float, float], f_hz: float, at: float) -> dict:
        _E, _load, wgs84 = _skyfield()
        sat = self.satellite(sat_name)
        here = wgs84.latlon(*qth)
        t = self.ts.from_datetime(_dt(at))
        topo = (sat - here).at(t)
        alt, az, dist, _, _, rr = topo.frame_latlon_and_rates(here)
        rate = rr.m_per_s
        return {"freq_hz": int(round(f_hz * (1 - rate / C_M_S))), "shift_hz": int(round(-f_hz * rate / C_M_S)),
                "elev_deg": round(float(alt.degrees), 1), "az_deg": round(float(az.degrees), 1),
                "range_km": int(round(float(dist.km))), "range_rate_m_s": round(float(rate), 1)}


def _dt(ts: float):
    from datetime import datetime, timezone
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def track(events, st, sats: "Satellites", downlink: dict, qth: tuple[float, float], aos: float, los: float, *,
          chunk_s: float = 10.0, max_wait_s: float = 3 * 3600, audio_dir: Path | None = None, job=None) -> dict:
    """Record a pass from AOS to LOS in chunks retuned for Doppler, decoding each chunk if the downlink
    has a decoder. The whole pass is also kept as one WAV."""
    import numpy as np

    from listening_post import capture, dsp
    from listening_post.decoders import registry
    from listening_post.hunt import Target, _decode_and_record

    wait = aos - time.time()
    if wait > max_wait_s:
        raise BadParam(f"pass starts in {wait / 60:.0f} min; schedule closer to AOS (max {max_wait_s / 3600:.0f} h)")
    src = st.source
    while src.realtime and time.time() < aos:
        if job is not None:
            job.report(0.0, f"waiting for AOS in {aos - time.time():.0f} s")
        time.sleep(min(5.0, max(0.0, aos - time.time())))
    dec = registry.get(downlink["decoder"]) if downlink.get("decoder") else None
    chunks, audio_all, frames = [], [], []
    n_chunks = max(1, int(np.ceil((los - aos) / chunk_s)))
    t_model = aos  # pass time the chunk represents (wall clock for live sources)
    for k in range(n_chunks):
        if job is not None:
            job.report(k / n_chunks, f"chunk {k + 1}/{n_chunks}")
        if src.realtime:
            t_model = time.time()
            if t_model >= los:
                break
        dur = min(chunk_s, los - t_model) if src.realtime else chunk_s
        dop = sats.doppler(downlink["match"], qth, downlink["freq_hz"], t_model + dur / 2)
        with st.lock:
            audio, ch = capture.capture_audio(src, dop["freq_hz"], downlink["mode"], dur)
            st.touch()
        audio_all.append(audio)
        row = {"t": round(t_model, 1), "freq_hz": dop["freq_hz"], "shift_hz": dop["shift_hz"], "elev_deg": dop["elev_deg"]}
        if dec is not None:
            t = Target(st, dop["freq_hz"], None, None)
            att = _decode_and_record(events, t, dec, audio, dop["freq_hz"], dur, ch.t_start if ch else t_model, 0.0,
                                     src, ch)
            row.update(decoded=len(att["messages"]), event=att["event"])
            frames += [m.get("frame") or m.get("message") or m.get("text") for m in att["messages"]]
        chunks.append(row)
        if not src.realtime:
            t_model += dur
    path = None
    if audio_dir is not None and audio_all:
        path = audio_dir / f"pass_{downlink['key']}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(aos))}.wav"
        dsp.write_wav(path, np.concatenate(audio_all))
    uniq = list(dict.fromkeys(f for f in frames if f))
    ev = events.add("satellite_pass", station=st.handle, task=st.task, f_center=downlink["freq_hz"], t_start=aos, t_end=los,
                    confirmed=bool(uniq and dec is not None and dec.stability == "stable"),
                    summary=f"{downlink['what']}: {len(chunks)} chunk(s), {len(uniq)} unique decode(s)",
                    payload={"downlink": downlink, "chunks": chunks, "decodes": uniq[:200], "wav": str(path) if path else None})
    return {"event": ev, "downlink": downlink["what"], "chunks": chunks, "unique_decodes": uniq[:100],
            "decoded": len(uniq), "wav": str(path) if path else None}
