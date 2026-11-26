"""Maidenhead locators, great-circle distance and bearings (SPEC §8)."""
from __future__ import annotations

import math
import re

from listening_post.errors import BadParam

EARTH_KM = 6371.0
_LOC = re.compile(r"^[A-Ra-r]{2}(\d{2}([A-Xa-x]{2}(\d{2})?)?)?$")


def locator_to_latlon(loc: str) -> tuple[float, float]:
    """Centre of a 2/4/6/8-character Maidenhead square."""
    loc = loc.strip()
    if not _LOC.match(loc):
        raise BadParam(f"not a Maidenhead locator: {loc!r}")
    loc = loc.upper()
    lon, lat = -180.0, -90.0
    lon += (ord(loc[0]) - 65) * 20
    lat += (ord(loc[1]) - 65) * 10
    w, h = 20.0, 10.0
    if len(loc) >= 4:
        lon += int(loc[2]) * 2
        lat += int(loc[3])
        w, h = 2.0, 1.0
    if len(loc) >= 6:
        lon += (ord(loc[4]) - 65) * 5 / 60
        lat += (ord(loc[5]) - 65) * 2.5 / 60
        w, h = 5 / 60, 2.5 / 60
    if len(loc) >= 8:
        lon += int(loc[6]) * 0.5 / 60
        lat += int(loc[7]) * 0.25 / 60
        w, h = 0.5 / 60, 0.25 / 60
    return lat + h / 2, lon + w / 2


def latlon_to_locator(lat: float, lon: float, chars: int = 6) -> str:
    lon += 180
    lat += 90
    out = chr(65 + int(lon // 20)) + chr(65 + int(lat // 10))
    lon %= 20
    lat %= 10
    out += str(int(lon // 2)) + str(int(lat // 1))
    if chars >= 6:
        lon %= 2
        lat %= 1
        out += chr(97 + int(lon * 12)) + chr(97 + int(lat * 24))
    return out


def parse_position(text: str) -> tuple[float, float]:
    """'lat,lon' or a Maidenhead locator."""
    t = str(text).strip()
    m = re.match(r"^\(?\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*\)?$", t)
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise BadParam(f"position out of range: {text!r}")
        return lat, lon
    return locator_to_latlon(t)


def distance_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_KM * math.asin(min(1.0, math.sqrt(h)))


def bearing_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    y = math.sin(lo2 - lo1) * math.cos(la2)
    x = math.cos(la1) * math.sin(la2) - math.sin(la1) * math.cos(la2) * math.cos(lo2 - lo1)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def path(a: tuple[float, float], b: tuple[float, float]) -> dict:
    """Short- and long-path bearing and distance."""
    d = distance_km(a, b)
    sp = bearing_deg(a, b)
    return {"short_path": {"bearing_deg": round(sp, 1), "distance_km": round(d, 1)},
            "long_path": {"bearing_deg": round((sp + 180) % 360, 1), "distance_km": round(2 * math.pi * EARTH_KM - d, 1)}}
