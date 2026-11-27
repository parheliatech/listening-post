"""Runtime configuration (SPEC §11): environment variables, then the config file, then defaults.

Config file: $LP_CONFIG or ~/.config/listening-post/config.env — KEY=VALUE lines, # comments.
Environment variables override it, so an MCP client's launch environment still wins.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_FILE = Path(os.environ.get("LP_CONFIG", Path.home() / ".config" / "listening-post" / "config.env"))


def _read_file(p: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


_FILE = _read_file(CONFIG_FILE)


def _get(name: str, default=None):
    return os.environ.get(name, _FILE.get(name, default))


def _env_float(name: str, default: float) -> float:
    try:
        return float(_get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Config:
    data_dir: Path = field(default_factory=lambda: Path(_get("LP_DATA_DIR", Path.home() / ".local/share/listening-post")))
    client_name: str = "listening-post"
    max_stations: int = int(_env_float("LP_MAX_STATIONS", 6))
    max_public_stations: int = int(_env_float("LP_MAX_PUBLIC_STATIONS", 2))
    public_session_cap_s: float = _env_float("LP_PUBLIC_SESSION_CAP_S", 30 * 60)
    public_idle_disconnect_s: float = _env_float("LP_PUBLIC_IDLE_S", 5 * 60)
    max_tool_block_s: float = _env_float("LP_MAX_TOOL_BLOCK_S", 55)
    qth: str | None = _get("LP_QTH")  # "lat,lon" or Maidenhead locator
    qrz_user: str | None = _get("QRZ_USER")
    qrz_key: str | None = field(default=_get("QRZ_KEY"), repr=False)  # QRZ XML password; never logged
    dx_callsign: str | None = _get("DX_CALLSIGN")  # required before any DX spot can be posted
    rtl_tcp_bin: str = _get("LP_RTL_TCP", "rtl_tcp")
    # local dongle's crystal error, applied when station_open doesn't pass params.ppm (measure against a
    # known carrier: an rtl_tcp offset of +x ppm needs ppm = -x)
    rtl_ppm: int = int(_env_float("LP_RTL_PPM", 0))

    def ensure_dirs(self) -> None:
        for sub in ("", "audio", "iq", "images", "spurmaps"):
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "events.sqlite"
