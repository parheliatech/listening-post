"""Runtime configuration from environment variables (SPEC §11)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Config:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("LP_DATA_DIR", Path.home() / ".local/share/listening-post")))
    client_name: str = "listening-post"
    max_stations: int = int(_env_float("LP_MAX_STATIONS", 6))
    max_public_stations: int = int(_env_float("LP_MAX_PUBLIC_STATIONS", 2))
    public_session_cap_s: float = _env_float("LP_PUBLIC_SESSION_CAP_S", 30 * 60)
    public_idle_disconnect_s: float = _env_float("LP_PUBLIC_IDLE_S", 5 * 60)
    max_tool_block_s: float = _env_float("LP_MAX_TOOL_BLOCK_S", 55)
    qth: str | None = os.environ.get("LP_QTH")  # "lat,lon" or Maidenhead locator
    qrz_user: str | None = os.environ.get("QRZ_USER")
    qrz_key: str | None = field(default=os.environ.get("QRZ_KEY"), repr=False)  # QRZ XML password; never logged
    dx_callsign: str | None = os.environ.get("DX_CALLSIGN")  # required before any DX spot can be posted
    rtl_tcp_bin: str = os.environ.get("LP_RTL_TCP", "rtl_tcp")

    def ensure_dirs(self) -> None:
        for sub in ("", "audio", "iq", "images", "spurmaps"):
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "events.sqlite"
