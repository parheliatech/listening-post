from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


class DemodMode(str, Enum):
    AM = "AM"
    SAM = "SAM"
    NFM = "NFM"
    WFM = "WFM"
    USB = "USB"
    LSB = "LSB"
    CW = "CW"
    RAW = "RAW"


class AGCMode(str, Enum):
    OFF = "Manual"
    FAST = "Rápido"
    MEDIUM = "Medio"
    SLOW = "Lento"


class SDRProtocol(str, Enum):
    SIMULATOR = "simulator"
    RTL_TCP = "rtl_tcp"
    KIWISDR = "kiwisdr"
    OPENWEBRX = "openwebrx"
    WEBSDR = "websdr"
    SPYSERVER = "spyserver"


@dataclass(slots=True)
class SDRCapabilities:
    """Capacidades reportadas por el conector SDR activo."""
    provides_iq: bool = True
    provides_remote_fft: bool = False
    provides_remote_audio: bool = False
    sample_rate: int = 2_048_000
    audio_rate: int = 48_000
    min_freq_hz: int = 100_000
    max_freq_hz: int = 1_766_000_000
    supports_gain: bool = True
    fft_bins: int = 2048


@dataclass(slots=True)
class ServerInfo:
    """Entrada del directorio global de receptores SDR."""
    id: Optional[int] = None
    name: str = ""
    protocol: SDRProtocol = SDRProtocol.KIWISDR
    host: str = ""
    port: int = 8073
    url: str = ""
    country: str = ""
    locator: str = ""  # Maidenhead grid
    lat: float = 0.0
    lon: float = 0.0
    bands: str = ""
    antenna: str = ""
    snr_db: float = 0.0
    users_online: int = 0
    users_max: int = 4
    ping_ms: Optional[float] = None
    is_favorite: bool = False
    last_connected: Optional[str] = None


@dataclass(slots=True)
class MemoryChannel:
    """Canal guardado en el gestor de memorias."""
    id: Optional[int] = None
    label: str = ""
    freq_hz: int = 7_100_000
    mode: DemodMode = DemodMode.LSB
    bandwidth_hz: int = 2800
    notes: str = ""


@dataclass(slots=True)
class NetworkStats:
    """Telemetría en tiempo real de red y buffers."""
    connected: bool = False
    protocol: str = "-"
    endpoint: str = "-"
    latency_ms: float = 0.0
    rx_kbps: float = 0.0
    packets_lost: int = 0
    iq_buffer_pct: float = 0.0
    audio_buffer_pct: float = 0.0


@dataclass(slots=True)
class DSPConfig:
    """Parámetros en caliente de la cadena DSP."""
    mode: DemodMode = DemodMode.USB
    filter_low_hz: int = 300
    filter_high_hz: int = 2800
    agc_mode: AGCMode = AGCMode.MEDIUM
    manual_gain_db: float = 20.0
    squelch_db: float = -120.0
    dnr_enabled: bool = False
    dnr_strength: float = 0.45
    auto_notch_enabled: bool = False
    nb_enabled: bool = False
    nb_threshold: float = 4.0
    cw_pitch_hz: int = 700
    wfm_stereo: bool = True


@dataclass(slots=True)
class DXMarker:
    """Marcador de plan de banda o estación DX en el dial de la cascada."""
    freq_hz: int
    label: str
    mode: Optional[DemodMode] = None
    category: str = "bandplan"


@dataclass(slots=True)
class BandOption:
    """Banda o perfil sintonizable disponible en el receptor SDR activo."""
    label: str
    freq_hz: int
    low_hz: int = 0
    high_hz: int = 0
    mode: Optional[DemodMode] = None
    band_index: Optional[int] = None
    profile_id: Optional[str] = None
    key: str = ""
    tooltip: str = ""


@dataclass(slots=True)
class StationProfile:
    """Perfil de estación de radioaficionado obtenido desde QRZ.com y redes alternativas."""

    callsign: str
    queried_callsign: str = ""
    found: bool = False
    primary_source: str = ""
    sources_used: list[str] = field(default_factory=list)
    source_log: list[str] = field(default_factory=list)
    fetched_at: str = ""

    name: str = ""
    nickname: str = ""
    license_class: str = ""
    station_type: str = ""
    license_status: str = ""
    grant_date: str = ""
    expiry_date: str = ""
    previous_call: str = ""
    aliases: str = ""
    trustee: str = ""
    manager: str = ""

    qth: str = ""
    address: str = ""
    state: str = ""
    postal_code: str = ""
    country: str = ""
    country_code: str = ""
    continent: str = ""
    dxcc: str = ""
    grid: str = ""
    lat: Optional[float] = None
    lon: Optional[float] = None
    cq_zone: str = ""
    itu_zone: str = ""
    iota: str = ""
    timezone: str = ""

    qsl_info: str = ""
    qsl_lotw: Optional[bool] = None
    qsl_eqsl: Optional[bool] = None
    qsl_bureau: Optional[bool] = None
    qsl_direct: Optional[bool] = None
    email: str = ""
    website: str = ""
    profile_url: str = ""
    dmr_id: str = ""
    lookups: str = ""

    flag_url: str = ""
    photo_urls: list[str] = field(default_factory=list)
    bio_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serializa el perfil a un diccionario apto para JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StationProfile:
        """Reconstruye un StationProfile ignorando claves desconocidas o ausentes."""
        if not isinstance(data, dict):
            return cls(callsign="")

        def _opt_float(v: Any) -> Optional[float]:
            if v is None or v == "":
                return None
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        def _opt_bool(v: Any) -> Optional[bool]:
            if v is None:
                return None
            if isinstance(v, bool):
                return v
            if isinstance(v, (int, float)):
                return bool(v)
            s = str(v).strip().lower()
            if s in {"1", "true", "yes", "y", "si", "sí"}:
                return True
            if s in {"0", "false", "no", "n"}:
                return False
            return None

        def _str_list(v: Any) -> list[str]:
            if isinstance(v, list):
                return [str(item) for item in v if item is not None and str(item).strip()]
            return []

        return cls(
            callsign=str(data.get("callsign") or ""),
            queried_callsign=str(data.get("queried_callsign") or ""),
            found=bool(data.get("found", False)),
            primary_source=str(data.get("primary_source") or ""),
            sources_used=_str_list(data.get("sources_used")),
            source_log=_str_list(data.get("source_log")),
            fetched_at=str(data.get("fetched_at") or ""),
            name=str(data.get("name") or ""),
            nickname=str(data.get("nickname") or ""),
            license_class=str(data.get("license_class") or ""),
            station_type=str(data.get("station_type") or ""),
            license_status=str(data.get("license_status") or ""),
            grant_date=str(data.get("grant_date") or ""),
            expiry_date=str(data.get("expiry_date") or ""),
            previous_call=str(data.get("previous_call") or ""),
            aliases=str(data.get("aliases") or ""),
            trustee=str(data.get("trustee") or ""),
            manager=str(data.get("manager") or ""),
            qth=str(data.get("qth") or ""),
            address=str(data.get("address") or ""),
            state=str(data.get("state") or ""),
            postal_code=str(data.get("postal_code") or ""),
            country=str(data.get("country") or ""),
            country_code=str(data.get("country_code") or ""),
            continent=str(data.get("continent") or ""),
            dxcc=str(data.get("dxcc") or ""),
            grid=str(data.get("grid") or ""),
            lat=_opt_float(data.get("lat")),
            lon=_opt_float(data.get("lon")),
            cq_zone=str(data.get("cq_zone") or ""),
            itu_zone=str(data.get("itu_zone") or ""),
            iota=str(data.get("iota") or ""),
            timezone=str(data.get("timezone") or ""),
            qsl_info=str(data.get("qsl_info") or ""),
            qsl_lotw=_opt_bool(data.get("qsl_lotw")),
            qsl_eqsl=_opt_bool(data.get("qsl_eqsl")),
            qsl_bureau=_opt_bool(data.get("qsl_bureau")),
            qsl_direct=_opt_bool(data.get("qsl_direct")),
            email=str(data.get("email") or ""),
            website=str(data.get("website") or ""),
            profile_url=str(data.get("profile_url") or ""),
            dmr_id=str(data.get("dmr_id") or ""),
            lookups=str(data.get("lookups") or ""),
            flag_url=str(data.get("flag_url") or ""),
            photo_urls=_str_list(data.get("photo_urls")),
            bio_text=str(data.get("bio_text") or ""),
        )


@dataclass(slots=True)
class DXFunSpot:
    """Spot o registro de actividad en vivo de DX Fun Cluster (https://www.dxfuncluster.com/)."""
    rowid: int
    spotter: str
    dx_call: str
    freq_khz: float
    freq_hz: int
    comments: str
    time_str: str
    dx_country: str = ""
    dx_pfx: str = ""
    dx_cont: str = ""
    dx_cq: str = ""
    dx_itu: str = ""
    spotter_country: str = ""
    spotter_pfx: str = ""
    spotter_cont: str = ""
    spotter_cq: str = ""
    spotter_itu: str = ""
    grid: str = ""
    flag_num: str = ""
    is_dxfun: bool = False
    spotter_lotw: bool = False
    dx_lotw: bool = False
    band: str = ""
    mode_hint: Optional[DemodMode] = None


# Bandas internacionales para superposición en Panadapter
BAND_MARKERS: list[tuple[int, int, str]] = [
    (135_700, 137_800, "2200m"),
    (472_000, 479_000, "630m"),
    (526_500, 1_606_500, "AM BC"),
    (1_800_000, 2_000_000, "160m"),
    (3_500_000, 3_800_000, "80m"),
    (5_351_500, 5_366_500, "60m"),
    (7_000_000, 7_200_000, "40m"),
    (10_100_000, 10_150_000, "30m"),
    (14_000_000, 14_350_000, "20m"),
    (18_068_000, 18_168_000, "17m"),
    (21_000_000, 21_450_000, "15m"),
    (24_890_000, 24_990_000, "12m"),
    (28_000_000, 29_700_000, "10m"),
    (50_000_000, 52_000_000, "6m"),
    (87_500_000, 108_000_000, "FM BC"),
    (118_000_000, 137_000_000, "AIR"),
    (144_000_000, 146_000_000, "2m"),
    (430_000_000, 440_000_000, "70cm"),
]

# Marcadores DX / Plan de Bandas IARU detallados para el dial bajo la cascada
DX_MARKERS: list[DXMarker] = [
    DXMarker(1_836_000, "QRP CW", DemodMode.CW),
    DXMarker(1_840_000, "FT8", DemodMode.USB),
    DXMarker(1_910_000, "SSB DX", DemodMode.LSB),
    DXMarker(3_560_000, "QRP CW", DemodMode.CW),
    DXMarker(3_573_000, "FT8", DemodMode.USB),
    DXMarker(3_690_000, "QRP SSB", DemodMode.LSB),
    DXMarker(3_760_000, "Emerg. Reg 1", DemodMode.LSB),
    DXMarker(5_357_000, "FT8 60m", DemodMode.USB),
    DXMarker(7_030_000, "QRP CW", DemodMode.CW),
    DXMarker(7_047_500, "FT4", DemodMode.USB),
    DXMarker(7_074_000, "FT8", DemodMode.USB),
    DXMarker(7_090_000, "QRP SSB", DemodMode.LSB),
    DXMarker(7_110_000, "Emerg. Reg 1", DemodMode.LSB),
    DXMarker(7_175_000, "DX up", DemodMode.LSB),
    DXMarker(10_116_000, "QRP CW", DemodMode.CW),
    DXMarker(10_136_000, "FT8", DemodMode.USB),
    DXMarker(14_060_000, "QRP CW", DemodMode.CW),
    DXMarker(14_074_000, "FT8", DemodMode.USB),
    DXMarker(14_195_000, "DX Exp", DemodMode.USB),
    DXMarker(14_285_000, "QRP SSB", DemodMode.USB),
    DXMarker(14_300_000, "Emerg. Global", DemodMode.USB),
    DXMarker(18_100_000, "FT8", DemodMode.USB),
    DXMarker(21_074_000, "FT8", DemodMode.USB),
    DXMarker(21_285_000, "QRP SSB", DemodMode.USB),
    DXMarker(24_915_000, "FT8", DemodMode.USB),
    DXMarker(27_555_000, "11m DX", DemodMode.USB),
    DXMarker(28_074_000, "FT8", DemodMode.USB),
    DXMarker(28_360_000, "QRP SSB", DemodMode.USB),
    DXMarker(50_313_000, "FT8 6m", DemodMode.USB),
    DXMarker(121_500_000, "AIR Emerg.", DemodMode.AM),
    DXMarker(144_174_000, "FT8 2m", DemodMode.USB),
    DXMarker(145_500_000, "FM Call", DemodMode.NFM),
]
