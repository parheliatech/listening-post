from __future__ import annotations

import re

from listening_post._vendor.omnisdr.core.i18n import tr
from listening_post._vendor.omnisdr.core.models import BandOption, DemodMode, SDRProtocol, ServerInfo

# Catálogo estándar de bandas con frecuencia central/llamada y modo recomendado:
# (label, low_hz, high_hz, default_freq_hz, default_mode, tooltip)
_STANDARD_BANDS: list[tuple[str, int, int, int, DemodMode, str]] = [
    ("LW", 130_000, 300_000, 198_000, DemodMode.AM, "Onda Larga / Balizas (130–300 kHz)"),
    ("MW / AM", 526_500, 1_606_500, 1_000_000, DemodMode.AM, "Onda Media Broadcast (530–1610 kHz)"),
    ("160m", 1_800_000, 2_000_000, 1_850_000, DemodMode.LSB, "Banda 160m (1.8–2.0 MHz)"),
    ("80m", 3_500_000, 4_000_000, 3_650_000, DemodMode.LSB, "Banda 80m (3.5–4.0 MHz)"),
    ("60m", 5_351_500, 5_366_500, 5_357_000, DemodMode.USB, "Banda 60m (5.35–5.37 MHz)"),
    ("49m BC", 5_900_000, 6_200_000, 6_070_000, DemodMode.AM, "Onda Corta 49m (5.9–6.2 MHz)"),
    ("40m", 7_000_000, 7_300_000, 7_100_000, DemodMode.LSB, "Banda 40m (7.0–7.3 MHz)"),
    ("31m BC", 9_400_000, 9_900_000, 9_550_000, DemodMode.AM, "Onda Corta 31m (9.4–9.9 MHz)"),
    ("30m", 10_100_000, 10_150_000, 10_136_000, DemodMode.USB, "Banda 30m CW/Dig (10.1–10.15 MHz)"),
    ("20m", 14_000_000, 14_350_000, 14_200_000, DemodMode.USB, "Banda 20m (14.0–14.35 MHz)"),
    ("17m", 18_068_000, 18_168_000, 18_120_000, DemodMode.USB, "Banda 17m (18.07–18.17 MHz)"),
    ("15m", 21_000_000, 21_450_000, 21_250_000, DemodMode.USB, "Banda 15m (21.0–21.45 MHz)"),
    ("12m", 24_890_000, 24_990_000, 24_940_000, DemodMode.USB, "Banda 12m (24.89–24.99 MHz)"),
    ("11m CB", 26_965_000, 27_900_000, 27_555_000, DemodMode.USB, "Banda Ciudadana / 11m DX (27 MHz)"),
    ("10m", 28_000_000, 29_700_000, 28_450_000, DemodMode.USB, "Banda 10m (28.0–29.7 MHz)"),
    ("6m", 50_000_000, 52_000_000, 50_150_000, DemodMode.USB, "Banda 6m VHF (50–52 MHz)"),
    ("4m", 70_000_000, 70_500_000, 70_200_000, DemodMode.USB, "Banda 4m VHF (70.0–70.5 MHz)"),
    ("FM BC", 87_500_000, 108_000_000, 98_000_000, DemodMode.WFM, "FM Comercial (87.5–108 MHz)"),
    ("AIR", 118_000_000, 137_000_000, 121_500_000, DemodMode.AM, "Banda Aérea (118–137 MHz)"),
    ("2m", 144_000_000, 148_000_000, 145_500_000, DemodMode.NFM, "Banda 2m VHF (144–148 MHz)"),
    ("70cm", 430_000_000, 440_000_000, 433_500_000, DemodMode.NFM, "Banda 70cm UHF (430–440 MHz)"),
    ("PMR446", 446_000_000, 446_200_000, 446_050_000, DemodMode.NFM, "PMR 446 MHz"),
    ("23cm", 1_240_000_000, 1_300_000_000, 1_296_200_000, DemodMode.USB, "Banda 23cm (1.24–1.30 GHz)"),
    ("QO-100", 10_489_400_000, 10_490_000_000, 10_489_750_000, DemodMode.USB, "Satélite QO-100 NB (10.49 GHz)"),
]

_DEFAULT_LABELS_BY_PROTOCOL: dict[SDRProtocol, tuple[str, ...]] = {
    SDRProtocol.KIWISDR: (
        "LW", "MW / AM", "160m", "80m", "60m", "40m", "31m BC", "30m", "20m", "17m", "15m", "12m", "11m CB", "10m",
    ),
    SDRProtocol.RTL_TCP: ("11m CB", "10m", "6m", "FM BC", "AIR", "2m", "70cm", "PMR446", "23cm"),
    SDRProtocol.SPYSERVER: ("160m", "80m", "40m", "20m", "15m", "10m", "6m", "FM BC", "AIR", "2m", "70cm"),
    SDRProtocol.SIMULATOR: ("80m", "40m", "20m", "15m", "11m CB", "10m", "6m", "FM BC", "AIR", "2m", "70cm"),
    SDRProtocol.OPENWEBRX: ("80m", "40m", "20m", "10m", "6m", "FM BC", "AIR", "2m", "70cm"),
    SDRProtocol.WEBSDR: ("80m", "40m", "20m", "15m", "11m CB", "10m", "2m", "70cm"),
}


def parse_band_ranges_mhz(bands_text: str) -> list[tuple[int, int]]:
    """Extrae intervalos (low_hz, high_hz) en MHz desde textos tipo '3.4-3.8M, 6.4-7.2M'."""
    ranges: list[tuple[int, int]] = []
    for lo_s, hi_s in re.findall(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*M", bands_text or "", re.I):
        try:
            lo_hz = int(round(float(lo_s) * 1_000_000))
            hi_hz = int(round(float(hi_s) * 1_000_000))
            if hi_hz > lo_hz:
                ranges.append((lo_hz, hi_hz))
        except ValueError:
            continue
    return ranges


def infer_mode_for_freq(freq_hz: int, label: str = "") -> DemodMode:
    """Selecciona el modo de demodulación habitual para una frecuencia o nombre de banda."""
    txt = (label or "").lower()
    if "cw" in txt:
        return DemodMode.CW
    if any(k in txt for k in ("fm bc", "wfm", "broadcast fm", "radio fm")):
        return DemodMode.WFM
    if any(k in txt for k in ("air", "aérea", "mw", "lw", "am ", " am", "sw ")):
        return DemodMode.AM
    for std_lbl, lo_hz, hi_hz, _, mode, _ in _STANDARD_BANDS:
        if lo_hz <= freq_hz <= hi_hz or (std_lbl.lower() == txt):
            return mode
    if 87_500_000 <= freq_hz <= 108_000_000:
        return DemodMode.WFM
    if freq_hz >= 50_000_000:
        return DemodMode.NFM
    if freq_hz < 1_800_000:
        return DemodMode.AM
    return DemodMode.LSB if freq_hz < 10_000_000 else DemodMode.USB


def band_label_for_freq(freq_hz: int, raw_name: str = "") -> str:
    """Devuelve etiqueta corta legible para una banda o frecuencia."""
    clean = (raw_name or "").strip()
    if clean:
        if clean.isdigit() and clean in {"160", "80", "60", "40", "30", "20", "17", "15", "12", "11", "10", "6", "4", "2"}:
            return f"{clean}m"
        return clean
    for lbl, lo_hz, hi_hz, _, _, _ in _STANDARD_BANDS:
        if lo_hz <= freq_hz <= hi_hz:
            return lbl
    if freq_hz >= 1_000_000_000:
        return f"{freq_hz / 1_000_000_000:.2f}G"
    if freq_hz >= 1_000_000:
        return f"{freq_hz / 1_000_000:.1f}M"
    return f"{freq_hz // 1000}k"


def estimate_freq_from_label(label: str, fallback_hz: int = 145_500_000) -> int:
    """Estima la frecuencia representativa a partir del nombre de un perfil o banda."""
    txt = (label or "").lower()
    m_mhz = re.search(r"(\d+(?:\.\d+)?)\s*mhz", txt)
    if m_mhz:
        return int(round(float(m_mhz.group(1)) * 1_000_000))
    m_khz = re.search(r"(\d+(?:\.\d+)?)\s*khz", txt)
    if m_khz:
        return int(round(float(m_khz.group(1)) * 1_000))
    for std_lbl, _, _, def_hz, _, _ in _STANDARD_BANDS:
        tok = std_lbl.split()[0].lower()
        if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", txt):
            return def_hz
    if "pmr" in txt or "446" in txt:
        return 446_050_000
    if "cb" in txt:
        return 27_555_000
    if "air" in txt:
        return 121_500_000
    if "fm" in txt:
        return 98_000_000
    if "vhf" in txt:
        return 145_500_000
    if "uhf" in txt:
        return 433_500_000
    if "hf" in txt:
        return 7_100_000
    return fallback_hz


def _build_standard_option(entry: tuple[str, int, int, int, DemodMode, str]) -> BandOption:
    lbl, lo_hz, hi_hz, def_hz, mode, tip = entry
    loc_tip = tr(f"dsp.band_tip.{lbl}")
    return BandOption(
        label=lbl,
        freq_hz=def_hz,
        low_hz=lo_hz,
        high_hz=hi_hz,
        mode=mode,
        key=f"std:{lbl}",
        tooltip=loc_tip if loc_tip != f"dsp.band_tip.{lbl}" else tip,
    )


def bands_for_server(server: ServerInfo) -> tuple[str, list[BandOption]]:
    """Genera (subtítulo_descriptivo, lista_de_bandas) inicial para cualquier protocolo SDR."""
    proto = server.protocol
    parsed_ranges = parse_band_ranges_mhz(server.bands)

    # Si hay rangos estrechos explícitos (p.ej. WebSDR con bandas específicas), convertir cada tramo
    if parsed_ranges and proto in (SDRProtocol.WEBSDR, SDRProtocol.OPENWEBRX):
        narrow = [r for r in parsed_ranges if (r[1] - r[0]) <= 12_000_000]
        if narrow:
            opts: list[BandOption] = []
            for idx, (lo_hz, hi_hz) in enumerate(narrow):
                mid = (lo_hz + hi_hz) // 2
                # Usar frecuencia de llamada estándar si cae dentro del tramo recibido
                tuned = mid
                mode = infer_mode_for_freq(mid)
                lbl = band_label_for_freq(mid)
                for std_lbl, s_lo, s_hi, s_def, s_mode, _ in _STANDARD_BANDS:
                    if lo_hz <= s_def <= hi_hz and not (s_lo > hi_hz or s_hi < lo_hz):
                        lbl = std_lbl
                        tuned = s_def
                        mode = s_mode
                        break
                opts.append(
                    BandOption(
                        label=lbl,
                        freq_hz=tuned,
                        low_hz=lo_hz,
                        high_hz=hi_hz,
                        mode=mode,
                        key=f"range:{idx}:{lo_hz}",
                        tooltip=f"{lo_hz / 1_000_000:.3f} – {hi_hz / 1_000_000:.3f} MHz",
                    )
                )
            sub = f"{proto.value.upper()} · {server.bands}" if server.bands else proto.value.upper()
            return sub, opts

    # Para receptores de cobertura continua o sin tramos detallados aún, filtrar catálogo del protocolo
    allowed_labels = set(_DEFAULT_LABELS_BY_PROTOCOL.get(proto, _DEFAULT_LABELS_BY_PROTOCOL[SDRProtocol.KIWISDR]))
    opts = []
    for entry in _STANDARD_BANDS:
        lbl, lo_hz, hi_hz, _, _, _ = entry
        if lbl not in allowed_labels:
            continue
        if parsed_ranges and not any(not (hi_hz < r_lo or lo_hz > r_hi) for r_lo, r_hi in parsed_ranges):
            continue
        opts.append(_build_standard_option(entry))

    if not opts:
        opts = [_build_standard_option(e) for e in _STANDARD_BANDS if e[0] in allowed_labels]

    sub_parts = [proto.value.upper()]
    if server.bands:
        sub_parts.append(server.bands)
    elif proto == SDRProtocol.KIWISDR:
        sub_parts.append("0.01 – 30 MHz")
    elif proto == SDRProtocol.RTL_TCP:
        sub_parts.append("24 – 1766 MHz")
    return " · ".join(sub_parts), opts
