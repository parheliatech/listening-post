"""Text translation (SPEC §9, Phase 4e): pluggable, local first.

Speech is translated by Whisper itself (stt.transcribe(task='translate')). For text — decoded NAVTEX,
transcripts, CW/RTTY traffic — the only built-in backend is Argos Translate, which runs locally
when installed. Cloud backends would send radio content off the machine, so none is enabled here;
adding one should be an explicit, opt-in configuration.
"""
from __future__ import annotations

from listening_post.errors import DecoderMissing


def backends() -> dict:
    out = {"whisper (speech → English)": _has("faster_whisper"), "argos (text, local)": _has("argostranslate")}
    return {k: ("installed" if v else "not installed") for k, v in out.items()}


def _has(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


def translate_text(text: str, source: str, target: str = "en") -> dict:
    if not _has("argostranslate"):
        raise DecoderMissing("no local text translation backend installed",
                             hint="pip install argostranslate (models download on first use); speech can be "
                                  "translated with listen(translate=yes) via Whisper")
    import argostranslate.package as pkg
    import argostranslate.translate as tr
    langs = {lang.code: lang for lang in tr.get_installed_languages()}
    if source not in langs or target not in langs:
        pkg.update_package_index()
        avail = [p for p in pkg.get_available_packages() if p.from_code == source and p.to_code == target]
        if not avail:
            raise DecoderMissing(f"no Argos model for {source} → {target}")
        pkg.install_from_path(avail[0].download())
        langs = {lang.code: lang for lang in tr.get_installed_languages()}
    out = langs[source].get_translation(langs[target]).translate(text)
    return {"text": out, "source": source, "target": target, "backend": "argos (local)"}
