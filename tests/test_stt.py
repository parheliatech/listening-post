"""Speech-to-text on a recorded NOAA weather radio clip (public domain NWS broadcast, local dongle).
Skipped when the stt extra or a cached Whisper model is unavailable (no network in CI)."""
import glob
import os
import wave
from pathlib import Path

import numpy as np
import pytest

from listening_post import stt
from listening_post.errors import DecoderMissing

CLIP = sorted(glob.glob(str(Path(__file__).parent / "fixtures" / "audio" / "noaa_wx_*.wav")))


def _load():
    with wave.open(CLIP[-1]) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


@pytest.fixture(scope="module")
def offline_model():
    if not stt.available() or not CLIP:
        pytest.skip("stt extra or fixture missing")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        stt._model(stt.DEFAULT_MODEL)
    except DecoderMissing:
        pytest.skip("no cached Whisper model")
    finally:
        os.environ.pop("HF_HUB_OFFLINE", None)


def test_weather_radio_transcript(offline_model):
    r = stt.transcribe(_load(), 12_000)
    t = r["text"].lower()
    assert r["language"] == "en" and ("wind" in t or "forecast" in t or "pressure" in t), t


def test_noise_gives_no_transcript(offline_model):
    noise = np.random.default_rng(0).standard_normal(12_000 * 8).astype(np.float32) * 0.2
    r = stt.transcribe(noise, 12_000)
    assert r["text"] == "", r


def test_translate_task_runs(offline_model):
    r = stt.transcribe(_load(), 12_000, task="translate")
    assert r["task"] == "translate" and r["text"]


def test_translation_backends_reported():
    from listening_post import translate
    b = translate.backends()
    assert "whisper (speech → English)" in b and "argos (text, local)" in b
    if b["argos (text, local)"] == "not installed":
        with pytest.raises(DecoderMissing):
            translate.translate_text("Bonjour", "fr")
