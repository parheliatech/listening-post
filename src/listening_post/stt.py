"""Speech-to-text for `listen` (SPEC §9): faster-whisper with its bundled Silero VAD.

Radio audio is mostly noise between transmissions, and Whisper invents text for noise. Three
guards: VAD drops non-speech before decoding; segments with a high no-speech probability, a low
average log-probability or a high compression ratio (repetition) are dropped; and a short list
of phrases Whisper is known to hallucinate on silence is removed when they stand alone.
"""
from __future__ import annotations

import os
import threading

import numpy as np
from scipy import signal as sps

from listening_post.errors import DecoderMissing

DEFAULT_MODEL = os.environ.get("LP_STT_MODEL", "base")
_HALLUCINATIONS = {
    "thank you.", "thanks for watching!", "thank you for watching.", "thank you for watching!", "you",
    "bye.", "please subscribe.", "subtitles by the amara.org community", ".", "thank you so much.",
}
_models: dict[tuple, object] = {}
_lock = threading.Lock()


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def _model(name: str):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise DecoderMissing("speech-to-text is not installed", hint="pip install 'listening-post-mcp[stt]'") from None
    with _lock:
        for key in list(_models):
            if key[0] == name:
                return _models[key]
        last = None
        # GPU when ctranslate2 can use it, CPU int8 otherwise (always works)
        for device, ctype in (("cuda", "float32"), ("cpu", "int8")):
            try:
                import ctranslate2
                if device == "cuda" and ctranslate2.get_cuda_device_count() == 0:
                    continue
                m = WhisperModel(name, device=device, compute_type=ctype)
                # CUDA libraries (cuBLAS, cuDNN) load only on the first inference: try one here, so a GPU
                # without them falls back to the CPU instead of failing the caller's transcription
                list(m.transcribe(np.zeros(8_000, dtype=np.float32), language="en", beam_size=1)[0])
                _models[(name, device)] = m
                return m
            except Exception as e:  # unsupported GPU, missing CUDA libraries…
                last = e
        raise DecoderMissing(f"could not load Whisper model {name!r}: {last}",
                             hint="models download from Hugging Face on first use; check network access")


def transcribe(audio: np.ndarray, rate: int, *, model: str | None = None, language: str | None = None,
               task: str = "transcribe") -> dict:
    """task='translate' gives English text from speech in any language Whisper knows (local: nothing
    leaves the machine)."""
    name = model or DEFAULT_MODEL
    m = _model(name)
    a = np.asarray(audio, dtype=np.float64)
    if rate != 16_000:
        from fractions import Fraction
        fr = Fraction(16_000, int(rate)).limit_denominator(1000)
        a = sps.resample_poly(a, fr.numerator, fr.denominator)
    pk = float(np.percentile(np.abs(a), 99.5)) if len(a) else 0.0
    if pk > 0:
        a = a * (0.5 / pk)
    if task not in ("transcribe", "translate"):
        raise ValueError("task must be transcribe or translate")
    segs, info = m.transcribe(a.astype(np.float32), language=language, vad_filter=True, beam_size=5,
                              condition_on_previous_text=False, task=task)
    kept, dropped = [], 0
    for s in segs:
        text = s.text.strip()
        bad = (s.no_speech_prob > 0.6 or s.avg_logprob < -1.0 or s.compression_ratio > 2.4
               or text.lower() in _HALLUCINATIONS or not text)
        if bad:
            dropped += 1
            continue
        kept.append({"start_s": round(s.start, 2), "end_s": round(s.end, 2), "text": text,
                     "avg_logprob": round(s.avg_logprob, 2), "no_speech_prob": round(s.no_speech_prob, 2)})
    device = next((k[1] for k in _models if k[0] == name), "?")
    return {"text": " ".join(x["text"] for x in kept), "segments": kept, "dropped_segments": dropped,
            "language": info.language, "language_probability": round(info.language_probability, 2),
            "model": name, "device": device, "task": task}
