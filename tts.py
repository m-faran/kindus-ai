"""Local Kokoro ONNX voiceover synthesis engine for zero-rate-limit scene narration."""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any

DEFAULT_KOKORO_MODEL = "/home/faran/Web Projects/videos/assets/models/kokoro-v1.0.onnx"
DEFAULT_KOKORO_VOICES = "/home/faran/Web Projects/videos/assets/models/voices-v1.0.bin"
DEFAULT_KOKORO_VOICE = "af_heart"
DEFAULT_KOKORO_SPEED = 1.0

_ENGINE_LOCK = threading.Lock()
_ENGINE_CACHE: tuple[str, str, Any] | None = None


def resolve_kokoro_paths() -> tuple[Path, Path]:
    model_path = Path(os.getenv("KOKORO_MODEL_PATH", DEFAULT_KOKORO_MODEL).strip() or DEFAULT_KOKORO_MODEL)
    voices_path = Path(os.getenv("KOKORO_VOICES_PATH", DEFAULT_KOKORO_VOICES).strip() or DEFAULT_KOKORO_VOICES)
    return model_path, voices_path


def is_tts_available() -> bool:
    """Return True if local Kokoro ONNX model files exist and kokoro_onnx is importable."""
    model_path, voices_path = resolve_kokoro_paths()
    if not model_path.exists() or not voices_path.exists():
        return False
    try:
        import kokoro_onnx  # noqa: F401
        import soundfile  # noqa: F401
    except ImportError:
        return False
    return True


def clean_narration_for_speech(text: str) -> str:
    """Convert Unicode math symbols and trig shorthand into natural spoken English."""
    cleaned = text.strip()
    replacements = (
        ("²", " squared"),
        ("³", " cubed"),
        ("θ", " theta "),
        ("π", " pi "),
        ("ω", " omega "),
        ("Δ", " delta "),
        ("→", " approaches "),
        ("−", " minus "),
        ("×", " times "),
        ("÷", " divided by "),
        ("√", " square root of "),
        ("≈", " is approximately "),
        ("≤", " is less than or equal to "),
        ("≥", " is greater than or equal to "),
        ("≠", " is not equal to "),
    )
    for src, dst in replacements:
        cleaned = cleaned.replace(src, dst)

    cleaned = re.sub(r"\bsin\s*\(", "sine of (", cleaned)
    cleaned = re.sub(r"\bcos\s*\(", "cosine of (", cleaned)
    cleaned = re.sub(r"\btan\s*\(", "tangent of (", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _get_kokoro() -> Any:
    global _ENGINE_CACHE
    model_path, voices_path = resolve_kokoro_paths()
    if not model_path.exists() or not voices_path.exists():
        raise FileNotFoundError(
            f"Kokoro model files not found at {model_path} / {voices_path}"
        )

    with _ENGINE_LOCK:
        if (
            _ENGINE_CACHE is not None
            and _ENGINE_CACHE[0] == str(model_path)
            and _ENGINE_CACHE[1] == str(voices_path)
        ):
            return _ENGINE_CACHE[2]

        from kokoro_onnx import Kokoro

        engine = Kokoro(str(model_path), str(voices_path))
        _ENGINE_CACHE = (str(model_path), str(voices_path), engine)
        return engine


def synthesize_scene_audio(
    narration_text: str,
    output_wav: Path,
    voice: str | None = None,
    speed: float | None = None,
) -> float:
    """Synthesize a narration WAV clip via Kokoro ONNX and return exact duration in seconds."""
    import soundfile as sf

    spoken = clean_narration_for_speech(narration_text)
    if not spoken:
        raise ValueError("Cannot synthesize empty narration text.")

    chosen_voice = voice or os.getenv("KOKORO_VOICE", DEFAULT_KOKORO_VOICE).strip() or DEFAULT_KOKORO_VOICE
    if speed is not None:
        chosen_speed = speed
    else:
        try:
            chosen_speed = float(os.getenv("KOKORO_SPEED", str(DEFAULT_KOKORO_SPEED)))
        except ValueError:
            chosen_speed = DEFAULT_KOKORO_SPEED

    engine = _get_kokoro()
    samples, sample_rate = engine.create(
        spoken,
        voice=chosen_voice,
        speed=chosen_speed,
        lang="en-us",
    )
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), samples, sample_rate)
    return round(len(samples) / float(sample_rate), 3)
