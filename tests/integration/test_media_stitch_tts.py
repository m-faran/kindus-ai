"""Integration tests for FFmpeg stitching, 1280x720 Visual QA sheets, and Kokoro TTS muxing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from renderer import probe_mp4
from tts import is_tts_available, synthesize_scene_audio
from video_stitcher import mux_scene_audio, probe_media_streams, stitch_videos
from visual_qa import _pick_steady_timestamps, extract_contact_sheet, inspect_video_keyframes


@pytest.mark.ffmpeg
def test_stitch_synthetic_clips_and_contact_sheet_fail_closed(
    synthetic_mp4: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    stitched = tmp_path / "stitched.mp4"
    info = stitch_videos([synthetic_mp4, synthetic_mp4], stitched, has_audio=False)
    assert info["codec_name"] == "h264"
    assert info["pix_fmt"] == "yuv420p"
    dur = float(info["duration"])
    assert dur >= 1.8

    stamps = _pick_steady_timestamps(stitched, dur)
    assert len(stamps) == 4
    assert stamps == sorted(stamps)
    assert all(0.05 <= t <= dur - 0.05 for t in stamps)

    sheet = extract_contact_sheet(stitched, tmp_path / "sheet.png")
    assert sheet.exists()
    assert sheet.stat().st_size > 100

    class _ExplodingCompletions:
        def create(self, **kwargs):
            raise RuntimeError("vision api outage")

    broken_client = SimpleNamespace(chat=SimpleNamespace(completions=_ExplodingCompletions()))
    qa = inspect_video_keyframes(stitched, topic="Test", client=broken_client)
    assert qa.passed is False
    assert "vision api outage" in qa.issues[0]


@pytest.mark.ffmpeg
@pytest.mark.tts
@pytest.mark.skipif(not is_tts_available(), reason="Local Kokoro ONNX weights not installed")
def test_kokoro_synthesis_and_zero_drift_mux(synthetic_mp4: Path, tmp_path: Path) -> None:
    wav = tmp_path / "voice.wav"
    audio_dur = synthesize_scene_audio("For any angle theta, sin²(θ) + cos²(θ) = 1.", wav)
    assert audio_dur > 1.5

    muxed = tmp_path / "muxed.mp4"
    mux_scene_audio(synthetic_mp4, wav, muxed)
    streams = probe_media_streams(muxed)
    assert streams["video"]["pix_fmt"] == "yuv420p"
    assert streams["audio"]["codec_name"] == "aac"
    meta = probe_mp4(muxed)
    assert float(meta["duration"]) >= audio_dur
