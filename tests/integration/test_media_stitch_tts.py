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


@pytest.mark.ffmpeg
def test_scene_aware_and_quartile_band_steady_timestamps(tmp_path: Path) -> None:
    import subprocess

    clip_12s = tmp_path / "twelve.mp4"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#0F172A:s=640x360:d=12.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip_12s),
        ],
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert proc.returncode == 0, f"ffmpeg failed: {proc.stderr}"

    stamps_4 = _pick_steady_timestamps(clip_12s, 12.0, scene_durations=[3.0, 3.0, 3.0, 3.0])
    assert len(stamps_4) == 4
    assert 2.34 <= stamps_4[0] <= 2.85
    assert 5.34 <= stamps_4[1] <= 5.85
    assert 8.34 <= stamps_4[2] <= 8.85
    assert 11.34 <= stamps_4[3] <= 11.85

    stamps_3 = _pick_steady_timestamps(clip_12s, 12.0, scene_durations=[4.0, 4.0, 4.0])
    assert len(stamps_3) == 4
    assert 3.12 <= stamps_3[0] <= 3.80
    assert 7.12 <= stamps_3[1] <= 7.80
    assert 10.20 <= stamps_3[2] <= 10.88
    assert 11.28 <= stamps_3[3] <= 11.84

    stamps_none = _pick_steady_timestamps(clip_12s, 12.0, scene_durations=None)
    assert len(stamps_none) == 4
    assert 1.80 <= stamps_none[0] <= 3.60
    assert 4.80 <= stamps_none[1] <= 6.60
    assert 7.80 <= stamps_none[2] <= 9.60
    assert 10.20 <= stamps_none[3] <= 11.52
    assert min(stamps_none[i + 1] - stamps_none[i] for i in range(3)) >= 0.6

    sheet = extract_contact_sheet(
        clip_12s,
        tmp_path / "scene_aware_sheet.png",
        scene_durations=[3.0, 3.0, 3.0, 3.0],
    )
    assert sheet.exists() and sheet.stat().st_size > 100
