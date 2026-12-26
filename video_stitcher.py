"""FFmpeg per-scene audio muxing (zero-drift sync) and multi-scene stitching."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from renderer import extract_stderr_tail, probe_mp4


def probe_media_streams(media_path: Path) -> dict[str, Any]:
    """Return video and audio stream metadata via ffprobe JSON output."""
    if not media_path.exists() or media_path.stat().st_size == 0:
        raise FileNotFoundError(f"Media file missing or empty: {media_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-of",
        "json",
        str(media_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr.strip()}")

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {"video": video, "audio": audio}


def assemble_beat_audio(
    beat_wavs: list[Path],
    beat_timings: list[dict[str, Any]],
    output_wav: Path,
    *,
    inter_beat_gap_seconds: float = 0.25,
    tail_pad_seconds: float = 0.30,
) -> dict[str, Any]:
    """Place per-beat WAV clips at recorded Manim beat timestamps with anti-overlap protection."""
    if not beat_wavs:
        raise ValueError("beat_wavs must contain at least one WAV file.")

    wav_durations: list[float] = []
    for wav in beat_wavs:
        meta = probe_media_streams(wav)
        if not meta["audio"] or meta["audio"].get("duration") is None:
            raise RuntimeError(f"No valid audio stream in {wav}")
        wav_durations.append(float(meta["audio"]["duration"]))

    timings_by_idx: dict[int, dict[str, Any]] = {}
    for entry in beat_timings:
        if isinstance(entry, dict) and "beat_index" in entry:
            try:
                timings_by_idx[int(entry["beat_index"])] = entry
            except (TypeError, ValueError):
                continue

    placements: list[dict[str, Any]] = []
    prev_end = 0.0
    last_recorded_end = 0.0
    for idx, (wav, wav_dur) in enumerate(zip(beat_wavs, wav_durations)):
        timing = timings_by_idx.get(idx)
        if timing is None and idx < len(beat_timings) and isinstance(beat_timings[idx], dict):
            timing = beat_timings[idx]

        if timing is not None and timing.get("start_s") is not None:
            recorded_start = max(0.0, float(timing["start_s"]))
        else:
            recorded_start = 0.0 if idx == 0 else prev_end + inter_beat_gap_seconds

        if timing is not None and timing.get("end_s") is not None:
            last_recorded_end = max(last_recorded_end, float(timing["end_s"]))

        effective_start = recorded_start if idx == 0 else max(recorded_start, prev_end + 0.08)
        effective_end = effective_start + wav_dur
        placements.append(
            {
                "beat_index": idx,
                "wav_path": str(wav),
                "wav_duration_s": round(wav_dur, 3),
                "recorded_start_s": round(recorded_start, 3),
                "start_s": round(effective_start, 3),
                "end_s": round(effective_end, 3),
            }
        )
        prev_end = effective_end

    total_dur = round(max(prev_end + tail_pad_seconds, last_recorded_end), 3)
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd = ["ffmpeg", "-y"]
    for wav in beat_wavs:
        cmd.extend(["-i", str(wav)])

    if len(beat_wavs) == 1:
        ms0 = max(0, int(round(placements[0]["start_s"] * 1000)))
        filter_complex = f"[0:a]adelay={ms0}:all=1,apad=whole_dur={total_dur}[out]"
    else:
        stage_filters: list[str] = []
        mix_labels: list[str] = []
        for idx, pl in enumerate(placements):
            ms = max(0, int(round(pl["start_s"] * 1000)))
            stage_filters.append(f"[{idx}:a]adelay={ms}:all=1[a{idx}]")
            mix_labels.append(f"[a{idx}]")
        filter_complex = (
            ";".join(stage_filters)
            + f";{''.join(mix_labels)}amix=inputs={len(beat_wavs)}"
            f":duration=longest:normalize=0:dropout_transition=0,apad=whole_dur={total_dur}[out]"
        )

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[out]",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            "-t",
            f"{total_dur}",
            str(output_wav),
        ]
    )

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"FFmpeg beat audio assembly timed out after {exc.timeout}s.") from exc

    if proc.returncode != 0:
        tail = extract_stderr_tail(proc.stderr, proc.stdout, max_lines=25)
        raise RuntimeError(f"FFmpeg beat audio assembly failed (exit {proc.returncode}):\n{tail}")

    out_meta = probe_media_streams(output_wav)
    if not out_meta["audio"] or out_meta["audio"].get("duration") is None:
        raise RuntimeError(f"Assembled beat audio has no audio stream: {output_wav}")

    return {
        "output_wav": str(output_wav),
        "audio_duration_seconds": round(float(out_meta["audio"]["duration"]), 3),
        "placements": placements,
    }


def mux_scene_audio(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
    tail_pad_seconds: float = 0.35,
) -> dict[str, Any]:
    """Align a rendered Manim scene MP4 with its Kokoro WAV narration without audio drift."""
    v_meta = probe_media_streams(video_path)
    a_meta = probe_media_streams(audio_path)
    if not v_meta["video"]:
        raise RuntimeError(f"No video stream in {video_path}")
    if not a_meta["audio"]:
        raise RuntimeError(f"No audio stream in {audio_path}")

    video_dur = float(v_meta["video"]["duration"])
    audio_dur = float(a_meta["audio"]["duration"])
    target_dur = round(max(video_dur, audio_dur + tail_pad_seconds), 3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-i", str(video_path), "-i", str(audio_path)]

    if video_dur + 0.02 < target_dur:
        pad_dur = round(target_dur - video_dur, 3)
        cmd.extend(["-vf", f"tpad=stop_mode=clone:stop_duration={pad_dur}"])

    cmd.extend(
        [
            "-af",
            f"apad=whole_dur={target_dur}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "15",
            "-c:a",
            "aac",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-b:a",
            "128k",
            "-t",
            f"{target_dur}",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"FFmpeg audio mux timed out after {exc.timeout}s.") from exc

    if proc.returncode != 0:
        tail = extract_stderr_tail(proc.stderr, proc.stdout, max_lines=25)
        raise RuntimeError(f"FFmpeg mux failed (exit {proc.returncode}):\n{tail}")

    return probe_media_streams(output_path)


def stitch_videos(
    scene_paths: list[Path],
    output_path: Path,
    has_audio: bool = False,
) -> dict[str, str]:
    """Concatenate scene MP4 clips into a single yuv420p H.264 MP4 (with optional AAC audio)."""
    if not scene_paths:
        raise ValueError("scene_paths must contain at least one MP4 clip.")

    resolved_scenes: list[Path] = []
    for path in scene_paths:
        resolved = path.resolve()
        if not resolved.exists() or resolved.stat().st_size == 0:
            raise FileNotFoundError(f"Scene MP4 missing or empty: {resolved}")
        resolved_scenes.append(resolved)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="kindus_stitch_") as tmp_dir:
        concat_file = Path(tmp_dir) / "concat.txt"
        lines = []
        for clip in resolved_scenes:
            escaped = str(clip).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
        if has_audio:
            cmd.extend(["-c:a", "aac", "-ar", "24000", "-ac", "1", "-b:a", "128k"])
        else:
            cmd.append("-an")
        cmd.append(str(output_path))

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"FFmpeg stitch timed out after {exc.timeout}s.") from exc

        if proc.returncode != 0:
            tail = extract_stderr_tail(proc.stderr, proc.stdout, max_lines=25)
            raise RuntimeError(f"FFmpeg stitch failed (exit {proc.returncode}):\n{tail}")

    info = probe_mp4(output_path)
    if info.get("pix_fmt") != "yuv420p":
        raise RuntimeError(f"Unexpected pixel format after stitch: {info.get('pix_fmt')}")
    if has_audio:
        streams = probe_media_streams(output_path)
        if not streams["audio"] or streams["audio"].get("codec_name") != "aac":
            raise RuntimeError(f"Expected AAC audio stream after stitch, got: {streams['audio']}")
        info["audio_codec"] = str(streams["audio"].get("codec_name"))
    return info
