"""FFmpeg multi-scene video stitching and browser-safe MP4 normalization."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from renderer import extract_stderr_tail, probe_mp4


def stitch_videos(scene_paths: list[Path], output_path: Path) -> dict[str, str]:
    """Concatenate scene MP4 clips into a single yuv420p H.264 MP4 file."""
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
            "-an",
            str(output_path),
        ]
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
    return info
