"""Multimodal Visual QA loop: extracts 4 keyframes via FFmpeg and checks layout via Vision."""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field

from agent import parse_first_json_object

logger = logging.getLogger(__name__)

VISION_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_VISION_MODEL = "gemini-3.5-flash-lite"


class VisualQAResult(BaseModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)
    suggested_fix: str = ""
    contact_sheet_path: str | None = None


def _get_video_duration(mp4_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe duration failed: {proc.stderr.strip()}")
    duration = float(proc.stdout.strip())
    if duration <= 0:
        raise RuntimeError(f"Non-positive duration: {duration}")
    return duration


def _pick_steady_timestamps(mp4_path: Path, duration: float) -> list[float]:
    """Choose 4 quartile timestamps favoring steady, foreground-rich hold frames over mid-fade frames."""
    fallback = [max(0.05, min(duration - 0.05, duration * pct)) for pct in (0.20, 0.45, 0.70, 0.90)]
    if duration < 1.5:
        return fallback

    try:
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory(prefix="kindus_steady_") as scan_dir:
            scan_path = Path(scan_dir)
            scan_cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(mp4_path),
                "-vf",
                "fps=2,scale=160:90",
                str(scan_path / "f_%04d.png"),
            ]
            proc = subprocess.run(scan_cmd, capture_output=True, text=True, timeout=20, check=False)
            frame_files = sorted(scan_path.glob("f_*.png"))
            if proc.returncode != 0 or len(frame_files) < 4:
                return fallback

            arrs = [np.asarray(Image.open(fp).convert("RGB"), dtype=np.float32) for fp in frame_files]
            n = len(arrs)
            bg_rgb = np.median(arrs[0].reshape(-1, 3), axis=0)
            fg = [float(np.mean(np.abs(a - bg_rgb))) for a in arrs]
            motion = [0.0] + [float(np.mean(np.abs(arrs[i] - arrs[i - 1]))) for i in range(1, n)]

            windows = ((0.10, 0.32), (0.33, 0.58), (0.59, 0.82), (0.83, 0.98))
            chosen: list[float] = []
            for lo_pct, hi_pct in windows:
                indices = [i for i in range(n) if lo_pct * duration <= (i + 0.5) * 0.5 <= hi_pct * duration]
                if not indices:
                    i_lo = max(0, min(n - 1, int(lo_pct * (n - 1))))
                    i_hi = max(i_lo, min(n - 1, int(hi_pct * (n - 1))))
                    indices = list(range(i_lo, i_hi + 1))
                max_fg = max(fg[i] for i in indices)
                rich = [i for i in indices if fg[i] >= 0.75 * max_fg] or indices
                best_i = min(rich, key=lambda i: (round(motion[i], 3), -fg[i]))
                ts = max(0.05, min(duration - 0.05, (best_i + 0.5) * 0.5))
                chosen.append(round(ts, 2))
            return chosen
    except Exception:  # noqa: BLE001
        return fallback


def extract_contact_sheet(mp4_path: Path, output_png: Path) -> Path:
    """Extract 4 steady keyframes (one per quartile) and stitch into a 2x2 1280x720 PNG."""
    if not mp4_path.exists():
        raise FileNotFoundError(f"MP4 not found for contact sheet: {mp4_path}")

    duration = _get_video_duration(mp4_path)
    timestamps = _pick_steady_timestamps(mp4_path, duration)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="kindus_qa_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        frame_paths: list[Path] = []
        for idx, ts in enumerate(timestamps):
            frame = tmp_path / f"frame_{idx}.png"
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(mp4_path),
                "-frames:v",
                "1",
                "-vf",
                "scale=640:360",
                str(frame),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
            if proc.returncode != 0 or not frame.exists():
                raise RuntimeError(
                    f"FFmpeg keyframe extraction failed at {ts:.2f}s: {proc.stderr.strip()}"
                )
            frame_paths.append(frame)

        stack_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(frame_paths[0]),
            "-i",
            str(frame_paths[1]),
            "-i",
            str(frame_paths[2]),
            "-i",
            str(frame_paths[3]),
            "-filter_complex",
            "xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0",
            str(output_png),
        ]
        stack_proc = subprocess.run(
            stack_cmd, capture_output=True, text=True, timeout=30, check=False
        )
        if stack_proc.returncode != 0 or not output_png.exists():
            raise RuntimeError(f"FFmpeg xstack failed: {stack_proc.stderr.strip()}")

    return output_png


def inspect_video_keyframes(
    mp4_path: Path,
    topic: str,
    model: str | None = None,
    client: Any | None = None,
    contact_sheet_path: Path | None = None,
) -> VisualQAResult:
    """Run Vision QA on a 2x2 contact sheet to catch overlapping text, clipping, or blank frames."""
    api_key = (
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )
    if client is None and (not api_key or api_key.startswith("your_")):
        return VisualQAResult(passed=True)

    try:
        with tempfile.TemporaryDirectory(prefix="kindus_vqa_") as tmp_dir:
            sheet = contact_sheet_path or (Path(tmp_dir) / "contact_sheet.png")
            extract_contact_sheet(mp4_path, sheet)
            b64_png = base64.b64encode(sheet.read_bytes()).decode("ascii")

            vision_client = client or OpenAI(base_url=VISION_BASE_URL, api_key=api_key, timeout=25)
            vision_model = model or os.getenv("VISION_QA_MODEL", "").strip() or DEFAULT_VISION_MODEL

            prompt = (
                f"You are inspecting a 2x2 keyframe contact sheet (at 20%, 45%, 70%, 90% of the video) "
                f"for an educational Manim animation on: {topic}\n\n"
                "Check ONLY for real visual defects:\n"
                "1. Overlapping text or labels colliding with each other OR with shapes, circles, arrows, lines, or axes.\n"
                "2. Text occluded/hidden behind filled shapes, or double-exposed mid-transition overlapping captions.\n"
                "3. Text or key diagram labels clipped/cut off at the frame edges.\n"
                "4. Obvious scientific symbol/formula typos (e.g., wrong particle symbol on a nucleus or broken flat notation).\n"
                "5. 2 or more panels completely blank/empty black.\n\n"
                "Ignore minor stylistic preferences. Output ONLY valid JSON:\n"
                '{"passed": true/false, "issues": ["short issue if any"], "suggested_fix": "concrete Manim layout fix if failed"}'
            )

            resp = vision_client.chat.completions.create(
                model=vision_model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                            },
                        ],
                    }
                ],
            )
            data = parse_first_json_object(resp.choices[0].message.content or "{}")
            return VisualQAResult(
                passed=bool(data.get("passed", True)),
                issues=[str(i) for i in data.get("issues", []) if str(i).strip()],
                suggested_fix=str(data.get("suggested_fix", "")),
                contact_sheet_path=str(sheet) if contact_sheet_path else None,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Visual QA failed (failing closed): %s", exc)
        return VisualQAResult(
            passed=False,
            issues=[f"Visual QA execution error: {exc}"],
            suggested_fix="",
            contact_sheet_path=(
                str(contact_sheet_path)
                if contact_sheet_path and contact_sheet_path.exists()
                else None
            ),
        )
