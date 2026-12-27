"""Multimodal Visual QA loop: extracts 4 steady keyframes via FFmpeg and checks layout via Vision."""

from __future__ import annotations

import base64
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI
from pydantic import BaseModel, Field

from agent import parse_first_json_object

logger = logging.getLogger(__name__)

VISION_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_VISION_MODEL = "gemini-3.5-flash-lite"


class VisualQAResult(BaseModel):
    passed: bool | None
    issues: list[str] = Field(default_factory=list)
    suggested_fix: str = ""
    contact_sheet_path: str | None = None
    skipped_reason: str | None = None


def _is_transport_error(exc: Exception) -> bool:
    """Return True for transient network/timeout/rate-limit/5xx VQA transport errors."""
    if isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            APITimeoutError,
            APIConnectionError,
            httpx.TimeoutException,
            httpx.TransportError,
        ),
    ):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in {408, 429} or exc.status_code >= 500
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and (status_code in {408, 429} or status_code >= 500):
        return True
    resp_status = getattr(getattr(exc, "response", None), "status_code", None)
    return isinstance(resp_status, int) and (resp_status in {408, 429} or resp_status >= 500)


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


def _build_time_windows(
    duration: float,
    scene_durations: list[float] | None = None,
    single_scene: bool = False,
    expected_scenes: int | None = None,
) -> list[tuple[float, float]]:
    """Build 4 non-overlapping time windows covering scenes, post-animation holds, or quartiles."""
    valid_durs = [float(d) for d in (scene_durations or []) if float(d) > 0.0]
    if (
        not valid_durs
        and scene_durations is None
        and expected_scenes is not None
        and expected_scenes >= 2
        and duration > 0.0
    ):
        valid_durs = [duration / expected_scenes] * expected_scenes
    if len(valid_durs) >= 2:
        total = sum(valid_durs)
        scale = duration / total if total > 0.0 else 1.0
        scaled = [d * scale for d in valid_durs]
        segments: list[tuple[float, float]] = []
        cursor = 0.0
        for d in scaled:
            segments.append((cursor, d))
            cursor += d

        n_scenes = len(segments)
        if n_scenes == 2:
            (s0, d0), (s1, d1) = segments
            return [
                (s0 + 0.55 * d0, s0 + 0.72 * d0),
                (s0 + 0.78 * d0, s0 + 0.95 * d0),
                (s1 + 0.55 * d1, s1 + 0.72 * d1),
                (s1 + 0.78 * d1, s1 + 0.95 * d1),
            ]
        if n_scenes == 3:
            (s0, d0), (s1, d1), (s2, d2) = segments
            return [
                (s0 + 0.78 * d0, s0 + 0.95 * d0),
                (s1 + 0.78 * d1, s1 + 0.95 * d1),
                (s2 + 0.55 * d2, s2 + 0.72 * d2),
                (s2 + 0.82 * d2, s2 + 0.96 * d2),
            ]
        chosen_idxs = [0, 1, 2, 3] if n_scenes == 4 else [0, 1, n_scenes - 2, n_scenes - 1]
        return [
            (segments[i][0] + 0.78 * segments[i][1], segments[i][0] + 0.95 * segments[i][1])
            for i in chosen_idxs
        ]

    if single_scene:
        return [
            (lo * duration, hi * duration)
            for lo, hi in ((0.65, 0.73), (0.73, 0.81), (0.81, 0.89), (0.89, 0.97))
        ]

    return [
        (lo * duration, hi * duration)
        for lo, hi in ((0.15, 0.30), (0.40, 0.55), (0.65, 0.80), (0.85, 0.96))
    ]


def _sample_hold_timestamps(
    hold_intervals: list[tuple[float, float]] | None,
    duration: float,
) -> list[float] | None:
    """Sample 4 interior timestamps distributed across recorded steady wait() holds."""
    if not hold_intervals or duration <= 0:
        return None
    usable: list[tuple[float, float]] = []
    for raw_lo, raw_hi in hold_intervals:
        lo = max(0.0, float(raw_lo))
        hi = min(duration, float(raw_hi))
        if hi - lo < 0.05:
            continue
        pad = min(0.15, 0.2 * (hi - lo))
        if hi - pad > lo + pad:
            usable.append((lo + pad, hi - pad))
        else:
            mid = 0.5 * (lo + hi)
            usable.append((mid, mid))
    if not usable:
        return None

    lengths = [max(0.0, hi - lo) for lo, hi in usable]
    total = sum(lengths)
    hi_clamp = max(0.05, duration - 0.05)
    if total <= 1e-6:
        mid = max(0.05, min(hi_clamp, usable[-1][0]))
        return [round(mid, 2)] * 4

    chosen: list[float] = []
    for frac in (0.15, 0.40, 0.65, 0.90):
        target = frac * total
        acc = 0.0
        picked = usable[-1][1]
        for (lo, hi), seg_len in zip(usable, lengths):
            if target <= acc + seg_len or seg_len == 0.0:
                picked = lo + (target - acc) if seg_len > 0.0 else lo
                break
            acc += seg_len
        chosen.append(round(max(0.05, min(hi_clamp, picked)), 2))
    return chosen


def _pick_steady_timestamps(
    mp4_path: Path,
    duration: float,
    scene_durations: list[float] | None = None,
    single_scene: bool = False,
    hold_intervals: list[tuple[float, float]] | None = None,
    expected_scenes: int | None = None,
) -> list[float]:
    """Choose 4 keyframes favoring exact wait() holds or steady post-animation windows."""
    exact_holds = _sample_hold_timestamps(hold_intervals, duration)
    if exact_holds is not None:
        return exact_holds

    windows = _build_time_windows(
        duration,
        scene_durations,
        single_scene=single_scene,
        expected_scenes=expected_scenes,
    )
    fallback = [
        round(max(0.05, min(duration - 0.05, 0.5 * (lo_t + hi_t))), 2)
        for lo_t, hi_t in windows
    ]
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

            chosen: list[float] = []
            for lo_t, hi_t in windows:
                win_lo = max(0.05, lo_t)
                win_hi = min(duration - 0.05, hi_t)
                indices = [i for i in range(n) if lo_t <= (i + 0.5) * 0.5 <= hi_t]
                if not indices:
                    target_t = 0.5 * (lo_t + hi_t)
                    best_i = min(range(n), key=lambda i: abs((i + 0.5) * 0.5 - target_t))
                    ts = max(0.05, min(duration - 0.05, (best_i + 0.5) * 0.5))
                else:
                    max_fg = max(fg[i] for i in indices)
                    rich = [i for i in indices if fg[i] >= 0.75 * max_fg] or indices
                    best_i = min(rich, key=lambda i: (round(motion[i], 3), -fg[i], -i))
                    ts = (best_i + 0.5) * 0.5
                    if win_lo <= win_hi:
                        ts = max(win_lo, min(win_hi, ts))
                    else:
                        ts = max(0.05, min(duration - 0.05, ts))
                chosen.append(round(ts, 2))
            return chosen
    except Exception:  # noqa: BLE001
        return fallback


def extract_contact_sheet(
    mp4_path: Path,
    output_png: Path,
    scene_durations: list[float] | None = None,
    *,
    single_scene: bool = False,
    hold_intervals: list[tuple[float, float]] | None = None,
    timestamps: list[float] | None = None,
    expected_scenes: int | None = None,
) -> Path:
    """Extract 4 steady keyframes (hold-, scene-, or quartile-based) into a 1280x720 PNG."""
    if not mp4_path.exists():
        raise FileNotFoundError(f"MP4 not found for contact sheet: {mp4_path}")

    if timestamps is None:
        duration = _get_video_duration(mp4_path)
        timestamps = _pick_steady_timestamps(
            mp4_path,
            duration,
            scene_durations=scene_durations,
            single_scene=single_scene,
            hold_intervals=hold_intervals,
            expected_scenes=expected_scenes,
        )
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


VISUAL_QA_SYSTEM_PROMPT = (
    "You inspect a 2x2 steady-hold keyframe contact sheet for an educational Manim animation.\n\n"
    "Check ONLY for real visual defects:\n"
    "1. Overlapping text or labels colliding with each other OR with shapes, circles, arrows, lines, or axes.\n"
    "2. Text occluded/hidden behind filled shapes, or double-exposed mid-transition overlapping captions.\n"
    "3. Text or key diagram labels clipped/cut off at the frame edges.\n"
    "4. Obvious scientific symbol/formula typos (e.g., wrong particle symbol on a nucleus or broken flat notation).\n"
    "5. 2 or more panels completely blank/empty black.\n\n"
    "Ignore minor stylistic preferences. Output ONLY valid JSON:\n"
    '{"passed": true/false, "issues": ["short issue if any"], "suggested_fix": "concrete Manim layout fix if failed"}'
)


def inspect_video_keyframes(
    mp4_path: Path,
    topic: str,
    model: str | None = None,
    client: Any | None = None,
    contact_sheet_path: Path | None = None,
    scene_durations: list[float] | None = None,
    single_scene: bool = False,
    hold_intervals: list[tuple[float, float]] | None = None,
    expected_scenes: int | None = None,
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
            duration = _get_video_duration(mp4_path)
            timestamps = _pick_steady_timestamps(
                mp4_path,
                duration,
                scene_durations=scene_durations,
                single_scene=single_scene,
                hold_intervals=hold_intervals,
                expected_scenes=expected_scenes,
            )
            extract_contact_sheet(
                mp4_path,
                sheet,
                scene_durations=scene_durations,
                single_scene=single_scene,
                hold_intervals=hold_intervals,
                timestamps=timestamps,
                expected_scenes=expected_scenes,
            )
            b64_png = base64.b64encode(sheet.read_bytes()).decode("ascii")

            vision_client = client or OpenAI(base_url=VISION_BASE_URL, api_key=api_key, timeout=25)
            vision_model = model or os.getenv("VISION_QA_MODEL", "").strip() or DEFAULT_VISION_MODEL
            ts_summary = ", ".join(f"{t:.1f}s" for t in timestamps)

            user_prompt = (
                f"Sampled at {ts_summary} of {duration:.1f}s "
                f"for an educational Manim animation on: {topic}"
            )

            resp = vision_client.chat.completions.create(
                model=vision_model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": VISUAL_QA_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                            },
                        ],
                    },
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
        sheet_str = (
            str(contact_sheet_path)
            if contact_sheet_path and contact_sheet_path.exists()
            else None
        )
        if _is_transport_error(exc):
            logger.warning("Visual QA skipped (transport/infra failure): %s", exc)
            return VisualQAResult(
                passed=None,
                issues=[],
                suggested_fix="",
                contact_sheet_path=sheet_str,
                skipped_reason=f"Visual QA transport error: {exc}",
            )
        logger.warning("Visual QA failed (failing closed): %s", exc)
        return VisualQAResult(
            passed=False,
            issues=[f"Visual QA execution error: {exc}"],
            suggested_fix="",
            contact_sheet_path=sheet_str,
        )
