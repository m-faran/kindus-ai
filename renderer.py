"""Phase 2: Self-healing Manim render harness with AST pre-validation."""

from __future__ import annotations

import argparse
import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from agent import ManimAgent, resolve_llm_config
from layout_guard import build_instrumented_runner, load_layout_report
from schemas import StyleGuide
from validator import validate_manim_code
from visual_qa import inspect_video_keyframes


class RenderResult(BaseModel):
    success: bool
    topic: str
    provider: str
    model: str
    mp4_path: str | None = None
    script_path: str | None = None
    attempts: int
    duration_seconds: float
    final_code: str = ""
    errors: list[str] = Field(default_factory=list)
    layout_issues: list[str] = Field(default_factory=list)
    prism_counts: dict[str, int] = Field(default_factory=dict)
    visual_qa_passed: bool | None = None
    used_fallback: bool = False


def extract_stderr_tail(stderr: str, stdout: str = "", max_lines: int = 25) -> str:
    """Return the last `max_lines` lines of stderr (falling back to stdout)."""
    text = stderr.strip() or stdout.strip()
    if not text:
        return "No stderr/stdout output captured."
    lines = text.splitlines()
    return "\n".join(lines[-max_lines:])


def slugify_topic(topic: str, max_len: int = 40) -> str:
    """Build a filesystem-safe slug from a topic string."""
    slug = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")
    if not slug:
        return "scene"
    return slug[:max_len].strip("_") or "scene"


def probe_mp4(mp4_path: Path) -> dict[str, str]:
    """Run ffprobe to verify video codec, dimensions, and positive duration."""
    if not mp4_path.exists() or mp4_path.stat().st_size == 0:
        raise RuntimeError(f"MP4 file missing or empty: {mp4_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,duration",
        "-of",
        "default=noprint_wrappers=1",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr.strip()}")

    info: dict[str, str] = {}
    for line in proc.stdout.strip().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            info[key.strip()] = value.strip()

    try:
        duration = float(info.get("duration", "0"))
    except ValueError as exc:
        raise RuntimeError(f"Invalid duration from ffprobe: {info}") from exc

    if duration <= 0 or not info.get("codec_name"):
        raise RuntimeError(f"Invalid video stream metadata: {info}")
    return info


def _find_rendered_mp4(
    media_dir: Path,
    script_stem: str,
    scene_class: str = "GeneratedScene",
) -> Path | None:
    expected = media_dir / "videos" / script_stem / "480p15" / f"{scene_class}.mp4"
    if expected.exists():
        return expected
    matches = sorted(media_dir.glob(f"**/{scene_class}.mp4"))
    if matches:
        return matches[0]
    fallback = sorted(media_dir.glob("**/*.mp4"))
    return fallback[0] if fallback else None


def _invoke_repair(
    agent: ManimAgent,
    topic: str,
    broken_code: str,
    error_feedback: str,
    *,
    attempt: int,
    failure_history: list[str],
    skeleton_ctx: str | None,
) -> str:
    """Pass repair memory and skeleton context when supported by the agent signature."""
    try:
        params = inspect.signature(agent.repair_scene_code).parameters
    except (TypeError, ValueError):
        params = {}
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if has_varkw or "attempt" in params:
        kwargs["attempt"] = attempt
    if has_varkw or "failure_history" in params:
        kwargs["failure_history"] = failure_history
    if has_varkw or "skeleton_ctx" in params:
        kwargs["skeleton_ctx"] = skeleton_ctx
    return agent.repair_scene_code(topic, broken_code, error_feedback, **kwargs)


def render_with_self_healing(
    topic: str,
    agent: ManimAgent,
    output_dir: Path = Path("output"),
    output_name: str | None = None,
    max_attempts: int = 3,
    timeout_seconds: int = 90,
    extra_context: str | None = None,
    enable_layout_guard: bool = True,
    enable_visual_qa: bool | None = None,
    style_guide: StyleGuide | None = None,
    scene_badge: str | None = None,
    initial_code: str | None = None,
    recompile_fn: Callable[[str], str | None] | None = None,
    vqa_topic: str | None = None,
) -> RenderResult:
    """Generate, AST-validate, layout-guard, visual-QA, and render with self-healing."""
    start_time = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = output_name or slugify_topic(topic)

    if enable_visual_qa is None:
        enable_visual_qa = os.getenv("ENABLE_VISUAL_QA", "true").strip().lower() == "true"

    errors: list[str] = []
    repair_history: list[str] = []
    layout_issues: list[str] = []
    prism_counts: dict[str, int] = {
        "overlap": 0,
        "out_of_bounds": 0,
        "leakage": 0,
        "occlusion": 0,
        "shape_overlap": 0,
    }
    visual_qa_passed: bool | None = None
    code = ""
    last_error = ""
    best_candidate: dict[str, Any] | None = None

    def _compute_rank(
        issues: list[str],
        counts: dict[str, int],
        vqa_ok: bool | None,
    ) -> tuple[int, int, int, int]:
        layout_pen = 1 if issues else 0
        if not enable_visual_qa or vqa_ok is True:
            vqa_pen = 0
        elif vqa_ok is False:
            vqa_pen = 1
        else:
            vqa_pen = 2
        return (layout_pen, vqa_pen, len(issues), sum(counts.values()))

    with tempfile.TemporaryDirectory(prefix="kindus_best_") as best_dir:
        best_mp4_path = Path(best_dir) / "best.mp4"

        def _record_candidate(rank: tuple[int, int, int, int], mp4_src: Path, attempt_num: int) -> None:
            nonlocal best_candidate
            if best_candidate is None or rank < best_candidate["rank"]:
                shutil.copy2(mp4_src, best_mp4_path)
                best_candidate = {
                    "rank": rank,
                    "mp4_path": best_mp4_path,
                    "code": code,
                    "attempts": attempt_num,
                    "layout_issues": list(layout_issues),
                    "prism_counts": dict(prism_counts),
                    "visual_qa_passed": visual_qa_passed,
                }

        for attempt in range(1, max_attempts + 1):
            if attempt == 1 and initial_code is not None:
                code = initial_code
            elif attempt == 1:
                code = agent.generate_scene_code(topic, extra_context=extra_context)
            elif attempt == 2 and recompile_fn is not None:
                recompiled: str | None = None
                try:
                    recompiled = recompile_fn(last_error)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"Attempt {attempt}: AxesPlotSpec recompile failed: {exc}")
                    recompiled = None
                if isinstance(recompiled, str) and recompiled.strip():
                    code = recompiled
                else:
                    code = _invoke_repair(
                        agent,
                        topic,
                        code,
                        last_error,
                        attempt=attempt,
                        failure_history=list(repair_history[:-1]),
                        skeleton_ctx=extra_context,
                    )
            else:
                code = _invoke_repair(
                    agent,
                    topic,
                    code,
                    last_error,
                    attempt=attempt,
                    failure_history=list(repair_history[:-1]),
                    skeleton_ctx=extra_context,
                )

            validation = validate_manim_code(code)
            if not validation.valid:
                last_error = "AST validation failed:\n" + "\n".join(
                    f"- {err}" for err in validation.errors
                )
                entry = f"Attempt {attempt}: {last_error}"
                errors.append(entry)
                repair_history.append(entry)
                continue

            with tempfile.TemporaryDirectory(prefix="kindus_render_") as tmp_dir:
                tmp_path = Path(tmp_dir)
                temp_script = tmp_path / "scene.py"
                temp_media_dir = tmp_path / "media"
                temp_script.write_text(code, encoding="utf-8")

                if enable_layout_guard:
                    report_path = tmp_path / "layout_report.json"
                    runner_script = tmp_path / "_runner_scene.py"
                    runner_script.write_text(
                        build_instrumented_runner(
                            temp_script,
                            report_path,
                            background_color=style_guide.background_color if style_guide else "#0F172A",
                            font_family=style_guide.font_family if style_guide else "DejaVu Sans",
                            scene_badge=scene_badge,
                        ),
                        encoding="utf-8",
                    )
                    target_script = runner_script
                    target_scene = "GuardedGeneratedScene"
                else:
                    report_path = None
                    target_script = temp_script
                    target_scene = "GeneratedScene"

                cmd = [
                    sys.executable,
                    "-m",
                    "manim",
                    "-ql",
                    "--fps",
                    "15",
                    "-r",
                    "854,480",
                    "--media_dir",
                    str(temp_media_dir),
                    str(target_script),
                    target_scene,
                ]
                repo_root = str(Path(__file__).resolve().parent)
                run_env = os.environ.copy()
                existing_pp = run_env.get("PYTHONPATH", "")
                run_env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
                try:
                    proc = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        timeout=timeout_seconds,
                        check=False,
                        env=run_env,
                    )
                except subprocess.TimeoutExpired:
                    last_error = (
                        f"Manim render timed out after {timeout_seconds}s. "
                        "Simplify animations or reduce animation count."
                    )
                    entry = f"Attempt {attempt}: {last_error}"
                    errors.append(entry)
                    repair_history.append(entry)
                    continue

                if proc.returncode != 0:
                    tail = extract_stderr_tail(proc.stderr, proc.stdout, max_lines=25)
                    last_error = f"Manim failed (exit {proc.returncode}):\n{tail}"
                    entry = f"Attempt {attempt}: {last_error}"
                    errors.append(entry)
                    repair_history.append(entry)
                    continue

                rendered_mp4 = _find_rendered_mp4(
                    temp_media_dir, target_script.stem, scene_class=target_scene
                )
                if rendered_mp4 is None:
                    last_error = "Manim exited 0, but rendered MP4 was not found."
                    entry = f"Attempt {attempt}: {last_error}"
                    errors.append(entry)
                    repair_history.append(entry)
                    continue

                layout_issues = []
                prism_counts = {
                    "overlap": 0,
                    "out_of_bounds": 0,
                    "leakage": 0,
                    "occlusion": 0,
                    "shape_overlap": 0,
                }
                hold_intervals: list[tuple[float, float]] = []
                if report_path is not None:
                    layout_report = load_layout_report(report_path)
                    layout_issues = layout_report["violations"]
                    prism_counts = layout_report["prism_counts"]
                    hold_intervals = layout_report.get("hold_intervals", [])
                    if layout_issues and attempt < max_attempts:
                        visual_qa_passed = None
                        _record_candidate(
                            _compute_rank(layout_issues, prism_counts, None),
                            rendered_mp4,
                            attempt,
                        )
                        last_error = (
                            "Programmatic layout check failed (bounding-box / overlap / leakage):\n"
                            + "\n".join(f"- {issue}" for issue in layout_issues)
                        )
                        entry = f"Attempt {attempt}: {last_error}"
                        errors.append(entry)
                        repair_history.append(entry)
                        continue

                if enable_visual_qa:
                    qa_res = inspect_video_keyframes(
                        rendered_mp4,
                        topic=vqa_topic or topic,
                        single_scene=True,
                        hold_intervals=hold_intervals,
                    )
                    visual_qa_passed = qa_res.passed
                    candidate_rank = _compute_rank(layout_issues, prism_counts, visual_qa_passed)
                    if qa_res.passed is False and attempt < max_attempts:
                        _record_candidate(candidate_rank, rendered_mp4, attempt)
                        issues_txt = "\n".join(f"- {issue}" for issue in qa_res.issues) or "- Visual layout defect detected."
                        fix_txt = f"\nSuggested fix: {qa_res.suggested_fix}" if qa_res.suggested_fix else ""
                        last_error = f"Multimodal Visual QA rejected keyframes:\n{issues_txt}{fix_txt}"
                        entry = f"Attempt {attempt}: {last_error}"
                        errors.append(entry)
                        repair_history.append(entry)
                        continue
                    if qa_res.passed is None and qa_res.skipped_reason:
                        errors.append(f"Attempt {attempt}: Visual QA skipped: {qa_res.skipped_reason}")
                else:
                    visual_qa_passed = None
                    candidate_rank = _compute_rank(layout_issues, prism_counts, None)

                if best_candidate is not None and best_candidate["rank"] < candidate_rank:
                    final_mp4 = (output_dir / f"{slug}.mp4").resolve()
                    final_script = (output_dir / f"{slug}.py").resolve()
                    shutil.copy2(best_candidate["mp4_path"], final_mp4)
                    final_script.write_text(best_candidate["code"], encoding="utf-8")
                    return RenderResult(
                        success=True,
                        topic=topic,
                        provider=agent.config.provider,
                        model=agent.config.model,
                        mp4_path=str(final_mp4),
                        script_path=str(final_script),
                        attempts=attempt,
                        duration_seconds=round(time.monotonic() - start_time, 2),
                        final_code=best_candidate["code"],
                        errors=errors,
                        layout_issues=best_candidate["layout_issues"],
                        prism_counts=best_candidate["prism_counts"],
                        visual_qa_passed=best_candidate["visual_qa_passed"],
                        used_fallback=True,
                    )

                final_mp4 = (output_dir / f"{slug}.mp4").resolve()
                final_script = (output_dir / f"{slug}.py").resolve()
                shutil.copy2(rendered_mp4, final_mp4)
                final_script.write_text(code, encoding="utf-8")

                return RenderResult(
                    success=True,
                    topic=topic,
                    provider=agent.config.provider,
                    model=agent.config.model,
                    mp4_path=str(final_mp4),
                    script_path=str(final_script),
                    attempts=attempt,
                    duration_seconds=round(time.monotonic() - start_time, 2),
                    final_code=code,
                    errors=errors,
                    layout_issues=layout_issues,
                    prism_counts=prism_counts,
                    visual_qa_passed=visual_qa_passed,
                    used_fallback=bool(layout_issues or (visual_qa_passed is False)),
                )

        if best_candidate is not None:
            final_mp4 = (output_dir / f"{slug}.mp4").resolve()
            final_script = (output_dir / f"{slug}.py").resolve()
            shutil.copy2(best_candidate["mp4_path"], final_mp4)
            final_script.write_text(best_candidate["code"], encoding="utf-8")
            return RenderResult(
                success=True,
                topic=topic,
                provider=agent.config.provider,
                model=agent.config.model,
                mp4_path=str(final_mp4),
                script_path=str(final_script),
                attempts=max_attempts,
                duration_seconds=round(time.monotonic() - start_time, 2),
                final_code=best_candidate["code"],
                errors=errors,
                layout_issues=best_candidate["layout_issues"],
                prism_counts=best_candidate["prism_counts"],
                visual_qa_passed=best_candidate["visual_qa_passed"],
                used_fallback=True,
            )

    failed_script_path: str | None = None
    if code:
        failed_script = (output_dir / f"{slug}_failed.py").resolve()
        failed_script.write_text(code, encoding="utf-8")
        failed_script_path = str(failed_script)

    return RenderResult(
        success=False,
        topic=topic,
        provider=agent.config.provider,
        model=agent.config.model,
        mp4_path=None,
        script_path=failed_script_path,
        attempts=max_attempts,
        duration_seconds=round(time.monotonic() - start_time, 2),
        final_code=code,
        errors=errors,
        layout_issues=layout_issues,
        prism_counts=prism_counts,
        visual_qa_passed=visual_qa_passed,
        used_fallback=False,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 2: Generate and render a Manim video with self-healing retries."
    )
    parser.add_argument("topic", help="Math or science topic to visualize.")
    parser.add_argument(
        "--provider",
        choices=["groq", "gemini"],
        default=None,
        help="LLM provider preset ('groq' or 'gemini').",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model override (e.g., openai/gpt-oss-120b or gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Maximum generation + repair attempts (default: 3).",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory to store output .mp4 and .py files (default: output).",
    )
    return parser


def main() -> None:
    load_dotenv()
    args = build_parser().parse_args()
    config = resolve_llm_config(provider=args.provider, model=args.model)
    agent = ManimAgent(config)

    print(
        f"Rendering '{args.topic}' via {config.provider} ({config.model}), "
        f"max_attempts={args.max_attempts}..."
    )
    result = render_with_self_healing(
        topic=args.topic,
        agent=agent,
        output_dir=Path(args.output_dir),
        max_attempts=args.max_attempts,
    )

    if not result.success:
        print(
            f"Render failed after {result.attempts} attempts in {result.duration_seconds}s.",
            file=sys.stderr,
        )
        if result.errors:
            print(result.errors[-1], file=sys.stderr)
        raise SystemExit(1)

    assert result.mp4_path is not None
    info = probe_mp4(Path(result.mp4_path))
    print(
        f"Success in {result.attempts} attempt(s) ({result.duration_seconds}s) "
        f"[{info.get('codec_name')} {info.get('width')}x{info.get('height')} "
        f"{info.get('duration')}s]"
    )
    print(f"MP4_PATH={result.mp4_path}")


if __name__ == "__main__":
    main()
