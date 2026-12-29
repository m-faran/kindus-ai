"""Sandboxed Manim planning, compilation, validation, and guarded render tools."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

import layout_guard
import manim_layout
import renderer
import repair_context
import scene_compiler
import validator
from kindus_agent.tools.media_tools import _to_hold_tuples, run_keyframe_vqa
from kindus_agent.tools.registry import RunSandbox, SandboxPathError, ToolRegistry
from kindus_agent.types import ArtifactRef, ToolObservation
from schemas import AXES_PLOT_SPEC_RULES, AxesPlotSpec, StyleGuide, VisualArchetype
from templates.layout_skeletons import format_skeleton_context, get_skeleton

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_PROGRESS_LINE_RE = re.compile(
    r"^\s*(?:Animation\s+\d+:|\d+%\|.*\||[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏]|Rendering\s+)"
)
_BOX_BORDER_ONLY_RE = re.compile(r"^[\s│┃┆┇┊┋─━┄┅┈┉╭╮╯╰┌┐└┘├┤┬┴┼═║╔╗╚╝╠╣╦╩╬+\-|_=]+$")


class GetLayoutSkeletonArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    archetype: VisualArchetype


class InspectManimApiArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = ""
    error_feedback: str = ""
    include_helpers: bool = True
    max_sigs: int = Field(default=5, ge=1, le=20)


class CompileAxesPlotArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec: AxesPlotSpec
    style_guide: StyleGuide | None = None
    target_duration_seconds: float | None = Field(default=None, gt=0.0)
    beat_durations: list[float] | None = None
    output_name: str = "compiled_axes_scene.py"

    @classmethod
    def _clean_curve_dict(cls, curve: Any) -> Any:
        if not isinstance(curve, dict):
            return curve
        cleaned = dict(curve)
        for key in ("expr", "x_expr", "y_expr"):
            if isinstance(cleaned.get(key), str) and not cleaned[key].strip():
                cleaned[key] = None
        if cleaned.get("expr") is not None and cleaned.get("x_expr") is None and cleaned.get("y_expr") is None:
            cleaned["t_min"] = None
            cleaned["t_max"] = None
        return cleaned

    @classmethod
    def _clean_shaded_region_dict(cls, region: Any) -> Any:
        if not isinstance(region, dict):
            return region
        cleaned = dict(region)
        raw_orientation = cleaned.get("orientation")
        orientation = raw_orientation.strip().lower() if isinstance(raw_orientation, str) else ""
        if not orientation:
            has_y = cleaned.get("y_min") is not None or cleaned.get("y_max") is not None
            has_x_or_curve = any(
                cleaned.get(key) is not None
                for key in ("curve_index", "other_curve_index", "x_min", "x_max")
            )
            orientation = "horizontal" if (has_y and not has_x_or_curve) else "vertical"
        if orientation == "horizontal":
            cleaned["orientation"] = "horizontal"
            cleaned["x_min"] = None
            cleaned["x_max"] = None
            cleaned["curve_index"] = None
            cleaned["other_curve_index"] = None
        elif orientation == "vertical":
            cleaned["orientation"] = "vertical"
            cleaned["y_min"] = None
            cleaned["y_max"] = None
        return cleaned

    @classmethod
    def model_validate(cls, obj: Any, *args: Any, **kwargs: Any) -> "CompileAxesPlotArgs":
        if isinstance(obj, dict) and isinstance(obj.get("spec"), dict):
            normalized = dict(obj)
            spec_copy = dict(obj["spec"])
            if isinstance(spec_copy.get("curves"), list):
                spec_copy["curves"] = [cls._clean_curve_dict(c) for c in spec_copy["curves"]]
            if isinstance(spec_copy.get("shaded_regions"), list):
                spec_copy["shaded_regions"] = [
                    cls._clean_shaded_region_dict(r) for r in spec_copy["shaded_regions"]
                ]
            if isinstance(spec_copy.get("equation_box"), str):
                spec_copy["equation_box"] = manim_layout._unescape_card_newlines(
                    manim_layout._repair_double_escaped_latex(spec_copy["equation_box"])
                )
            normalized["spec"] = spec_copy
            obj = normalized
        return super().model_validate(obj, *args, **kwargs)

    @classmethod
    def validation_error_hint(
        cls,
        exc: ValidationError,
        raw: dict[str, Any] | None = None,
    ) -> str:
        messages = " ".join(str(err.get("msg", "")) for err in exc.errors())
        raw_exprs: list[str] = []
        if isinstance(raw, dict) and isinstance(raw.get("spec"), dict):
            curves = raw["spec"].get("curves")
            if isinstance(curves, list):
                for curve in curves:
                    if isinstance(curve, dict):
                        for key in ("expr", "x_expr", "y_expr"):
                            val = curve.get(key)
                            if isinstance(val, str):
                                raw_exprs.append(val)

        hints: list[str] = []
        if any(re.search(r"\b(?:np|numpy|math)\s*\.", expr) for expr in raw_exprs) or (
            "Disallowed construct Attribute" in messages
        ):
            hints.append(
                "Use bare safe math names like `exp(x)`, `sin(x)`, `sqrt(x)` without `np.` or `math.` prefixes."
            )
        if any("=" in expr for expr in raw_exprs):
            hints.append(
                "Write only the right-hand side expression in `x` (e.g. `'2*x + 1'`), never `'y = ...'`."
            )
        if "not both" in messages or "Parametric curves" in messages:
            hints.append(
                "Use either explicit `expr` in `x` (with `x_expr`/`y_expr`/`t_min`/`t_max` null) "
                "or parametric `x_expr`/`y_expr` in `t` with `t_min < t_max` (with `expr`/`x_min`/`x_max` null)."
            )
        if any(
            token in messages
            for token in (
                "strictly less than",
                "x_range must be",
                "y_range must be",
                "does not overlap",
            )
        ):
            hints.append(
                "Ensure all bounds are strictly increasing (`x_min < x_max`, `y_min < y_max`, `t_min < t_max`, `step > 0`)."
            )
        if "shaded_regions" in messages or "shaded region" in messages.lower():
            hints.append(
                "Vertical shaded regions need `curve_index` (and distinct `other_curve_index` if set) with `x_min < x_max`; "
                "horizontal bands need `orientation='horizontal'` with `y_min < y_max` only."
            )
        if "fewer than 2 in-bounds points" in messages:
            hints.append(
                "Adjust `x_range`/`y_range` or the curve expression so at least 2 points lie inside the plotted axes window."
            )
        if not hints:
            return ""
        return "Hint: " + " ".join(hints[:2])


class ValidateSceneCodeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str | None = None
    artifact_path: str | None = None
    scene_name: str = "GeneratedScene"


class RenderSceneGuardedArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str | None = None
    artifact_path: str | None = None
    scene_label: str = "scene_01"
    background_color: str | None = None
    font_family: str | None = None
    timeout_seconds: int = Field(default=120, ge=5, le=600)


def _clean_rich_line(line: str) -> str:
    stripped = _ANSI_RE.sub("", line).strip()
    if not stripped or _BOX_BORDER_ONLY_RE.match(stripped):
        return ""
    cleaned = stripped.strip(" \t│┃║")
    if not cleaned or _BOX_BORDER_ONLY_RE.match(cleaned) or re.fullmatch(r"\d+", cleaned):
        return ""
    return cleaned


def _strip_progress_bars(text: str) -> str:
    cleaned_lines: list[str] = []
    for raw_line in text.replace("\r", "\n").splitlines():
        line = _ANSI_RE.sub("", raw_line).rstrip()
        if not line:
            continue
        if _PROGRESS_LINE_RE.match(line):
            continue
        if not _clean_rich_line(line):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _validate_scene_label(scene_label: str) -> str:
    label = scene_label.strip()
    if (
        not label
        or label in (".", "..")
        or "/" in label
        or "\\" in label
        or ".." in label
        or "\x00" in label
    ):
        raise SandboxPathError(f"Unsafe scene_label: {scene_label!r}")
    return label


def _load_scene_source(
    code: str | None,
    artifact_path: str | None,
    sandbox: RunSandbox,
) -> tuple[str | None, ToolObservation | None]:
    if code is not None and code.strip():
        return code, None
    if artifact_path is not None and artifact_path.strip():
        resolved = sandbox.resolve_path(artifact_path)
        if not resolved.exists() or not resolved.is_file():
            return None, ToolObservation(
                call_id="",
                tool_name="",
                ok=False,
                error_code="file_not_found",
                summary=f"Scene artifact not found: {artifact_path}",
            )
        return resolved.read_text(encoding="utf-8"), None
    if code is not None:
        return code, None
    return None, ToolObservation(
        call_id="",
        tool_name="",
        ok=False,
        error_code="validation_error",
        summary="Provide either inline 'code' or a sandbox 'artifact_path'.",
    )


def _find_guarded_mp4(media_dir: Path, runner_stem: str) -> Path | None:
    expected = media_dir / "videos" / runner_stem / "480p15" / "GuardedGeneratedScene.mp4"
    if expected.exists():
        return expected
    scoped = sorted(media_dir.glob(f"**/{runner_stem}/**/GuardedGeneratedScene.mp4"))
    if scoped:
        return scoped[0]
    matches = sorted(media_dir.glob("**/GuardedGeneratedScene.mp4"))
    return matches[0] if matches else None


def _focused_repair_lines(source: str, stderr: str, stdout: str, max_lines: int = 25, max_chars: int = 1_350) -> list[str]:
    clean_err = _strip_progress_bars(stderr)
    clean_out = _strip_progress_bars(stdout)
    tail = renderer.extract_stderr_tail(clean_err, clean_out, max_lines=max_lines)
    context = repair_context.build_repair_context(source, tail)

    selected: list[str] = []
    in_code_section = False
    for raw_line in context.splitlines():
        line = raw_line.rstrip()
        if not line or not _clean_rich_line(line):
            continue
        if line.startswith("Broken Python Script"):
            in_code_section = True
            selected.append(line)
            continue
        if in_code_section:
            if line.startswith(">>"):
                selected.append(line)
            continue
        selected.append(line)
    clipped = selected[:max_lines]
    bounded: list[str] = []
    used = 0
    for line in clipped:
        short = line[:180]
        if used + len(short) + 1 > max_chars and bounded:
            break
        bounded.append(short)
        used += len(short) + 1
    return bounded


def _extract_primary_exception_line(stderr: str, stdout: str) -> str:
    clean_err = _strip_progress_bars(stderr)
    clean_out = _strip_progress_bars(stdout)
    lines = [
        cleaned
        for raw in (clean_err + "\n" + clean_out).splitlines()
        if (cleaned := _clean_rich_line(raw))
    ]
    for ln in reversed(lines):
        if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception):", ln):
            return ln[:200]
    return lines[-1][:200] if lines else "unknown error"


def _handle_get_layout_skeleton(
    args: GetLayoutSkeletonArgs,
    sandbox: RunSandbox,
) -> ToolObservation:
    skeleton = get_skeleton(args.archetype)
    formatted_context = format_skeleton_context(args.archetype)
    artifact = sandbox.write_artifact(
        "manim_source",
        f"skeleton_{args.archetype}.py",
        skeleton.code,
        summary=f"Reference layout skeleton for {args.archetype}",
    )
    guidelines = [
        line.strip()
        for line in formatted_context.splitlines()[:3]
        if line.strip()
    ]
    snippet_lines = skeleton.code.strip().splitlines()[:18]
    snippet = "\n".join(snippet_lines)
    if len(snippet) > 650:
        snippet = snippet[:647].rstrip() + "..."

    return ToolObservation(
        call_id="",
        tool_name="get_layout_skeleton",
        ok=True,
        summary=f"Loaded '{args.archetype}' skeleton ({len(skeleton.code.splitlines())} lines) at {artifact.path}.",
        payload={
            "archetype": args.archetype,
            "description": skeleton.description,
            "guidelines": guidelines,
            "artifact_path": artifact.path,
            "line_count": len(skeleton.code.splitlines()),
            "snippet": snippet,
        },
        artifacts=[artifact],
    )


def _handle_inspect_manim_api(
    args: InspectManimApiArgs,
    sandbox: RunSandbox,
) -> ToolObservation:
    helper_sigs = repair_context.format_helper_signatures() if args.include_helpers else ""
    manim_sigs = (
        repair_context.extract_manim_signatures(
            args.code,
            args.error_feedback,
            max_sigs=args.max_sigs,
        )
        if (args.code.strip() or args.error_feedback.strip())
        else ""
    )

    helper_lines = [line for line in helper_sigs.splitlines() if line.strip()]
    manim_lines = [line for line in manim_sigs.splitlines() if line.strip()]
    return ToolObservation(
        call_id="",
        tool_name="inspect_manim_api",
        ok=True,
        summary=(
            f"Collected {len(helper_lines)} helper signature(s) and "
            f"{len(manim_lines)} Manim signature(s)."
        ),
        payload={
            "helper_signatures": helper_sigs,
            "manim_signatures": manim_sigs,
        },
    )


def _handle_compile_axes_plot(
    args: CompileAxesPlotArgs,
    sandbox: RunSandbox,
) -> ToolObservation:
    source = scene_compiler.compile_axes_plot_scene(
        args.spec,
        style_guide=args.style_guide,
        target_duration_seconds=args.target_duration_seconds,
        beat_durations=args.beat_durations,
    )
    artifact = sandbox.write_artifact(
        "manim_source",
        args.output_name,
        source,
        summary=f"Compiled AxesPlotSpec scene '{args.spec.title}'",
    )
    line_count = len(source.splitlines())
    return ToolObservation(
        call_id="",
        tool_name="compile_axes_plot",
        ok=True,
        summary=f"Compiled AxesPlotSpec '{args.spec.title}' ({line_count} lines) to {artifact.path}.",
        payload={
            "artifact_path": artifact.path,
            "scene_name": "GeneratedScene",
            "line_count": line_count,
            "title": args.spec.title,
            "curve_count": len(args.spec.curves),
        },
        artifacts=[artifact],
    )


def _handle_validate_scene_code(
    args: ValidateSceneCodeArgs,
    sandbox: RunSandbox,
) -> ToolObservation:
    source, err_obs = _load_scene_source(args.code, args.artifact_path, sandbox)
    if err_obs is not None:
        return err_obs
    assert source is not None

    result = validator.validate_manim_code(source, scene_name=args.scene_name)
    warnings = list(getattr(result, "warnings", []))[:10]
    errors = list(result.errors)[:10]

    artifacts: list[ArtifactRef] = []
    saved_artifact_path = args.artifact_path
    if result.valid:
        if args.code is not None and args.code.strip():
            saved_ref = sandbox.write_artifact(
                "manim_source",
                "validated_scene.py",
                source,
                summary=f"Validated Manim scene '{args.scene_name}'",
            )
            artifacts.append(saved_ref)
            saved_artifact_path = saved_ref.path
        summary = (
            f"AST validation passed for scene '{args.scene_name}'. "
            f"Pass artifact_path='{saved_artifact_path}' with code=null to render_scene_guarded."
            if saved_artifact_path
            else f"AST validation passed for scene '{args.scene_name}'."
        )
        error_code = None
    else:
        summary = (
            f"AST validation failed with {len(result.errors)} error(s): "
            f"{errors[0] if errors else 'unknown error'}"
        )
        error_code = "validation_failed"

    payload: dict[str, Any] = {
        "valid": result.valid,
        "scene_name": args.scene_name,
        "error_count": len(result.errors),
        "errors": errors,
        "warnings": warnings,
    }
    if saved_artifact_path:
        payload["artifact_path"] = saved_artifact_path

    return ToolObservation(
        call_id="",
        tool_name="validate_scene_code",
        ok=result.valid,
        error_code=error_code,
        summary=summary,
        payload=payload,
        artifacts=artifacts,
    )


def _handle_render_scene_guarded(
    args: RenderSceneGuardedArgs,
    sandbox: RunSandbox,
    *,
    enable_vqa: bool = False,
    vqa_client: Any | None = None,
    vqa_topic: str | None = None,
) -> ToolObservation:
    scene_label = _validate_scene_label(args.scene_label)
    source, err_obs = _load_scene_source(args.code, args.artifact_path, sandbox)
    if err_obs is not None:
        return err_obs
    assert source is not None

    val = validator.validate_manim_code(source)
    if not val.valid:
        errors = list(val.errors)[:10]
        warnings = list(getattr(val, "warnings", []))[:10]
        first_err = errors[0] if errors else "unknown error"
        return ToolObservation(
            call_id="",
            tool_name="render_scene_guarded",
            ok=False,
            error_code="ast_validation",
            summary=(
                f"AST validation failed for '{scene_label}' with "
                f"{len(val.errors)} error(s): {first_err}"
            ),
            payload={
                "valid": False,
                "scene_label": scene_label,
                "error_count": len(val.errors),
                "errors": errors,
                "warnings": warnings,
            },
        )

    source_ref = sandbox.write_artifact(
        "manim_source",
        f"{scene_label}.py",
        source,
        summary=f"Manim source for {scene_label}",
    )
    scene_script_path = sandbox.resolve_path(source_ref.path)
    report_path = sandbox.resolve_artifact_path(f"{scene_label}_layout_report.json")
    runner_path = sandbox.resolve_artifact_path(f"_{scene_label}_runner.py")
    if report_path.exists():
        report_path.unlink()

    runner_code = layout_guard.build_instrumented_runner(
        scene_script_path,
        report_path,
        background_color=args.background_color,
        font_family=args.font_family,
        scene_badge=layout_guard.format_scene_badge(sandbox.scene_badge),
    )
    runner_path.write_text(runner_code, encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "manim",
        "-ql",
        "--fps",
        "15",
        "-r",
        "854,480",
        "--disable_caching",
        "--media_dir",
        str(sandbox.media_dir),
        str(runner_path),
        "GuardedGeneratedScene",
    ]
    run_env = os.environ.copy()
    existing_pp = run_env.get("PYTHONPATH", "")
    repo_root_str = str(_REPO_ROOT)
    run_env["PYTHONPATH"] = (
        f"{repo_root_str}{os.pathsep}{existing_pp}" if existing_pp else repo_root_str
    )

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=args.timeout_seconds,
            check=False,
            cwd=repo_root_str,
            env=run_env,
        )
    except subprocess.TimeoutExpired as exc:
        partial_out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        partial_err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        log_ref = sandbox.write_artifact(
            "traceback",
            f"{scene_label}_render.log",
            f"{partial_out}\n{partial_err}".strip() or "Render timed out with no output.",
            summary=f"Manim timeout log for {scene_label}",
        )
        return ToolObservation(
            call_id="",
            tool_name="render_scene_guarded",
            ok=False,
            error_code="render_timeout",
            summary=f"Manim render for '{scene_label}' timed out after {args.timeout_seconds}s.",
            payload={
                "exit_code": None,
                "scene_label": scene_label,
                "timeout_seconds": args.timeout_seconds,
                "log_path": log_ref.path,
            },
            artifacts=[source_ref, log_ref],
        )

    combined_log = (
        f"=== STDOUT ===\n{proc.stdout}\n=== STDERR ===\n{proc.stderr}"
    )

    if proc.returncode != 0:
        log_ref = sandbox.write_artifact(
            "traceback",
            f"{scene_label}_render.log",
            combined_log,
            summary=f"Manim render traceback log for {scene_label}",
        )
        focused_lines = _focused_repair_lines(source, proc.stderr, proc.stdout, max_lines=25)
        exc_line = _extract_primary_exception_line(proc.stderr, proc.stdout)
        return ToolObservation(
            call_id="",
            tool_name="render_scene_guarded",
            ok=False,
            error_code="render_failed",
            summary=f"Manim render for '{scene_label}' failed (exit {proc.returncode}): {exc_line}",
            payload={
                "exit_code": proc.returncode,
                "scene_label": scene_label,
                "error_line": exc_line,
                "log_path": log_ref.path,
                "focused_error_lines": focused_lines,
            },
            artifacts=[source_ref, log_ref],
        )

    rendered_mp4 = _find_guarded_mp4(sandbox.media_dir, runner_path.stem)
    if rendered_mp4 is None:
        log_ref = sandbox.write_artifact(
            "traceback",
            f"{scene_label}_render.log",
            combined_log,
            summary=f"Manim log for {scene_label} (missing MP4)",
        )
        return ToolObservation(
            call_id="",
            tool_name="render_scene_guarded",
            ok=False,
            error_code="missing_output",
            summary=f"Manim exited 0 for '{scene_label}', but rendered MP4 was not found.",
            payload={
                "exit_code": 0,
                "scene_label": scene_label,
                "log_path": log_ref.path,
            },
            artifacts=[source_ref, log_ref],
        )

    final_mp4 = sandbox.resolve_artifact_path(f"{scene_label}.mp4")
    shutil.copy2(rendered_mp4, final_mp4)
    video_ref = sandbox.register_existing_artifact(
        "video_mp4",
        final_mp4,
        summary=f"Guarded Manim MP4 for {scene_label}",
    )

    artifacts: list[ArtifactRef] = [video_ref]
    report = layout_guard.load_layout_report(report_path)
    if report_path.exists():
        report_ref = sandbox.register_existing_artifact(
            "layout_report",
            report_path,
            summary=f"PRISM layout report for {scene_label}",
        )
        artifacts.append(report_ref)

    log_ref = sandbox.write_artifact(
        "other",
        f"{scene_label}_render.log",
        combined_log,
        summary=f"Manim render log for {scene_label}",
    )

    raw_counts = report["prism_counts"]
    prism_counts: dict[str, int] = {
        "overlap": int(raw_counts.get("overlap", 0)),
        "out_of_bounds": int(raw_counts.get("out_of_bounds", 0)),
        "leakage": int(raw_counts.get("leakage", 0)),
        "occlusion": int(raw_counts.get("occlusion", 0)),
        "shape_overlap": int(raw_counts.get("shape_overlap", 0)),
    }
    prism_counts["total"] = sum(prism_counts.values())
    violations = list(dict.fromkeys(report["violations"]))
    hold_intervals = [[float(lo), float(hi)] for lo, hi in report.get("hold_intervals", [])]
    beat_timings = list(report.get("beat_timings", []))

    duration_seconds: float | None = None
    try:
        probe = renderer.probe_mp4(final_mp4)
        duration_seconds = round(float(probe["duration"]), 3)
    except Exception:  # noqa: BLE001
        duration_seconds = None

    payload: dict[str, Any] = {
        "exit_code": 0,
        "scene_label": scene_label,
        "video_path": video_ref.path,
        "log_path": log_ref.path,
        "duration_seconds": duration_seconds,
        "checkpoints": int(report.get("checkpoints", 0)),
        "prism_counts": prism_counts,
        "violations": violations[:10],
        "violation_count": len(violations),
        "hold_intervals": hold_intervals,
        "beat_timings": beat_timings,
    }

    if enable_vqa and prism_counts["total"] == 0:
        sheet_path = sandbox.resolve_artifact_path(f"{scene_label}_vqa_sheet.png")
        hold_tuples = _to_hold_tuples(hold_intervals) if hold_intervals else None
        vqa_payload, vqa_artifacts, _vqa_summary = run_keyframe_vqa(
            final_mp4,
            sandbox,
            topic=(vqa_topic or scene_label),
            vqa_client=vqa_client,
            contact_sheet_path=sheet_path,
            single_scene=True,
            hold_intervals=hold_tuples,
        )
        artifacts.extend(vqa_artifacts)
        payload["vqa"] = vqa_payload
        if vqa_payload.get("passed") is True:
            summary = f"Rendered '{scene_label}' cleanly (0 PRISM violations; Visual QA passed)."
        elif vqa_payload.get("passed") is False:
            first_issue = (
                vqa_payload["issues"][0]
                if vqa_payload.get("issues")
                else "layout defect detected"
            )
            summary = (
                f"Rendered '{scene_label}' cleanly (0 PRISM violations), "
                f"but Visual QA failed: {first_issue}"
            )
        else:
            reason = (
                vqa_payload.get("error")
                or vqa_payload.get("skipped_reason")
                or "unavailable"
            )
            summary = (
                f"Rendered '{scene_label}' cleanly "
                f"(0 PRISM violations; Visual QA skipped: {reason})."
            )
    elif not violations:
        summary = f"Rendered '{scene_label}' cleanly ({prism_counts['total']} PRISM violations)."
    else:
        summary = (
            f"Rendered '{scene_label}' with {len(violations)} layout violation(s) "
            f"(PRISM total={prism_counts['total']})."
        )

    return ToolObservation(
        call_id="",
        tool_name="render_scene_guarded",
        ok=True,
        summary=summary,
        payload=payload,
        artifacts=artifacts,
    )


def register_manim_tools(
    registry: ToolRegistry,
    *,
    include_validate_tool: bool = True,
    enable_vqa: bool = False,
    vqa_client: Any | None = None,
    vqa_topic: str | None = None,
) -> None:
    registry.register(
        name="get_layout_skeleton",
        description="Load a deterministic Manim layout skeleton and helper guidelines for a VisualArchetype.",
        args_model=GetLayoutSkeletonArgs,
        handler=_handle_get_layout_skeleton,
    )
    registry.register(
        name="inspect_manim_api",
        description="Inspect live manim_layout helper signatures and Manim Community API signatures.",
        args_model=InspectManimApiArgs,
        handler=_handle_inspect_manim_api,
    )
    registry.register(
        name="compile_axes_plot",
        description=(
            "Compile a structured AxesPlotSpec into overlap-free Manim Python code inside the sandbox.\n"
            f"{AXES_PLOT_SPEC_RULES}"
        ),
        args_model=CompileAxesPlotArgs,
        handler=_handle_compile_axes_plot,
    )
    if include_validate_tool:
        registry.register(
            name="validate_scene_code",
            description="Run static AST and live Manim API validation on inline or sandbox Manim Python code.",
            args_model=ValidateSceneCodeArgs,
            handler=_handle_validate_scene_code,
        )

    def _render_handler(
        args: RenderSceneGuardedArgs,
        sandbox: RunSandbox,
    ) -> ToolObservation:
        return _handle_render_scene_guarded(
            args,
            sandbox,
            enable_vqa=enable_vqa,
            vqa_client=vqa_client,
            vqa_topic=vqa_topic,
        )

    registry.register(
        name="render_scene_guarded",
        description=(
            "Validate Manim AST/APIs and render a scene inside the sandbox under layout_guard, "
            "returning PRISM counts and the MP4 artifact."
        ),
        args_model=RenderSceneGuardedArgs,
        handler=_render_handler,
    )


__all__ = [
    "CompileAxesPlotArgs",
    "GetLayoutSkeletonArgs",
    "InspectManimApiArgs",
    "RenderSceneGuardedArgs",
    "ValidateSceneCodeArgs",
    "register_manim_tools",
]
