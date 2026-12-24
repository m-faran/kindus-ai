"""Shared multi-scene execution pipeline used by both main.py and benchmark.py."""

from __future__ import annotations

import inspect
import logging
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from agent import ManimAgent, build_scene_prompt, format_failure_ledger
from renderer import RenderResult, probe_mp4, render_with_self_healing
from scene_compiler import compile_axes_plot_scene
from schemas import AxesPlotSpec, LessonPlan, SceneSpec, StyleGuide
from templates.layout_skeletons import format_skeleton_context
from video_stitcher import mux_scene_audio, stitch_videos

logger = logging.getLogger(__name__)


def _maybe_compile_axes_plot(
    *,
    scene: SceneSpec,
    scene_prompt: str,
    coder: Any,
    style_guide: StyleGuide | None,
    audio_dur: float | None,
    feedback: str | None = None,
    previous_spec: AxesPlotSpec | None = None,
) -> tuple[str | None, AxesPlotSpec | None]:
    if scene.visual_archetype != "axes_plot" or not hasattr(coder, "generate_axes_plot_spec"):
        return None, None
    try:
        try:
            params = inspect.signature(coder.generate_axes_plot_spec).parameters
        except (TypeError, ValueError):
            params = {}
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        gen_kwargs: dict[str, Any] = {"max_attempts": 2}
        if feedback is not None and (has_varkw or "feedback" in params):
            gen_kwargs["feedback"] = feedback
        if previous_spec is not None and (has_varkw or "previous_spec" in params):
            gen_kwargs["previous_spec"] = previous_spec
        axes_spec = coder.generate_axes_plot_spec(scene_prompt, **gen_kwargs)
        code = compile_axes_plot_scene(
            axes_spec,
            style_guide=style_guide,
            target_duration_seconds=(audio_dur + 0.4) if audio_dur else None,
        )
        return code, axes_spec
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "AxesPlotSpec compilation fallback for scene %d (%s): %s",
            scene.scene_number,
            scene.scene_title,
            exc,
        )
        return None, None


def _probe_clip_duration(clip_path: Path) -> float:
    try:
        meta = probe_mp4(clip_path)
        return round(float(meta.get("duration", "0")), 2)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not probe clip duration for %s: %s", clip_path, exc)
        return 0.0


class LessonExecutionResult(BaseModel):
    success: bool
    partial_success: bool = False
    mp4_path: str | None = None
    video_duration_seconds: float = 0.0
    scene_durations: list[float] = Field(default_factory=list)
    scenes_total: int = 0
    scenes_passed: int = 0
    used_fallback_scenes: int = 0
    used_archetypes: list[str] = Field(default_factory=list)
    duration_seconds: float = 0.0
    prism_counts: dict[str, int] = Field(default_factory=dict)


def execute_lesson_scenes(
    *,
    plan: LessonPlan,
    work_dir: Path,
    final_mp4_path: Path,
    coder: ManimAgent,
    max_attempts: int = 3,
    timeout_seconds: int = 90,
    enable_tts: bool = True,
    voice: str | None = None,
    strict: bool = True,
    fail_on_tts_error: bool = True,
    on_scene_start: Callable[[int, SceneSpec], None] | None = None,
    on_scene_finish: Callable[[int, SceneSpec, RenderResult], None] | None = None,
    on_stitch_start: Callable[[], None] | None = None,
) -> LessonExecutionResult:
    """Execute TTS synthesis, deterministic skeleton injection, Stage B render, mux, and stitch."""
    start = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)

    tts_active = False
    if enable_tts:
        try:
            from tts import is_tts_available, synthesize_scene_audio

            tts_active = is_tts_available()
        except Exception:  # noqa: BLE001
            tts_active = False

    scene_mp4s: list[Path] = []
    scene_durations: list[float] = []
    used_archetypes: list[str] = []
    prism_totals: dict[str, int] = {
        "overlap": 0,
        "out_of_bounds": 0,
        "leakage": 0,
        "occlusion": 0,
        "shape_overlap": 0,
    }
    used_fallback_scenes = 0
    scene_ledger: list[str] = []
    has_audio = False
    total_scenes = len(plan.scenes)

    for idx, scene in enumerate(plan.scenes):
        if on_scene_start is not None:
            on_scene_start(idx, scene)

        wav_path: Path | None = None
        audio_dur: float | None = None
        spoken_text = (scene.narration_script or scene.caption_summary).strip()
        if tts_active and spoken_text:
            candidate_wav = work_dir / f"scene_{scene.scene_number:02d}.wav"
            try:
                audio_dur = synthesize_scene_audio(spoken_text, candidate_wav, voice=voice)
                wav_path = candidate_wav
            except Exception:  # noqa: BLE001
                if fail_on_tts_error:
                    raise
                wav_path = None
                audio_dur = None

        if scene.visual_archetype not in used_archetypes:
            used_archetypes.append(scene.visual_archetype)
        skeleton_ctx = format_skeleton_context(scene.visual_archetype)

        scene_prompt = build_scene_prompt(
            lesson_topic=plan.topic,
            scene=scene,
            total_scenes=total_scenes,
            previous_summary=scene_ledger[-1] if scene_ledger else None,
            style_guide=plan.style_guide,
            target_duration_seconds=(audio_dur + 0.4) if audio_dur else None,
            shared_continuity=plan.shared_continuity,
            previous_summaries=list(scene_ledger),
        )
        axes_prompt = (
            build_scene_prompt(
                lesson_topic=plan.topic,
                scene=scene,
                total_scenes=total_scenes,
                previous_summary=scene_ledger[-1] if scene_ledger else None,
                style_guide=plan.style_guide,
                target_duration_seconds=(audio_dur + 0.4) if audio_dur else None,
                shared_continuity=plan.shared_continuity,
                previous_summaries=list(scene_ledger),
                include_code_hints=False,
            )
            if scene.visual_archetype == "axes_plot"
            else scene_prompt
        )
        vqa_topic = f"{plan.topic} | Scene {scene.scene_number}: {scene.scene_title} | {scene.caption_summary}"
        compiled_initial_code, compiled_spec = _maybe_compile_axes_plot(
            scene=scene,
            scene_prompt=axes_prompt,
            coder=coder,
            style_guide=plan.style_guide,
            audio_dur=audio_dur,
        )

        recompile_fn: Callable[[str], str | None] | None = None
        if compiled_initial_code is not None:
            def _recompile_axes(
                feedback: str,
                *,
                _scene: SceneSpec = scene,
                _prompt: str = axes_prompt,
                _prev: AxesPlotSpec | None = compiled_spec,
                _audio_dur: float | None = audio_dur,
            ) -> str | None:
                code_retry, _spec_retry = _maybe_compile_axes_plot(
                    scene=_scene,
                    scene_prompt=_prompt,
                    coder=coder,
                    style_guide=plan.style_guide,
                    audio_dur=_audio_dur,
                    feedback=feedback,
                    previous_spec=_prev,
                )
                return code_retry

            recompile_fn = _recompile_axes

        render_kwargs: dict[str, Any] = {
            "topic": scene_prompt,
            "vqa_topic": vqa_topic,
            "agent": coder,
            "output_dir": work_dir,
            "output_name": f"scene_{scene.scene_number:02d}",
            "max_attempts": max_attempts,
            "timeout_seconds": timeout_seconds,
            "extra_context": skeleton_ctx,
            "enable_layout_guard": True,
            "enable_visual_qa": True,
            "style_guide": plan.style_guide,
            "scene_badge": f"{idx + 1} / {total_scenes}",
            "initial_code": compiled_initial_code,
        }
        if recompile_fn is not None:
            render_kwargs["recompile_fn"] = recompile_fn
        render_res = render_with_self_healing(**render_kwargs)

        if not render_res.success and hasattr(coder, "replan_scene"):
            original_arch = scene.visual_archetype
            failure_summary = (
                format_failure_ledger(render_res.errors)
                or f"Scene failed after {render_res.attempts} render attempt(s)."
            )
            try:
                replanned_scene = coder.replan_scene(
                    lesson_topic=plan.topic,
                    scene=scene,
                    failure_summary=failure_summary,
                    style_guide=plan.style_guide,
                    shared_continuity=plan.shared_continuity,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Single-scene replan failed for scene %d (%s): %s",
                    scene.scene_number,
                    scene.scene_title,
                    exc,
                )
                replanned_scene = None

            if replanned_scene is not None:
                logger.info(
                    "Replanned scene %d (%s -> %s) after %d failed attempts.",
                    scene.scene_number,
                    original_arch,
                    replanned_scene.visual_archetype,
                    render_res.attempts,
                )
                scene = replanned_scene
                if scene.visual_archetype not in used_archetypes:
                    used_archetypes.append(scene.visual_archetype)
                replan_skeleton_ctx = format_skeleton_context(scene.visual_archetype)
                replan_prompt = build_scene_prompt(
                    lesson_topic=plan.topic,
                    scene=scene,
                    total_scenes=total_scenes,
                    previous_summary=scene_ledger[-1] if scene_ledger else None,
                    style_guide=plan.style_guide,
                    target_duration_seconds=(audio_dur + 0.4) if audio_dur else None,
                    shared_continuity=plan.shared_continuity,
                    previous_summaries=list(scene_ledger),
                )
                replan_axes_prompt = (
                    build_scene_prompt(
                        lesson_topic=plan.topic,
                        scene=scene,
                        total_scenes=total_scenes,
                        previous_summary=scene_ledger[-1] if scene_ledger else None,
                        style_guide=plan.style_guide,
                        target_duration_seconds=(audio_dur + 0.4) if audio_dur else None,
                        shared_continuity=plan.shared_continuity,
                        previous_summaries=list(scene_ledger),
                        include_code_hints=False,
                    )
                    if scene.visual_archetype == "axes_plot"
                    else replan_prompt
                )
                replan_vqa_topic = f"{plan.topic} | Scene {scene.scene_number}: {scene.scene_title} | {scene.caption_summary}"
                replan_initial_code, _replan_spec = _maybe_compile_axes_plot(
                    scene=scene,
                    scene_prompt=replan_axes_prompt,
                    coder=coder,
                    style_guide=plan.style_guide,
                    audio_dur=audio_dur,
                )
                retry_res = render_with_self_healing(
                    topic=replan_prompt,
                    vqa_topic=replan_vqa_topic,
                    agent=coder,
                    output_dir=work_dir,
                    output_name=f"scene_{scene.scene_number:02d}_replan",
                    max_attempts=1,
                    timeout_seconds=timeout_seconds,
                    extra_context=replan_skeleton_ctx,
                    enable_layout_guard=True,
                    enable_visual_qa=True,
                    style_guide=plan.style_guide,
                    scene_badge=f"{idx + 1} / {total_scenes}",
                    initial_code=replan_initial_code,
                )
                render_res = retry_res.model_copy(
                    update={
                        "attempts": render_res.attempts + retry_res.attempts,
                        "duration_seconds": round(
                            render_res.duration_seconds + retry_res.duration_seconds, 2
                        ),
                        "errors": [
                            *render_res.errors,
                            f"Replan ({original_arch} -> {scene.visual_archetype})",
                            *retry_res.errors,
                        ],
                        "used_fallback": bool(retry_res.success or retry_res.used_fallback),
                    }
                )

        for key in prism_totals:
            prism_totals[key] += int(render_res.prism_counts.get(key, 0))
        if render_res.used_fallback:
            used_fallback_scenes += 1

        if on_scene_finish is not None:
            on_scene_finish(idx, scene, render_res)

        if not render_res.success or not render_res.mp4_path:
            if strict:
                err_msg = render_res.errors[-1] if render_res.errors else "Scene render failed."
                raise RuntimeError(
                    f"Scene {scene.scene_number} ({scene.scene_title}) failed: {err_msg}"
                )
            scene_ledger.append(
                f"Scene {scene.scene_number} ({scene.scene_title}): {scene.caption_summary}"
            )
            continue

        clip_path = Path(render_res.mp4_path)
        if wav_path is not None and wav_path.exists():
            muxed_mp4 = work_dir / f"scene_{scene.scene_number:02d}_av.mp4"
            mux_scene_audio(clip_path, wav_path, muxed_mp4)
            clip_path = muxed_mp4
            has_audio = True

        scene_mp4s.append(clip_path)
        scene_durations.append(_probe_clip_duration(clip_path))
        scene_ledger.append(
            f"Scene {scene.scene_number} ({scene.scene_title}): {scene.caption_summary}"
        )

    all_scenes_ok = len(scene_mp4s) == total_scenes and total_scenes > 0
    partial_success = bool(scene_mp4s) and not all_scenes_ok
    video_duration = 0.0
    out_mp4: str | None = None

    if all_scenes_ok:
        if on_stitch_start is not None:
            on_stitch_start()
        stitch_videos(scene_mp4s, final_mp4_path, has_audio=has_audio)
        meta = probe_mp4(final_mp4_path)
        video_duration = round(float(meta.get("duration", "0")), 2)
        out_mp4 = str(final_mp4_path.resolve())

    return LessonExecutionResult(
        success=all_scenes_ok,
        partial_success=partial_success,
        mp4_path=out_mp4,
        video_duration_seconds=video_duration,
        scene_durations=scene_durations,
        scenes_total=total_scenes,
        scenes_passed=len(scene_mp4s),
        used_fallback_scenes=used_fallback_scenes,
        used_archetypes=used_archetypes,
        duration_seconds=round(time.monotonic() - start, 2),
        prism_counts=prism_totals,
    )
