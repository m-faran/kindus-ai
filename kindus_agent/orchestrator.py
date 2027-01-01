"""Lead Orchestrator with bounded-concurrency isolated Scene Workers."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

import tts
import video_stitcher
from kindus_agent.context_engine import ContextLedger
from kindus_agent.llm_client import AgentLLMClient
from kindus_agent.loop import AgentLoop, AgentLoopResult, register_memory_tools
from kindus_agent.memory.episodic import EpisodicMemory
from kindus_agent.memory.semantic import SemanticMemory
from kindus_agent.tools.manim_tools import register_manim_tools
from kindus_agent.tools.media_tools import (
    StitchLessonArgs,
    _handle_stitch_lesson,
    register_media_tools,
)
from kindus_agent.tools.registry import RunSandbox, ToolRegistry
from kindus_agent.types import (
    AgentBudget,
    AgentGoal,
    AgentRunResponse,
    ArtifactRef,
    CompactionCheckpoint,
    LessonPlan,
    ReflexionNote,
    SceneArtifactSummary,
    SceneBeat,
    SceneSpec,
    SharedContinuity,
    StyleGuide,
    ToolObservation,
    UsageTelemetry,
)

logger = logging.getLogger(__name__)

ORCHESTRATOR_SYSTEM_PROMPT = """You are the Kindus Lead Orchestrator agent. Your job is to plan, ground, delegate, and assemble a coherent multi-scene STEM educational video lesson using only the provided orchestration tools.

Follow this workflow strictly:
1. Ground first: On your first turn, call `search_curriculum` (using the topic, subject, and grade) and `recall_episodes` to anchor authoritative OpenStax facts and avoid known scene pitfalls. If `matched_tier` is `"abstained"` or `"subject_only"`, or if the topic spans multiple concepts, issue targeted follow-up `search_curriculum` sub-queries before planning.
2. Plan and delegate: Design a coherent 3-scene (or 3-4 scene) `LessonPlan` with a consistent `StyleGuide` and `SharedContinuity` (canonical equations, key values, axes ranges, and entity roles). Lock ONE concrete worked example and keep its exact equations, symbols, numerical values, and color roles unchanged across all scenes (reinforcing the handoff in each scene's `transition_note`) so scenes never introduce competing examples or contradictory numbers. Keep every `scene_title` short and clean plain English/Unicode (<= 48 chars, no `Scene N:` prefix, no raw LaTeX backslashes, `$`, or underscores like `P_1`); keep captions and narration free of raw LaTeX or underscore notation (natural spoken words in `narration`, clean Unicode like `P₁V₁ = P₂V₂` in `caption`). Every `SceneSpec` MUST include `beats`: 3 to 4 `SceneBeat` objects, each with 1 spoken sentence (`narration`, 12 to 22 words), a concise `caption` (<= 65 characters), and a specific `visual_action` describing what animates during that spoken sentence, alongside `narration_script` as the joined narration (<= 450 characters) and a concise `caption_summary`. On initial delegation pass `lesson_plan` to `delegate_scene_worker` (bounded concurrency 2). If any scene fails, call `delegate_scene_worker` with `retry_scenes=[...]` containing ONLY the failed scene(s) (`lesson_plan=null`) so completed scenes are reused without re-rendering.
3. Stitch and finish: Once all scenes complete, ALWAYS call `stitch_lesson` with the ordered list of completed scene `video_path` values (`has_audio` matching `enable_tts`), and then ALWAYS call `finish_lesson` with the stitched `video_path` and a concise summary of the finished lesson (never stop after delegation or stitching without calling `finish_lesson`)."""

_ORCHESTRATOR_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"```.*?```", re.DOTALL), "[redacted]"),
    (re.compile(r"\bfrom\s+manim\s+import\b[^\n;]*"), "[redacted]"),
    (re.compile(r"\bclass\s+GeneratedScene\b[^\n;]*"), "[redacted]"),
    (re.compile(r"\bdef\s+construct\s*\([^)]*\)"), "[redacted]"),
    (re.compile(r"Traceback\s*\(most recent call last\):.*", re.DOTALL), "worker render error"),
    (re.compile(r'File\s+"[^"]+",\s*line\s+\d+[^\n]*'), "[redacted]"),
)

_MAX_CURRICULUM_HANDOFF_CHARS = 3_500


class DelegateSceneWorkerArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lesson_plan: LessonPlan | None = None
    retry_scenes: list[SceneSpec] | None = Field(default=None, min_length=1)
    force_rerun: bool = False

    @model_validator(mode="after")
    def _require_lesson_plan_or_retry_scenes(self) -> "DelegateSceneWorkerArgs":
        if self.lesson_plan is None and self.retry_scenes is None:
            raise ValueError("Provide either lesson_plan or retry_scenes.")
        return self


class FinishLessonArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_path: str = Field(min_length=1)
    summary: str = Field(min_length=3, max_length=600)


class OrchestratorResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    response: AgentRunResponse
    video_path: str | None = None
    trace: dict[str, Any] = Field(default_factory=dict)
    orchestrator_messages: list[dict[str, Any]] = Field(default_factory=list)


WorkerRunner = Callable[[AgentGoal, RunSandbox], AgentLoopResult]
StatusCallback = Callable[[str, list[SceneArtifactSummary], dict[str, Any]], None]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_for_orchestrator(text: str | None, *, max_chars: int = 180) -> str | None:
    if text is None:
        return None
    cleaned = text
    for pattern, replacement in _ORCHESTRATOR_REDACTIONS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned or None


def _prism_total(prism_counts: dict[str, int]) -> int:
    if "total" in prism_counts:
        return max(0, int(prism_counts["total"]))
    return sum(max(0, int(v)) for k, v in prism_counts.items() if k != "total")


def _trace_step_count(wt: dict[str, Any]) -> int:
    raw_steps = wt.get("steps")
    if isinstance(raw_steps, list):
        return len(raw_steps)
    if isinstance(raw_steps, (int, float)):
        return int(raw_steps)
    return int(wt.get("steps_used", 0) or 0)


def compute_worker_kv_cache_hit_ratio(worker_traces: Sequence[Any]) -> float:
    dict_traces = [wt for wt in worker_traces if isinstance(wt, dict)]
    total_prompt = sum(
        int(wt.get("subsequent_prompt_tokens", 0) or 0)
        for wt in dict_traces
    )
    total_cached = sum(
        int(wt.get("subsequent_cached_tokens", 0) or 0)
        for wt in dict_traces
    )
    if total_prompt > 0:
        return round(total_cached / total_prompt, 4)
    multi_step_ratios = [
        float(wt.get("kv_cache_hit_ratio", 0.0) or 0.0)
        for wt in dict_traces
        if _trace_step_count(wt) > 1
    ]
    if multi_step_ratios:
        return round(sum(multi_step_ratios) / len(multi_step_ratios), 4)
    active_ratios = [
        float(wt.get("kv_cache_hit_ratio", 0.0) or 0.0)
        for wt in dict_traces
        if _trace_step_count(wt) > 0
        or float(wt.get("kv_cache_hit_ratio", 0.0) or 0.0) > 0.0
    ]
    if active_ratios:
        return round(sum(active_ratios) / len(active_ratios), 4)
    return 0.0


def _recover_overflow_payload(
    obs: ToolObservation,
    sandbox: RunSandbox,
) -> dict[str, Any]:
    if not obs.truncated:
        return obs.payload
    overflow_path = obs.payload.get("overflow_path")
    if not isinstance(overflow_path, str) or not overflow_path:
        return obs.payload
    try:
        resolved = sandbox.resolve_path(overflow_path)
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("payload"), dict):
            return raw["payload"]
    except Exception:  # noqa: BLE001
        return obs.payload
    return obs.payload


def _compact_curriculum_handoff(facts: list[str]) -> str:
    combined = "\n\n".join(part.strip() for part in facts if part.strip())
    if len(combined) <= _MAX_CURRICULUM_HANDOFF_CHARS:
        return combined
    return combined[: _MAX_CURRICULUM_HANDOFF_CHARS - 3].rstrip() + "..."


def _build_orchestrator_bootstrap(
    *,
    topic: str,
    subject: str,
    grade: str | None,
    enable_tts: bool,
    enable_vqa: bool,
    max_concurrency: int,
) -> str:
    payload: dict[str, Any] = {
        "topic": topic,
        "subject": subject,
        "grade": grade,
        "enable_tts": enable_tts,
        "enable_vqa": enable_vqa,
        "max_concurrency": max_concurrency,
    }
    return "[LESSON_TASK]\n\n" + json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2)


@dataclass
class _OrchestratorRunContext:
    run_id: str
    topic: str
    subject: str
    grade: str | None
    tts_active: bool
    effective_concurrency: int
    rag_queries_count: int = 0
    rag_filter_tiers: list[str] = field(default_factory=list)
    retrieved_sources: list[dict[str, Any]] = field(default_factory=list)
    seen_source_keys: set[tuple[str, str, str]] = field(default_factory=set)
    curriculum_facts: list[str] = field(default_factory=list)
    seen_facts: set[str] = field(default_factory=set)
    episode_recalls: int = 0
    peak_concurrent_workers: int = 0
    scenes: list[SceneArtifactSummary] = field(default_factory=list)
    worker_traces: list[dict[str, Any]] = field(default_factory=list)
    muxed_scene_paths: set[str] = field(default_factory=set)
    verified_artifacts: list[ArtifactRef] = field(default_factory=list)
    seen_artifact_ids: set[str] = field(default_factory=set)
    active_reflexions: list[ReflexionNote] = field(default_factory=list)
    open_work: list[str] = field(
        default_factory=lambda: [
            "Ground facts with search_curriculum and check recall_episodes",
            "Design LessonPlan and call delegate_scene_worker",
            "Stitch completed scenes with stitch_lesson",
            "Call finish_lesson with stitched video_path",
        ]
    )
    style_guide: StyleGuide | None = None
    shared_continuity: SharedContinuity | None = None
    lesson_topic: str = ""
    completed_scene_results: dict[
        int, tuple[SceneArtifactSummary, dict[str, Any], dict[str, Any]]
    ] = field(default_factory=dict)
    completed_scene_summaries: dict[int, str] = field(default_factory=dict)
    planned_specs: dict[int, SceneSpec] = field(default_factory=dict)
    planned_scene_numbers: list[int] = field(default_factory=list)
    latest_stitched_path: str | None = None
    final_sandbox_video_path: str | None = None
    final_summary: str = ""
    finished: bool = False


class LessonOrchestrator:
    """Lead Orchestrator managing active RAG grounding, bounded Scene Workers, and stitching."""

    def __init__(
        self,
        llm_client: AgentLLMClient,
        *,
        semantic_memory: SemanticMemory | None = None,
        episodic_memory: EpisodicMemory | None = None,
        runs_base_dir: Path | str = Path("output/agent_runs"),
        videos_dir: Path | str = Path("output/agent_videos"),
        max_concurrency: int = 2,
        max_steps: int = 12,
        working_context_tokens: int = 24_000,
        worker_runner: WorkerRunner | None = None,
        vqa_client: Any | None = None,
        enable_tts: bool = True,
        enable_vqa: bool = True,
        voice: str | None = None,
        model_candidates: list[str] | None = None,
        status_callback: StatusCallback | None = None,
        max_tokens: int = 180_000,
        max_wall_seconds: float = 900.0,
        max_compactions: int = 2,
        max_frontier_calls_per_scene: int = 2,
    ) -> None:
        self.llm_client = llm_client
        self.semantic_memory = semantic_memory if semantic_memory is not None else SemanticMemory()
        self.episodic_memory = episodic_memory
        self.runs_base_dir = Path(runs_base_dir)
        self.videos_dir = Path(videos_dir)
        self.max_concurrency = max(1, min(2, int(max_concurrency)))
        self.max_steps = max(1, int(max_steps))
        self.working_context_tokens = int(working_context_tokens)
        self.worker_runner = worker_runner
        self.vqa_client = vqa_client
        self.enable_tts = bool(enable_tts)
        self.enable_vqa = bool(enable_vqa)
        self.voice = voice
        self.model_candidates = list(model_candidates) if model_candidates is not None else None
        self.status_callback = status_callback
        self.max_tokens = int(max_tokens)
        self.max_wall_seconds = float(max_wall_seconds)
        self.max_compactions = max(1, int(max_compactions))
        self.max_frontier_calls_per_scene = max(0, int(max_frontier_calls_per_scene))
        self._scene_badges: dict[str, str] = {}
        self._scene_badges_lock = threading.Lock()

    def _effective_model_candidates(self) -> list[str] | None:
        if self.model_candidates is not None:
            return list(self.model_candidates)
        return self.llm_client.default_candidates("orchestrator")

    def _emit_status(
        self,
        status: str,
        scenes: list[SceneArtifactSummary],
        telemetry: dict[str, Any],
    ) -> None:
        if self.status_callback is None:
            return
        try:
            self.status_callback(status, list(scenes), dict(telemetry))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Orchestrator status callback failed for status=%s: %s", status, exc)

    def _run_default_worker(
        self,
        scene_goal: AgentGoal,
        worker_sandbox: RunSandbox,
    ) -> AgentLoopResult:
        with self._scene_badges_lock:
            scene_badge = self._scene_badges.get(scene_goal.run_id)
        worker_registry = ToolRegistry(worker_sandbox)
        vqa_topic = (
            f"{scene_goal.topic} — {scene_goal.scene_title}"
            if scene_goal.scene_title and scene_goal.scene_title != scene_goal.topic
            else scene_goal.topic
        )
        register_manim_tools(
            worker_registry,
            include_validate_tool=False,
            enable_vqa=self.enable_vqa,
            vqa_client=self.vqa_client,
            vqa_topic=vqa_topic,
        )
        register_media_tools(worker_registry, vqa_client=self.vqa_client)
        worker_loop = AgentLoop(
            llm_client=self.llm_client,
            registry=worker_registry,
            semantic_memory=self.semantic_memory,
            episodic_memory=self.episodic_memory,
            enable_tts=False,
            enable_vqa=self.enable_vqa,
            max_frontier_calls_per_scene=self.max_frontier_calls_per_scene,
            scene_badge=scene_badge,
        )
        return worker_loop.run(
            scene_goal,
            budget=AgentBudget(
                working_context_tokens=16_000,
                max_tokens=220_000,
                max_wall_seconds=420.0,
            ),
        )

    def _build_orchestrator_registry(
        self,
        run_sandbox: RunSandbox,
        ctx: _OrchestratorRunContext,
        t_start: float,
    ) -> ToolRegistry:
        registry = ToolRegistry(run_sandbox)
        episodic = self.episodic_memory if self.episodic_memory is not None else EpisodicMemory()
        register_memory_tools(
            registry,
            semantic_memory=self.semantic_memory,
            episodic_memory=episodic,
        )

        sandbox_lock = threading.Lock()
        concurrency_lock = threading.Lock()
        active_workers = 0

        def _register_verified_artifact(art: ArtifactRef) -> None:
            if art.artifact_id not in ctx.seen_artifact_ids:
                ctx.seen_artifact_ids.add(art.artifact_id)
                ctx.verified_artifacts.append(art)

        def _handle_delegate_scene_worker(
            args: DelegateSceneWorkerArgs,
            sandbox: RunSandbox,
        ) -> ToolObservation:
            nonlocal active_workers

            if ctx.rag_queries_count == 0:
                return ToolObservation(
                    call_id="",
                    tool_name="delegate_scene_worker",
                    ok=False,
                    error_code="grounding_required",
                    summary="Call search_curriculum at least once before delegating scenes.",
                )

            if args.lesson_plan is not None:
                ctx.style_guide = args.lesson_plan.style_guide
                ctx.shared_continuity = args.lesson_plan.shared_continuity
                ctx.lesson_topic = args.lesson_plan.topic or ctx.topic
                planned_specs = sorted(args.lesson_plan.scenes, key=lambda s: s.scene_number)
                ctx.planned_specs = {s.scene_number: s for s in planned_specs}
                ctx.planned_scene_numbers = [s.scene_number for s in planned_specs]
            else:
                planned_specs = []

            active_style_guide = ctx.style_guide if ctx.style_guide is not None else StyleGuide()
            active_continuity = (
                ctx.shared_continuity if ctx.shared_continuity is not None else SharedContinuity()
            )
            active_topic = ctx.lesson_topic or ctx.topic
            curriculum_handoff = _compact_curriculum_handoff(ctx.curriculum_facts)

            skipped_completed_scenes: list[int] = []
            if args.retry_scenes is not None:
                specs_to_run = sorted(args.retry_scenes, key=lambda s: s.scene_number)
                for spec in specs_to_run:
                    ctx.planned_specs[spec.scene_number] = spec
                    if spec.scene_number not in ctx.planned_scene_numbers:
                        ctx.planned_scene_numbers = sorted(
                            {*ctx.planned_scene_numbers, spec.scene_number}
                        )
                retry_nums = {s.scene_number for s in specs_to_run}
                skipped_completed_scenes = sorted(
                    num for num in ctx.completed_scene_results if num not in retry_nums
                )
            elif args.force_rerun:
                specs_to_run = planned_specs
            else:
                specs_to_run = []
                for spec in planned_specs:
                    if spec.scene_number in ctx.completed_scene_results:
                        skipped_completed_scenes.append(spec.scene_number)
                    else:
                        specs_to_run.append(spec)

            self._emit_status(
                "delegating",
                ctx.scenes,
                {
                    "rag_queries_count": ctx.rag_queries_count,
                    "rag_filter_tiers": list(ctx.rag_filter_tiers),
                    "retrieved_sources": list(ctx.retrieved_sources),
                    "episode_recalls": ctx.episode_recalls,
                    "peak_concurrent_workers": ctx.peak_concurrent_workers,
                    "wall_seconds": round(time.monotonic() - t_start, 3),
                },
            )

            planned_specs_snapshot = dict(ctx.planned_specs)
            completed_summaries_snapshot = dict(ctx.completed_scene_summaries)
            total_scenes_planned = len(planned_specs_snapshot) or len(specs_to_run)

            def _build_prior_scenes(scene_number: int) -> list[str]:
                prior: list[str] = []
                for prior_num in sorted(planned_specs_snapshot):
                    if prior_num >= scene_number:
                        break
                    prior_spec = planned_specs_snapshot[prior_num]
                    prior_text = (
                        completed_summaries_snapshot.get(prior_num)
                        or prior_spec.caption_summary
                    ).strip()
                    prior.append(
                        f"Scene {prior_spec.scene_number} ({prior_spec.scene_title}): {prior_text}"
                    )
                return prior

            def _execute_scene(spec: SceneSpec) -> tuple[SceneArtifactSummary, dict[str, Any], dict[str, Any]]:
                nonlocal active_workers
                with concurrency_lock:
                    active_workers += 1
                    if active_workers > ctx.peak_concurrent_workers:
                        ctx.peak_concurrent_workers = active_workers

                worker_sandbox = RunSandbox(
                    f"scene_{spec.scene_number:02d}",
                    base_dir=sandbox.root / "workers",
                )
                scene_badge = f"Scene {spec.scene_number} / {total_scenes_planned}"
                scene_run_id = f"{ctx.run_id}_s{spec.scene_number:02d}"
                timed_beats: list[SceneBeat] = []
                beat_wav_paths: list[Path] = []
                pre_synth_wav_path: Path | None = None
                pre_synth_audio_dur: float | None = None
                target_duration_seconds: float | None = None

                try:
                    if ctx.tts_active:
                        if spec.beats:
                            beat_durs: list[float] = []
                            for idx, beat in enumerate(spec.beats):
                                b_wav = sandbox.resolve_artifact_path(
                                    f"scene_{spec.scene_number:02d}_beat_{idx + 1:02d}.wav"
                                )
                                b_dur = round(
                                    float(
                                        tts.synthesize_scene_audio(
                                            beat.narration,
                                            b_wav,
                                            voice=self.voice,
                                        )
                                    ),
                                    3,
                                )
                                beat_durs.append(b_dur)
                                beat_wav_paths.append(b_wav)
                                timed_beats.append(
                                    beat.model_copy(update={"audio_duration_seconds": b_dur})
                                )
                            target_duration_seconds = round(sum(beat_durs) + 0.35, 3)
                        else:
                            narration_text = (
                                spec.narration_script
                                or spec.caption_summary
                                or spec.scene_title
                            ).strip()
                            pre_synth_wav_path = sandbox.resolve_artifact_path(
                                f"scene_{spec.scene_number:02d}.wav"
                            )
                            pre_synth_audio_dur = round(
                                float(
                                    tts.synthesize_scene_audio(
                                        narration_text,
                                        pre_synth_wav_path,
                                        voice=self.voice,
                                    )
                                ),
                                3,
                            )
                            target_duration_seconds = round(pre_synth_audio_dur + 0.35, 3)
                    elif spec.beats:
                        timed_beats = list(spec.beats)

                    joined_narration = (
                        spec.narration_script
                        or (" ".join(b.narration for b in timed_beats) if timed_beats else "")
                        or spec.caption_summary
                    )
                    scene_goal = AgentGoal(
                        run_id=scene_run_id,
                        topic=active_topic,
                        subject=ctx.subject,
                        grade=ctx.grade,
                        scene_number=spec.scene_number,
                        scene_title=spec.scene_title,
                        visual_archetype=spec.visual_archetype,
                        visual_instructions=spec.visual_instructions,
                        caption_summary=spec.caption_summary,
                        narration_script=joined_narration,
                        style_guide=active_style_guide,
                        shared_continuity=active_continuity,
                        curriculum_facts=curriculum_handoff,
                        beats=timed_beats,
                        target_duration_seconds=target_duration_seconds,
                        transition_note=spec.transition_note,
                        recommended_primitives=list(spec.recommended_primitives),
                        prior_scenes=_build_prior_scenes(spec.scene_number),
                        total_scenes=total_scenes_planned,
                    )

                    with self._scene_badges_lock:
                        self._scene_badges[scene_run_id] = scene_badge
                    runner = self.worker_runner or self._run_default_worker
                    loop_result = runner(scene_goal, worker_sandbox)
                    summary = loop_result.scene_summary
                    worker_trace = dict(loop_result.trace)
                    worker_final_summary = (
                        _sanitize_for_orchestrator(loop_result.state.final_summary, max_chars=180)
                        or ""
                    )
                except Exception as exc:  # noqa: BLE001
                    safe_err = _sanitize_for_orchestrator(f"{type(exc).__name__}: {exc}") or "Scene worker failed."
                    failed_summary = SceneArtifactSummary(
                        scene_number=spec.scene_number,
                        scene_title=spec.scene_title,
                        visual_archetype=spec.visual_archetype,
                        status="failed",
                        error=safe_err,
                    )
                    compact_item = {
                        "scene_number": spec.scene_number,
                        "scene_title": spec.scene_title,
                        "scene_badge": scene_badge,
                        "visual_archetype": spec.visual_archetype,
                        "status": "failed",
                        "video_path": None,
                        "duration_seconds": None,
                        "prism_counts": {},
                        "steps_used": 0,
                        "compactions_used": 0,
                        "error": safe_err,
                    }
                    trace_entry = {
                        "scene_number": spec.scene_number,
                        "scene_title": spec.scene_title,
                        "scene_badge": scene_badge,
                        "visual_archetype": spec.visual_archetype,
                        "status": "failed",
                        "steps": 0,
                        "compactions": 0,
                        "rag_queries_count": 0,
                        "tool_calls_total": 0,
                        "prism_counts": {},
                        "kv_cache_hit_ratio": 0.0,
                        "subsequent_prompt_tokens": 0,
                        "subsequent_cached_tokens": 0,
                        "wall_seconds": 0.0,
                        "episode_id": None,
                        "models_used": [],
                        "escalated_steps": 0,
                        "frontier_calls_used": 0,
                    }
                    return failed_summary, compact_item, trace_entry
                finally:
                    with self._scene_badges_lock:
                        self._scene_badges.pop(scene_run_id, None)
                    with concurrency_lock:
                        active_workers -= 1

                final_video_ref: ArtifactRef | None = None
                final_audio_ref: ArtifactRef | None = None
                final_duration = summary.duration_seconds
                safe_error = _sanitize_for_orchestrator(summary.error)
                scene_status = summary.status
                merged_beat_metrics = dict(summary.beat_sync_metrics)

                if summary.status == "completed" and summary.video_artifact is not None:
                    try:
                        worker_mp4 = worker_sandbox.resolve_path(summary.video_artifact.path)
                        if worker_mp4.exists() and worker_mp4.is_file():
                            dest_mp4 = sandbox.resolve_artifact_path(
                                f"scene_{spec.scene_number:02d}.mp4"
                            )
                            shutil.copy2(worker_mp4, dest_mp4)
                            with sandbox_lock:
                                final_video_ref = sandbox.register_existing_artifact(
                                    "video_mp4",
                                    dest_mp4,
                                    summary=f"Scene {spec.scene_number} rendered MP4",
                                )

                            raw_video_dur: float | None = summary.duration_seconds
                            try:
                                raw_streams = video_stitcher.probe_media_streams(dest_mp4)
                                raw_v = raw_streams.get("video") if isinstance(raw_streams, dict) else None
                                if isinstance(raw_v, dict) and raw_v.get("duration") is not None:
                                    raw_video_dur = round(float(raw_v["duration"]), 3)
                            except Exception:  # noqa: BLE001
                                pass

                            if ctx.tts_active:
                                wav_path = sandbox.resolve_artifact_path(
                                    f"scene_{spec.scene_number:02d}.wav"
                                )
                                muxed_mp4 = sandbox.resolve_artifact_path(
                                    f"scene_{spec.scene_number:02d}_muxed.mp4"
                                )
                                audio_dur: float | None = None
                                if timed_beats and beat_wav_paths:
                                    beat_timings = list(
                                        merged_beat_metrics.get("beat_timings", [])
                                    )
                                    assembled = video_stitcher.assemble_beat_audio(
                                        beat_wav_paths,
                                        beat_timings,
                                        wav_path,
                                    )
                                    if assembled.get("audio_duration_seconds") is not None:
                                        audio_dur = round(
                                            float(assembled["audio_duration_seconds"]),
                                            3,
                                        )
                                else:
                                    wav_path = pre_synth_wav_path or wav_path
                                    audio_dur = pre_synth_audio_dur

                                if timed_beats and beat_wav_paths:
                                    streams = video_stitcher.mux_scene_audio(
                                        dest_mp4,
                                        wav_path,
                                        muxed_mp4,
                                        tail_pad_seconds=0.0,
                                    )
                                else:
                                    streams = video_stitcher.mux_scene_audio(
                                        dest_mp4,
                                        wav_path,
                                        muxed_mp4,
                                    )
                                video_stream = streams.get("video") if isinstance(streams, dict) else None
                                if isinstance(video_stream, dict) and video_stream.get("duration") is not None:
                                    final_duration = round(float(video_stream["duration"]), 3)
                                elif audio_dur is not None:
                                    final_duration = round(float(audio_dur), 3)

                                if audio_dur is not None:
                                    merged_beat_metrics["audio_duration_s"] = audio_dur
                                if raw_video_dur is not None:
                                    merged_beat_metrics["raw_video_duration_s"] = raw_video_dur
                                if final_duration is not None and raw_video_dur is not None:
                                    merged_beat_metrics["tpad_freeze_s"] = round(
                                        max(0.0, float(final_duration) - float(raw_video_dur)),
                                        3,
                                    )

                                with sandbox_lock:
                                    final_audio_ref = sandbox.register_existing_artifact(
                                        "audio_wav",
                                        wav_path,
                                        summary=f"Scene {spec.scene_number} narration WAV",
                                    )
                                    final_video_ref = sandbox.register_existing_artifact(
                                        "video_mp4",
                                        muxed_mp4,
                                        summary=f"Scene {spec.scene_number} muxed MP4",
                                    )
                                    ctx.muxed_scene_paths.add(final_video_ref.path)
                        else:
                            scene_status = "failed"
                            safe_error = f"Worker MP4 missing for scene {spec.scene_number}."
                    except Exception as exc:  # noqa: BLE001
                        scene_status = "failed"
                        safe_error = _sanitize_for_orchestrator(
                            f"Post-processing failed for scene {spec.scene_number}: {exc}"
                        )

                updated_summary = summary.model_copy(
                    update={
                        "scene_number": spec.scene_number,
                        "scene_title": spec.scene_title,
                        "visual_archetype": spec.visual_archetype,
                        "status": scene_status,
                        "video_artifact": final_video_ref,
                        "audio_artifact": final_audio_ref or summary.audio_artifact,
                        "duration_seconds": final_duration,
                        "error": safe_error,
                        "beat_sync_metrics": merged_beat_metrics,
                    }
                )
                compact_item = {
                    "scene_number": updated_summary.scene_number,
                    "scene_title": updated_summary.scene_title,
                    "scene_badge": scene_badge,
                    "visual_archetype": updated_summary.visual_archetype,
                    "status": updated_summary.status,
                    "video_path": final_video_ref.path if final_video_ref is not None else None,
                    "duration_seconds": updated_summary.duration_seconds,
                    "prism_counts": dict(updated_summary.prism_counts),
                    "steps_used": updated_summary.steps_used,
                    "compactions_used": updated_summary.compactions_used,
                    "error": safe_error,
                }
                worker_models_used = worker_trace.get("models_used")
                trace_entry = {
                    "scene_number": updated_summary.scene_number,
                    "scene_title": updated_summary.scene_title,
                    "scene_badge": scene_badge,
                    "visual_archetype": updated_summary.visual_archetype,
                    "status": updated_summary.status,
                    "steps": updated_summary.steps_used,
                    "compactions": updated_summary.compactions_used,
                    "rag_queries_count": int(
                        worker_trace.get("rag_queries_count", loop_result.state.rag_queries_count)
                    ),
                    "tool_calls_total": int(
                        worker_trace.get("tool_calls_total", loop_result.state.tool_calls_total)
                    ),
                    "prism_counts": dict(updated_summary.prism_counts),
                    "kv_cache_hit_ratio": float(worker_trace.get("kv_cache_hit_ratio", 0.0)),
                    "subsequent_prompt_tokens": int(
                        worker_trace.get("subsequent_prompt_tokens", 0) or 0
                    ),
                    "subsequent_cached_tokens": int(
                        worker_trace.get("subsequent_cached_tokens", 0) or 0
                    ),
                    "wall_seconds": float(
                        worker_trace.get("wall_seconds", round(loop_result.state.elapsed_seconds, 3))
                    ),
                    "episode_id": worker_trace.get("episode_id"),
                    "models_used": (
                        list(worker_models_used) if isinstance(worker_models_used, list) else []
                    ),
                    "escalated_steps": int(worker_trace.get("escalated_steps", 0)),
                    "frontier_calls_used": int(worker_trace.get("frontier_calls_used", 0)),
                    "beat_sync_metrics": merged_beat_metrics,
                    "final_summary": worker_final_summary,
                }
                return updated_summary, compact_item, trace_entry

            results_by_scene: dict[int, tuple[SceneArtifactSummary, dict[str, Any], dict[str, Any]]] = {}
            if specs_to_run:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=ctx.effective_concurrency
                ) as executor:
                    future_map = {
                        executor.submit(_execute_scene, spec): spec.scene_number
                        for spec in specs_to_run
                    }
                    for future in concurrent.futures.as_completed(future_map):
                        scene_num = future_map[future]
                        results_by_scene[scene_num] = future.result()

            for scene_num, result_tuple in results_by_scene.items():
                summary_item, compact_item, trace_item = result_tuple
                if summary_item.status == "completed" and compact_item["video_path"]:
                    ctx.completed_scene_results[scene_num] = result_tuple
                    completed_summary = str(trace_item.get("final_summary") or "").strip()
                    if completed_summary:
                        ctx.completed_scene_summaries[scene_num] = completed_summary
                elif scene_num in ctx.completed_scene_results:
                    del ctx.completed_scene_results[scene_num]
                    ctx.completed_scene_summaries.pop(scene_num, None)

            prev_scenes_by_num = {s.scene_number: s for s in ctx.scenes}
            prev_traces_by_num = {
                int(t["scene_number"]): t for t in ctx.worker_traces if "scene_number" in t
            }
            all_scene_nums = sorted(
                set(ctx.planned_scene_numbers)
                | set(ctx.completed_scene_results.keys())
                | set(results_by_scene.keys())
            )

            ordered_summaries: list[SceneArtifactSummary] = []
            compact_scenes: list[dict[str, Any]] = []
            ordered_worker_traces: list[dict[str, Any]] = []
            completed_paths: list[str] = []

            for scene_num in all_scene_nums:
                entry = results_by_scene.get(scene_num) or ctx.completed_scene_results.get(scene_num)
                if entry is not None:
                    summary_item, compact_item, trace_item = entry
                else:
                    prev_summary = prev_scenes_by_num.get(scene_num)
                    if prev_summary is None:
                        continue
                    summary_item = prev_summary
                    compact_item = {
                        "scene_number": prev_summary.scene_number,
                        "scene_title": prev_summary.scene_title,
                        "visual_archetype": prev_summary.visual_archetype,
                        "status": prev_summary.status,
                        "video_path": (
                            prev_summary.video_artifact.path
                            if prev_summary.video_artifact is not None
                            else None
                        ),
                        "duration_seconds": prev_summary.duration_seconds,
                        "prism_counts": dict(prev_summary.prism_counts),
                        "steps_used": prev_summary.steps_used,
                        "compactions_used": prev_summary.compactions_used,
                        "error": prev_summary.error,
                    }
                    trace_item = prev_traces_by_num.get(
                        scene_num,
                        {
                            "scene_number": prev_summary.scene_number,
                            "scene_title": prev_summary.scene_title,
                            "visual_archetype": prev_summary.visual_archetype,
                            "status": prev_summary.status,
                            "steps": prev_summary.steps_used,
                            "compactions": prev_summary.compactions_used,
                            "rag_queries_count": 0,
                            "tool_calls_total": 0,
                            "prism_counts": dict(prev_summary.prism_counts),
                            "kv_cache_hit_ratio": 0.0,
                            "subsequent_prompt_tokens": 0,
                            "subsequent_cached_tokens": 0,
                            "wall_seconds": 0.0,
                            "episode_id": None,
                            "models_used": [],
                            "escalated_steps": 0,
                        },
                    )
                ordered_summaries.append(summary_item)
                compact_scenes.append(compact_item)
                ordered_worker_traces.append(trace_item)
                if summary_item.video_artifact is not None:
                    _register_verified_artifact(summary_item.video_artifact)
                if summary_item.audio_artifact is not None:
                    _register_verified_artifact(summary_item.audio_artifact)
                if summary_item.status == "completed" and compact_item["video_path"]:
                    completed_paths.append(str(compact_item["video_path"]))

            ctx.scenes = ordered_summaries
            ctx.worker_traces = ordered_worker_traces
            total_scenes = len(ordered_summaries)
            all_ok = total_scenes > 0 and len(completed_paths) == total_scenes
            failed_nums = [
                str(s.scene_number) for s in ordered_summaries if s.status != "completed"
            ]
            reused_note = (
                f" Reused {len(skipped_completed_scenes)} completed scene(s): "
                f"{', '.join(str(n) for n in skipped_completed_scenes)}."
                if skipped_completed_scenes
                else ""
            )
            obs_summary = (
                f"Completed {len(completed_paths)}/{total_scenes} scene(s) "
                f"(peak_concurrency={ctx.peak_concurrent_workers}, has_audio={ctx.tts_active})."
                f"{reused_note}"
                if all_ok
                else (
                    f"Completed {len(completed_paths)}/{total_scenes} scene(s); "
                    f"failed scene(s): {', '.join(failed_nums)}.{reused_note} "
                    "Retry only failed scene(s) using delegate_scene_worker(retry_scenes=[...])."
                )
            )
            return ToolObservation(
                call_id="",
                tool_name="delegate_scene_worker",
                ok=all_ok,
                error_code=None if all_ok else "scene_worker_failed",
                summary=obs_summary,
                payload={
                    "scenes": compact_scenes,
                    "completed_scene_paths": completed_paths,
                    "skipped_completed_scenes": skipped_completed_scenes,
                    "has_audio": ctx.tts_active,
                    "peak_concurrent_workers": ctx.peak_concurrent_workers,
                },
            )

        def _handle_orchestrator_stitch(
            args: StitchLessonArgs,
            sandbox: RunSandbox,
        ) -> ToolObservation:
            self._emit_status(
                "stitching",
                ctx.scenes,
                {
                    "rag_queries_count": ctx.rag_queries_count,
                    "rag_filter_tiers": list(ctx.rag_filter_tiers),
                    "retrieved_sources": list(ctx.retrieved_sources),
                    "episode_recalls": ctx.episode_recalls,
                    "peak_concurrent_workers": ctx.peak_concurrent_workers,
                    "wall_seconds": round(time.monotonic() - t_start, 3),
                },
            )
            all_muxed = bool(ctx.muxed_scene_paths) and all(
                path in ctx.muxed_scene_paths for path in args.scene_paths
            )
            effective_has_audio = True if all_muxed else (args.has_audio and ctx.tts_active)
            effective_args = args.model_copy(update={"has_audio": effective_has_audio})
            return _handle_stitch_lesson(effective_args, sandbox)

        def _handle_finish_lesson(
            args: FinishLessonArgs,
            sandbox: RunSandbox,
        ) -> ToolObservation:
            video = sandbox.resolve_path(args.video_path)
            if not video.exists() or not video.is_file():
                return ToolObservation(
                    call_id="",
                    tool_name="finish_lesson",
                    ok=False,
                    error_code="file_not_found",
                    summary=f"Stitched lesson MP4 not found in sandbox: {args.video_path}",
                )
            video_ref = sandbox.register_existing_artifact(
                "video_mp4",
                video,
                summary=args.summary[:120],
            )
            return ToolObservation(
                call_id="",
                tool_name="finish_lesson",
                ok=True,
                summary=f"Finalized lesson with stitched video at {video_ref.path}.",
                payload={
                    "video_path": video_ref.path,
                    "summary": args.summary,
                },
                artifacts=[video_ref],
            )

        registry.register(
            name="delegate_scene_worker",
            description=(
                "Delegate LessonPlan scenes (or retry_scenes for only failed scenes) to "
                "isolated Scene Workers with bounded concurrency (<= 2), reusing "
                "already-completed scenes and returning compact SceneArtifactSummary results."
            ),
            args_model=DelegateSceneWorkerArgs,
            handler=_handle_delegate_scene_worker,
        )
        registry.register(
            name="stitch_lesson",
            description=(
                "Concatenate ordered sandbox scene MP4 clips into a single H.264/yuv420p "
                "lesson MP4."
            ),
            args_model=StitchLessonArgs,
            handler=_handle_orchestrator_stitch,
        )
        registry.register(
            name="finish_lesson",
            description="Complete the lesson after verifying the stitched sandbox MP4 exists.",
            args_model=FinishLessonArgs,
            handler=_handle_finish_lesson,
        )
        return registry

    def _build_checkpoint(
        self,
        ctx: _OrchestratorRunContext,
        *,
        epoch: int,
        step_count: int,
        total_tokens: int,
    ) -> CompactionCheckpoint:
        planned_specs = [
            {
                "scene_number": spec.scene_number,
                "title": _sanitize_for_orchestrator(spec.scene_title, max_chars=100) or "",
                "visual_archetype": spec.visual_archetype,
                "caption_summary": (
                    _sanitize_for_orchestrator(spec.caption_summary, max_chars=160) or ""
                ),
            }
            for _, spec in sorted(ctx.planned_specs.items())
        ]
        scenes_by_num: dict[int, SceneArtifactSummary] = {
            num: entry[0] for num, entry in ctx.completed_scene_results.items()
        }
        for scene in ctx.scenes:
            scenes_by_num[scene.scene_number] = scene
        completed_scenes = []
        for scene_num in sorted(scenes_by_num):
            scene = scenes_by_num[scene_num]
            if scene.status == "completed":
                raw_summary: str | None = (
                    ctx.completed_scene_summaries.get(scene_num) or scene.scene_title
                )
            else:
                raw_summary = scene.error or scene.scene_title
            completed_scenes.append(
                {
                    "scene_number": scene.scene_number,
                    "status": scene.status,
                    "video_path": (
                        scene.video_artifact.path if scene.video_artifact is not None else None
                    ),
                    "summary": _sanitize_for_orchestrator(raw_summary, max_chars=180) or "",
                }
            )
        goal_and_constraints: dict[str, Any] = {
            "run_id": ctx.run_id,
            "topic": ctx.topic,
            "lesson_topic": ctx.lesson_topic or ctx.topic,
            "subject": ctx.subject,
            "grade": ctx.grade,
            "enable_tts": ctx.tts_active,
            "enable_vqa": self.enable_vqa,
            "max_concurrency": ctx.effective_concurrency,
            "remaining_steps": max(0, self.max_steps - step_count),
            "remaining_tokens": max(0, self.max_tokens - total_tokens),
            "rag_queries_count": ctx.rag_queries_count,
            "rag_filter_tiers": list(ctx.rag_filter_tiers),
            "planned_scene_numbers": list(ctx.planned_scene_numbers),
            "planned_specs": planned_specs,
            "completed_scenes": completed_scenes,
            "latest_stitched_path": ctx.latest_stitched_path,
        }
        shared_continuity: dict[str, Any] = (
            ctx.shared_continuity.model_dump(mode="json")
            if ctx.shared_continuity is not None
            else {}
        )
        if ctx.style_guide is not None:
            shared_continuity["style_guide"] = ctx.style_guide.model_dump(mode="json")

        return CompactionCheckpoint(
            goal_and_constraints=goal_and_constraints,
            shared_continuity=shared_continuity,
            verified_artifacts=list(ctx.verified_artifacts),
            open_work=list(ctx.open_work),
            active_reflexions=list(ctx.active_reflexions),
            curriculum_facts=list(ctx.curriculum_facts),
            epoch=max(1, epoch),
            compacted_turn_count=0,
        )

    def run(
        self,
        topic: str,
        *,
        subject: str = "physics",
        grade: str | None = None,
        run_id: str | None = None,
    ) -> OrchestratorResult:
        t_start = time.monotonic()
        created_at = _now_iso()
        active_run_id = run_id or uuid.uuid4().hex[:12]
        run_sandbox = RunSandbox(active_run_id, base_dir=self.runs_base_dir)
        tts_active = bool(self.enable_tts and tts.is_tts_available())

        ctx = _OrchestratorRunContext(
            run_id=active_run_id,
            topic=topic,
            subject=subject,
            grade=grade,
            tts_active=tts_active,
            effective_concurrency=self.max_concurrency,
        )
        registry = self._build_orchestrator_registry(run_sandbox, ctx, t_start)

        bootstrap_cap = min(2_000, max(256, self.working_context_tokens // 2))
        ledger = ContextLedger(
            system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
            tools=registry.openai_tools(),
            working_context_tokens=self.working_context_tokens,
            high_water_ratio=0.70,
            low_water_ratio=0.35,
            keep_recent_turns=2,
            bootstrap_max_tokens=bootstrap_cap,
        )
        ledger.set_bootstrap(
            _build_orchestrator_bootstrap(
                topic=topic,
                subject=subject,
                grade=grade,
                enable_tts=tts_active,
                enable_vqa=self.enable_vqa,
                max_concurrency=self.max_concurrency,
            )
        )

        initial_slot0_sha256 = ledger.slot0_sha256
        slot0_sha256_drift_count = 0
        usage_log: list[UsageTelemetry] = []
        step_records: list[dict[str, Any]] = []
        compaction_events: list[dict[str, Any]] = []
        step_count = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        max_orchestrator_prompt_tokens = 0
        orchestrator_compactions = 0
        tool_calls_total = 0
        status = "failed"
        error_msg: str | None = None

        self._emit_status(
            "grounding",
            [],
            {"rag_queries_count": 0, "peak_concurrent_workers": 0},
        )

        def _remove_open_work(prefix: str) -> None:
            ctx.open_work[:] = [item for item in ctx.open_work if not item.startswith(prefix)]

        while True:
            elapsed = time.monotonic() - t_start
            total_tokens = total_prompt_tokens + total_completion_tokens
            if step_count >= self.max_steps:
                status = "budget_exceeded"
                error_msg = f"max_steps ({self.max_steps}) reached"
                break
            if total_tokens >= self.max_tokens:
                status = "budget_exceeded"
                error_msg = f"max_tokens ({self.max_tokens}) exceeded ({total_tokens})"
                break
            if elapsed >= self.max_wall_seconds:
                status = "budget_exceeded"
                error_msg = f"max_wall_seconds ({self.max_wall_seconds:.1f}s) exceeded"
                break

            max_util, max_label = max(
                [
                    (step_count / self.max_steps, "step budget"),
                    (total_tokens / self.max_tokens, "token budget"),
                    (elapsed / self.max_wall_seconds, "wall-time budget"),
                ],
                key=lambda pair: pair[0],
            )
            ledger.maybe_append_budget_warning(max_util, max_label)

            try:
                turn = self.llm_client.chat_with_tools(
                    ledger.build_messages(),
                    ledger.tools,
                    role_label="LeadOrchestrator",
                    model_candidates=self._effective_model_candidates(),
                    slot0_sha256=ledger.slot0_sha256,
                )
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                error_msg = f"Orchestrator LLM call failed ({type(exc).__name__}): {exc}"
                break

            usage = turn.usage
            if ledger.slot0_sha256 != initial_slot0_sha256 or (
                usage.slot0_sha256 and usage.slot0_sha256 != initial_slot0_sha256
            ):
                slot0_sha256_drift_count += 1

            step_count += 1
            total_prompt_tokens += usage.prompt_tokens
            total_completion_tokens += usage.completion_tokens
            max_orchestrator_prompt_tokens = max(
                max_orchestrator_prompt_tokens,
                usage.prompt_tokens,
            )
            usage_log.append(usage)
            ledger.append_assistant_message(turn.content, turn.tool_calls)

            step_record: dict[str, Any] = {
                "step_index": step_count,
                "model": turn.model_used,
                "prompt_tokens": usage.prompt_tokens,
                "cached_tokens": usage.cached_tokens,
                "completion_tokens": usage.completion_tokens,
                "latency_ms": round(usage.latency_ms, 2),
                "tool_calls": [tc.name for tc in turn.tool_calls],
                "observations": [],
            }
            step_records.append(step_record)

            if not turn.tool_calls:
                if ctx.latest_stitched_path:
                    ctx.final_sandbox_video_path = ctx.latest_stitched_path
                    ctx.final_summary = (
                        turn.content.strip()[:600]
                        or f"Completed stitched lesson for {topic}."
                    )
                    ctx.open_work.clear()
                    status = "completed"
                    break

                if step_count < self.max_steps:
                    ledger.append_user_message(
                        "No tool call was emitted. Call the next required tool "
                        "(`search_curriculum`, `delegate_scene_worker`, `stitch_lesson`, "
                        "or `finish_lesson`) to progress."
                    )
                    continue
                status = "budget_exceeded"
                error_msg = f"max_steps ({self.max_steps}) reached without tool calls"
                break

            for tc in turn.tool_calls:
                obs = registry.dispatch(tc)
                tool_calls_total += 1
                step_record["observations"].append(
                    {
                        "tool_name": obs.tool_name,
                        "ok": obs.ok,
                        "error_code": obs.error_code,
                        "summary": obs.summary,
                    }
                )

                if obs.ok:
                    for art in obs.artifacts:
                        if art.artifact_id not in ctx.seen_artifact_ids:
                            ctx.seen_artifact_ids.add(art.artifact_id)
                            ctx.verified_artifacts.append(art)

                if tc.name == "search_curriculum" and obs.ok:
                    full_payload = _recover_overflow_payload(obs, run_sandbox)
                    tier = str(full_payload.get("matched_tier") or "unknown")
                    ctx.rag_queries_count += 1
                    ctx.rag_filter_tiers.append(tier)
                    raw_sources = full_payload.get("sources")
                    if isinstance(raw_sources, list):
                        for src in raw_sources:
                            if not isinstance(src, dict):
                                continue
                            src_key = (
                                str(src.get("source_title", "")),
                                str(src.get("section", "")),
                                str(src.get("grade", "")),
                            )
                            if src_key not in ctx.seen_source_keys:
                                ctx.seen_source_keys.add(src_key)
                                ctx.retrieved_sources.append(dict(src))
                    facts = str(full_payload.get("curriculum_facts") or "").strip()
                    if facts and facts not in ctx.seen_facts:
                        ctx.seen_facts.add(facts)
                        ctx.curriculum_facts.append(facts)
                    _remove_open_work("Ground facts")

                elif tc.name == "recall_episodes" and obs.ok:
                    ctx.episode_recalls += 1

                elif tc.name == "delegate_scene_worker" and obs.ok:
                    _remove_open_work("Design LessonPlan")

                elif tc.name == "stitch_lesson" and obs.ok:
                    stitched = str(obs.payload.get("video_path") or "")
                    if stitched:
                        ctx.latest_stitched_path = stitched
                    _remove_open_work("Stitch completed scenes")

                elif tc.name == "finish_lesson" and obs.ok:
                    ctx.finished = True
                    ctx.final_sandbox_video_path = str(
                        obs.payload.get("video_path") or ctx.latest_stitched_path or ""
                    )
                    ctx.final_summary = str(obs.payload.get("summary") or obs.summary)
                    ctx.open_work.clear()

                elif not obs.ok and obs.error_code == "grounding_required":
                    ctx.active_reflexions.append(
                        ReflexionNote(
                            failure_kind="grounding_required",
                            root_cause="Attempted scene delegation before curriculum grounding.",
                            do_not_repeat="Do not call delegate_scene_worker before search_curriculum.",
                            next_action="Call search_curriculum first, then delegate_scene_worker.",
                            step_index=step_count,
                        )
                    )

                ledger.append_tool_observation(obs)

            if ctx.finished:
                status = "completed"
                break

            if (
                ledger.needs_compaction()
                and orchestrator_compactions < self.max_compactions
            ):
                checkpoint = self._build_checkpoint(
                    ctx,
                    epoch=ledger.epoch + 1,
                    step_count=step_count,
                    total_tokens=total_prompt_tokens + total_completion_tokens,
                )
                comp_result = ledger.compact(checkpoint)
                if comp_result.tier_used != "none":
                    orchestrator_compactions += 1
                    compaction_events.append(comp_result.model_dump(mode="json"))

        final_video_path: str | None = None
        video_url: str | None = None
        candidate_rel = ctx.final_sandbox_video_path or ctx.latest_stitched_path
        if status == "budget_exceeded" and ctx.scenes and all(
            s.status == "completed" and s.video_artifact for s in ctx.scenes
        ):
            if not candidate_rel:
                ordered_paths = [
                    s.video_artifact.path
                    for s in sorted(ctx.scenes, key=lambda item: item.scene_number)
                    if s.video_artifact is not None
                ]
                all_muxed = bool(ctx.muxed_scene_paths) and all(
                    path in ctx.muxed_scene_paths for path in ordered_paths
                )
                effective_has_audio = True if all_muxed else ctx.tts_active
                stitch_obs = _handle_stitch_lesson(
                    StitchLessonArgs(scene_paths=ordered_paths, has_audio=effective_has_audio),
                    run_sandbox,
                )
                if stitch_obs.ok:
                    stitched_path = str(stitch_obs.payload.get("video_path") or "")
                    if stitched_path:
                        ctx.latest_stitched_path = stitched_path
                        candidate_rel = stitched_path
            if candidate_rel:
                status = "completed"
                error_msg = None
        if status == "completed" and candidate_rel:
            try:
                src_video = run_sandbox.resolve_path(candidate_rel)
                if src_video.exists() and src_video.is_file():
                    self.videos_dir.mkdir(parents=True, exist_ok=True)
                    dest_video = (self.videos_dir / f"{active_run_id}.mp4").resolve()
                    if not dest_video.is_relative_to(self.videos_dir.resolve()):
                        raise ValueError("Final video path escapes videos_dir.")
                    shutil.copy2(src_video, dest_video)
                    final_video_path = str(dest_video)
                    video_url = f"/agent/videos/{active_run_id}.mp4"
                else:
                    status = "failed"
                    error_msg = f"Final stitched video missing at {candidate_rel}."
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                error_msg = f"Failed to publish stitched video: {exc}"
        elif status == "completed" and not candidate_rel:
            status = "failed"
            error_msg = "Lesson completed without a stitched video artifact."

        if status == "completed":
            completed_nums = {
                s.scene_number
                for s in ctx.scenes
                if s.status == "completed" and s.video_artifact is not None
            }
            expected_nums = sorted(
                set(ctx.planned_scene_numbers) | {s.scene_number for s in ctx.scenes}
            )
            incomplete_nums = [num for num in expected_nums if num not in completed_nums]
            if incomplete_nums:
                status = "partial_success" if completed_nums else "failed"
                missing_str = ", ".join(str(n) for n in incomplete_nums)
                error_msg = (
                    f"Incomplete lesson: {len(completed_nums)}/{len(expected_nums)} "
                    f"planned scene(s) completed; incomplete/missing scene(s): {missing_str}."
                )

        subsequent_usage = usage_log[1:]
        subsequent_prompt = sum(u.prompt_tokens for u in subsequent_usage)
        subsequent_cached = sum(u.cached_tokens for u in subsequent_usage)
        kv_cache_hit_ratio = (
            round(subsequent_cached / subsequent_prompt, 4)
            if subsequent_prompt > 0
            else 0.0
        )
        worker_kv_cache_hit_ratio = compute_worker_kv_cache_hit_ratio(ctx.worker_traces)
        prism_total = sum(_prism_total(scene.prism_counts) for scene in ctx.scenes)
        wall_seconds = round(time.monotonic() - t_start, 3)
        models_used = list(dict.fromkeys(s["model"] for s in step_records if s.get("model")))

        telemetry: dict[str, Any] = {
            "rag_queries_count": ctx.rag_queries_count,
            "rag_filter_tiers": list(ctx.rag_filter_tiers),
            "retrieved_sources": list(ctx.retrieved_sources),
            "episode_recalls": ctx.episode_recalls,
            "max_orchestrator_prompt_tokens": max_orchestrator_prompt_tokens,
            "orchestrator_compactions": orchestrator_compactions,
            "kv_cache_hit_ratio": kv_cache_hit_ratio,
            "worker_kv_cache_hit_ratio": worker_kv_cache_hit_ratio,
            "prism_total": prism_total,
            "tool_calls_total": tool_calls_total,
            "wall_seconds": wall_seconds,
            "peak_concurrent_workers": ctx.peak_concurrent_workers,
            "models_used": models_used,
        }

        trace: dict[str, Any] = {
            "run_id": active_run_id,
            "topic": topic,
            "subject": subject,
            "grade": grade,
            "status": status,
            "rag_queries_count": ctx.rag_queries_count,
            "rag_filter_tiers": list(ctx.rag_filter_tiers),
            "retrieved_sources": list(ctx.retrieved_sources),
            "episode_recalls": ctx.episode_recalls,
            "peak_concurrent_workers": ctx.peak_concurrent_workers,
            "max_orchestrator_prompt_tokens": max_orchestrator_prompt_tokens,
            "orchestrator_compactions": orchestrator_compactions,
            "kv_cache_hit_ratio": kv_cache_hit_ratio,
            "worker_kv_cache_hit_ratio": worker_kv_cache_hit_ratio,
            "slot0_sha256": ledger.slot0_sha256,
            "slot0_sha256_drift_count": slot0_sha256_drift_count,
            "tool_calls_total": tool_calls_total,
            "wall_seconds": wall_seconds,
            "prism_total": prism_total,
            "models_used": models_used,
            "compaction_events": compaction_events,
            "steps": step_records,
            "worker_traces": ctx.worker_traces,
            "summary": ctx.final_summary,
            "error": error_msg,
        }

        run_sandbox.write_artifact(
            "json_trace",
            "orchestrator_trace.json",
            json.dumps(trace, indent=2, ensure_ascii=False, default=str),
            summary=f"Lead Orchestrator trace ({status})",
        )

        cfg = getattr(self.llm_client, "config", None)
        provider_name = str(getattr(cfg, "provider", "unknown"))
        model_name = str(
            getattr(self.llm_client, "last_model_used", None)
            or getattr(cfg, "model", "unknown")
        )
        updated_at = _now_iso()
        response = AgentRunResponse(
            run_id=active_run_id,
            topic=topic,
            subject=subject,
            grade=grade,
            status=status,
            provider=provider_name,
            model=model_name,
            created_at=created_at,
            updated_at=updated_at,
            video_url=video_url,
            error=error_msg,
            scenes=ctx.scenes,
            telemetry=telemetry,
        )

        self._emit_status(status, ctx.scenes, telemetry)

        return OrchestratorResult(
            response=response,
            video_path=final_video_path,
            trace=trace,
            orchestrator_messages=ledger.build_messages(),
        )


__all__ = [
    "DelegateSceneWorkerArgs",
    "FinishLessonArgs",
    "LessonOrchestrator",
    "ORCHESTRATOR_SYSTEM_PROMPT",
    "OrchestratorResult",
    "compute_worker_kv_cache_hit_ratio",
]
