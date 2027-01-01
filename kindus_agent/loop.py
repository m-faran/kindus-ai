"""Bounded ReAct and Reflexion state-machine loop for Kindus scene workers."""

from __future__ import annotations

import copy
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from kindus_agent.context_engine import ContextLedger, estimate_tokens
from kindus_agent.llm_client import AgentLLMClient
from kindus_agent.memory.episodic import (
    EpisodeRecord,
    EpisodicMemory,
    RecallEpisodesArgs,
)
from kindus_agent.memory.semantic import SearchCurriculumArgs, SemanticMemory
from kindus_agent.tools.registry import RunSandbox, ToolRegistry
from kindus_agent.types import (
    AgentBudget,
    AgentGoal,
    AgentPhase,
    AgentRunState,
    ArtifactRef,
    CompactionCheckpoint,
    ReflexionNote,
    SceneArtifactSummary,
    ToolCallRequest,
    ToolObservation,
    VisualArchetype,
)

LoopEventKind = Literal[
    "start",
    "act_complete",
    "observe_complete",
    "reflect",
    "compact",
    "complete",
    "fail",
    "budget_exceeded",
]

_PHASE_TRANSITIONS: dict[tuple[AgentPhase, LoopEventKind], AgentPhase] = {
    ("INIT", "start"): "ACTING",
    ("INIT", "fail"): "FAILED",
    ("INIT", "budget_exceeded"): "BUDGET_EXCEEDED",
    ("ACTING", "start"): "ACTING",
    ("ACTING", "act_complete"): "OBSERVING",
    ("ACTING", "complete"): "COMPLETED",
    ("ACTING", "fail"): "FAILED",
    ("ACTING", "budget_exceeded"): "BUDGET_EXCEEDED",
    ("OBSERVING", "observe_complete"): "ACTING",
    ("OBSERVING", "reflect"): "REFLECTING",
    ("OBSERVING", "compact"): "COMPACTING",
    ("OBSERVING", "complete"): "COMPLETED",
    ("OBSERVING", "fail"): "FAILED",
    ("OBSERVING", "budget_exceeded"): "BUDGET_EXCEEDED",
    ("REFLECTING", "compact"): "COMPACTING",
    ("REFLECTING", "observe_complete"): "ACTING",
    ("REFLECTING", "start"): "ACTING",
    ("REFLECTING", "fail"): "FAILED",
    ("REFLECTING", "budget_exceeded"): "BUDGET_EXCEEDED",
    ("COMPACTING", "observe_complete"): "ACTING",
    ("COMPACTING", "start"): "ACTING",
    ("COMPACTING", "fail"): "FAILED",
    ("COMPACTING", "budget_exceeded"): "BUDGET_EXCEEDED",
}

_RAW_MANIM_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bfrom\s+manim\s+import\b"), "manim import"),
    (re.compile(r"\bclass\s+GeneratedScene\b"), "scene class"),
    (re.compile(r"\bdef\s+construct\s*\("), "construct method("),
    (re.compile(r"\bself\.play\s*\("), "animation call("),
    (re.compile(r"\bself\.add\s*\("), "scene add call("),
    (re.compile(r"```\s*python\b", re.IGNORECASE), "[code]"),
)

_MAX_EPISODE_TEXT_CHARS = 440

SCHEMA_ERROR_KINDS: frozenset[str] = frozenset(
    {
        "validation_error",
        "invalid_json",
        "ast_validation",
        "unknown_tool",
        "path_violation",
        "compile_axes_plot_error",
    }
)

FRONTIER_ESCALATION_KINDS: frozenset[str] = frozenset(
    {
        "render_runtime",
        "render_timeout",
        "prism_layout",
        "timing_sync",
        "vqa_visual",
    }
)

SCENE_WORKER_SYSTEM_PROMPT = """You are the Kindus Scene Worker agent. Your job is to produce one verified, overlap-free Manim Community (v0.18+) educational STEM animation scene using the provided tools.

Follow this workflow strictly:
1. Ground first: Use the provided `CURRICULUM FACTS` directly when supplied in the task instead of re-querying RAG (call `search_curriculum` only when it is available and curriculum facts were not already provided). Call `recall_episodes` (using the topic, subject, and archetype) to avoid known pitfalls.
2. Preserve cross-scene continuity: Strictly reuse the exact canonical equations, symbols, numerical values, axes ranges, and entity color roles from `shared_continuity`, `style_guide`, `transition_note`, and `prior_scenes` in `[SCENE_TASK]`. Build seamlessly from `prior_scenes` without inventing competing worked examples or contradicting prior numbers.
3. Build and render the scene:
   - For `axes_plot`: Construct a valid `AxesPlotSpec` (with `title`, `x_range`, `y_range`, `x_label`, `y_label`, `curves`, optional `points_on_curve` / `equation_box`, and `captions`; for explicit `y = f(x)` curves set `expr` and leave `x_expr`/`y_expr`/`t_min`/`t_max` as null) and call `compile_axes_plot`, then call `render_scene_guarded` directly with `artifact_path` (`code: null`) (`render_scene_guarded` runs AST validation automatically before rendering). When `beats` are provided in `[SCENE_TASK]`, set `spec.captions` to `[b.caption for b in beats]` and pass `beat_durations=[b.audio_duration_seconds for b in beats]` to `compile_axes_plot`.
   - For non-axes archetypes (`two_panel_comparison`, `process_flow`, `energy_stack`, `particle_motion`, `geometric_diagram`): Call `get_layout_skeleton` for the requested archetype (and `inspect_manim_api` if you need extra signatures). Write a complete Manim script defining `class GeneratedScene(Scene):` using `manim_layout` helpers (NEVER call raw `MathTex`, `Tex`, `SingleStringMathTex`, `Title`, `DecimalNumber`, `Integer`, `.add_coordinates()`, or `include_numbers=True`). When `beats` are provided in `[SCENE_TASK]`, import `BeatClock` from `manim_layout`, set `BEAT_DURATIONS = [...]` from each beat's `audio_duration_seconds`, initialize `clock = BeatClock(self, BEAT_DURATIONS)`, and wrap EACH beat's animations inside `with clock.beat(i, captions, caption_i):` with 1.5 to 3.0s of active animation per beat (`BeatClock` pads remaining time and records exact timestamps). Keep all mobjects inside `x in [-6.2, 6.2]`, `y in [-3.4, 3.4]` across the 3 zones: Top Title `y in [2.9, 3.4]`, Center Visual `y in [-2.2, 2.5]` (call `fit_to_stage(main_group, max_h=4.2, center_y=0.05)` so cards/shapes stay strictly below `y = 2.6`), Bottom Caption `y in [-3.4, -2.8]`. Draw text after filled shapes or call `.set_z_index(10)`, keep diagrams visible at the end, then call `render_scene_guarded` directly.
   - Math, Unicode, raw strings & helper signatures (strict):
     * Always pass Python raw strings `r"..."` to `make_math(r"...")` and `make_equation_box(r"...")` so LaTeX backslashes (`\\frac`, `\\sqrt`, `\\pi`, `\\Delta`, `\\ce{...}`) never become control characters.
     * `make_math` is for pure math/chemistry expressions ONLY — never wrap multi-word English prose sentences inside `make_math`; keep prose in `Text(...)` or `make_card(...)`.
     * In `Text(...)`, `make_title(...)`, `make_card(...)`, and captions, NEVER write raw LaTeX (`\\frac`, `$...$`, `^2`) or underscore subscripts (`P_1`, `E_a`); use clean Unicode (`²³₀₁₂₃₄₅₆₇₈₉⁺⁻πθΔαβγ→−×≈≤≥`, e.g., `P₁V₁ = P₂V₂`, `Ca²⁺`, `Eₐ`).
     * Key `manim_layout` signatures (do not guess kwargs):
       - `make_title(text, color=WHITE, font_size=28, max_width=10.2)`
       - `make_card(title, body='', color=BLUE, width=3.6, min_height=1.35, fill_opacity=0.16)`
       - `make_math(expression, color=WHITE, font_size=36, max_width=None)`
       - `make_equation_box(equation, color=YELLOW, font_size=24, max_width=10.2, fill_opacity=0.14)`
       - `CaptionManager(scene)` / `captions.show(text)` | `fit_to_stage(mob, max_w=11.8, max_h=4.35, center_y=0.05)` | `place_label_with_clearance(label, anchor, direction=UP, obstacles=None, buff=0.28)`
4. Obey Reflexion: On any AST validation error, render traceback, PRISM layout violation (`prism_counts.total > 0`), `timing_sync` under-pacing error, or Visual QA failure (`vqa.passed == False`), follow every `[REFLEXION]` `do_not_repeat` rule and fix the root cause before re-rendering.
5. Finalize cleanly: Once `render_scene_guarded` succeeds with `prism_counts.total == 0` (and `vqa.passed == True` whenever `enable_vqa=True`, which runs automatically after a 0-PRISM render; plus TTS when requested), call `finish_scene` with the verified sandbox `video_path` and a concise summary."""


class LoopEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: LoopEventKind
    detail: str = ""
    step_index: int = Field(default=0, ge=0)


class FinishSceneArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_path: str = Field(min_length=1)
    summary: str = Field(min_length=3, max_length=500)
    audio_path: str | None = None
    contact_sheet_path: str | None = None
    duration_seconds: float | None = Field(default=None, gt=0.0)


class AgentLoopResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: AgentRunState
    scene_summary: SceneArtifactSummary
    trace_artifact: ArtifactRef | None = None
    trace: dict[str, Any] = Field(default_factory=dict)


@dataclass
class AgentLoopState:
    frontier_calls_used: int = 0
    frontier_fallback_attempts: int = 0
    skeleton_fetched: bool = False
    has_attempted_code: bool = False
    last_step_reflexion_kind: str | None = None


@dataclass
class _RenderCandidate:
    video_artifact: ArtifactRef | None
    video_path: str
    prism_counts: dict[str, int]
    prism_total: int
    duration_seconds: float | None
    hold_intervals: list[list[float]]
    beat_timings: list[dict[str, Any]] = field(default_factory=list)


def advance_phase(state: AgentRunState, event: LoopEvent) -> AgentRunState:
    key = (state.phase, event.kind)
    next_phase = _PHASE_TRANSITIONS.get(key)
    if next_phase is None:
        raise ValueError(
            f"Illegal phase transition from '{state.phase}' on event '{event.kind}'."
        )
    updates: dict[str, Any] = {"phase": next_phase}
    if next_phase in ("FAILED", "BUDGET_EXCEEDED") and event.detail and not state.error:
        updates["error"] = event.detail
    if next_phase == "COMPLETED" and event.detail and not state.final_summary:
        updates["final_summary"] = event.detail
    return state.model_copy(update=updates)


def _sanitize_episode_text(text: str, *, max_chars: int = _MAX_EPISODE_TEXT_CHARS) -> str:
    collapsed = " ".join(text.split())
    for pattern, replacement in _RAW_MANIM_REDACTIONS:
        collapsed = pattern.sub(replacement, collapsed)
    if len(collapsed) > max_chars:
        collapsed = collapsed[: max_chars - 3].rstrip() + "..."
    return collapsed


def _register_finish_scene_tool(registry: ToolRegistry) -> None:
    if "finish_scene" in registry.tool_names():
        return

    def _handle_finish_scene(
        args: FinishSceneArgs,
        sandbox: RunSandbox,
    ) -> ToolObservation:
        video = sandbox.resolve_path(args.video_path)
        if not video.exists() or not video.is_file():
            return ToolObservation(
                call_id="",
                tool_name="finish_scene",
                ok=False,
                error_code="file_not_found",
                summary=f"Video file not found in sandbox: {args.video_path}",
            )

        artifacts: list[ArtifactRef] = []
        video_ref = sandbox.register_existing_artifact(
            "video_mp4",
            video,
            summary=args.summary[:120],
        )
        artifacts.append(video_ref)

        audio_rel: str | None = None
        if args.audio_path is not None:
            audio = sandbox.resolve_path(args.audio_path)
            if not audio.exists() or not audio.is_file():
                return ToolObservation(
                    call_id="",
                    tool_name="finish_scene",
                    ok=False,
                    error_code="file_not_found",
                    summary=f"Audio file not found in sandbox: {args.audio_path}",
                )
            audio_ref = sandbox.register_existing_artifact(
                "audio_wav",
                audio,
                summary=f"Final narration audio for {video.name}",
            )
            artifacts.append(audio_ref)
            audio_rel = audio_ref.path

        sheet_rel: str | None = None
        if args.contact_sheet_path is not None:
            sheet = sandbox.resolve_path(args.contact_sheet_path)
            if not sheet.exists() or not sheet.is_file():
                return ToolObservation(
                    call_id="",
                    tool_name="finish_scene",
                    ok=False,
                    error_code="file_not_found",
                    summary=f"Contact sheet not found in sandbox: {args.contact_sheet_path}",
                )
            sheet_ref = sandbox.register_existing_artifact(
                "contact_sheet_png",
                sheet,
                summary=f"Final contact sheet for {video.name}",
            )
            artifacts.append(sheet_ref)
            sheet_rel = sheet_ref.path

        return ToolObservation(
            call_id="",
            tool_name="finish_scene",
            ok=True,
            summary=f"Finalized scene with verified video at {video_ref.path}.",
            payload={
                "video_path": video_ref.path,
                "audio_path": audio_rel,
                "contact_sheet_path": sheet_rel,
                "duration_seconds": args.duration_seconds,
                "summary": args.summary,
            },
            artifacts=artifacts,
        )

    registry.register(
        name="finish_scene",
        description="Complete the scene after verifying the rendered sandbox MP4 has 0 PRISM violations.",
        args_model=FinishSceneArgs,
        handler=_handle_finish_scene,
    )


def register_memory_tools(
    registry: ToolRegistry,
    *,
    semantic_memory: SemanticMemory | None = None,
    episodic_memory: EpisodicMemory | None = None,
    include_search: bool = True,
) -> None:
    existing = set(registry.tool_names())

    if include_search and semantic_memory is not None and "search_curriculum" not in existing:
        def _handle_search_curriculum(
            args: SearchCurriculumArgs,
            sandbox: RunSandbox,
        ) -> ToolObservation:
            _ = sandbox
            result = semantic_memory.search(
                args.query,
                subject=args.subject,
                grade=args.grade,
                top_k=args.top_k,
            )
            return semantic_memory.to_tool_observation("", result)

        registry.register(
            name="search_curriculum",
            description="Search OpenStax Hybrid RAG curriculum chunks for authoritative STEM facts and formulas.",
            args_model=SearchCurriculumArgs,
            handler=_handle_search_curriculum,
        )

    if episodic_memory is not None and "recall_episodes" not in existing:
        def _handle_recall_episodes(
            args: RecallEpisodesArgs,
            sandbox: RunSandbox,
        ) -> ToolObservation:
            _ = sandbox
            result = episodic_memory.recall_episodes(
                args.query,
                subject=args.subject,
                archetype=args.archetype,
                top_k=args.top_k,
                max_tokens=args.max_tokens,
            )
            return episodic_memory.to_tool_observation("", result)

        registry.register(
            name="recall_episodes",
            description="Recall compact prior scene episodes and Reflexion do-not-repeat rules for similar topics.",
            args_model=RecallEpisodesArgs,
            handler=_handle_recall_episodes,
        )


def _initial_open_work(
    enable_tts: bool,
    enable_vqa: bool,
    *,
    has_curriculum_facts: bool = False,
) -> list[str]:
    items: list[str] = []
    if has_curriculum_facts:
        items.append("Check recall_episodes for prior pitfalls")
    else:
        items.append("Ground STEM facts with search_curriculum and check recall_episodes")
    items.append("Render scene via render_scene_guarded with 0 PRISM violations")
    if enable_tts:
        items.append("Synthesize narration audio and mux into scene MP4")
    if enable_vqa:
        items.append("Verify steady keyframes via automatic Visual QA")
    items.append("Call finish_scene with verified sandbox video_path")
    return items


_BOOTSTRAP_CHARS_PER_TOKEN = 3.5


def _trim_str(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    if max_chars <= 3:
        return value[: max(0, max_chars)]
    return value[: max_chars - 3].rstrip() + "..."


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _join_bootstrap(task_json: str, facts: str) -> str:
    if facts:
        return f"[SCENE_TASK]\n\n{task_json}\n\n{facts}"
    return f"[SCENE_TASK]\n\n{task_json}"


def _trim_facts_at_boundary(text: str, max_tokens: int) -> str:
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text

    max_chars = max(0, int(max_tokens * _BOOTSTRAP_CHARS_PER_TOKEN))
    window = text[:max_chars]
    min_keep = max_chars // 2

    candidate = ""
    nl_pos = window.rfind("\n")
    if nl_pos >= min_keep:
        candidate = window[:nl_pos].rstrip()
    else:
        sentence_ends = [m.end() for m in re.finditer(r"[.!?](?:\s|$)", window)]
        if sentence_ends and sentence_ends[-1] >= min_keep:
            candidate = window[: sentence_ends[-1]].rstrip()
        else:
            ws_pos = window.rfind(" ")
            if ws_pos >= min_keep:
                candidate = window[:ws_pos].rstrip()
            else:
                candidate = window.rstrip()

    while candidate and estimate_tokens(candidate) > max_tokens:
        candidate = candidate[:-8].rstrip()
    return candidate


def _trim_nested_strings(obj: Any, max_chars: int) -> None:
    if isinstance(obj, dict):
        for key, value in list(obj.items()):
            if isinstance(value, str) and len(value) > max_chars:
                obj[key] = _trim_str(value, max_chars)
            elif isinstance(value, (dict, list)):
                _trim_nested_strings(value, max_chars)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, str) and len(item) > max_chars:
                obj[idx] = _trim_str(item, max_chars)
            elif isinstance(item, (dict, list)):
                _trim_nested_strings(item, max_chars)


def _fit_bootstrap_task_payload(
    payload: dict[str, Any],
    facts: str,
    max_tokens: int,
) -> str:
    fitted = copy.deepcopy(payload)

    def _serialize() -> str:
        return _compact_json(fitted)

    def _fits(serialized: str) -> bool:
        return estimate_tokens(_join_bootstrap(serialized, facts)) <= max_tokens

    serialized = _serialize()
    if _fits(serialized):
        return serialized

    for cap in (600, 320, 160, 80):
        for key in ("narration_script", "visual_instructions", "caption_summary", "transition_note"):
            val = fitted.get(key)
            if isinstance(val, str) and len(val) > cap:
                fitted[key] = _trim_str(val, cap)
                serialized = _serialize()
                if _fits(serialized):
                    return serialized
        prior_scenes = fitted.get("prior_scenes")
        if isinstance(prior_scenes, list) and prior_scenes:
            changed = False
            for idx, item in enumerate(prior_scenes):
                if isinstance(item, str) and len(item) > cap:
                    prior_scenes[idx] = _trim_str(item, cap)
                    changed = True
            if changed:
                serialized = _serialize()
                if _fits(serialized):
                    return serialized

    beats = fitted.get("beats")
    if isinstance(beats, list) and beats:
        for cap in (200, 120, 72, 40):
            changed = False
            for beat in beats:
                if not isinstance(beat, dict):
                    continue
                for field_name in ("narration", "visual_action", "caption"):
                    val = beat.get(field_name)
                    if isinstance(val, str) and len(val) > cap:
                        beat[field_name] = _trim_str(val, cap)
                        changed = True
            if changed:
                serialized = _serialize()
                if _fits(serialized):
                    return serialized

    for cap in (180, 90, 48):
        for section_key in ("shared_continuity", "style_guide"):
            section = fitted.get(section_key)
            if isinstance(section, dict):
                _trim_nested_strings(section, cap)
                serialized = _serialize()
                if _fits(serialized):
                    return serialized

    prior_scenes = fitted.get("prior_scenes")
    if isinstance(prior_scenes, list):
        while prior_scenes:
            prior_scenes.pop(0)
            serialized = _serialize()
            if _fits(serialized):
                return serialized

    optional_drop_order = (
        "narration_script",
        "prior_scenes",
        "recommended_primitives",
        "transition_note",
        "caption_summary",
        "style_guide",
    )
    for key in optional_drop_order:
        if key == "narration_script" and not fitted.get("beats"):
            continue
        if key in fitted:
            del fitted[key]
            serialized = _serialize()
            if _fits(serialized):
                return serialized

    for key in ("visual_instructions", "narration_script"):
        val = fitted.get(key)
        if isinstance(val, str) and len(val) > 32:
            fitted[key] = _trim_str(val, 32)
    if isinstance(beats, list):
        for beat in beats:
            if isinstance(beat, dict):
                for field_name in ("narration", "visual_action", "caption"):
                    val = beat.get(field_name)
                    if isinstance(val, str) and len(val) > 20:
                        beat[field_name] = _trim_str(val, 20)
    serialized = _serialize()
    if _fits(serialized):
        return serialized

    shared_continuity = fitted.get("shared_continuity")
    if isinstance(shared_continuity, dict):
        by_size = sorted(
            shared_continuity.keys(),
            key=lambda k: len(_compact_json(shared_continuity[k])),
            reverse=True,
        )
        for key in by_size:
            del shared_continuity[key]
            serialized = _serialize()
            if _fits(serialized):
                return serialized
        if "shared_continuity" in fitted:
            del fitted["shared_continuity"]
            serialized = _serialize()
            if _fits(serialized):
                return serialized

    for cap in (400, 200, 100, 48):
        for key in ("scene_title", "topic"):
            val = fitted.get(key)
            if isinstance(val, str) and len(val) > cap:
                fitted[key] = _trim_str(val, cap)
                serialized = _serialize()
                if _fits(serialized):
                    return serialized

    if isinstance(beats, list) and beats:
        for field_name in ("narration", "visual_action", "caption"):
            changed = False
            for beat in beats:
                if isinstance(beat, dict) and field_name in beat:
                    del beat[field_name]
                    changed = True
            if changed:
                serialized = _serialize()
                if _fits(serialized):
                    return serialized

    fallback_drop_order = (
        "visual_instructions",
        "narration_script",
        "caption_summary",
        "scene_title",
        "grade",
        "total_scenes",
        "enable_tts",
        "enable_vqa",
        "scene_label",
        "visual_archetype",
        "subject",
        "scene_number",
        "target_duration_seconds",
    )
    for key in fallback_drop_order:
        if key in fitted:
            del fitted[key]
            serialized = _serialize()
            if _fits(serialized):
                return serialized

    if isinstance(beats, list):
        while beats:
            beats.pop()
            serialized = _serialize()
            if _fits(serialized):
                return serialized
        if "beats" in fitted:
            del fitted["beats"]
            serialized = _serialize()
            if _fits(serialized):
                return serialized

    for cap in (24, 12, 0):
        val = fitted.get("topic")
        if isinstance(val, str) and len(val) > cap:
            fitted["topic"] = _trim_str(val, cap)
            serialized = _serialize()
            if _fits(serialized):
                return serialized

    for key in sorted(
        list(fitted.keys()),
        key=lambda k: len(_compact_json(fitted[k])),
        reverse=True,
    ):
        del fitted[key]
        serialized = _serialize()
        if _fits(serialized):
            return serialized

    return _serialize()


def _build_bootstrap_message(
    goal: AgentGoal,
    *,
    scene_label: str,
    enable_tts: bool,
    enable_vqa: bool,
    bootstrap_max_tokens: int | None = None,
) -> str:
    scene_number = goal.scene_number if goal.scene_number is not None else 1
    payload: dict[str, Any] = {
        "topic": goal.topic,
        "subject": goal.subject,
        "grade": goal.grade,
        "scene_number": scene_number,
        "scene_title": goal.scene_title or goal.topic,
        "scene_label": scene_label,
        "visual_archetype": goal.visual_archetype or "process_flow",
        "visual_instructions": goal.visual_instructions,
        "caption_summary": goal.caption_summary,
        "enable_tts": enable_tts,
        "enable_vqa": enable_vqa,
    }
    if goal.narration_script:
        payload["narration_script"] = goal.narration_script
    if goal.beats:
        payload["beats"] = [b.model_dump(mode="json") for b in goal.beats]
    if goal.target_duration_seconds is not None:
        payload["target_duration_seconds"] = goal.target_duration_seconds
    if goal.style_guide is not None:
        payload["style_guide"] = goal.style_guide.model_dump(mode="json")
    if goal.shared_continuity is not None:
        payload["shared_continuity"] = goal.shared_continuity.model_dump(mode="json")
    if goal.transition_note:
        payload["transition_note"] = goal.transition_note
    if goal.recommended_primitives:
        payload["recommended_primitives"] = list(goal.recommended_primitives)
    if goal.prior_scenes:
        payload["prior_scenes"] = list(goal.prior_scenes)
    if goal.total_scenes is not None:
        payload["total_scenes"] = goal.total_scenes

    facts = goal.curriculum_facts.strip()
    pretty_json = json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2)
    pretty_msg = _join_bootstrap(pretty_json, facts)
    if bootstrap_max_tokens is None or estimate_tokens(pretty_msg) <= bootstrap_max_tokens:
        return pretty_msg

    compact_json = _compact_json(payload)
    compact_msg = _join_bootstrap(compact_json, facts)
    if estimate_tokens(compact_msg) <= bootstrap_max_tokens:
        return compact_msg

    trimmed_facts = ""
    if facts:
        desired_facts_budget = min(700, max(200, int(bootstrap_max_tokens * 0.30)))
        max_facts_share = max(1, int(bootstrap_max_tokens * 0.45))
        reserved_facts = min(desired_facts_budget, max_facts_share)
        leftover_after_compact = (
            bootstrap_max_tokens - estimate_tokens(_join_bootstrap(compact_json, "")) - 2
        )
        facts_budget = min(
            estimate_tokens(facts),
            max(reserved_facts, leftover_after_compact),
        )
        trimmed_facts = _trim_facts_at_boundary(facts, facts_budget)

    fitted_task_json = _fit_bootstrap_task_payload(payload, trimmed_facts, bootstrap_max_tokens)
    result = _join_bootstrap(fitted_task_json, trimmed_facts)
    if trimmed_facts and estimate_tokens(result) > bootstrap_max_tokens:
        remaining_tokens = (
            bootstrap_max_tokens - estimate_tokens(_join_bootstrap(fitted_task_json, "")) - 2
        )
        trimmed_facts = _trim_facts_at_boundary(trimmed_facts, max(0, remaining_tokens))
        result = _join_bootstrap(fitted_task_json, trimmed_facts)
    return result


def _extract_prism_total(prism_counts: dict[str, Any]) -> tuple[dict[str, int], int]:
    cleaned: dict[str, int] = {}
    for key, val in prism_counts.items():
        cleaned[str(key)] = max(0, int(val))
    if "total" in cleaned:
        total = cleaned["total"]
    else:
        total = sum(v for k, v in cleaned.items() if k != "total")
        cleaned["total"] = total
    return cleaned, total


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


def _build_vqa_reflexion_note(
    vqa_payload: dict[str, Any],
    fallback_summary: str,
    step_index: int,
) -> ReflexionNote | None:
    if vqa_payload.get("passed") is not False:
        return None
    issues = vqa_payload.get("issues")
    first_issue = (
        str(issues[0]) if isinstance(issues, list) and issues else fallback_summary
    )
    suggested = str(vqa_payload.get("suggested_fix") or "").strip()
    return ReflexionNote(
        failure_kind="vqa_visual",
        root_cause=_sanitize_episode_text(f"Visual QA failed: {first_issue}"),
        do_not_repeat=_sanitize_episode_text(
            f"Avoid visual defect: {first_issue}"
        ),
        next_action=_sanitize_episode_text(
            suggested
            or "Fix the visual clarity issue reported by VQA and re-render."
        ),
        step_index=step_index,
    )


def _build_reflexion_note(
    obs: ToolObservation,
    step_index: int,
    *,
    expected_audio_s: float | None = None,
) -> ReflexionNote | None:
    if not obs.ok and obs.error_code in (
        "validation_error",
        "invalid_json",
        "unknown_tool",
        "path_violation",
    ):
        return ReflexionNote(
            failure_kind=obs.error_code,
            root_cause=_sanitize_episode_text(
                f"Tool '{obs.tool_name}' failed: {obs.summary}"
            ),
            do_not_repeat=_sanitize_episode_text(
                f"Do not repeat invalid '{obs.tool_name}' call: {obs.summary}"
            ),
            next_action=_sanitize_episode_text(
                f"Correct arguments or prerequisites for '{obs.tool_name}' before retrying."
            ),
            step_index=step_index,
        )

    if obs.tool_name == "validate_scene_code" and not obs.ok:
        errors = obs.payload.get("errors")
        first_err = str(errors[0]) if isinstance(errors, list) and errors else obs.summary
        return ReflexionNote(
            failure_kind="ast_validation",
            root_cause=_sanitize_episode_text(f"AST validation failed: {first_err}"),
            do_not_repeat=_sanitize_episode_text(
                f"Avoid invalid Manim code pattern: {first_err}"
            ),
            next_action=(
                "Fix the reported syntax or disallowed API call and re-run "
                "validate_scene_code before rendering."
            ),
            step_index=step_index,
        )

    if obs.tool_name == "render_scene_guarded" and not obs.ok:
        if obs.error_code == "ast_validation":
            errors = obs.payload.get("errors")
            first_err = str(errors[0]) if isinstance(errors, list) and errors else obs.summary
            return ReflexionNote(
                failure_kind="ast_validation",
                root_cause=_sanitize_episode_text(f"AST validation failed: {first_err}"),
                do_not_repeat=_sanitize_episode_text(
                    f"Avoid invalid Manim code pattern: {first_err}"
                ),
                next_action=(
                    "Fix the reported syntax or disallowed API call and re-run "
                    "render_scene_guarded."
                ),
                step_index=step_index,
            )
        focused = obs.payload.get("focused_error_lines")
        err_excerpt = obs.summary
        if isinstance(focused, list) and focused:
            non_code = [
                str(line).strip()
                for line in focused
                if str(line).strip()
                and not str(line).strip().startswith(">>")
                and not str(line).strip().startswith("Broken Python Script")
            ]
            err_excerpt = non_code[-1] if non_code else str(focused[-1])
        failure_kind = (
            "render_timeout" if obs.error_code == "render_timeout" else "render_runtime"
        )
        return ReflexionNote(
            failure_kind=failure_kind,
            root_cause=_sanitize_episode_text(f"Manim render failed: {err_excerpt}"),
            do_not_repeat=_sanitize_episode_text(
                f"Do not trigger render error: {err_excerpt}"
            ),
            next_action=(
                "Inspect Manim helper signatures if needed, fix the runtime error, "
                "and re-run render_scene_guarded."
            ),
            step_index=step_index,
        )

    if obs.tool_name == "render_scene_guarded" and obs.ok:
        raw_counts = obs.payload.get("prism_counts")
        if isinstance(raw_counts, dict):
            counts, total = _extract_prism_total(raw_counts)
            if total > 0:
                active = [
                    f"{k}={v}"
                    for k, v in sorted(counts.items())
                    if k != "total" and v > 0
                ]
                violations = obs.payload.get("violations")
                first_v = (
                    str(violations[0])
                    if isinstance(violations, list) and violations
                    else ", ".join(active)
                )
                return ReflexionNote(
                    failure_kind="prism_layout",
                    root_cause=_sanitize_episode_text(
                        f"PRISM reported {total} violation(s) ({', '.join(active)}): {first_v}"
                    ),
                    do_not_repeat=_sanitize_episode_text(
                        f"Avoid PRISM violation ({', '.join(active)}): {first_v}"
                    ),
                    next_action=(
                        "Adjust mobject positions, font sizes, margins, or sequential "
                        "fade-outs so all elements stay separated inside safe bounds, "
                        "then re-render."
                    ),
                    step_index=step_index,
                )
        dur_raw = obs.payload.get("duration_seconds")
        dur = float(dur_raw) if isinstance(dur_raw, (int, float)) else None
        if (
            expected_audio_s is not None
            and expected_audio_s > 0.0
            and dur is not None
            and dur < expected_audio_s * 0.72
        ):
            return ReflexionNote(
                failure_kind="timing_sync",
                root_cause=_sanitize_episode_text(
                    f"Rendered duration ({dur:.2f}s) is shorter than spoken beat audio "
                    f"({expected_audio_s:.2f}s), which would freeze the final frame."
                ),
                do_not_repeat=_sanitize_episode_text(
                    f"Do not render under {expected_audio_s * 0.72:.2f}s when spoken beats total {expected_audio_s:.2f}s."
                ),
                next_action=(
                    "Use BeatClock(self, BEAT_DURATIONS) with one `with clock.beat(i, captions, caption_i):` "
                    "block per beat (or pass `beat_durations` to `compile_axes_plot`) so each beat spans its "
                    "full spoken duration, then re-render."
                ),
                step_index=step_index,
            )
        inline_vqa = obs.payload.get("vqa")
        if isinstance(inline_vqa, dict):
            return _build_vqa_reflexion_note(inline_vqa, obs.summary, step_index)
        return None

    if obs.tool_name == "inspect_keyframes_vqa" and obs.ok:
        return _build_vqa_reflexion_note(obs.payload, obs.summary, step_index)

    if not obs.ok:
        if obs.tool_name == "compile_axes_plot" and obs.error_code in (None, "tool_error"):
            failure_kind = "compile_axes_plot_error"
        else:
            failure_kind = obs.error_code or f"{obs.tool_name}_error"
        return ReflexionNote(
            failure_kind=failure_kind,
            root_cause=_sanitize_episode_text(
                f"Tool '{obs.tool_name}' failed: {obs.summary}"
            ),
            do_not_repeat=_sanitize_episode_text(
                f"Do not repeat invalid '{obs.tool_name}' call: {obs.summary}"
            ),
            next_action=_sanitize_episode_text(
                f"Correct arguments or prerequisites for '{obs.tool_name}' before retrying."
            ),
            step_index=step_index,
        )

    return None


def _build_checkpoint(
    state: AgentRunState,
    *,
    epoch: int,
    enable_tts: bool,
    enable_vqa: bool,
    scene_label: str | None = None,
) -> CompactionCheckpoint:
    goal = state.goal
    scene_number = goal.scene_number if goal.scene_number is not None else 1
    resolved_scene_label = scene_label or f"scene_{scene_number:02d}"
    total_tokens = state.total_prompt_tokens + state.total_completion_tokens
    goal_and_constraints: dict[str, Any] = {
        "run_id": state.run_id,
        "topic": goal.topic,
        "subject": goal.subject,
        "grade": goal.grade,
        "scene_number": scene_number,
        "scene_title": goal.scene_title or goal.topic,
        "scene_label": resolved_scene_label,
        "visual_archetype": goal.visual_archetype or "process_flow",
        "visual_instructions": goal.visual_instructions,
        "caption_summary": goal.caption_summary,
        "enable_tts": enable_tts,
        "enable_vqa": enable_vqa,
        "remaining_steps": max(0, state.budget.max_steps - state.step_count),
        "remaining_tokens": max(0, state.budget.max_tokens - total_tokens),
    }
    if goal.narration_script:
        goal_and_constraints["narration_script"] = goal.narration_script
    if goal.beats:
        goal_and_constraints["beats"] = [b.model_dump(mode="json") for b in goal.beats]
    if goal.target_duration_seconds is not None:
        goal_and_constraints["target_duration_seconds"] = goal.target_duration_seconds
    if goal.transition_note:
        goal_and_constraints["transition_note"] = goal.transition_note
    if goal.recommended_primitives:
        goal_and_constraints["recommended_primitives"] = list(goal.recommended_primitives)
    if goal.prior_scenes:
        goal_and_constraints["prior_scenes"] = list(goal.prior_scenes)
    if goal.total_scenes is not None:
        goal_and_constraints["total_scenes"] = goal.total_scenes
    shared_continuity: dict[str, Any] = (
        goal.shared_continuity.model_dump(mode="json")
        if goal.shared_continuity is not None
        else {}
    )
    if goal.style_guide is not None:
        shared_continuity["style_guide"] = goal.style_guide.model_dump(mode="json")

    return CompactionCheckpoint(
        goal_and_constraints=goal_and_constraints,
        shared_continuity=shared_continuity,
        verified_artifacts=list(state.verified_artifacts),
        open_work=list(state.open_work),
        active_reflexions=list(state.active_reflexions),
        curriculum_facts=list(state.curriculum_facts),
        epoch=max(1, epoch),
        compacted_turn_count=0,
    )


class AgentLoop:
    """Explicit state-machine ReAct + Reflexion loop over ContextLedger and ToolRegistry."""

    def __init__(
        self,
        *,
        llm_client: AgentLLMClient,
        registry: ToolRegistry,
        semantic_memory: SemanticMemory | None = None,
        episodic_memory: EpisodicMemory | None = None,
        system_prompt: str = SCENE_WORKER_SYSTEM_PROMPT,
        role_label: str = "SceneWorker",
        model_candidates: list[str] | None = None,
        enable_tts: bool = False,
        enable_vqa: bool = False,
        persist_episode: bool = True,
        high_water_ratio: float = 0.70,
        low_water_ratio: float = 0.35,
        keep_recent_turns: int = 2,
        max_frontier_calls_per_scene: int = 2,
        scene_badge: str | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.registry = registry
        self.semantic_memory = semantic_memory
        self.episodic_memory = episodic_memory
        self.system_prompt = system_prompt
        self.role_label = role_label
        self.model_candidates = list(model_candidates) if model_candidates is not None else None
        self.enable_tts = enable_tts
        self.enable_vqa = enable_vqa
        self.persist_episode = persist_episode
        self.high_water_ratio = high_water_ratio
        self.low_water_ratio = low_water_ratio
        self.keep_recent_turns = keep_recent_turns
        self.max_frontier_calls_per_scene = max(0, int(max_frontier_calls_per_scene))
        self.scene_badge = scene_badge
        if self.scene_badge:
            self.registry.sandbox.scene_badge = self.scene_badge

        register_memory_tools(
            self.registry,
            semantic_memory=None,
            episodic_memory=self.episodic_memory,
            include_search=False,
        )
        _register_finish_scene_tool(self.registry)

    def _should_use_frontier(
        self,
        goal: AgentGoal,
        loop_state: AgentLoopState,
        step_index: int,
    ) -> bool:
        total_frontier_attempts = (
            loop_state.frontier_calls_used + loop_state.frontier_fallback_attempts
        )
        if total_frontier_attempts >= self.max_frontier_calls_per_scene:
            return False
        if loop_state.last_step_reflexion_kind in SCHEMA_ERROR_KINDS:
            return False
        if loop_state.last_step_reflexion_kind in FRONTIER_ESCALATION_KINDS:
            return True
        archetype = goal.visual_archetype or "process_flow"
        if (
            archetype != "axes_plot"
            and total_frontier_attempts == 0
            and not loop_state.has_attempted_code
            and (loop_state.skeleton_fetched or step_index >= 2)
        ):
            return True
        return False

    def _is_frontier_model(self, model_used: str | None) -> bool:
        if not model_used:
            return False
        cfg = getattr(self.llm_client, "config", None)
        if cfg is None:
            return False
        cheap_model = getattr(cfg, "model", None)
        if model_used == cheap_model:
            return False
        frontier_models = {
            m
            for m in (
                getattr(cfg, "repair_escalation_fallback_model", None),
                getattr(cfg, "planner_tertiary_model", None),
                getattr(cfg, "repair_escalation_model", None),
            )
            if m
        }
        return model_used in frontier_models

    def _effective_model_candidates(self, *, escalated: bool = False) -> list[str] | None:
        if self.model_candidates is not None:
            return list(self.model_candidates)
        if self.role_label.strip().lower() != "sceneworker":
            return None
        cfg = getattr(self.llm_client, "config", None)
        if cfg is None:
            return None
        cheap_model = getattr(cfg, "model", None)
        tertiary = getattr(cfg, "planner_tertiary_model", None)
        if escalated:
            raw = [
                getattr(cfg, "repair_escalation_fallback_model", None),
                tertiary,
                cheap_model,
            ]
        else:
            raw = [cheap_model] if cheap_model else [tertiary]
        chain: list[str] = []
        for item in raw:
            if item and item not in chain:
                chain.append(item)
        return chain or None

    def run(
        self,
        goal: AgentGoal,
        budget: AgentBudget | None = None,
    ) -> AgentLoopResult:
        t_start = time.monotonic()
        active_budget = budget or AgentBudget()
        scene_number = goal.scene_number if goal.scene_number is not None else 1
        scene_label = f"scene_{scene_number:02d}"
        archetype: VisualArchetype = goal.visual_archetype or "process_flow"

        has_curriculum_facts = bool(goal.curriculum_facts.strip())
        if has_curriculum_facts:
            self.registry.unregister("search_curriculum")
        register_memory_tools(
            self.registry,
            semantic_memory=self.semantic_memory,
            episodic_memory=self.episodic_memory,
            include_search=not has_curriculum_facts,
        )

        initial_facts = [goal.curriculum_facts.strip()] if has_curriculum_facts else []
        state = AgentRunState(
            run_id=goal.run_id,
            phase="INIT",
            goal=goal,
            budget=active_budget,
            curriculum_facts=initial_facts,
            open_work=_initial_open_work(
                self.enable_tts,
                self.enable_vqa,
                has_curriculum_facts=has_curriculum_facts,
            ),
        )

        bootstrap_cap = min(2_000, max(256, active_budget.working_context_tokens // 2))
        ledger = ContextLedger(
            system_prompt=self.system_prompt,
            tools=self.registry.openai_tools(),
            working_context_tokens=active_budget.working_context_tokens,
            high_water_ratio=self.high_water_ratio,
            low_water_ratio=self.low_water_ratio,
            keep_recent_turns=self.keep_recent_turns,
            bootstrap_max_tokens=bootstrap_cap,
        )
        ledger.set_bootstrap(
            _build_bootstrap_message(
                goal,
                scene_label=scene_label,
                enable_tts=self.enable_tts,
                enable_vqa=self.enable_vqa,
                bootstrap_max_tokens=bootstrap_cap,
            )
        )

        initial_slot0_sha256 = ledger.slot0_sha256
        slot0_sha256_drift_count = 0
        escalated_steps = 0
        loop_state = AgentLoopState()
        phase_history: list[dict[str, Any]] = []
        step_records: list[dict[str, Any]] = []
        compaction_events: list[dict[str, Any]] = []

        best_render: _RenderCandidate | None = None
        latest_render: _RenderCandidate | None = None
        renders_by_path: dict[str, _RenderCandidate] = {}
        vqa_by_path: dict[str, tuple[bool | None, str | None]] = {}
        mux_source_by_path: dict[str, str] = {}
        final_video_artifact: ArtifactRef | None = None
        final_audio_artifact: ArtifactRef | None = None
        final_contact_sheet_artifact: ArtifactRef | None = None
        final_duration_seconds: float | None = None
        latest_muxed_artifact: ArtifactRef | None = None
        latest_vqa_passed: bool | None = None
        latest_vqa_issues: list[str] = []
        latest_vqa_skipped_reason: str | None = None
        seen_reflexions: set[tuple[str, str]] = set()
        seen_artifact_ids: set[str] = set()
        seen_facts: set[str] = set(initial_facts)
        expected_beat_durations = [
            float(b.audio_duration_seconds)
            for b in goal.beats
            if b.audio_duration_seconds is not None and b.audio_duration_seconds > 0
        ]
        expected_audio_s: float | None = (
            round(sum(expected_beat_durations), 3) if expected_beat_durations else None
        )

        def _is_timing_ok(render: _RenderCandidate | None) -> bool:
            if expected_audio_s is None or render is None or render.duration_seconds is None:
                return True
            return render.duration_seconds >= expected_audio_s * 0.72

        def _normalize_video_path(raw: str | None) -> str | None:
            if not isinstance(raw, str):
                return None
            cleaned = raw.strip()
            if not cleaned:
                return None
            try:
                resolved = self.registry.sandbox.resolve_path(cleaned)
                return resolved.relative_to(self.registry.sandbox.root).as_posix()
            except (ValueError, OSError):
                return cleaned

        def _extract_tc_video_path(tc: ToolCallRequest) -> str | None:
            try:
                parsed = json.loads(tc.arguments_json)
            except (json.JSONDecodeError, TypeError):
                return None
            if isinstance(parsed, dict) and isinstance(parsed.get("video_path"), str):
                return parsed["video_path"]
            return None

        def _extract_skipped_reason(
            vqa_payload: dict[str, Any],
            passed: bool | None,
        ) -> str | None:
            if passed is not None:
                return None
            raw = vqa_payload.get("skipped_reason")
            cleaned = raw.strip() if isinstance(raw, str) else ""
            return cleaned or None

        def _record_vqa_result(
            target_video_path: str | None,
            passed: bool | None,
            issues: list[str],
            skipped_reason: str | None,
        ) -> None:
            nonlocal latest_vqa_passed, latest_vqa_issues, latest_vqa_skipped_reason
            norm_path = _normalize_video_path(target_video_path)
            if norm_path is None and latest_render is not None:
                norm_path = _normalize_video_path(latest_render.video_path)
            if norm_path is not None:
                norm_path = mux_source_by_path.get(norm_path, norm_path)
            existing = vqa_by_path.get(norm_path) if norm_path is not None else None
            if passed is None and existing is not None and existing[0] is False:
                latest_vqa_passed = False
                latest_vqa_skipped_reason = None
                return
            latest_vqa_passed = passed
            latest_vqa_issues = issues
            latest_vqa_skipped_reason = skipped_reason
            if norm_path is not None:
                vqa_by_path[norm_path] = (passed, skipped_reason)

        def _is_vqa_outage_bypass(target_video_path: str | None = None) -> bool:
            norm_target = _normalize_video_path(target_video_path)
            if norm_target is not None:
                canonical = mux_source_by_path.get(norm_target, norm_target)
                target_render = renders_by_path.get(canonical)
            else:
                target_render = latest_render
                canonical = (
                    _normalize_video_path(target_render.video_path)
                    if target_render is not None
                    else None
                )
            if target_render is None or target_render.prism_total != 0 or not canonical:
                return False
            vqa_record = vqa_by_path.get(canonical)
            if vqa_record is None:
                return False
            vqa_passed, skipped_reason = vqa_record
            return vqa_passed is None and bool(skipped_reason)

        def _transition(cur_state: AgentRunState, event: LoopEvent) -> AgentRunState:
            prev = cur_state.phase
            updated = advance_phase(cur_state, event)
            phase_history.append(
                {
                    "from_phase": prev,
                    "to_phase": updated.phase,
                    "event": event.kind,
                    "detail": event.detail,
                    "step_index": event.step_index,
                }
            )
            return updated

        def _check_budget(cur_state: AgentRunState) -> str | None:
            elapsed = time.monotonic() - t_start
            total_tokens = cur_state.total_prompt_tokens + cur_state.total_completion_tokens
            if cur_state.step_count >= active_budget.max_steps:
                return f"max_steps ({active_budget.max_steps}) reached"
            if total_tokens >= active_budget.max_tokens:
                return f"max_tokens ({active_budget.max_tokens}) exceeded ({total_tokens})"
            if elapsed >= active_budget.max_wall_seconds:
                return f"max_wall_seconds ({active_budget.max_wall_seconds:.1f}s) exceeded"
            return None

        def _remove_open_work(prefix: str) -> None:
            state.open_work[:] = [
                item for item in state.open_work if not item.startswith(prefix)
            ]

        while True:
            budget_reason = _check_budget(state)
            if budget_reason is not None:
                state = _transition(
                    state,
                    LoopEvent(
                        kind="budget_exceeded",
                        detail=budget_reason,
                        step_index=state.step_count,
                    ),
                )
                break

            elapsed = time.monotonic() - t_start
            total_tokens = state.total_prompt_tokens + state.total_completion_tokens
            util_candidates = [
                (state.step_count / active_budget.max_steps, "step budget"),
                (total_tokens / active_budget.max_tokens, "token budget"),
                (elapsed / active_budget.max_wall_seconds, "wall-time budget"),
            ]
            max_util, max_label = max(util_candidates, key=lambda pair: pair[0])
            ledger.maybe_append_budget_warning(max_util, max_label)

            act_event_kind: LoopEventKind = (
                "start" if state.phase in ("INIT", "ACTING") else "observe_complete"
            )
            state = _transition(
                state,
                LoopEvent(
                    kind=act_event_kind,
                    detail=f"step {state.step_count + 1}",
                    step_index=state.step_count,
                ),
            )

            use_frontier = self._should_use_frontier(goal, loop_state, state.step_count)
            try:
                turn = self.llm_client.chat_with_tools(
                    ledger.build_messages(),
                    ledger.tools,
                    role_label=self.role_label,
                    model_candidates=self._effective_model_candidates(escalated=use_frontier),
                    slot0_sha256=ledger.slot0_sha256,
                )
            except Exception as exc:  # noqa: BLE001
                state = _transition(
                    state,
                    LoopEvent(
                        kind="fail",
                        detail=f"LLM call failed ({type(exc).__name__}): {exc}",
                        step_index=state.step_count,
                    ),
                )
                break

            actual_model = self.llm_client.last_model_used or turn.model_used
            if self._is_frontier_model(actual_model):
                loop_state.frontier_calls_used += 1
                escalated_steps += 1
            elif use_frontier:
                loop_state.frontier_fallback_attempts += 1

            usage = turn.usage
            if ledger.slot0_sha256 != initial_slot0_sha256 or (
                usage.slot0_sha256 and usage.slot0_sha256 != initial_slot0_sha256
            ):
                slot0_sha256_drift_count += 1

            state = state.model_copy(
                update={
                    "step_count": state.step_count + 1,
                    "total_prompt_tokens": state.total_prompt_tokens + usage.prompt_tokens,
                    "total_cached_tokens": state.total_cached_tokens + usage.cached_tokens,
                    "total_completion_tokens": (
                        state.total_completion_tokens + usage.completion_tokens
                    ),
                    "usage_log": [*state.usage_log, usage],
                    "elapsed_seconds": time.monotonic() - t_start,
                }
            )
            ledger.append_assistant_message(turn.content, turn.tool_calls)

            step_record: dict[str, Any] = {
                "step_index": state.step_count,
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
                tts_ready = (not self.enable_tts) or (latest_muxed_artifact is not None)
                vqa_ready = (
                    (not self.enable_vqa)
                    or (latest_vqa_passed is True)
                    or _is_vqa_outage_bypass()
                )
                timing_ready = _is_timing_ok(best_render)
                if (
                    best_render is not None
                    and best_render.prism_total == 0
                    and tts_ready
                    and vqa_ready
                    and timing_ready
                ):
                    state = state.model_copy(update={"open_work": []})
                    summary_text = (
                        turn.content.strip()[:500]
                        or f"Completed {scene_label} with verified 0-PRISM render."
                    )
                    state = _transition(
                        state,
                        LoopEvent(
                            kind="complete",
                            detail=summary_text,
                            step_index=state.step_count,
                        ),
                    )
                    break

                if state.step_count < active_budget.max_steps:
                    if best_render is not None and best_render.prism_total == 0 and not timing_ready:
                        nudge = (
                            f"Your render duration ({best_render.duration_seconds:.2f}s) is much shorter "
                            f"than the spoken beat audio ({expected_audio_s:.2f}s). Use BeatClock(self, BEAT_DURATIONS) "
                            "(or pass `beat_durations` to `compile_axes_plot`) and re-render before calling `finish_scene`."
                        )
                    elif best_render is not None and best_render.prism_total == 0:
                        nudge = (
                            f"You have a clean 0-PRISM render at '{best_render.video_path}'. "
                            "Call `finish_scene` with this `video_path` (after any required "
                            "TTS/VQA steps) to complete the scene."
                        )
                    else:
                        nudge = (
                            "No tool call was emitted. Call the next required tool "
                            "(`compile_axes_plot`/`get_layout_skeleton`, "
                            "`render_scene_guarded`, or `finish_scene`) "
                            "to progress."
                        )
                    ledger.append_user_message(nudge)
                    continue

                state = _transition(
                    state,
                    LoopEvent(
                        kind="budget_exceeded",
                        detail=f"max_steps ({active_budget.max_steps}) reached without tool calls",
                        step_index=state.step_count,
                    ),
                )
                break

            state = _transition(
                state,
                LoopEvent(
                    kind="act_complete",
                    detail=", ".join(tc.name for tc in turn.tool_calls),
                    step_index=state.step_count,
                ),
            )

            step_observations: list[ToolObservation] = []
            finish_succeeded = False
            finish_summary = ""
            finish_video_path: str | None = None

            for tc in turn.tool_calls:
                obs = self.registry.dispatch(tc)
                step_observations.append(obs)
                state = state.model_copy(
                    update={"tool_calls_total": state.tool_calls_total + 1}
                )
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
                        if art.kind != "traceback" and art.artifact_id not in seen_artifact_ids:
                            seen_artifact_ids.add(art.artifact_id)
                            state.verified_artifacts.append(art)

                if tc.name == "search_curriculum" and obs.ok:
                    full_payload = _recover_overflow_payload(obs, self.registry.sandbox)
                    tier = str(full_payload.get("matched_tier") or "unknown")
                    state = state.model_copy(
                        update={
                            "rag_queries_count": state.rag_queries_count + 1,
                            "rag_filter_tiers": [*state.rag_filter_tiers, tier],
                        }
                    )
                    facts = str(full_payload.get("curriculum_facts") or "").strip()
                    if facts and facts not in seen_facts:
                        seen_facts.add(facts)
                        state.curriculum_facts.append(facts)
                    _remove_open_work("Ground STEM facts")

                elif tc.name == "recall_episodes" and obs.ok:
                    state = state.model_copy(
                        update={"episode_recalls": state.episode_recalls + 1}
                    )
                    _remove_open_work("Check recall_episodes")

                elif tc.name == "get_layout_skeleton" and obs.ok:
                    loop_state.skeleton_fetched = True

                elif tc.name == "validate_scene_code":
                    loop_state.has_attempted_code = True
                    if obs.ok:
                        _remove_open_work("Build and validate")

                elif tc.name == "render_scene_guarded":
                    loop_state.has_attempted_code = True
                    if obs.ok:
                        raw_counts = obs.payload.get("prism_counts")
                        counts, total = _extract_prism_total(
                            raw_counts if isinstance(raw_counts, dict) else {}
                        )
                        video_art = next(
                            (a for a in obs.artifacts if a.kind == "video_mp4"),
                            None,
                        )
                        video_path = str(
                            obs.payload.get("video_path")
                            or (video_art.path if video_art is not None else "")
                        )
                        if video_art is None and video_path:
                            try:
                                resolved = self.registry.sandbox.resolve_path(video_path)
                                if resolved.exists() and resolved.is_file():
                                    video_art = self.registry.sandbox.register_existing_artifact(
                                        "video_mp4",
                                        resolved,
                                        summary=f"Rendered MP4 for {scene_label}",
                                    )
                                    if video_art.artifact_id not in seen_artifact_ids:
                                        seen_artifact_ids.add(video_art.artifact_id)
                                        state.verified_artifacts.append(video_art)
                            except Exception:  # noqa: BLE001
                                video_art = None

                        dur_raw = obs.payload.get("duration_seconds")
                        dur = float(dur_raw) if isinstance(dur_raw, (int, float)) else None
                        holds_raw = obs.payload.get("hold_intervals")
                        holds = holds_raw if isinstance(holds_raw, list) else []
                        timings_raw = obs.payload.get("beat_timings")
                        beat_timings = (
                            [dict(item) for item in timings_raw if isinstance(item, dict)]
                            if isinstance(timings_raw, list)
                            else []
                        )

                        candidate = _RenderCandidate(
                            video_artifact=video_art,
                            video_path=video_path,
                            prism_counts=counts,
                            prism_total=total,
                            duration_seconds=dur,
                            hold_intervals=holds,
                            beat_timings=beat_timings,
                        )
                        latest_render = candidate
                        norm_render_path = _normalize_video_path(candidate.video_path)
                        if norm_render_path is not None:
                            renders_by_path[norm_render_path] = candidate
                            vqa_by_path.pop(norm_render_path, None)
                        if best_render is None or candidate.prism_total <= best_render.prism_total:
                            best_render = candidate
                        if total == 0 and _is_timing_ok(candidate):
                            _remove_open_work("Render scene via render_scene_guarded")

                        inline_vqa = obs.payload.get("vqa")
                        if isinstance(inline_vqa, dict):
                            passed_val = inline_vqa.get("passed")
                            parsed_passed = (
                                bool(passed_val) if isinstance(passed_val, bool) else None
                            )
                            issues_raw = inline_vqa.get("issues")
                            parsed_issues = (
                                [str(item) for item in issues_raw]
                                if isinstance(issues_raw, list)
                                else []
                            )
                            parsed_skipped = _extract_skipped_reason(
                                inline_vqa, parsed_passed
                            )
                            _record_vqa_result(
                                candidate.video_path,
                                parsed_passed,
                                parsed_issues,
                                parsed_skipped,
                            )
                            sheet_art = next(
                                (a for a in obs.artifacts if a.kind == "contact_sheet_png"),
                                None,
                            )
                            if sheet_art is not None:
                                final_contact_sheet_artifact = sheet_art
                            if latest_vqa_passed is True or _is_vqa_outage_bypass(candidate.video_path):
                                _remove_open_work("Verify steady keyframes")
                        else:
                            latest_vqa_passed = None
                            latest_vqa_issues = []
                            latest_vqa_skipped_reason = None

                elif tc.name == "synthesize_audio" and obs.ok:
                    audio_art = next(
                        (a for a in obs.artifacts if a.kind == "audio_wav"),
                        None,
                    )
                    if audio_art is not None:
                        final_audio_artifact = audio_art

                elif tc.name == "mux_scene_audio" and obs.ok:
                    mux_art = next(
                        (a for a in obs.artifacts if a.kind == "video_mp4"),
                        None,
                    )
                    if mux_art is not None:
                        latest_muxed_artifact = mux_art
                        norm_mux_path = _normalize_video_path(mux_art.path)
                        src_path = _normalize_video_path(
                            _extract_tc_video_path(tc)
                            or (latest_render.video_path if latest_render is not None else None)
                        )
                        if norm_mux_path is not None and src_path is not None:
                            mux_source_by_path[norm_mux_path] = src_path
                    _remove_open_work("Synthesize narration audio")

                elif tc.name == "extract_contact_sheet" and obs.ok:
                    sheet_art = next(
                        (a for a in obs.artifacts if a.kind == "contact_sheet_png"),
                        None,
                    )
                    if sheet_art is not None:
                        final_contact_sheet_artifact = sheet_art

                elif tc.name == "inspect_keyframes_vqa" and obs.ok:
                    passed_val = obs.payload.get("passed")
                    parsed_passed = (
                        bool(passed_val) if isinstance(passed_val, bool) else None
                    )
                    issues_raw = obs.payload.get("issues")
                    parsed_issues = (
                        [str(item) for item in issues_raw]
                        if isinstance(issues_raw, list)
                        else []
                    )
                    parsed_skipped = _extract_skipped_reason(
                        obs.payload, parsed_passed
                    )
                    vqa_target = (
                        obs.payload.get("video_path")
                        if isinstance(obs.payload.get("video_path"), str)
                        else None
                    ) or _extract_tc_video_path(tc) or (
                        latest_render.video_path if latest_render is not None else None
                    )
                    _record_vqa_result(
                        vqa_target,
                        parsed_passed,
                        parsed_issues,
                        parsed_skipped,
                    )
                    sheet_art = next(
                        (a for a in obs.artifacts if a.kind == "contact_sheet_png"),
                        None,
                    )
                    if sheet_art is not None:
                        final_contact_sheet_artifact = sheet_art
                    if latest_vqa_passed is True or _is_vqa_outage_bypass(vqa_target):
                        _remove_open_work("Verify steady keyframes")

                elif tc.name == "finish_scene" and obs.ok:
                    finish_succeeded = True
                    finish_summary = str(obs.payload.get("summary") or obs.summary)
                    finish_video_path = str(obs.payload.get("video_path") or "") or None
                    vid_art = next(
                        (a for a in obs.artifacts if a.kind == "video_mp4"),
                        None,
                    )
                    aud_art = next(
                        (a for a in obs.artifacts if a.kind == "audio_wav"),
                        None,
                    )
                    sht_art = next(
                        (a for a in obs.artifacts if a.kind == "contact_sheet_png"),
                        None,
                    )
                    if vid_art is not None:
                        final_video_artifact = vid_art
                    if aud_art is not None:
                        final_audio_artifact = aud_art
                    if sht_art is not None:
                        final_contact_sheet_artifact = sht_art
                    dur_val = obs.payload.get("duration_seconds")
                    if isinstance(dur_val, (int, float)):
                        final_duration_seconds = float(dur_val)

                ledger.append_tool_observation(obs)

            premature_timing_finish = (
                finish_succeeded
                and best_render is not None
                and not _is_timing_ok(best_render)
                and state.step_count < active_budget.max_steps
            )
            premature_vqa_finish = (
                finish_succeeded
                and self.enable_vqa
                and not (latest_vqa_passed is True or _is_vqa_outage_bypass(finish_video_path))
                and state.step_count < active_budget.max_steps
            )
            if premature_timing_finish or premature_vqa_finish:
                finish_succeeded = False
                final_video_artifact = None
                final_duration_seconds = None

            if finish_succeeded:
                state = state.model_copy(update={"open_work": []})
                state = _transition(
                    state,
                    LoopEvent(
                        kind="complete",
                        detail=finish_summary,
                        step_index=state.step_count,
                    ),
                )
                break

            step_notes: list[ReflexionNote] = []
            for obs in step_observations:
                recovered = (
                    obs.model_copy(
                        update={"payload": _recover_overflow_payload(obs, self.registry.sandbox)}
                    )
                    if obs.truncated
                    else obs
                )
                note = _build_reflexion_note(
                    recovered,
                    state.step_count,
                    expected_audio_s=expected_audio_s,
                )
                if note is not None:
                    step_notes.append(note)

            if (
                premature_timing_finish
                and not any(n.failure_kind == "timing_sync" for n in step_notes)
                and best_render is not None
                and best_render.duration_seconds is not None
                and expected_audio_s is not None
            ):
                step_notes.append(
                    ReflexionNote(
                        failure_kind="timing_sync",
                        root_cause=_sanitize_episode_text(
                            f"Cannot finish scene with duration {best_render.duration_seconds:.2f}s "
                            f"when spoken beat audio totals {expected_audio_s:.2f}s."
                        ),
                        do_not_repeat=_sanitize_episode_text(
                            f"Do not finish a scene under {expected_audio_s * 0.72:.2f}s when spoken beats total {expected_audio_s:.2f}s."
                        ),
                        next_action=(
                            "Use BeatClock(self, BEAT_DURATIONS) with one `with clock.beat(i, captions, caption_i):` "
                            "block per beat (or pass `beat_durations` to `compile_axes_plot`), re-render, then call `finish_scene`."
                        ),
                        step_index=state.step_count,
                    )
                )

            if (
                premature_vqa_finish
                and not any(n.failure_kind == "vqa_visual" for n in step_notes)
            ):
                if latest_vqa_passed is False:
                    first_issue = (
                        latest_vqa_issues[0]
                        if latest_vqa_issues
                        else "Visual QA reported layout defects"
                    )
                    vqa_root = f"Cannot finish scene while Visual QA failed: {first_issue}"
                    vqa_dnr = f"Do not call finish_scene while Visual QA fails: {first_issue}"
                    vqa_next = (
                        "Fix the reported visual defect and re-render with render_scene_guarded "
                        "until Visual QA passes (`vqa.passed == True`), then call `finish_scene`."
                    )
                else:
                    vqa_root = "Cannot finish scene before Visual QA passes on the rendered video."
                    vqa_dnr = "Do not call finish_scene before Visual QA passes (`vqa.passed == True`)."
                    vqa_next = (
                        "Re-render cleanly with 0 PRISM violations (or run `inspect_keyframes_vqa`) "
                        "so Visual QA passes before calling `finish_scene`."
                    )
                step_notes.append(
                    ReflexionNote(
                        failure_kind="vqa_visual",
                        root_cause=_sanitize_episode_text(vqa_root),
                        do_not_repeat=_sanitize_episode_text(vqa_dnr),
                        next_action=vqa_next,
                        step_index=state.step_count,
                    )
                )

            loop_state.last_step_reflexion_kind = (
                step_notes[-1].failure_kind if step_notes else None
            )

            if step_notes:
                state = _transition(
                    state,
                    LoopEvent(
                        kind="reflect",
                        detail=", ".join(n.failure_kind for n in step_notes),
                        step_index=state.step_count,
                    ),
                )
                reflexion_lines: list[str] = []
                for note in step_notes:
                    dedupe_key = (note.failure_kind, note.do_not_repeat.strip().lower())
                    if dedupe_key not in seen_reflexions:
                        seen_reflexions.add(dedupe_key)
                        state.active_reflexions.append(note)
                    reflexion_lines.append(
                        f"- [{note.failure_kind}] DO NOT REPEAT: {note.do_not_repeat} | "
                        f"NEXT ACTION: {note.next_action}"
                    )
                ledger.append_user_message(
                    "[REFLEXION]\n" + "\n".join(reflexion_lines)
                )

            if (
                ledger.needs_compaction()
                and state.compaction_count < active_budget.max_compactions
            ):
                state = _transition(
                    state,
                    LoopEvent(
                        kind="compact",
                        detail=f"tokens={ledger.estimated_tokens()}/{active_budget.working_context_tokens}",
                        step_index=state.step_count,
                    ),
                )
                checkpoint = _build_checkpoint(
                    state,
                    epoch=ledger.epoch + 1,
                    enable_tts=self.enable_tts,
                    enable_vqa=self.enable_vqa,
                    scene_label=scene_label,
                )
                comp_result = ledger.compact(checkpoint)
                if comp_result.tier_used != "none":
                    state = state.model_copy(
                        update={"compaction_count": state.compaction_count + 1}
                    )
                    compaction_events.append(comp_result.model_dump(mode="json"))

        elapsed_total = time.monotonic() - t_start
        state = state.model_copy(update={"elapsed_seconds": elapsed_total})

        resolved_video = (
            final_video_artifact
            or latest_muxed_artifact
            or (best_render.video_artifact if best_render is not None else None)
        )
        resolved_duration = (
            final_duration_seconds
            if final_duration_seconds is not None
            else (best_render.duration_seconds if best_render is not None else None)
        )
        resolved_prism = (
            dict(best_render.prism_counts) if best_render is not None else {}
        )

        status: Literal["completed", "failed", "budget_exceeded"]
        if state.phase == "COMPLETED":
            status = "completed"
        elif state.phase == "BUDGET_EXCEEDED":
            status = "budget_exceeded"
        else:
            status = "failed"

        best_timings = list(best_render.beat_timings) if best_render is not None else []
        max_overrun = (
            round(max((float(t.get("overrun_s", 0.0)) for t in best_timings), default=0.0), 3)
            if best_timings
            else 0.0
        )
        beat_sync_metrics: dict[str, Any] = {}
        if goal.beats or best_timings:
            beat_sync_metrics = {
                "beat_count": len(goal.beats) if goal.beats else len(best_timings),
                "expected_audio_s": expected_audio_s,
                "rendered_duration_s": resolved_duration,
                "beat_timings_count": len(best_timings),
                "max_beat_overrun_s": max_overrun,
                "beat_timings": best_timings,
            }

        scene_summary = SceneArtifactSummary(
            scene_number=scene_number,
            scene_title=goal.scene_title or goal.topic,
            visual_archetype=archetype,
            status=status,
            video_artifact=resolved_video,
            audio_artifact=final_audio_artifact,
            contact_sheet_artifact=final_contact_sheet_artifact,
            duration_seconds=resolved_duration,
            prism_counts=resolved_prism,
            vqa_passed=latest_vqa_passed,
            vqa_issues=list(latest_vqa_issues),
            reflexions=list(state.active_reflexions),
            steps_used=state.step_count,
            compactions_used=state.compaction_count,
            error=state.error,
            beat_sync_metrics=beat_sync_metrics,
        )

        episode_id: str | None = None
        if self.persist_episode and self.episodic_memory is not None:
            candidate_episode_id = f"{goal.run_id}_s{scene_number:02d}_{uuid.uuid4().hex[:8]}"
            episode = EpisodeRecord(
                episode_id=candidate_episode_id,
                run_id=goal.run_id,
                topic=_sanitize_episode_text(goal.topic, max_chars=480),
                subject=goal.subject,
                grade=goal.grade,
                archetype=archetype,
                outcome=status,
                prism_counts={k: max(0, int(v)) for k, v in resolved_prism.items()},
                vqa_issues=[
                    _sanitize_episode_text(issue, max_chars=480)
                    for issue in latest_vqa_issues
                ],
                reflexion_notes=list(state.active_reflexions),
            )
            episode_id = self.episodic_memory.record_episode(episode)

        subsequent_usage = state.usage_log[1:]
        subsequent_prompt = sum(u.prompt_tokens for u in subsequent_usage)
        subsequent_cached = sum(u.cached_tokens for u in subsequent_usage)
        kv_cache_hit_ratio = (
            round(subsequent_cached / subsequent_prompt, 4)
            if subsequent_prompt > 0
            else 0.0
        )

        models_used = list(dict.fromkeys(s["model"] for s in step_records if s.get("model")))
        trace: dict[str, Any] = {
            "run_id": state.run_id,
            "phase_history": phase_history,
            "steps": step_records,
            "models_used": models_used,
            "escalated_steps": escalated_steps,
            "frontier_calls_used": loop_state.frontier_calls_used,
            "frontier_fallback_attempts": loop_state.frontier_fallback_attempts,
            "kv_cache_hit_ratio": kv_cache_hit_ratio,
            "subsequent_prompt_tokens": subsequent_prompt,
            "subsequent_cached_tokens": subsequent_cached,
            "slot0_sha256": ledger.slot0_sha256,
            "slot0_sha256_drift_count": slot0_sha256_drift_count,
            "compaction_events": compaction_events,
            "rag_queries_count": state.rag_queries_count,
            "rag_filter_tiers": list(state.rag_filter_tiers),
            "episode_recalls": state.episode_recalls,
            "reflexions": [r.model_dump(mode="json") for r in state.active_reflexions],
            "tool_calls_total": state.tool_calls_total,
            "wall_seconds": round(elapsed_total, 3),
            "episode_id": episode_id,
            "vqa_skipped_reason": latest_vqa_skipped_reason,
            "beat_sync_metrics": beat_sync_metrics,
        }

        trace_artifact = self.registry.sandbox.write_artifact(
            "json_trace",
            f"{scene_label}_trace.json",
            json.dumps(trace, indent=2, ensure_ascii=False, default=str),
            summary=f"AgentLoop trace for {scene_label} ({state.phase})",
        )

        return AgentLoopResult(
            state=state,
            scene_summary=scene_summary,
            trace_artifact=trace_artifact,
            trace=trace,
        )


__all__ = [
    "AgentLoop",
    "AgentLoopResult",
    "AgentLoopState",
    "FRONTIER_ESCALATION_KINDS",
    "FinishSceneArgs",
    "LoopEvent",
    "LoopEventKind",
    "SCENE_WORKER_SYSTEM_PROMPT",
    "SCHEMA_ERROR_KINDS",
    "advance_phase",
    "register_memory_tools",
]
