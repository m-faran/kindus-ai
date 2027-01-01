"""Unit tests for the bounded ReAct and Reflexion AgentLoop state machine."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from openai.types.chat import ChatCompletionMessageToolCall
from openai.types.chat.chat_completion_message_tool_call import Function
from openai.types.completion_usage import CompletionUsage, PromptTokensDetails

from agent import LLMConfig
from db import CurriculumChunk
from kindus_agent.context_engine import ContextLedger, estimate_tokens
from kindus_agent.llm_client import AgentLLMClient
from kindus_agent.loop import (
    AgentLoop,
    FRONTIER_ESCALATION_KINDS,
    LoopEvent,
    SCENE_WORKER_SYSTEM_PROMPT,
    SCHEMA_ERROR_KINDS,
    _build_bootstrap_message,
    advance_phase,
)
from kindus_agent.tools.manim_tools import (
    CompileAxesPlotArgs,
    GetLayoutSkeletonArgs,
    RenderSceneGuardedArgs,
    ValidateSceneCodeArgs,
    _handle_compile_axes_plot,
    _handle_get_layout_skeleton,
    _handle_validate_scene_code,
)
from kindus_agent.tools.media_tools import InspectKeyframesVqaArgs
from kindus_agent.memory.episodic import (
    EpisodeRecord,
    RecallEpisodesResult,
    RecalledEpisode,
)
from kindus_agent.memory.semantic import SemanticMemory
from kindus_agent.tools.registry import RunSandbox, ToolRegistry
from kindus_agent.types import (
    AgentBudget,
    AgentGoal,
    AgentRunState,
    COMPACTION_PINNED_FIELDS,
    SceneBeat,
    SharedContinuity,
    StyleGuide,
    ToolObservation,
)

pytestmark = pytest.mark.unit


def _make_llm_config() -> LLMConfig:
    return LLMConfig(
        provider="gemini",
        base_url="https://example.invalid/v1",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        planner_model="gemini-helium",
        planner_fallback_model="gemini-4-hydrogen",
        planner_tertiary_model="gemini-3.8-flash",
        repair_escalation_model="gemini-helium",
        repair_escalation_fallback_model="gemini-4-hydrogen",
    )


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=json.dumps(args, sort_keys=True)),
    )


def _fake_completion(
    *,
    content: str = "",
    tool_calls: list[ChatCompletionMessageToolCall] | None = None,
    prompt_tokens: int = 800,
    cached_tokens: int = 0,
    completion_tokens: int = 80,
) -> Any:
    usage = CompletionUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens),
    )
    msg = SimpleNamespace(content=content, tool_calls=tool_calls or [], parsed=None)
    choice = SimpleNamespace(
        message=msg,
        finish_reason="tool_calls" if tool_calls else "stop",
    )
    return SimpleNamespace(choices=[choice], usage=usage)


class _ScriptedOpenAIClient:
    def __init__(self, turns: list[Any]) -> None:
        self._turns = list(turns)
        self.recorded_requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> Any:
        self.recorded_requests.append(copy.deepcopy(kwargs))
        assert self._turns, f"Unexpected extra LLM turn #{len(self.recorded_requests)}"
        return self._turns.pop(0)


class _InMemoryEpisodicMemory:
    def __init__(self, recalled: list[RecalledEpisode] | None = None) -> None:
        self.recalled = list(recalled or [])
        self.recorded: list[EpisodeRecord] = []
        self.recall_queries: list[dict[str, Any]] = []

    def recall_episodes(
        self,
        query: str,
        *,
        subject: str | None = None,
        archetype: str | None = None,
        top_k: int = 4,
        max_tokens: int = 1_200,
    ) -> RecallEpisodesResult:
        self.recall_queries.append(
            {
                "query": query,
                "subject": subject,
                "archetype": archetype,
                "top_k": top_k,
                "max_tokens": max_tokens,
            }
        )
        return RecallEpisodesResult(
            episodes=list(self.recalled[:top_k]),
            estimated_tokens=120 if self.recalled else 0,
            truncated_count=0,
        )

    def to_tool_observation(
        self,
        call_id: str,
        result: RecallEpisodesResult,
    ) -> ToolObservation:
        return ToolObservation(
            call_id=call_id,
            tool_name="recall_episodes",
            ok=True,
            summary=f"Recalled {len(result.episodes)} prior episode(s).",
            payload={
                "episodes": [ep.model_dump(mode="json") for ep in result.episodes],
                "estimated_tokens": result.estimated_tokens,
                "truncated_count": result.truncated_count,
            },
        )

    def record_episode(self, episode: EpisodeRecord) -> str:
        validated = EpisodeRecord.model_validate(episode)
        self.recorded.append(validated)
        return validated.episode_id


def _make_fake_semantic_memory(
    *,
    facts_text: str = "Vertex form of a quadratic is y = a(x - h)^2 + k with vertex (h, k).",
    filter_tier: str = "subject_grade",
) -> SemanticMemory:
    def fake_embed(text: str, mode: str = "query") -> list[float]:
        _ = (text, mode)
        return [0.1] * 8

    def fake_search(**kwargs: Any) -> list[CurriculumChunk]:
        _ = kwargs
        return [
            CurriculumChunk(
                id=1,
                source_title="OpenStax Algebra and Trigonometry",
                section_heading="5.1 Quadratic Functions",
                subject="math",
                grade="10",
                content=facts_text,
                cosine_sim=0.91,
                lexical_score=0.8,
                hybrid_score=0.88,
                filter_tier=filter_tier,
            )
        ]

    return SemanticMemory(embed_fn=fake_embed, search_fn=fake_search)


def _register_stub_scene_tools(
    registry: ToolRegistry,
    render_outcomes: list[dict[str, Any]],
) -> None:
    registry.register(
        name="compile_axes_plot",
        description="Compile structured AxesPlotSpec to Manim script.",
        args_model=CompileAxesPlotArgs,
        handler=_handle_compile_axes_plot,
    )
    registry.register(
        name="validate_scene_code",
        description="Validate Manim script AST and APIs.",
        args_model=ValidateSceneCodeArgs,
        handler=_handle_validate_scene_code,
    )

    outcomes = list(render_outcomes)

    def _stub_render(args: RenderSceneGuardedArgs, sandbox: RunSandbox) -> ToolObservation:
        outcome = outcomes.pop(0) if outcomes else {"ok": True, "prism_counts": {"total": 0}}
        if not outcome.get("ok", True):
            return ToolObservation(
                call_id="",
                tool_name="render_scene_guarded",
                ok=False,
                error_code=outcome.get("error_code", "render_failed"),
                summary=outcome.get("summary", "Render failed."),
                payload=outcome.get("payload", {}),
            )

        mp4_ref = sandbox.write_artifact(
            "video_mp4",
            f"{args.scene_label}.mp4",
            b"\x00\x00\x00\x18ftypmp42stubvideo",
            summary=f"Stub MP4 for {args.scene_label}",
        )
        prism_counts = dict(outcome.get("prism_counts", {"overlap": 0, "total": 0}))
        violations = list(outcome.get("violations", []))
        return ToolObservation(
            call_id="",
            tool_name="render_scene_guarded",
            ok=True,
            summary=(
                f"Rendered '{args.scene_label}' cleanly (0 PRISM violations)."
                if prism_counts.get("total", 0) == 0
                else f"Rendered '{args.scene_label}' with PRISM total={prism_counts['total']}."
            ),
            payload={
                "exit_code": 0,
                "scene_label": args.scene_label,
                "video_path": mp4_ref.path,
                "duration_seconds": outcome.get("duration_seconds", 6.0),
                "prism_counts": prism_counts,
                "violations": violations,
                "violation_count": len(violations),
                "hold_intervals": [[1.0, 3.0]],
            },
            artifacts=[mp4_ref],
        )

    registry.register(
        name="render_scene_guarded",
        description="Render Manim scene under layout_guard.",
        args_model=RenderSceneGuardedArgs,
        handler=_stub_render,
    )


def _axes_spec_args() -> dict[str, Any]:
    return {
        "spec": {
            "title": "Quadratic Vertex Form",
            "x_range": [-1, 5, 1],
            "y_range": [-2, 8, 2],
            "x_label": "x",
            "y_label": "y",
            "curves": [{"expr": "(x - 2)**2 - 1", "label": "y", "color": "YELLOW"}],
            "points_on_curve": [
                {"curve_index": 0, "x": 2.0, "label": "Vertex (2, -1)", "color": "ORANGE"}
            ],
            "equation_box": "y = (x - 2)^2 - 1",
            "captions": ["Minimum vertex lies at (2, -1)."],
        },
        "output_name": "scene_01_compiled.py",
    }


def _clean_manim_script() -> str:
    return (
        "from manim import *\n"
        "from manim_layout import CaptionManager, make_title\n\n"
        "class GeneratedScene(Scene):\n"
        "    def construct(self):\n"
        "        title = make_title('Hooke Law')\n"
        "        captions = CaptionManager(self)\n"
        "        self.play(FadeIn(title))\n"
        "        captions.show('Restoring force opposes displacement.')\n"
        "        self.wait(2)\n"
    )


def test_clean_one_shot_completion_records_telemetry_and_episode(tmp_path: Path) -> None:
    sandbox = RunSandbox("pr04_unit_clean", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[{"ok": True, "prism_counts": {"overlap": 0, "total": 0}}],
    )
    semantic = _make_fake_semantic_memory()
    episodic = _InMemoryEpisodicMemory()

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                content="Grounding curriculum and checking prior episodes.",
                tool_calls=[
                    _tool_call(
                        "c1",
                        "search_curriculum",
                        {"query": "quadratic vertex form", "subject": "math", "grade": "10"},
                    ),
                    _tool_call(
                        "c2",
                        "recall_episodes",
                        {"query": "quadratic vertex", "subject": "math", "archetype": "axes_plot"},
                    ),
                ],
                prompt_tokens=1200,
                cached_tokens=0,
                completion_tokens=90,
            ),
            _fake_completion(
                content="Compiling and validating AxesPlotSpec.",
                tool_calls=[_tool_call("c3", "compile_axes_plot", _axes_spec_args())],
                prompt_tokens=1500,
                cached_tokens=1100,
                completion_tokens=110,
            ),
            _fake_completion(
                content="Validating compiled script.",
                tool_calls=[
                    _tool_call(
                        "c4",
                        "validate_scene_code",
                        {"artifact_path": "artifacts/scene_01_compiled.py"},
                    )
                ],
                prompt_tokens=1700,
                cached_tokens=1400,
                completion_tokens=50,
            ),
            _fake_completion(
                content="Rendering scene guarded.",
                tool_calls=[
                    _tool_call(
                        "c5",
                        "render_scene_guarded",
                        {
                            "artifact_path": "artifacts/scene_01_compiled.py",
                            "scene_label": "scene_01",
                        },
                    )
                ],
                prompt_tokens=1900,
                cached_tokens=1600,
                completion_tokens=55,
            ),
            _fake_completion(
                content="Finalizing scene.",
                tool_calls=[
                    _tool_call(
                        "c6",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Verified 0-PRISM quadratic vertex plot.",
                            "duration_seconds": 6.0,
                        },
                    )
                ],
                prompt_tokens=2100,
                cached_tokens=1800,
                completion_tokens=60,
            ),
        ]
    )
    llm = AgentLLMClient(_make_llm_config(), client=scripted)
    loop = AgentLoop(
        llm_client=llm,
        registry=registry,
        semantic_memory=semantic,
        episodic_memory=episodic,  # type: ignore[arg-type]
    )

    goal = AgentGoal(
        run_id="pr04_unit_clean",
        topic="Quadratic vertex form y = (x - 2)^2 - 1",
        subject="math",
        grade="10",
        scene_number=1,
        scene_title="Vertex of a Parabola",
        visual_archetype="axes_plot",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=10))

    assert result.state.phase == "COMPLETED"
    assert result.scene_summary.status == "completed"
    assert result.state.rag_queries_count == 1
    assert result.state.rag_filter_tiers == ["subject_grade"]
    assert result.state.episode_recalls == 1
    assert result.state.tool_calls_total == 6
    assert result.scene_summary.prism_counts["total"] == 0
    assert result.scene_summary.video_artifact is not None
    assert result.trace["slot0_sha256_drift_count"] == 0
    assert result.trace["kv_cache_hit_ratio"] > 0.75
    assert result.trace["escalated_steps"] == 0
    assert result.trace["models_used"] == ["gemini-3.5-flash-lite"]
    assert all(req["model"] == "gemini-3.5-flash-lite" for req in scripted.recorded_requests)
    assert result.trace["episode_id"] is not None
    assert len(episodic.recorded) == 1
    assert episodic.recorded[0].outcome == "completed"
    assert episodic.recorded[0].archetype == "axes_plot"
    assert result.trace_artifact is not None
    trace_file = sandbox.resolve_path(result.trace_artifact.path)
    assert trace_file.exists()
    persisted_trace = json.loads(trace_file.read_text(encoding="utf-8"))
    assert persisted_trace["run_id"] == "pr04_unit_clean"
    assert persisted_trace["rag_queries_count"] == 1


def test_ast_validation_failure_triggers_reflexion_then_recovers(tmp_path: Path) -> None:
    sandbox = RunSandbox("pr04_unit_ast", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[{"ok": True, "prism_counts": {"overlap": 0, "total": 0}}],
    )
    episodic = _InMemoryEpisodicMemory()

    broken_code = (
        "from manim import *\n"
        "class GeneratedScene(Scene):\n"
        "    def construct(self):\n"
        "        eq = MathTex('F = -kx')\n"
        "        self.play(Write(eq))\n"
    )
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call("a1", "validate_scene_code", {"code": broken_code})
                ],
                prompt_tokens=900,
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call("a2", "validate_scene_code", {"code": _clean_manim_script()}),
                    _tool_call(
                        "a3",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    ),
                ],
                prompt_tokens=1200,
                cached_tokens=800,
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "a4",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Recovered from AST failure and rendered cleanly.",
                        },
                    )
                ],
                prompt_tokens=1400,
                cached_tokens=1100,
            ),
        ]
    )
    llm = AgentLLMClient(_make_llm_config(), client=scripted)
    loop = AgentLoop(
        llm_client=llm,
        registry=registry,
        episodic_memory=episodic,  # type: ignore[arg-type]
    )

    goal = AgentGoal(
        run_id="pr04_unit_ast",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=8))

    assert result.state.phase == "COMPLETED"
    visited_phases = [entry["to_phase"] for entry in result.trace["phase_history"]]
    assert "REFLECTING" in visited_phases
    assert len(result.state.active_reflexions) == 1
    assert result.state.active_reflexions[0].failure_kind == "ast_validation"

    second_turn_messages = scripted.recorded_requests[1]["messages"]
    reflexion_msgs = [
        m["content"]
        for m in second_turn_messages
        if m["role"] == "user" and isinstance(m["content"], str) and "[REFLEXION]" in m["content"]
    ]
    assert len(reflexion_msgs) == 1
    assert "ast_validation" in reflexion_msgs[0]
    assert len(episodic.recorded) == 1
    assert len(episodic.recorded[0].reflexion_notes) == 1
    assert [req["model"] for req in scripted.recorded_requests] == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    assert result.trace["escalated_steps"] == 0
    assert result.trace["frontier_calls_used"] == 0
    assert result.trace["models_used"] == ["gemini-3.5-flash-lite"]


def test_prism_failure_triggers_reflexion_deduplicates_then_passes(tmp_path: Path) -> None:
    sandbox = RunSandbox("pr04_unit_prism", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[
            {
                "ok": True,
                "prism_counts": {"overlap": 2, "total": 2},
                "violations": ["Text overlap between 'F=-kx' and 'x=0'"],
            },
            {
                "ok": True,
                "prism_counts": {"overlap": 2, "total": 2},
                "violations": ["Text overlap between 'F=-kx' and 'x=0'"],
            },
            {
                "ok": True,
                "prism_counts": {"overlap": 0, "total": 0},
                "violations": [],
            },
        ],
    )
    episodic = _InMemoryEpisodicMemory()

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "p1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "p2",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "p3",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "p4",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Fixed label spacing and achieved 0 PRISM violations.",
                        },
                    )
                ]
            ),
        ]
    )
    llm = AgentLLMClient(_make_llm_config(), client=scripted)
    loop = AgentLoop(
        llm_client=llm,
        registry=registry,
        episodic_memory=episodic,  # type: ignore[arg-type]
    )

    goal = AgentGoal(
        run_id="pr04_unit_prism",
        topic="Hooke's law spring force",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=8))

    assert result.state.phase == "COMPLETED"
    assert result.scene_summary.prism_counts["total"] == 0
    assert len(result.state.active_reflexions) == 1
    assert result.state.active_reflexions[0].failure_kind == "prism_layout"
    reflect_transitions = [
        entry
        for entry in result.trace["phase_history"]
        if entry["to_phase"] == "REFLECTING"
    ]
    assert len(reflect_transitions) == 2
    assert [req["model"] for req in scripted.recorded_requests] == [
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
    ]
    assert result.trace["escalated_steps"] == 2
    assert result.trace["frontier_calls_used"] == 2
    assert result.trace["models_used"] == ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]


def test_forced_epoch_compaction_preserves_all_six_pinned_fields(tmp_path: Path) -> None:
    sandbox = RunSandbox("pr04_unit_compact", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[
            {
                "ok": True,
                "prism_counts": {"overlap": 1, "total": 1},
                "violations": ["Equation box collided with axis title"],
            },
            {
                "ok": True,
                "prism_counts": {"overlap": 0, "total": 0},
                "violations": [],
            },
        ],
    )
    semantic = _make_fake_semantic_memory(
        facts_text=(
            "OpenStax Physics: Hooke's law states F = -kx for ideal elastic springs "
            "within the linear deformation regime. " + ("detail " * 80)
        )
    )
    episodic = _InMemoryEpisodicMemory()

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                content="Step 1: Search OpenStax curriculum for Hooke's law. " + ("x " * 120),
                tool_calls=[
                    _tool_call(
                        "k1",
                        "search_curriculum",
                        {"query": "Hooke's law restoring force", "subject": "physics"},
                    )
                ],
            ),
            _fake_completion(
                content="Step 2: Compile axes plot. " + ("y " * 120),
                tool_calls=[_tool_call("k2", "compile_axes_plot", _axes_spec_args())],
            ),
            _fake_completion(
                content="Step 3: First render attempt with overlap. " + ("z " * 160),
                tool_calls=[
                    _tool_call(
                        "k3",
                        "render_scene_guarded",
                        {
                            "artifact_path": "artifacts/scene_01_compiled.py",
                            "scene_label": "scene_01",
                        },
                    )
                ],
            ),
            _fake_completion(
                content="Step 4: Re-render cleanly after compaction.",
                tool_calls=[
                    _tool_call(
                        "k4",
                        "render_scene_guarded",
                        {
                            "artifact_path": "artifacts/scene_01_compiled.py",
                            "scene_label": "scene_01",
                        },
                    )
                ],
            ),
            _fake_completion(
                content="Step 5: Finish scene.",
                tool_calls=[
                    _tool_call(
                        "k5",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Completed after epoch compaction.",
                        },
                    )
                ],
            ),
        ]
    )
    llm = AgentLLMClient(_make_llm_config(), client=scripted)
    loop = AgentLoop(
        llm_client=llm,
        registry=registry,
        semantic_memory=semantic,
        episodic_memory=episodic,  # type: ignore[arg-type]
        keep_recent_turns=1,
    )

    goal = AgentGoal(
        run_id="pr04_unit_compact",
        topic="Hooke's law restoring force F = -kx",
        subject="physics",
        grade="12",
        scene_number=1,
        scene_title="Hooke's Law Force Plot",
        visual_archetype="axes_plot",
        style_guide=StyleGuide(primary_color="BLUE", accent_color="ORANGE"),
        shared_continuity=SharedContinuity(
            canonical_equations=["F = -kx"],
            key_values={"k": "10 N/m"},
            axes_range="x in [-2, 2], F in [-20, 20]",
            entity_roles={"spring": "BLUE", "force_arrow": "ORANGE"},
        ),
    )
    result = loop.run(
        goal,
        budget=AgentBudget(
            max_steps=10,
            max_compactions=3,
            working_context_tokens=4_400,
        ),
    )

    assert result.state.phase == "COMPLETED"
    assert result.state.compaction_count >= 1
    visited_phases = [entry["to_phase"] for entry in result.trace["phase_history"]]
    assert "COMPACTING" in visited_phases
    assert result.trace["slot0_sha256_drift_count"] == 0

    tier2_events = [
        ev for ev in result.trace["compaction_events"] if ev["tier_used"] == "tier2"
    ]
    assert tier2_events, f"Expected Tier 2 epoch compaction, got: {result.trace['compaction_events']}"
    assert tier2_events[0]["dropped_pinned_fields"] == []

    post_compaction_checkpoint: dict[str, Any] | None = None
    for req in reversed(scripted.recorded_requests):
        slot1 = req["messages"][1]["content"]
        if isinstance(slot1, str) and slot1.startswith("[COMPACTION_CHECKPOINT epoch="):
            _, json_blob = slot1.split("\n", 1)
            post_compaction_checkpoint = json.loads(json_blob)
            break

    assert post_compaction_checkpoint is not None
    assert post_compaction_checkpoint["goal_and_constraints"]["topic"] == goal.topic
    assert post_compaction_checkpoint["shared_continuity"]["canonical_equations"] == ["F = -kx"]
    assert post_compaction_checkpoint["shared_continuity"]["key_values"] == {"k": "10 N/m"}
    assert len(post_compaction_checkpoint["verified_artifacts"]) >= 1
    assert len(post_compaction_checkpoint["open_work"]) >= 1
    assert any(
        "Equation box collided with axis title" in note["do_not_repeat"]
        for note in post_compaction_checkpoint["active_reflexions"]
    )
    assert any(
        "Hooke's law states F = -kx" in fact
        for fact in post_compaction_checkpoint["curriculum_facts"]
    )


def test_hard_budget_exceeded_halts_at_max_steps_and_records_episode(tmp_path: Path) -> None:
    sandbox = RunSandbox("pr04_unit_budget", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(registry, render_outcomes=[])
    semantic = _make_fake_semantic_memory()
    episodic = _InMemoryEpisodicMemory()

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call("b1", "search_curriculum", {"query": "quadratic vertex"})
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call("b2", "search_curriculum", {"query": "parabola minimum"})
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call("b3", "search_curriculum", {"query": "should never run"})
                ]
            ),
        ]
    )
    llm = AgentLLMClient(_make_llm_config(), client=scripted)
    loop = AgentLoop(
        llm_client=llm,
        registry=registry,
        semantic_memory=semantic,
        episodic_memory=episodic,  # type: ignore[arg-type]
    )

    goal = AgentGoal(
        run_id="pr04_unit_budget",
        topic="Quadratic vertex form",
        subject="math",
        scene_number=1,
        visual_archetype="axes_plot",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=2))

    assert result.state.phase == "BUDGET_EXCEEDED"
    assert result.state.step_count == 2
    assert len(scripted.recorded_requests) == 2
    assert result.scene_summary.status == "budget_exceeded"
    assert result.scene_summary.error is not None
    assert len(episodic.recorded) == 1
    assert episodic.recorded[0].outcome == "budget_exceeded"


def test_finish_scene_rejects_missing_sandbox_file_and_recovers(tmp_path: Path) -> None:
    sandbox = RunSandbox("pr04_unit_finish_guard", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[{"ok": True, "prism_counts": {"overlap": 0, "total": 0}}],
    )
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "f1",
                        "finish_scene",
                        {
                            "video_path": "artifacts/nonexistent.mp4",
                            "summary": "Premature finish call.",
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "f2",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "f3",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Finalized after rendering real MP4.",
                        },
                    )
                ]
            ),
        ]
    )
    llm = AgentLLMClient(_make_llm_config(), client=scripted)
    loop = AgentLoop(llm_client=llm, registry=registry, persist_episode=False)

    goal = AgentGoal(
        run_id="pr04_unit_finish_guard",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=6))

    assert result.state.phase == "COMPLETED"
    assert any(r.failure_kind == "file_not_found" for r in result.state.active_reflexions)
    assert result.trace["episode_id"] is None


def test_advance_phase_enforces_legal_transitions_and_is_pure() -> None:
    goal = AgentGoal(run_id="phase_test", topic="Test topic")
    base = AgentRunState(run_id="phase_test", phase="INIT", goal=goal, budget=AgentBudget())

    acting = advance_phase(base, LoopEvent(kind="start", detail="step 1"))
    assert base.phase == "INIT"
    assert acting.phase == "ACTING"

    observing = advance_phase(acting, LoopEvent(kind="act_complete"))
    assert observing.phase == "OBSERVING"

    reflecting = advance_phase(observing, LoopEvent(kind="reflect"))
    assert reflecting.phase == "REFLECTING"

    compacting = advance_phase(reflecting, LoopEvent(kind="compact"))
    assert compacting.phase == "COMPACTING"

    acting_again = advance_phase(compacting, LoopEvent(kind="observe_complete"))
    assert acting_again.phase == "ACTING"

    completed = advance_phase(acting_again, LoopEvent(kind="complete", detail="done"))
    assert completed.phase == "COMPLETED"
    assert completed.final_summary == "done"

    with pytest.raises(ValueError):
        advance_phase(completed, LoopEvent(kind="start"))

    failed = advance_phase(base, LoopEvent(kind="fail", detail="boom"))
    assert failed.phase == "FAILED"
    with pytest.raises(ValueError):
        advance_phase(failed, LoopEvent(kind="start"))

    exceeded = advance_phase(acting, LoopEvent(kind="budget_exceeded", detail="limit"))
    assert exceeded.phase == "BUDGET_EXCEEDED"
    with pytest.raises(ValueError):
        advance_phase(exceeded, LoopEvent(kind="observe_complete"))

    with pytest.raises(ValueError):
        advance_phase(base, LoopEvent(kind="act_complete"))

    with pytest.raises(ValueError):
        advance_phase(base, LoopEvent(kind="complete"))

    assert "run_id" not in SCENE_WORKER_SYSTEM_PROMPT.lower()


def test_schema_and_compile_errors_stay_on_cheap_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = RunSandbox("ws1_schema_cheap", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[{"ok": True, "prism_counts": {"overlap": 0, "total": 0}}],
    )

    real_compile = __import__("scene_compiler").compile_axes_plot_scene
    compile_attempts = [0]

    def _flaky_compile(*args: Any, **kwargs: Any) -> str:
        compile_attempts[0] += 1
        if compile_attempts[0] == 1:
            raise ValueError("Invalid domain for curve evaluation")
        return real_compile(*args, **kwargs)

    monkeypatch.setattr("scene_compiler.compile_axes_plot_scene", _flaky_compile)

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[_tool_call("s1", "compile_axes_plot", {"spec": {}})]
            ),
            _fake_completion(
                tool_calls=[_tool_call("s2", "compile_axes_plot", _axes_spec_args())]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call("s3", "compile_axes_plot", _axes_spec_args()),
                    _tool_call(
                        "s4",
                        "render_scene_guarded",
                        {
                            "artifact_path": "artifacts/scene_01_compiled.py",
                            "scene_label": "scene_01",
                        },
                    ),
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "s5",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Fixed schema and compiled cleanly.",
                        },
                    )
                ]
            ),
        ]
    )
    llm = AgentLLMClient(_make_llm_config(), client=scripted)
    loop = AgentLoop(llm_client=llm, registry=registry, persist_episode=False)

    goal = AgentGoal(
        run_id="ws1_schema_cheap",
        topic="Quadratic vertex form",
        subject="math",
        scene_number=1,
        visual_archetype="axes_plot",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=8))

    assert result.state.phase == "COMPLETED"
    reflexion_kinds = [r.failure_kind for r in result.state.active_reflexions]
    assert "validation_error" in reflexion_kinds
    assert "compile_axes_plot_error" in reflexion_kinds
    assert [req["model"] for req in scripted.recorded_requests] == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    assert result.trace["frontier_calls_used"] == 0
    assert result.trace["escalated_steps"] == 0
    assert "validation_error" in SCHEMA_ERROR_KINDS
    assert "compile_axes_plot_error" in SCHEMA_ERROR_KINDS
    assert "prism_layout" in FRONTIER_ESCALATION_KINDS


def test_non_axes_synthesis_escalates_after_skeleton_and_strictly_caps_frontier_at_two(
    tmp_path: Path,
) -> None:
    sandbox = RunSandbox("ws1_non_axes_cap", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    registry.register(
        name="get_layout_skeleton",
        description="Get reference layout skeleton.",
        args_model=GetLayoutSkeletonArgs,
        handler=_handle_get_layout_skeleton,
    )
    _register_stub_scene_tools(
        registry,
        render_outcomes=[
            {
                "ok": False,
                "error_code": "render_failed",
                "summary": "NameError: name 'x' is not defined",
                "payload": {"focused_error_lines": ["NameError: name 'x' is not defined"]},
            },
            {
                "ok": True,
                "prism_counts": {"overlap": 1, "total": 1},
                "violations": ["Title overlaps box"],
            },
            {
                "ok": True,
                "prism_counts": {"overlap": 0, "total": 0},
                "violations": [],
            },
        ],
    )

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call("n1", "get_layout_skeleton", {"archetype": "process_flow"})
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "n2",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "n3",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "n4",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "n5",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Completed non-axes scene within frontier cap.",
                        },
                    )
                ]
            ),
        ]
    )
    llm = AgentLLMClient(_make_llm_config(), client=scripted)
    loop = AgentLoop(
        llm_client=llm,
        registry=registry,
        persist_episode=False,
        max_frontier_calls_per_scene=2,
        scene_badge="Scene 1 / 3",
    )
    goal = AgentGoal(
        run_id="ws1_non_axes_cap",
        topic="ATP synthesis flow",
        subject="biology",
        scene_number=1,
        visual_archetype="process_flow",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=8))

    assert result.state.phase == "COMPLETED"
    assert [req["model"] for req in scripted.recorded_requests] == [
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    assert "gemini-helium" not in [req["model"] for req in scripted.recorded_requests]
    assert result.trace["frontier_calls_used"] == 2
    assert result.trace["escalated_steps"] == 2
    assert sandbox.scene_badge == "Scene 1 / 3"
    bootstrap_content = scripted.recorded_requests[0]["messages"][1]["content"]
    assert "scene_badge" not in bootstrap_content


def test_frontier_chain_falls_back_from_rpd_hydrogen_to_flash_never_helium(
    tmp_path: Path,
) -> None:
    import httpx
    from openai import RateLimitError

    sandbox = RunSandbox("ws1_frontier_fb", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[
            {
                "ok": True,
                "prism_counts": {"overlap": 1, "total": 1},
                "violations": ["Overlap"],
            },
            {
                "ok": True,
                "prism_counts": {"overlap": 0, "total": 0},
                "violations": [],
            },
        ],
    )

    turns = [
        _fake_completion(
            tool_calls=[
                _tool_call(
                    "fb1",
                    "render_scene_guarded",
                    {"code": _clean_manim_script(), "scene_label": "scene_01"},
                )
            ]
        ),
        _fake_completion(
            tool_calls=[
                _tool_call(
                    "fb2",
                    "render_scene_guarded",
                    {"code": _clean_manim_script(), "scene_label": "scene_01"},
                )
            ]
        ),
        _fake_completion(
            tool_calls=[
                _tool_call(
                    "fb3",
                    "finish_scene",
                    {
                        "video_path": "artifacts/scene_01.mp4",
                        "summary": "Recovered via gemini-3.8-flash fallback.",
                    },
                )
            ]
        ),
    ]
    attempted_models: list[str] = []

    class _HydrogenRpdClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs: Any) -> Any:
            model = kwargs["model"]
            attempted_models.append(model)
            if model == "gemini-4-hydrogen":
                req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
                resp = httpx.Response(status_code=429, request=req)
                raise RateLimitError(
                    message="GenerateRequestsPerDay exceeded for hydrogen",
                    response=resp,
                    body={"error": {"message": "GenerateRequestsPerDay exceeded"}},
                )
            return turns.pop(0)

    llm = AgentLLMClient(_make_llm_config(), client=_HydrogenRpdClient())
    loop = AgentLoop(llm_client=llm, registry=registry, persist_episode=False)
    goal = AgentGoal(
        run_id="ws1_frontier_fb",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=6))

    assert result.state.phase == "COMPLETED"
    assert attempted_models == [
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]
    assert "gemini-helium" not in attempted_models
    assert result.trace["frontier_calls_used"] == 1
    assert result.trace["models_used"] == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


def test_render_scene_guarded_ast_validation_error_stays_on_cheap_model(tmp_path: Path) -> None:
    sandbox = RunSandbox("fix1_render_ast", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[
            {
                "ok": False,
                "error_code": "ast_validation",
                "summary": "AST validation failed for 'scene_01': MathTex is disallowed",
                "payload": {
                    "valid": False,
                    "errors": ["Disallowed call 'MathTex' at line 4."],
                    "warnings": [],
                },
            },
            {"ok": True, "prism_counts": {"overlap": 0, "total": 0}},
        ],
    )
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "ra1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "ra2",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "ra3",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Fixed inline AST validation error and rendered cleanly.",
                        },
                    )
                ]
            ),
        ]
    )
    llm = AgentLLMClient(_make_llm_config(), client=scripted)
    loop = AgentLoop(llm_client=llm, registry=registry, persist_episode=False)
    goal = AgentGoal(
        run_id="fix1_render_ast",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=6))

    assert result.state.phase == "COMPLETED"
    assert [r.failure_kind for r in result.state.active_reflexions] == ["ast_validation"]
    assert [req["model"] for req in scripted.recorded_requests] == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    assert result.trace["frontier_calls_used"] == 0
    assert result.trace["escalated_steps"] == 0


def test_render_scene_guarded_schema_validation_error_stays_on_cheap_model(
    tmp_path: Path,
) -> None:
    sandbox = RunSandbox("fix_render_val", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[{"ok": True, "prism_counts": {"overlap": 0, "total": 0}}],
    )
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "rv1",
                        "render_scene_guarded",
                        {
                            "code": _clean_manim_script(),
                            "scene_label": "scene_01",
                            "scene_badge": "Scene 1 / 3",
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "rv2",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "rv3",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Fixed unexpected scene_badge kwarg and rendered cleanly.",
                        },
                    )
                ]
            ),
        ]
    )
    llm = AgentLLMClient(_make_llm_config(), client=scripted)
    loop = AgentLoop(llm_client=llm, registry=registry, persist_episode=False)
    goal = AgentGoal(
        run_id="fix_render_val",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=6))

    assert result.state.phase == "COMPLETED"
    assert [r.failure_kind for r in result.state.active_reflexions] == ["validation_error"]
    assert [req["model"] for req in scripted.recorded_requests] == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    assert result.trace["frontier_calls_used"] == 0
    assert result.trace["escalated_steps"] == 0


def test_worker_omits_search_curriculum_only_when_curriculum_facts_provided(tmp_path: Path) -> None:
    semantic = _make_fake_semantic_memory()
    episodic = _InMemoryEpisodicMemory()

    sandbox_grounded = RunSandbox("fix1_rag_skip", base_dir=tmp_path)
    registry_grounded = ToolRegistry(sandbox_grounded)
    _register_stub_scene_tools(
        registry_grounded,
        render_outcomes=[{"ok": True, "prism_counts": {"overlap": 0, "total": 0}}],
    )
    scripted_grounded = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "g1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
        ]
    )
    loop_grounded = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted_grounded),
        registry=registry_grounded,
        semantic_memory=semantic,
        episodic_memory=episodic,  # type: ignore[arg-type]
        persist_episode=False,
    )
    res_grounded = loop_grounded.run(
        AgentGoal(
            run_id="fix1_rag_skip",
            topic="Boyle's Law",
            subject="chemistry",
            scene_number=1,
            visual_archetype="process_flow",
            curriculum_facts="CURRICULUM FACTS:\nBoyle's law: P1*V1 = P2*V2 at constant T.",
        ),
        budget=AgentBudget(max_steps=1),
    )
    assert res_grounded.state.phase == "BUDGET_EXCEEDED"
    grounded_tool_names = [
        t["function"]["name"] for t in scripted_grounded.recorded_requests[0]["tools"]
    ]
    assert "search_curriculum" not in registry_grounded.tool_names()
    assert "search_curriculum" not in grounded_tool_names
    assert "recall_episodes" in grounded_tool_names
    assert not any("search_curriculum" in item for item in res_grounded.state.open_work)

    sandbox_ungrounded = RunSandbox("fix1_rag_keep", base_dir=tmp_path)
    registry_ungrounded = ToolRegistry(sandbox_ungrounded)
    _register_stub_scene_tools(
        registry_ungrounded,
        render_outcomes=[{"ok": True, "prism_counts": {"overlap": 0, "total": 0}}],
    )
    scripted_ungrounded = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "u1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "u2",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
        ]
    )
    loop_ungrounded = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted_ungrounded),
        registry=registry_ungrounded,
        semantic_memory=semantic,
        episodic_memory=episodic,  # type: ignore[arg-type]
        persist_episode=False,
    )
    res_ungrounded = loop_ungrounded.run(
        AgentGoal(
            run_id="fix1_rag_keep",
            topic="Boyle's Law",
            subject="chemistry",
            scene_number=1,
            visual_archetype="process_flow",
            curriculum_facts="",
        ),
        budget=AgentBudget(max_steps=1),
    )
    assert res_ungrounded.state.phase == "BUDGET_EXCEEDED"
    ungrounded_tool_names = [
        t["function"]["name"] for t in scripted_ungrounded.recorded_requests[0]["tools"]
    ]
    assert "search_curriculum" in registry_ungrounded.tool_names()
    assert "search_curriculum" in ungrounded_tool_names
    assert "recall_episodes" in ungrounded_tool_names
    assert any("search_curriculum" in item for item in res_ungrounded.state.open_work)

    res_reused_grounded = loop_ungrounded.run(
        AgentGoal(
            run_id="fix1_rag_reused_grounded",
            topic="Boyle's Law",
            subject="chemistry",
            scene_number=1,
            visual_archetype="process_flow",
            curriculum_facts="CURRICULUM FACTS:\nBoyle's law: P1*V1 = P2*V2 at constant T.",
        ),
        budget=AgentBudget(max_steps=1),
    )
    assert res_reused_grounded.state.phase == "BUDGET_EXCEEDED"
    reused_tool_names = [
        t["function"]["name"] for t in scripted_ungrounded.recorded_requests[-1]["tools"]
    ]
    assert "search_curriculum" not in registry_ungrounded.tool_names()
    assert "search_curriculum" not in reused_tool_names
    assert "recall_episodes" in reused_tool_names


def test_bootstrap_includes_continuity_fields_and_prompt_enforces_shared_continuity(
    tmp_path: Path,
) -> None:
    sandbox = RunSandbox("fix3_continuity", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[{"ok": True, "prism_counts": {"overlap": 0, "total": 0}}],
    )
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_02"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c2",
                        "finish_scene",
                        {"video_path": "artifacts/scene_02.mp4", "summary": "Consistent Scene 2."},
                    )
                ]
            ),
        ]
    )
    loop = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        registry=registry,
        persist_episode=False,
    )
    goal = AgentGoal(
        run_id="fix3_continuity",
        topic="Boyle's Law P1V1 = P2V2",
        subject="chemistry",
        grade="10",
        scene_number=2,
        scene_title="Pressure-Volume Curve",
        visual_archetype="axes_plot",
        shared_continuity=SharedContinuity(
            canonical_equations=["P_1 V_1 = P_2 V_2"],
            key_values={"P1": "1 atm", "V1": "4 L", "P2": "2 atm", "V2": "2 L"},
            axes_range="V in [1, 5], P in [0, 5]",
            entity_roles={"gas": "BLUE"},
        ),
        transition_note="Plot the exact 1 atm/4 L -> 2 atm/2 L compression from Scene 1.",
        recommended_primitives=["Axes", "Dot"],
        prior_scenes=["Scene 1 (Gas Compression): Halving volume from 4 L to 2 L doubles pressure."],
        total_scenes=3,
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=4))
    assert result.state.phase == "COMPLETED"

    first_messages = scripted.recorded_requests[0]["messages"]
    system_prompt = first_messages[0]["content"]
    assert "shared_continuity" in system_prompt
    assert "style_guide" in system_prompt
    assert "transition_note" in system_prompt
    assert "prior_scenes" in system_prompt

    bootstrap = first_messages[1]["content"]
    assert bootstrap.startswith("[SCENE_TASK]\n\n")
    payload = json.loads(bootstrap.split("\n\n", 1)[1])
    assert payload["transition_note"] == goal.transition_note
    assert payload["recommended_primitives"] == ["Axes", "Dot"]
    assert payload["prior_scenes"] == goal.prior_scenes
    assert payload["total_scenes"] == 3
    assert payload["shared_continuity"]["canonical_equations"] == ["P_1 V_1 = P_2 V_2"]


def test_inline_vqa_failure_emits_reflexion_escalates_and_blocks_finish_until_pass(
    tmp_path: Path,
) -> None:
    sandbox = RunSandbox("vqa_inline_loop", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)

    outcomes = [
        {
            "ok": True,
            "prism_counts": {"overlap": 0, "total": 0},
            "vqa": {
                "passed": False,
                "issues": ["Formula overlaps card"],
                "suggested_fix": "Shift box down",
                "contact_sheet_path": None,
            },
        },
        {
            "ok": True,
            "prism_counts": {"overlap": 0, "total": 0},
            "vqa": {
                "passed": True,
                "issues": [],
                "suggested_fix": "",
                "contact_sheet_path": None,
            },
        },
    ]

    def _stub_render_vqa(args: RenderSceneGuardedArgs, sb: RunSandbox) -> ToolObservation:
        outcome = outcomes.pop(0)
        mp4_ref = sb.write_artifact(
            "video_mp4",
            f"{args.scene_label}.mp4",
            b"\x00\x00\x00\x18ftypmp42stub",
            summary=f"Stub MP4 for {args.scene_label}",
        )
        payload: dict[str, Any] = {
            "exit_code": 0,
            "scene_label": args.scene_label,
            "video_path": mp4_ref.path,
            "duration_seconds": 6.0,
            "prism_counts": outcome["prism_counts"],
            "violations": [],
            "violation_count": 0,
            "hold_intervals": [[1.0, 3.0]],
        }
        if "vqa" in outcome:
            payload["vqa"] = outcome["vqa"]
        return ToolObservation(
            call_id="",
            tool_name="render_scene_guarded",
            ok=True,
            summary="Rendered cleanly.",
            payload=payload,
            artifacts=[mp4_ref],
        )

    registry.register(
        name="render_scene_guarded",
        description="Render Manim scene under layout_guard.",
        args_model=RenderSceneGuardedArgs,
        handler=_stub_render_vqa,
    )

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "v1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "v2",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Premature finish while VQA failed.",
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "v3",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "v4",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Finalized after VQA passed.",
                        },
                    )
                ]
            ),
        ]
    )

    loop = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        registry=registry,
        enable_vqa=True,
        persist_episode=False,
    )
    goal = AgentGoal(
        run_id="vqa_inline_loop",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=8))

    assert result.state.phase == "COMPLETED"
    assert result.scene_summary.vqa_passed is True
    assert result.scene_summary.vqa_issues == []
    assert any(
        r.failure_kind == "vqa_visual" and "Formula overlaps card" in r.root_cause
        for r in result.state.active_reflexions
    )
    assert [req["model"] for req in scripted.recorded_requests] == [
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
    ]
    turn2_messages = scripted.recorded_requests[1]["messages"]
    assert any(
        m["role"] == "user"
        and isinstance(m["content"], str)
        and "[REFLEXION]" in m["content"]
        and "vqa_visual" in m["content"]
        and "Shift box down" in m["content"]
        for m in turn2_messages
    )


def test_finish_scene_blocked_when_enable_vqa_and_latest_vqa_is_none(tmp_path: Path) -> None:
    sandbox = RunSandbox("vqa_none_block", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)

    outcomes: list[dict[str, Any]] = [
        {"prism_counts": {"overlap": 0, "total": 0}},
        {
            "prism_counts": {"overlap": 0, "total": 0},
            "vqa": {"passed": True, "issues": [], "suggested_fix": ""},
        },
    ]

    def _stub_render(args: RenderSceneGuardedArgs, sb: RunSandbox) -> ToolObservation:
        outcome = outcomes.pop(0)
        mp4_ref = sb.write_artifact(
            "video_mp4",
            f"{args.scene_label}.mp4",
            b"\x00\x00\x00\x18ftypmp42stub",
            summary="Stub MP4",
        )
        payload: dict[str, Any] = {
            "exit_code": 0,
            "scene_label": args.scene_label,
            "video_path": mp4_ref.path,
            "duration_seconds": 6.0,
            "prism_counts": outcome["prism_counts"],
            "violations": [],
            "violation_count": 0,
            "hold_intervals": [[1.0, 2.0]],
        }
        if "vqa" in outcome:
            payload["vqa"] = outcome["vqa"]
        return ToolObservation(
            call_id="",
            tool_name="render_scene_guarded",
            ok=True,
            summary="Rendered cleanly.",
            payload=payload,
            artifacts=[mp4_ref],
        )

    registry.register(
        name="render_scene_guarded",
        description="Render scene.",
        args_model=RenderSceneGuardedArgs,
        handler=_stub_render,
    )

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "n1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "n2",
                        "finish_scene",
                        {"video_path": "artifacts/scene_01.mp4", "summary": "Early finish"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "n3",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "n4",
                        "finish_scene",
                        {"video_path": "artifacts/scene_01.mp4", "summary": "Verified finish"},
                    )
                ]
            ),
        ]
    )

    loop = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        registry=registry,
        enable_vqa=True,
        persist_episode=False,
    )
    goal = AgentGoal(
        run_id="vqa_none_block",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=6))

    assert result.state.phase == "COMPLETED"
    assert result.state.step_count == 4
    assert result.scene_summary.vqa_passed is True
    assert any(r.failure_kind == "vqa_visual" for r in result.state.active_reflexions)


def test_scene_worker_system_prompt_contains_math_unicode_raw_string_and_helper_signatures() -> None:
    assert 'r"..."' in SCENE_WORKER_SYSTEM_PROMPT
    assert "make_math" in SCENE_WORKER_SYSTEM_PROMPT
    assert "pure math" in SCENE_WORKER_SYSTEM_PROMPT.lower()
    assert "underscore" in SCENE_WORKER_SYSTEM_PROMPT.lower()
    assert "unicode" in SCENE_WORKER_SYSTEM_PROMPT.lower()
    for sig_prefix in ("make_title(", "make_card(", "make_math(", "make_equation_box("):
        assert sig_prefix in SCENE_WORKER_SYSTEM_PROMPT


def test_frontier_timeout_fallback_to_cheap_model_counts_toward_frontier_cap(
    tmp_path: Path,
) -> None:
    import httpx
    from openai import APITimeoutError

    sandbox = RunSandbox("frontier_timeout_cap", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[
            {
                "ok": True,
                "prism_counts": {"overlap": 1, "total": 1},
                "violations": ["Overlap 1"],
            },
            {
                "ok": True,
                "prism_counts": {"overlap": 1, "total": 1},
                "violations": ["Overlap 2"],
            },
            {
                "ok": True,
                "prism_counts": {"overlap": 1, "total": 1},
                "violations": ["Overlap 3"],
            },
            {
                "ok": True,
                "prism_counts": {"overlap": 0, "total": 0},
                "violations": [],
            },
        ],
    )

    turns = [
        _fake_completion(
            tool_calls=[
                _tool_call(
                    "t1",
                    "render_scene_guarded",
                    {"code": _clean_manim_script(), "scene_label": "scene_01"},
                )
            ]
        ),
        _fake_completion(
            tool_calls=[
                _tool_call(
                    "t2",
                    "render_scene_guarded",
                    {"code": _clean_manim_script(), "scene_label": "scene_01"},
                )
            ]
        ),
        _fake_completion(
            tool_calls=[
                _tool_call(
                    "t3",
                    "render_scene_guarded",
                    {"code": _clean_manim_script(), "scene_label": "scene_01"},
                )
            ]
        ),
        _fake_completion(
            tool_calls=[
                _tool_call(
                    "t4",
                    "render_scene_guarded",
                    {"code": _clean_manim_script(), "scene_label": "scene_01"},
                )
            ]
        ),
        _fake_completion(
            tool_calls=[
                _tool_call(
                    "t5",
                    "finish_scene",
                    {
                        "video_path": "artifacts/scene_01.mp4",
                        "summary": "Recovered on cheap model without thrashing frontier timeouts.",
                    },
                )
            ]
        ),
    ]
    attempted_models: list[str] = []

    class _FrontierTimeoutClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs: Any) -> Any:
            model = kwargs["model"]
            attempted_models.append(model)
            if model in ("gemini-4-hydrogen", "gemini-3.8-flash"):
                req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
                raise APITimeoutError(request=req)
            return turns.pop(0)

    llm = AgentLLMClient(
        _make_llm_config(),
        client=_FrontierTimeoutClient(),
        cooldown_seconds=0.0,
    )
    loop = AgentLoop(
        llm_client=llm,
        registry=registry,
        persist_episode=False,
        max_frontier_calls_per_scene=2,
    )
    goal = AgentGoal(
        run_id="frontier_timeout_cap",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=8))

    assert result.state.phase == "COMPLETED"
    assert result.trace["frontier_calls_used"] == 0
    assert result.trace["frontier_fallback_attempts"] == 2
    assert attempted_models == [
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]


def test_tier2_checkpoint_preserves_all_worker_goal_fields(tmp_path: Path) -> None:
    sandbox = RunSandbox("fix02_worker_compact", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[
            {
                "ok": True,
                "prism_counts": {"overlap": 1, "total": 1},
                "violations": ["Axis label collided with legend"],
            },
            {
                "ok": True,
                "prism_counts": {"overlap": 0, "total": 0},
                "violations": [],
            },
        ],
    )
    semantic = _make_fake_semantic_memory(
        facts_text=(
            "OpenStax Physics: Hooke's law states F = -kx for ideal elastic springs. "
            + ("detail " * 80)
        )
    )
    episodic = _InMemoryEpisodicMemory()

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                content="Step 1: Search OpenStax curriculum. " + ("x " * 2_800),
                tool_calls=[
                    _tool_call(
                        "f1",
                        "search_curriculum",
                        {"query": "Hooke's law restoring force", "subject": "physics"},
                    )
                ],
            ),
            _fake_completion(
                content="Step 2: Compile axes plot. " + ("y " * 1_200),
                tool_calls=[_tool_call("f2", "compile_axes_plot", _axes_spec_args())],
            ),
            _fake_completion(
                content="Step 3: First render attempt with overlap.",
                tool_calls=[
                    _tool_call(
                        "f3",
                        "render_scene_guarded",
                        {
                            "artifact_path": "artifacts/scene_01_compiled.py",
                            "scene_label": "scene_02",
                        },
                    )
                ],
            ),
            _fake_completion(
                content="Step 4: Re-render cleanly after compaction.",
                tool_calls=[
                    _tool_call(
                        "f4",
                        "render_scene_guarded",
                        {
                            "artifact_path": "artifacts/scene_01_compiled.py",
                            "scene_label": "scene_02",
                        },
                    )
                ],
            ),
            _fake_completion(
                content="Step 5: Finish scene.",
                tool_calls=[
                    _tool_call(
                        "f5",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_02.mp4",
                            "summary": "Completed scene 2 cleanly after Tier-2 compaction.",
                        },
                    )
                ],
            ),
        ]
    )
    llm = AgentLLMClient(_make_llm_config(), client=scripted)
    loop = AgentLoop(
        llm_client=llm,
        registry=registry,
        semantic_memory=semantic,
        episodic_memory=episodic,
        keep_recent_turns=1,
    )

    beats = [
        SceneBeat(
            beat_id=1,
            narration="Plot the linear restoring force F equals minus k x.",
            caption="F = -kx (k = 10 N/m)",
            visual_action="Draw straight line through origin from x=-2 to x=2.",
            audio_duration_seconds=3.2,
        ),
        SceneBeat(
            beat_id=2,
            narration="Shade the triangular area to show elastic potential energy.",
            caption="U = 0.5 k x^2",
            visual_action="Shade right triangle under force curve between 0 and 2.",
            audio_duration_seconds=3.8,
        ),
    ]
    goal = AgentGoal(
        run_id="fix02_worker_compact",
        topic="Hooke's law restoring force F = -kx",
        subject="physics",
        grade="12",
        scene_number=2,
        scene_title="Hooke's Law Force Plot",
        visual_archetype="axes_plot",
        visual_instructions="Plot F = -kx with k = 10 N/m and shade the work triangle.",
        caption_summary="Linear Hooke's law force vs displacement.",
        narration_script=(
            "Plot the linear restoring force F equals minus k x. "
            "Shade the triangular area to show elastic potential energy."
        ),
        beats=beats,
        target_duration_seconds=7.0,
        transition_note="Continue directly from Scene 1 spring setup using k = 10 N/m.",
        recommended_primitives=["make_title", "CaptionManager", "BeatClock"],
        prior_scenes=["Scene 1 (Spring Setup): Introduced k = 10 N/m and equilibrium x = 0."],
        total_scenes=3,
        style_guide=StyleGuide(primary_color="BLUE", accent_color="ORANGE"),
        shared_continuity=SharedContinuity(
            canonical_equations=["F = -kx"],
            key_values={"k": "10 N/m"},
            axes_range="x in [-2, 2], F in [-20, 20]",
            entity_roles={"spring": "BLUE", "force_arrow": "ORANGE"},
        ),
    )

    result = loop.run(
        goal,
        budget=AgentBudget(
            max_steps=10,
            max_compactions=3,
            working_context_tokens=12_000,
        ),
    )

    assert result.state.phase == "COMPLETED"
    assert result.trace["slot0_sha256_drift_count"] == 0

    tier2_events = [
        ev for ev in result.trace["compaction_events"] if ev["tier_used"] == "tier2"
    ]
    assert tier2_events, f"Expected Tier 2 epoch compaction, got: {result.trace['compaction_events']}"
    assert tier2_events[0]["dropped_pinned_fields"] == []

    compact_steps = [
        entry["step_index"]
        for entry in result.trace["phase_history"]
        if entry["to_phase"] == "COMPACTING"
    ]
    for prev_step, next_step in zip(compact_steps, compact_steps[1:]):
        assert next_step - prev_step > 1, f"Back-to-back compactions on steps {compact_steps}"

    post_compaction_checkpoint: dict[str, Any] | None = None
    for req in reversed(scripted.recorded_requests):
        slot1 = req["messages"][1]["content"]
        if isinstance(slot1, str) and slot1.startswith("[COMPACTION_CHECKPOINT epoch="):
            _, json_blob = slot1.split("\n", 1)
            post_compaction_checkpoint = json.loads(json_blob)
            break

    assert post_compaction_checkpoint is not None
    for pinned in COMPACTION_PINNED_FIELDS:
        assert pinned in post_compaction_checkpoint

    gac = post_compaction_checkpoint["goal_and_constraints"]
    assert gac["scene_label"] == "scene_02"
    assert gac["visual_instructions"] == goal.visual_instructions
    assert gac["caption_summary"] == goal.caption_summary
    assert gac["narration_script"] == goal.narration_script
    assert gac["beats"] == [b.model_dump(mode="json") for b in beats]
    assert gac["target_duration_seconds"] == 7.0
    assert gac["transition_note"] == goal.transition_note
    assert gac["recommended_primitives"] == ["make_title", "CaptionManager", "BeatClock"]
    assert gac["prior_scenes"] == goal.prior_scenes
    assert gac["total_scenes"] == 3


def _make_heavy_four_beat_goal(*, include_facts: bool = True) -> AgentGoal:
    beats = [
        SceneBeat(
            beat_id=idx,
            narration=(
                f"Beat {idx} explains how isothermal compression changes pressure and volume "
                f"while temperature stays fixed at 300 K inside the sealed piston chamber "
                f"and wall collision frequency increases inversely with volume."
            ),
            caption=f"Step {idx}: P{idx}V{idx} = 4.0 atm·L at constant T = 300 K",
            visual_action=(
                f"Animate piston moving to position {idx}, update pressure gauge needle, "
                f"highlight state dot ({idx} L, {4.0 / idx:.2f} atm) on the P-V isotherm, "
                f"and trace dashed projection lines to both axes cleanly."
            ),
            audio_duration_seconds=dur,
        )
        for idx, dur in enumerate((4.2, 4.5, 4.1, 3.8), start=1)
    ]
    facts_lines = [
        "CURRICULUM FACTS:",
        *[
            (
                f"- [OpenStax Chemistry 2e Ch. 9.{i}] At constant temperature and moles of gas, "
                f"pressure is inversely proportional to volume (P1*V1 = P2*V2 = nRT); "
                f"reducing volume from 4.0 L to 2.0 L doubles molecular collision rate against "
                f"container walls and raises pressure from 1.0 atm to 2.0 atm."
            )
            for i in range(1, 16)
        ],
    ]
    curriculum_facts = "\n".join(facts_lines) if include_facts else ""
    if include_facts:
        assert len(curriculum_facts) >= 3_500

    return AgentGoal(
        run_id="fix03_bootstrap_split",
        topic="Boyle's Law and Isothermal Pressure-Volume Hyperbola",
        subject="chemistry",
        grade="11",
        scene_number=2,
        scene_title="Isothermal P-V Curve and Molecular Collisions",
        visual_archetype="axes_plot",
        visual_instructions=(
            "Construct a clear pressure-versus-volume isotherm with four synchronized beats, "
            "showing exact numerical readouts at V = 4 L, 2 L, 1.33 L, and 1 L. "
            + (
                "Keep title, curve labels, equation box, and caption well separated across "
                "all three layout zones while preserving exact color roles from Scene 1. "
                * 14
            )
        ),
        caption_summary=(
            "Four-beat derivation linking microscopic wall collisions to the macroscopic "
            "hyperbolic P = k / V curve at constant temperature T = 300 K."
        ),
        narration_script=" ".join(b.narration for b in beats) + (" " + "Explain each state transition with exact numerical readouts and units. " * 12),
        beats=beats,
        target_duration_seconds=16.6,
        style_guide=StyleGuide(
            primary_color="BLUE",
            accent_color="ORANGE",
            secondary_color="TEAL",
            entity_colors={
                "gas_particles": "BLUE",
                "piston_wall": "GRAY_B",
                "pressure_curve": "ORANGE",
                "state_markers": "YELLOW",
            },
            notation_conventions=[
                "Use Unicode subscripts P₁, V₁, P₂, V₂ in captions and Text labels.",
                "Reserve make_math exclusively for equations P_1 V_1 = P_2 V_2 and P = 4.0 / V.",
                "Maintain generous whitespace between axes, equation box, and bottom caption bar.",
            ],
        ),
        shared_continuity=SharedContinuity(
            canonical_equations=["P_1 V_1 = P_2 V_2", "P V = n R T", "P = 4.0 / V"],
            key_values={
                "P1": "1.0 atm",
                "V1": "4.0 L",
                "P2": "2.0 atm",
                "V2": "2.0 L",
                "T": "300 K",
                "nR_T": "4.0 atm*L",
            },
            axes_range="V in [0.5, 5.0] L, P in [0.0, 5.0] atm",
            entity_roles={
                "gas_particles": "BLUE",
                "piston_wall": "GREY",
                "pressure_curve": "ORANGE",
                "state_markers": "YELLOW",
            },
        ),
        transition_note=(
            "Continue directly from Scene 1's sealed piston cylinder where V1 = 4.0 L and P1 = 1.0 atm "
            "were established, mapping each compression snapshot onto the hyperbolic isotherm."
        ),
        recommended_primitives=[
            "Axes",
            "Dot",
            "DashedLine",
            "make_title",
            "make_equation_box",
            "CaptionManager",
            "BeatClock",
        ],
        prior_scenes=[
            (
                "Scene 1 (Sealed Piston Setup): Introduced a 4.0 L cylinder at 1.0 atm and 300 K "
                "with blue gas particles colliding against a movable grey piston wall. "
                + ("Verified continuity markers and axis units. " * 6)
            ),
            (
                "Scene 1b (Collision Frequency Recap): Showed qualitatively that halving chamber "
                "volume doubles wall impacts per second while average kinetic energy stays fixed. "
                + ("Preserved canonical symbol table across transitions. " * 6)
            ),
        ],
        total_scenes=3,
        curriculum_facts=curriculum_facts,
    )


def test_bootstrap_splits_budget_for_heavy_scene_task_and_curriculum_facts(
    tmp_path: Path,
) -> None:
    sandbox = RunSandbox("fix03_bootstrap_split", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[
            {
                "ok": True,
                "prism_counts": {"overlap": 0, "total": 0},
                "duration_seconds": 16.6,
            }
        ],
    )
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "b1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_02"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "b2",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_02.mp4",
                            "summary": "Rendered 4-beat Boyle's law scene with grounded facts.",
                        },
                    )
                ]
            ),
        ]
    )
    loop = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        registry=registry,
        persist_episode=False,
    )
    goal = _make_heavy_four_beat_goal(include_facts=True)
    result = loop.run(
        goal,
        budget=AgentBudget(max_steps=4, working_context_tokens=16_000),
    )
    assert result.state.phase == "COMPLETED"

    messages = scripted.recorded_requests[0]["messages"]
    slot1 = messages[1]["content"]
    assert isinstance(slot1, str)
    assert estimate_tokens(slot1) <= 2_000
    assert "\n...[truncated to bootstrap budget]" not in slot1

    parts = slot1.split("\n\n", 2)
    assert len(parts) == 3
    assert parts[0] == "[SCENE_TASK]"
    parsed_task = json.loads(parts[1])
    assert len(parsed_task["beats"]) == 4
    assert [b["beat_id"] for b in parsed_task["beats"]] == [1, 2, 3, 4]
    assert [b["audio_duration_seconds"] for b in parsed_task["beats"]] == [4.2, 4.5, 4.1, 3.8]

    preserved_facts = parts[2]
    assert len(preserved_facts) >= 400
    assert "OpenStax" in preserved_facts


def test_build_bootstrap_message_direct_ledger_and_empty_facts_contract() -> None:
    goal_with_facts = _make_heavy_four_beat_goal(include_facts=True)
    ledger = ContextLedger(
        system_prompt=SCENE_WORKER_SYSTEM_PROMPT,
        bootstrap_max_tokens=2_000,
    )
    ledger.set_bootstrap(
        _build_bootstrap_message(
            goal_with_facts,
            scene_label="scene_02",
            enable_tts=True,
            enable_vqa=True,
            bootstrap_max_tokens=2_000,
        )
    )
    messages = ledger.build_messages()
    slot1 = messages[1]["content"]
    assert estimate_tokens(slot1) <= 2_000
    assert "\n...[truncated to bootstrap budget]" not in slot1
    header, task_json, preserved_facts = slot1.split("\n\n", 2)
    assert header == "[SCENE_TASK]"
    parsed = json.loads(task_json)
    assert len(parsed["beats"]) == 4
    assert len(preserved_facts) >= 400
    assert preserved_facts.endswith(".")

    single_para_facts = " ".join(
        f"OpenStax sentence {i} explains that isothermal compression keeps P*V constant at 4.0 atm*L."
        for i in range(1, 55)
    )
    assert len(single_para_facts) >= 3_500
    goal_para = goal_with_facts.model_copy(update={"curriculum_facts": single_para_facts})
    para_ledger = ContextLedger(
        system_prompt=SCENE_WORKER_SYSTEM_PROMPT,
        bootstrap_max_tokens=2_000,
    )
    para_ledger.set_bootstrap(
        _build_bootstrap_message(
            goal_para,
            scene_label="scene_02",
            enable_tts=True,
            enable_vqa=True,
            bootstrap_max_tokens=2_000,
        )
    )
    para_slot1 = para_ledger.build_messages()[1]["content"]
    assert estimate_tokens(para_slot1) <= 2_000
    assert "\n...[truncated to bootstrap budget]" not in para_slot1
    _, para_json, para_facts = para_slot1.split("\n\n", 2)
    assert len(json.loads(para_json)["beats"]) == 4
    assert len(para_facts) >= 400
    assert para_facts.endswith(".")

    goal_no_facts = _make_heavy_four_beat_goal(include_facts=False)
    tight_ledger = ContextLedger(
        system_prompt=SCENE_WORKER_SYSTEM_PROMPT,
        bootstrap_max_tokens=1_000,
    )
    tight_ledger.set_bootstrap(
        _build_bootstrap_message(
            goal_no_facts,
            scene_label="scene_02",
            enable_tts=False,
            enable_vqa=False,
            bootstrap_max_tokens=1_000,
        )
    )
    no_facts_slot1 = tight_ledger.build_messages()[1]["content"]
    assert estimate_tokens(no_facts_slot1) <= 1_000
    assert "\n...[truncated to bootstrap budget]" not in no_facts_slot1
    assert no_facts_slot1.startswith("[SCENE_TASK]\n\n")
    no_facts_payload = json.loads(no_facts_slot1.split("\n\n", 1)[1])
    assert len(no_facts_payload["beats"]) == 4


def _register_vqa_stub_render(
    registry: ToolRegistry,
    outcomes: list[dict[str, Any]],
) -> None:
    remaining = list(outcomes)

    def _stub_render(args: RenderSceneGuardedArgs, sb: RunSandbox) -> ToolObservation:
        outcome = remaining.pop(0)
        mp4_ref = sb.write_artifact(
            "video_mp4",
            f"{args.scene_label}.mp4",
            b"\x00\x00\x00\x18ftypmp42stub",
            summary=f"Stub MP4 for {args.scene_label}",
        )
        prism_counts = dict(outcome.get("prism_counts", {"overlap": 0, "total": 0}))
        violations = list(outcome.get("violations", []))
        payload: dict[str, Any] = {
            "exit_code": 0,
            "scene_label": args.scene_label,
            "video_path": mp4_ref.path,
            "duration_seconds": outcome.get("duration_seconds", 6.0),
            "prism_counts": prism_counts,
            "violations": violations,
            "violation_count": len(violations),
            "hold_intervals": [[1.0, 2.0]],
        }
        if "vqa" in outcome:
            payload["vqa"] = outcome["vqa"]
        return ToolObservation(
            call_id="",
            tool_name="render_scene_guarded",
            ok=True,
            summary="Rendered scene.",
            payload=payload,
            artifacts=[mp4_ref],
        )

    registry.register(
        name="render_scene_guarded",
        description="Render scene.",
        args_model=RenderSceneGuardedArgs,
        handler=_stub_render,
    )


def test_vqa_outage_with_skipped_reason_at_zero_prism_allows_finish_and_no_tool_exit(
    tmp_path: Path,
) -> None:
    outage_reason = "Visual QA transport error: 503 Service Unavailable"

    sandbox_finish = RunSandbox("fix04_outage_finish", base_dir=tmp_path)
    registry_finish = ToolRegistry(sandbox_finish)
    _register_vqa_stub_render(
        registry_finish,
        [
            {
                "prism_counts": {"overlap": 0, "total": 0},
                "vqa": {
                    "passed": None,
                    "issues": [],
                    "suggested_fix": "",
                    "skipped_reason": outage_reason,
                },
            }
        ],
    )
    scripted_finish = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "o1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "o2",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Clean 0-PRISM scene completed during VQA 503 outage.",
                        },
                    )
                ]
            ),
        ]
    )
    loop_finish = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted_finish),
        registry=registry_finish,
        enable_vqa=True,
        persist_episode=False,
    )
    goal = AgentGoal(
        run_id="fix04_outage_finish",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop_finish.run(goal, budget=AgentBudget(max_steps=8))

    assert result.state.phase == "COMPLETED"
    assert result.scene_summary.status == "completed"
    assert result.state.step_count == 2
    assert result.trace["frontier_calls_used"] == 0
    assert result.scene_summary.vqa_passed is None
    assert result.trace["vqa_skipped_reason"] == outage_reason
    assert not any(r.failure_kind == "vqa_visual" for r in result.state.active_reflexions)
    assert result.trace_artifact is not None
    persisted = json.loads(
        sandbox_finish.resolve_path(result.trace_artifact.path).read_text(encoding="utf-8")
    )
    assert persisted["vqa_skipped_reason"] == outage_reason

    sandbox_notool = RunSandbox("fix04_outage_notool", base_dir=tmp_path)
    registry_notool = ToolRegistry(sandbox_notool)
    _register_vqa_stub_render(
        registry_notool,
        [
            {
                "prism_counts": {"overlap": 0, "total": 0},
                "vqa": {
                    "passed": None,
                    "issues": [],
                    "suggested_fix": "",
                    "skipped_reason": outage_reason,
                },
            }
        ],
    )
    scripted_notool = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "nt1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                content="Scene rendered cleanly; Visual QA was unavailable.",
                tool_calls=[],
            ),
        ]
    )
    loop_notool = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted_notool),
        registry=registry_notool,
        enable_vqa=True,
        persist_episode=False,
    )
    result_notool = loop_notool.run(
        goal.model_copy(update={"run_id": "fix04_outage_notool"}),
        budget=AgentBudget(max_steps=8),
    )

    assert result_notool.state.phase == "COMPLETED"
    assert result_notool.state.step_count == 2
    assert result_notool.trace["frontier_calls_used"] == 0
    assert result_notool.trace["vqa_skipped_reason"] == outage_reason

    sandbox_standalone = RunSandbox("fix04_outage_standalone", base_dir=tmp_path)
    registry_standalone = ToolRegistry(sandbox_standalone)
    _register_vqa_stub_render(
        registry_standalone,
        [{"prism_counts": {"overlap": 0, "total": 0}}],
    )

    def _stub_vqa_outage(
        args: InspectKeyframesVqaArgs,
        sb: RunSandbox,
    ) -> ToolObservation:
        _ = (args, sb)
        return ToolObservation(
            call_id="",
            tool_name="inspect_keyframes_vqa",
            ok=True,
            summary="Visual QA skipped: timeout",
            payload={
                "passed": None,
                "issues": [],
                "suggested_fix": "",
                "contact_sheet_path": None,
                "skipped_reason": "Visual QA transport error: request timed out",
            },
        )

    registry_standalone.register(
        name="inspect_keyframes_vqa",
        description="Inspect keyframes VQA.",
        args_model=InspectKeyframesVqaArgs,
        handler=_stub_vqa_outage,
    )
    scripted_standalone = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "sa1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "sa2",
                        "inspect_keyframes_vqa",
                        {"video_path": "artifacts/scene_01.mp4", "topic": "Hooke's law"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "sa3",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Completed after standalone VQA timeout outage.",
                        },
                    )
                ]
            ),
        ]
    )
    loop_standalone = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted_standalone),
        registry=registry_standalone,
        enable_vqa=True,
        persist_episode=False,
    )
    result_standalone = loop_standalone.run(
        goal.model_copy(update={"run_id": "fix04_outage_standalone"}),
        budget=AgentBudget(max_steps=8),
    )

    assert result_standalone.state.phase == "COMPLETED"
    assert result_standalone.state.step_count == 3
    assert result_standalone.trace["frontier_calls_used"] == 0
    assert (
        result_standalone.trace["vqa_skipped_reason"]
        == "Visual QA transport error: request timed out"
    )


def test_vqa_outage_with_skipped_reason_still_blocks_when_prism_nonzero(
    tmp_path: Path,
) -> None:
    sandbox = RunSandbox("fix04_outage_prism_nonzero", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_vqa_stub_render(
        registry,
        [
            {
                "prism_counts": {"overlap": 1, "total": 1},
                "violations": ["Title overlaps equation box"],
                "vqa": {
                    "passed": None,
                    "issues": [],
                    "suggested_fix": "",
                    "skipped_reason": "Visual QA transport error: 503 Service Unavailable",
                },
            },
            {
                "prism_counts": {"overlap": 0, "total": 0},
                "vqa": {
                    "passed": True,
                    "issues": [],
                    "suggested_fix": "",
                },
            },
        ],
    )
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "p1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "p2",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Attempted finish with PRISM=1 despite VQA outage.",
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "p3",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "p4",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Completed after fixing PRISM violation and VQA pass.",
                        },
                    )
                ]
            ),
        ]
    )
    loop = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        registry=registry,
        enable_vqa=True,
        persist_episode=False,
    )
    goal = AgentGoal(
        run_id="fix04_outage_prism_nonzero",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=8))

    assert result.state.phase == "COMPLETED"
    assert result.state.step_count == 4
    assert result.scene_summary.prism_counts["total"] == 0
    assert result.scene_summary.vqa_passed is True
    assert result.trace["vqa_skipped_reason"] is None
    assert any(r.failure_kind == "vqa_visual" for r in result.state.active_reflexions)


def test_vqa_failed_at_zero_prism_still_blocks_finish_scene(tmp_path: Path) -> None:
    sandbox = RunSandbox("fix04_vqa_false_blocks", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_vqa_stub_render(
        registry,
        [
            {
                "prism_counts": {"overlap": 0, "total": 0},
                "vqa": {
                    "passed": False,
                    "issues": ["Caption clipped at bottom edge"],
                    "suggested_fix": "Shorten caption text",
                    "skipped_reason": "should be ignored when passed is False",
                },
            },
            {
                "prism_counts": {"overlap": 0, "total": 0},
                "vqa": {
                    "passed": True,
                    "issues": [],
                    "suggested_fix": "",
                },
            },
        ],
    )
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "f1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "f2",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Premature finish while VQA returned passed=False.",
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "f3",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "f4",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Finalized after fixing VQA issue.",
                        },
                    )
                ]
            ),
        ]
    )
    loop = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        registry=registry,
        enable_vqa=True,
        persist_episode=False,
    )
    goal = AgentGoal(
        run_id="fix04_vqa_false_blocks",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=8))

    assert result.state.phase == "COMPLETED"
    assert result.state.step_count == 4
    assert result.scene_summary.vqa_passed is True
    assert result.trace["vqa_skipped_reason"] is None
    assert any(
        r.failure_kind == "vqa_visual" and "Caption clipped" in r.root_cause
        for r in result.state.active_reflexions
    )


def test_fresh_render_without_vqa_key_resets_prior_vqa_skipped_reason(
    tmp_path: Path,
) -> None:
    sandbox = RunSandbox("fix04_vqa_reset", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_vqa_stub_render(
        registry,
        [
            {
                "prism_counts": {"overlap": 0, "total": 0},
                "vqa": {
                    "passed": None,
                    "issues": [],
                    "suggested_fix": "",
                    "skipped_reason": "Visual QA transport error: 503 Service Unavailable",
                },
            },
            {
                "prism_counts": {"overlap": 0, "total": 0},
            },
            {
                "prism_counts": {"overlap": 0, "total": 0},
                "vqa": {
                    "passed": True,
                    "issues": [],
                    "suggested_fix": "",
                },
            },
        ],
    )
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "r1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "r2",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "r3",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Attempted finish after fresh render without VQA key.",
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "r4",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "r5",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Completed after verified render.",
                        },
                    )
                ]
            ),
        ]
    )
    loop = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        registry=registry,
        enable_vqa=True,
        persist_episode=False,
    )
    goal = AgentGoal(
        run_id="fix04_vqa_reset",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=8))

    assert result.state.phase == "COMPLETED"
    assert result.state.step_count == 5
    assert result.scene_summary.vqa_passed is True
    assert result.trace["vqa_skipped_reason"] is None
    assert any(r.failure_kind == "vqa_visual" for r in result.state.active_reflexions)


def test_trace_records_subsequent_prompt_and_cached_token_counters(tmp_path: Path) -> None:
    sandbox = RunSandbox("fix06_loop_kv_counters", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_stub_scene_tools(
        registry,
        render_outcomes=[{"ok": True, "prism_counts": {"overlap": 0, "total": 0}}],
    )
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[_tool_call("t1", "compile_axes_plot", _axes_spec_args())],
                prompt_tokens=1_000,
                cached_tokens=200,
                completion_tokens=60,
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "t2",
                        "render_scene_guarded",
                        {
                            "artifact_path": "artifacts/scene_01_compiled.py",
                            "scene_label": "scene_01",
                        },
                    )
                ],
                prompt_tokens=2_500,
                cached_tokens=1_500,
                completion_tokens=50,
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "t3",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Completed scene for KV counter verification.",
                        },
                    )
                ],
                prompt_tokens=3_500,
                cached_tokens=2_700,
                completion_tokens=40,
            ),
        ]
    )
    loop = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        registry=registry,
        persist_episode=False,
    )
    goal = AgentGoal(
        run_id="fix06_loop_kv_counters",
        topic="Quadratic vertex form",
        subject="math",
        grade="10",
        scene_number=1,
        visual_archetype="axes_plot",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=8))

    assert result.state.phase == "COMPLETED"
    expected_prompt = sum(u.prompt_tokens for u in result.state.usage_log[1:])
    expected_cached = sum(u.cached_tokens for u in result.state.usage_log[1:])
    assert expected_prompt == 6_000
    assert expected_cached == 4_200
    assert result.trace["subsequent_prompt_tokens"] == expected_prompt
    assert result.trace["subsequent_cached_tokens"] == expected_cached
    assert result.trace["kv_cache_hit_ratio"] == round(expected_cached / expected_prompt, 4)

    assert result.trace_artifact is not None
    persisted = json.loads(
        sandbox.resolve_path(result.trace_artifact.path).read_text(encoding="utf-8")
    )
    assert persisted["subsequent_prompt_tokens"] == expected_prompt
    assert persisted["subsequent_cached_tokens"] == expected_cached


def test_vqa_outage_does_not_overwrite_prior_vqa_failure_on_same_video(
    tmp_path: Path,
) -> None:
    sandbox = RunSandbox("fix04_path_a_same_video", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_vqa_stub_render(
        registry,
        [
            {
                "prism_counts": {"overlap": 0, "total": 0},
                "vqa": {
                    "passed": False,
                    "issues": ["Label overlaps curve"],
                    "suggested_fix": "Move label above curve",
                },
            },
            {
                "prism_counts": {"overlap": 0, "total": 0},
                "vqa": {
                    "passed": True,
                    "issues": [],
                    "suggested_fix": "",
                },
            },
        ],
    )

    def _stub_vqa_503(
        args: InspectKeyframesVqaArgs,
        sb: RunSandbox,
    ) -> ToolObservation:
        _ = (args, sb)
        return ToolObservation(
            call_id="",
            tool_name="inspect_keyframes_vqa",
            ok=True,
            summary="Visual QA skipped: 503",
            payload={
                "passed": None,
                "issues": [],
                "suggested_fix": "",
                "contact_sheet_path": None,
                "skipped_reason": "Visual QA transport error: 503 Service Unavailable",
            },
        )

    registry.register(
        name="inspect_keyframes_vqa",
        description="Inspect keyframes VQA.",
        args_model=InspectKeyframesVqaArgs,
        handler=_stub_vqa_503,
    )

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "pa1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "pa2",
                        "inspect_keyframes_vqa",
                        {"video_path": "artifacts/scene_01.mp4", "topic": "Hooke's law"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "pa3",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Attempted finish after 503 on already-failed video.",
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "pa4",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "pa5",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Completed after fixing defect and passing VQA.",
                        },
                    )
                ]
            ),
        ]
    )
    loop = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        registry=registry,
        enable_vqa=True,
        persist_episode=False,
    )
    goal = AgentGoal(
        run_id="fix04_path_a_same_video",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=8))

    assert result.state.phase == "COMPLETED"
    assert result.state.step_count == 5
    assert result.scene_summary.vqa_passed is True
    assert result.trace["vqa_skipped_reason"] is None
    assert any(
        r.failure_kind == "vqa_visual" and "Label overlaps curve" in r.root_cause
        for r in result.state.active_reflexions
    )


def test_vqa_outage_on_prism_nonzero_render_cannot_combine_with_earlier_zero_prism_render(
    tmp_path: Path,
) -> None:
    sandbox = RunSandbox("fix04_path_b_cross_render", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    _register_vqa_stub_render(
        registry,
        [
            {
                "prism_counts": {"overlap": 0, "total": 0},
                "vqa": {
                    "passed": False,
                    "issues": ["Formula clipped on right edge"],
                    "suggested_fix": "Reduce font size",
                },
            },
            {
                "prism_counts": {"overlap": 2, "total": 2},
                "violations": ["Text overlap", "Shape overlap"],
            },
            {
                "prism_counts": {"overlap": 0, "total": 0},
                "vqa": {
                    "passed": True,
                    "issues": [],
                    "suggested_fix": "",
                },
            },
        ],
    )

    def _stub_vqa_503(
        args: InspectKeyframesVqaArgs,
        sb: RunSandbox,
    ) -> ToolObservation:
        _ = (args, sb)
        return ToolObservation(
            call_id="",
            tool_name="inspect_keyframes_vqa",
            ok=True,
            summary="Visual QA skipped: 503",
            payload={
                "passed": None,
                "issues": [],
                "suggested_fix": "",
                "contact_sheet_path": None,
                "skipped_reason": "Visual QA transport error: 503 Service Unavailable",
            },
        )

    registry.register(
        name="inspect_keyframes_vqa",
        description="Inspect keyframes VQA.",
        args_model=InspectKeyframesVqaArgs,
        handler=_stub_vqa_503,
    )

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "pb1",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "pb2",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01_v2"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "pb3",
                        "inspect_keyframes_vqa",
                        {"video_path": "artifacts/scene_01_v2.mp4", "topic": "Hooke's law"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "pb4",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01_v2.mp4",
                            "summary": "Attempted finish on PRISM=2 video after 503.",
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "pb5",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Attempted finish on failed VQA video using Render 2 outage.",
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "pb6",
                        "render_scene_guarded",
                        {"code": _clean_manim_script(), "scene_label": "scene_01_v3"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "pb7",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01_v3.mp4",
                            "summary": "Completed after clean render passed VQA.",
                        },
                    )
                ]
            ),
        ]
    )
    loop = AgentLoop(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        registry=registry,
        enable_vqa=True,
        persist_episode=False,
    )
    goal = AgentGoal(
        run_id="fix04_path_b_cross_render",
        topic="Hooke's law",
        subject="physics",
        scene_number=1,
        visual_archetype="geometric_diagram",
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=10))

    assert result.state.phase == "COMPLETED"
    assert result.state.step_count == 7
    assert result.scene_summary.vqa_passed is True
    assert result.scene_summary.video_artifact is not None
    assert result.scene_summary.video_artifact.path == "artifacts/scene_01_v3.mp4"


def test_bootstrap_budget_strict_guarantee_for_long_topic_and_tight_256_token_cap() -> None:
    long_topic = "Isothermal compression of an ideal gas in a piston cylinder " * 68
    assert len(long_topic) >= 3_800
    long_topic_goal = AgentGoal(
        run_id="fix03_long_topic",
        topic=long_topic,
        subject="chemistry",
        grade="11",
        scene_number=1,
        scene_title=None,
        visual_archetype="process_flow",
        visual_instructions="Show piston compression cleanly.",
    )
    long_ledger = ContextLedger(
        system_prompt=SCENE_WORKER_SYSTEM_PROMPT,
        bootstrap_max_tokens=2_000,
    )
    long_ledger.set_bootstrap(
        _build_bootstrap_message(
            long_topic_goal,
            scene_label="scene_01",
            enable_tts=True,
            enable_vqa=True,
            bootstrap_max_tokens=2_000,
        )
    )
    long_slot1 = long_ledger.build_messages()[1]["content"]
    assert estimate_tokens(long_slot1) <= 2_000
    assert "\n...[truncated to bootstrap budget]" not in long_slot1
    long_header, long_json = long_slot1.split("\n\n", 1)
    assert long_header == "[SCENE_TASK]"
    parsed_long = json.loads(long_json)
    assert isinstance(parsed_long["topic"], str)
    assert len(parsed_long["scene_title"]) <= 400

    for include_facts in (False, True):
        tight_goal = _make_heavy_four_beat_goal(include_facts=include_facts)
        tight_ledger = ContextLedger(
            system_prompt=SCENE_WORKER_SYSTEM_PROMPT,
            bootstrap_max_tokens=256,
        )
        tight_ledger.set_bootstrap(
            _build_bootstrap_message(
                tight_goal,
                scene_label="scene_02",
                enable_tts=True,
                enable_vqa=True,
                bootstrap_max_tokens=256,
            )
        )
        tight_slot1 = tight_ledger.build_messages()[1]["content"]
        assert estimate_tokens(tight_slot1) <= 256
        assert "\n...[truncated to bootstrap budget]" not in tight_slot1
        parts = tight_slot1.split("\n\n", 2)
        assert parts[0] == "[SCENE_TASK]"
        parsed_tight = json.loads(parts[1])
        assert isinstance(parsed_tight, dict)









