"""Unit tests for LessonOrchestrator, bounded Scene Workers, AgentRunsDB, and agent_cli."""

from __future__ import annotations

import copy
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from openai.types.chat import ChatCompletionMessageToolCall
from openai.types.chat.chat_completion_message_tool_call import Function
from openai.types.completion_usage import CompletionUsage, PromptTokensDetails

import agent_cli
import tts
import video_stitcher
from agent import LLMConfig
from db import CurriculumChunk
from kindus_agent.llm_client import AgentLLMClient
from kindus_agent.loop import AgentLoopResult
from kindus_agent.memory.episodic import RecallEpisodesResult
from kindus_agent.memory.semantic import SemanticMemory
from kindus_agent.orchestrator import (
    DelegateSceneWorkerArgs,
    LessonOrchestrator,
    ORCHESTRATOR_SYSTEM_PROMPT,
)
from kindus_agent.runs_db import AgentRunsDB
from kindus_agent.tools.registry import RunSandbox
from kindus_agent.types import (
    AgentBudget,
    AgentGoal,
    AgentRunResponse,
    AgentRunState,
    COMPACTION_PINNED_FIELDS,
    SceneArtifactSummary,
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
    prompt_tokens: int = 900,
    cached_tokens: int = 450,
    completion_tokens: int = 120,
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


class _FakeEpisodicMemory:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def recall_episodes(
        self,
        query: str,
        *,
        subject: str | None = None,
        archetype: Any = None,
        top_k: int = 4,
        max_tokens: int = 1_200,
    ) -> RecallEpisodesResult:
        self.calls.append({"query": query, "subject": subject, "archetype": archetype})
        return RecallEpisodesResult(episodes=[], estimated_tokens=0, truncated_count=0)

    def to_tool_observation(
        self,
        call_id: str,
        result: RecallEpisodesResult,
    ) -> ToolObservation:
        return ToolObservation(
            call_id=call_id,
            tool_name="recall_episodes",
            ok=True,
            summary="No matching prior episodes recalled.",
            payload={
                "episodes": [ep.model_dump(mode="json") for ep in result.episodes],
                "estimated_tokens": result.estimated_tokens,
                "truncated_count": result.truncated_count,
            },
        )


def _make_fake_semantic_memory() -> SemanticMemory:
    chunk = CurriculumChunk(
        id=42,
        source_title="OpenStax Chemistry 2e",
        section_heading="9.2 Relating Pressure, Volume, Amount, and Temperature",
        content="Boyle's law states that P1*V1 = P2*V2 at constant temperature and moles.",
        subject="chemistry",
        grade="10",
        score=0.032,
        cosine_sim=0.91,
        filter_tier="subject_grade",
    )
    return SemanticMemory(
        embed_fn=lambda text, mode="query": [0.1] * 768,
        search_fn=lambda **kwargs: [chunk],
    )


def _sample_lesson_plan(num_scenes: int = 3) -> dict[str, Any]:
    archetypes = [
        "two_panel_comparison",
        "axes_plot",
        "particle_motion",
        "process_flow",
    ]
    return {
        "topic": "Boyle's Law P1V1 = P2V2",
        "target_grade": "10",
        "style_guide": {
            "primary_color": "BLUE",
            "secondary_color": "YELLOW",
            "accent_color": "ORANGE",
            "muted_color": "GRAY_B",
            "background_color": "#0F172A",
            "font_family": "DejaVu Sans",
            "title_font_size": 28,
            "caption_font_size": 22,
            "entity_colors": {"gas": "BLUE", "piston": "ORANGE"},
            "notation_conventions": ["P1 V1 = P2 V2"],
        },
        "shared_continuity": {
            "canonical_equations": ["P_1 V_1 = P_2 V_2"],
            "key_values": {"P1": "1 atm", "V1": "4 L", "P2": "2 atm", "V2": "2 L"},
            "axes_range": "V in [1, 5], P in [0, 5]",
            "entity_roles": {"piston": "compresses gas at constant T"},
        },
        "scenes": [
            {
                "scene_number": i,
                "scene_title": f"Boyle Scene {i}",
                "visual_archetype": archetypes[(i - 1) % len(archetypes)],
                "visual_instructions": (
                    f"Show stage {i} of Boyle's law compression clearly inside safe bounds."
                ),
                "caption_summary": f"Scene {i}: P1 V1 equals P2 V2.",
                "narration_script": f"In scene {i}, halving the volume doubles the gas pressure.",
                "transition_note": "Keep constant temperature T.",
                "recommended_primitives": ["make_title", "CaptionManager"],
            }
            for i in range(1, num_scenes + 1)
        ],
    }


def _fake_stitch_videos(
    scene_paths: list[Path],
    output_path: Path,
    has_audio: bool = False,
) -> dict[str, str]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined = b"stitched:" + b"+".join(p.read_bytes() for p in scene_paths)
    output_path.write_bytes(combined)
    info = {"codec": "h264", "pix_fmt": "yuv420p", "duration": "24.0"}
    if has_audio:
        info["audio_codec"] = "aac"
    return info


def _fake_probe_media_streams(media_path: Path) -> dict[str, Any]:
    return {
        "video": {
            "codec_name": "h264",
            "pix_fmt": "yuv420p",
            "width": 854,
            "height": 480,
            "duration": "24.0",
            "r_frame_rate": "15/1",
        },
        "audio": {
            "codec_name": "aac",
            "sample_rate": "24000",
            "channels": 1,
            "duration": "24.0",
        },
    }


def _make_worker_result(
    goal: AgentGoal,
    worker_sandbox: RunSandbox,
    *,
    status: str = "completed",
    error: str | None = None,
) -> AgentLoopResult:
    scene_num = goal.scene_number or 1
    raw_manim_script = (
        "from manim import *\n"
        "class GeneratedScene(Scene):\n"
        "    def construct(self):\n"
        "        self.wait(1)\n"
    )
    worker_sandbox.write_artifact(
        "manim_source",
        f"scene_{scene_num:02d}.py",
        raw_manim_script,
        summary="Worker raw Manim script",
    )
    video_ref = None
    if status == "completed":
        video_ref = worker_sandbox.write_artifact(
            "video_mp4",
            f"scene_{scene_num:02d}.mp4",
            f"mp4-scene-{scene_num}".encode("utf-8"),
            summary=f"Rendered scene {scene_num}",
        )
    state = AgentRunState(
        run_id=goal.run_id,
        phase="COMPLETED" if status == "completed" else "FAILED",
        goal=goal,
        budget=AgentBudget(),
        step_count=3,
        compaction_count=0,
        rag_queries_count=1,
        elapsed_seconds=1.25,
        error=error,
    )
    summary = SceneArtifactSummary(
        scene_number=scene_num,
        scene_title=goal.scene_title or f"Scene {scene_num}",
        visual_archetype=goal.visual_archetype or "process_flow",
        status=status,  # type: ignore[arg-type]
        video_artifact=video_ref,
        duration_seconds=8.0 if status == "completed" else None,
        prism_counts={
            "overlap": 0,
            "out_of_bounds": 0,
            "leakage": 0,
            "occlusion": 0,
            "shape_overlap": 0,
            "total": 0,
        },
        steps_used=3,
        compactions_used=0,
        error=error,
    )
    return AgentLoopResult(
        state=state,
        scene_summary=summary,
        trace={
            "rag_queries_count": 1,
            "kv_cache_hit_ratio": 0.65,
            "wall_seconds": 1.25,
            "episode_id": f"ep_{scene_num}",
            "models_used": ["gemini-3.5-flash-lite"],
            "escalated_steps": 0,
            "raw_source_internal": raw_manim_script,
            "raw_traceback_internal": (
                "Traceback (most recent call last):\n"
                '  File "scene.py", line 4, in construct\n'
                "ValueError: internal worker detail"
            ),
        },
    )


def test_grounding_guard_blocks_delegation_before_search_then_completes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch_videos)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)
    monkeypatch.setattr(tts, "is_tts_available", lambda: False)

    plan = _sample_lesson_plan(num_scenes=3)
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[_tool_call("c1", "delegate_scene_worker", {"lesson_plan": plan})],
                prompt_tokens=850,
                cached_tokens=0,
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c2",
                        "search_curriculum",
                        {"query": "Boyle's Law P1V1 = P2V2", "subject": "chemistry", "grade": "10"},
                    ),
                    _tool_call(
                        "c3",
                        "recall_episodes",
                        {"query": "Boyle's Law", "subject": "chemistry"},
                    ),
                ],
                prompt_tokens=1_200,
                cached_tokens=700,
            ),
            _fake_completion(
                tool_calls=[_tool_call("c4", "delegate_scene_worker", {"lesson_plan": plan})],
                prompt_tokens=1_600,
                cached_tokens=1_000,
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c5",
                        "stitch_lesson",
                        {
                            "scene_paths": [
                                "artifacts/scene_01.mp4",
                                "artifacts/scene_02.mp4",
                                "artifacts/scene_03.mp4",
                            ],
                            "output_name": "lesson.mp4",
                            "has_audio": False,
                        },
                    )
                ],
                prompt_tokens=2_000,
                cached_tokens=1_400,
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c6",
                        "finish_lesson",
                        {
                            "video_path": "artifacts/lesson.mp4",
                            "summary": "Completed 3-scene Boyle's Law lesson.",
                        },
                    )
                ],
                prompt_tokens=2_200,
                cached_tokens=1_600,
            ),
        ]
    )
    llm_client = AgentLLMClient(_make_llm_config(), client=scripted)
    runs_dir = tmp_path / "runs"
    videos_dir = tmp_path / "videos"

    orchestrator = LessonOrchestrator(
        llm_client=llm_client,
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),  # type: ignore[arg-type]
        runs_base_dir=runs_dir,
        videos_dir=videos_dir,
        max_concurrency=2,
        enable_tts=False,
        worker_runner=lambda goal, sb: _make_worker_result(goal, sb),
    )

    result = orchestrator.run(
        "Boyle's Law P1V1 = P2V2",
        subject="chemistry",
        grade="10",
        run_id="run_ground01",
    )

    assert result.response.status == "completed"
    assert result.response.video_url == "/agent/videos/run_ground01.mp4"
    published_mp4 = videos_dir / "run_ground01.mp4"
    assert published_mp4.exists()
    assert result.video_path == str(published_mp4.resolve())
    assert published_mp4.read_bytes() == b"stitched:mp4-scene-1+mp4-scene-2+mp4-scene-3"

    first_step_obs = result.trace["steps"][0]["observations"][0]
    assert first_step_obs["tool_name"] == "delegate_scene_worker"
    assert first_step_obs["ok"] is False
    assert first_step_obs["error_code"] == "grounding_required"

    assert result.trace["rag_queries_count"] == 1
    assert result.trace["episode_recalls"] == 1
    assert result.trace["max_orchestrator_prompt_tokens"] <= 24_000
    assert result.trace["orchestrator_compactions"] <= 2
    assert result.trace["slot0_sha256_drift_count"] == 0
    assert len(result.trace["retrieved_sources"]) == 1
    assert len(result.trace["worker_traces"]) == 3
    assert result.response.telemetry["rag_queries_count"] == 1
    assert result.response.telemetry["prism_total"] == 0

    exported_tool_names = sorted(
        t["function"]["name"] for t in scripted.recorded_requests[0]["tools"]
    )
    assert exported_tool_names == [
        "delegate_scene_worker",
        "finish_lesson",
        "recall_episodes",
        "search_curriculum",
        "stitch_lesson",
    ]
    for forbidden in (
        "render_scene_guarded",
        "validate_scene_code",
        "compile_axes_plot",
        "get_layout_skeleton",
        "inspect_manim_api",
    ):
        assert forbidden not in exported_tool_names

    assert "run_ground01" not in ORCHESTRATOR_SYSTEM_PROMPT
    assert scripted.recorded_requests[0]["model"] == "gemini-helium"
    assert result.trace["models_used"] == ["gemini-helium"]
    assert result.response.telemetry["models_used"] == ["gemini-helium"]
    assert all(wt["models_used"] == ["gemini-3.5-flash-lite"] for wt in result.trace["worker_traces"])
    assert all(wt["escalated_steps"] == 0 for wt in result.trace["worker_traces"])


def test_bounded_concurrency_caps_at_two_for_four_scenes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch_videos)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)
    monkeypatch.setattr(tts, "is_tts_available", lambda: False)

    plan = _sample_lesson_plan(num_scenes=4)
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "search_curriculum",
                        {"query": "Boyle's Law", "subject": "chemistry", "grade": "10"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[_tool_call("c2", "delegate_scene_worker", {"lesson_plan": plan})]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c3",
                        "stitch_lesson",
                        {
                            "scene_paths": [
                                "artifacts/scene_01.mp4",
                                "artifacts/scene_02.mp4",
                                "artifacts/scene_03.mp4",
                                "artifacts/scene_04.mp4",
                            ],
                            "has_audio": False,
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c4",
                        "finish_lesson",
                        {"video_path": "artifacts/lesson.mp4", "summary": "4 scenes stitched."},
                    )
                ]
            ),
        ]
    )

    lock = threading.Lock()
    active = 0
    observed_peak = 0
    both_started = threading.Event()

    def _slow_worker(goal: AgentGoal, sb: RunSandbox) -> AgentLoopResult:
        nonlocal active, observed_peak
        with lock:
            active += 1
            if active > observed_peak:
                observed_peak = active
            if active >= 2:
                both_started.set()
        both_started.wait(timeout=1.5)
        time.sleep(0.08)
        try:
            return _make_worker_result(goal, sb)
        finally:
            with lock:
                active -= 1

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),  # type: ignore[arg-type]
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        max_concurrency=2,
        enable_tts=False,
        worker_runner=_slow_worker,
    )
    result = orchestrator.run("Boyle's Law", subject="chemistry", grade="10", run_id="run_conc04")

    assert result.response.status == "completed"
    assert observed_peak == 2
    assert result.trace["peak_concurrent_workers"] == 2
    assert result.response.telemetry["peak_concurrent_workers"] == 2
    assert [s.scene_number for s in result.response.scenes] == [1, 2, 3, 4]


def test_strict_context_isolation_excludes_manim_code_and_tracebacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch_videos)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)
    monkeypatch.setattr(tts, "is_tts_available", lambda: False)

    plan = _sample_lesson_plan(num_scenes=3)
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call("c1", "search_curriculum", {"query": "Boyle's Law", "subject": "chemistry"})
                ]
            ),
            _fake_completion(
                tool_calls=[_tool_call("c2", "delegate_scene_worker", {"lesson_plan": plan})]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c3",
                        "stitch_lesson",
                        {
                            "scene_paths": ["artifacts/scene_01.mp4", "artifacts/scene_03.mp4"],
                            "has_audio": False,
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c4",
                        "finish_lesson",
                        {"video_path": "artifacts/lesson.mp4", "summary": "Completed available scenes."},
                    )
                ]
            ),
        ]
    )

    def _noisy_worker(goal: AgentGoal, sb: RunSandbox) -> AgentLoopResult:
        if goal.scene_number == 2:
            return _make_worker_result(
                goal,
                sb,
                status="failed",
                error=(
                    "Traceback (most recent call last):\n"
                    '  File "scene_02.py", line 12, in construct\n'
                    "from manim import *; class GeneratedScene(Scene): pass\n"
                    "RuntimeError: boom"
                ),
            )
        return _make_worker_result(goal, sb)

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),  # type: ignore[arg-type]
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        enable_tts=False,
        worker_runner=_noisy_worker,
    )
    result = orchestrator.run("Boyle's Law", subject="chemistry", run_id="run_iso01")

    serialized_messages = json.dumps(result.orchestrator_messages, ensure_ascii=False)
    assert "class GeneratedScene" not in serialized_messages
    assert "from manim import" not in serialized_messages
    assert "Traceback (most recent call last)" not in serialized_messages


def test_deterministic_tts_muxing_inside_delegate_scene_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stitch_calls: list[dict[str, Any]] = []

    def _recording_stitch(scene_paths: list[Path], output_path: Path, has_audio: bool = False) -> dict[str, str]:
        stitch_calls.append({"paths": [p.name for p in scene_paths], "has_audio": has_audio})
        return _fake_stitch_videos(scene_paths, output_path, has_audio=has_audio)

    def _fake_synth(text: str, out_wav: Path, voice: str | None = None, speed: float | None = None) -> float:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(b"RIFF-WAV")
        return 6.5

    def _fake_mux(video_path: Path, audio_path: Path, out_mp4: Path, tail_pad_seconds: float = 0.35) -> dict[str, Any]:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(video_path.read_bytes() + b"+aac")
        return {
            "video": {"codec_name": "h264", "duration": "6.85"},
            "audio": {"codec_name": "aac", "sample_rate": "24000", "channels": 1},
        }

    monkeypatch.setattr(tts, "is_tts_available", lambda: True)
    monkeypatch.setattr(tts, "synthesize_scene_audio", _fake_synth)
    monkeypatch.setattr(video_stitcher, "mux_scene_audio", _fake_mux)
    monkeypatch.setattr(video_stitcher, "stitch_videos", _recording_stitch)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)

    plan = _sample_lesson_plan(num_scenes=3)
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call("c1", "search_curriculum", {"query": "Boyle's Law", "subject": "chemistry"})
                ]
            ),
            _fake_completion(
                tool_calls=[_tool_call("c2", "delegate_scene_worker", {"lesson_plan": plan})]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c3",
                        "stitch_lesson",
                        {
                            "scene_paths": [
                                "artifacts/scene_01_muxed.mp4",
                                "artifacts/scene_02_muxed.mp4",
                                "artifacts/scene_03_muxed.mp4",
                            ],
                            "has_audio": True,
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c4",
                        "finish_lesson",
                        {"video_path": "artifacts/lesson.mp4", "summary": "Muxed lesson complete."},
                    )
                ]
            ),
        ]
    )

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),  # type: ignore[arg-type]
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        enable_tts=True,
        worker_runner=lambda goal, sb: _make_worker_result(goal, sb),
    )
    result = orchestrator.run("Boyle's Law", subject="chemistry", run_id="run_tts01")

    assert result.response.status == "completed"
    assert len(result.response.scenes) == 3
    for idx, scene in enumerate(result.response.scenes, start=1):
        assert scene.video_artifact is not None
        assert scene.video_artifact.path == f"artifacts/scene_{idx:02d}_muxed.mp4"
        assert scene.audio_artifact is not None
        assert scene.audio_artifact.path == f"artifacts/scene_{idx:02d}.wav"
        assert scene.duration_seconds == 6.85
    assert stitch_calls == [
        {
            "paths": ["scene_01_muxed.mp4", "scene_02_muxed.mp4", "scene_03_muxed.mp4"],
            "has_audio": True,
        }
    ]


def test_agent_runs_db_upsert_and_read_roundtrip() -> None:
    store: dict[str, tuple[Any, ...]] = {}
    executed_sql: list[str] = []

    class _FakeCursor:
        def __init__(self) -> None:
            self._rows: list[tuple[Any, ...]] = []

        def __enter__(self) -> "_FakeCursor":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            executed_sql.append(sql)
            normalized = " ".join(sql.split()).upper()
            if normalized.startswith("CREATE TABLE"):
                return
            if normalized.startswith("INSERT INTO AGENT_RUNS"):
                run_id = params[0]
                existing = store.get(run_id)
                video_url = params[7] if params[7] is not None else (existing[7] if existing else None)
                video_path = params[8] if params[8] is not None else (existing[8] if existing else None)
                trace_json = params[12] if params[15] else (existing[12] if existing else "{}")
                store[run_id] = (
                    params[0],
                    params[1],
                    params[2],
                    params[3],
                    params[4],
                    params[5],
                    params[6],
                    video_url,
                    video_path,
                    params[9],
                    params[10],
                    params[11],
                    trace_json,
                    existing[13] if existing else params[13],
                    params[14],
                )
            elif "WHERE RUN_ID = %S" in normalized:
                row = store.get(params[0])
                self._rows = [row] if row is not None else []
            elif "ORDER BY CREATED_AT DESC" in normalized:
                self._rows = list(store.values())[: params[0]]

        def fetchone(self) -> tuple[Any, ...] | None:
            return self._rows[0] if self._rows else None

        def fetchall(self) -> list[tuple[Any, ...]]:
            return list(self._rows)

    class _FakeConn:
        def __enter__(self) -> "_FakeConn":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

        def commit(self) -> None:
            return None

    runs_db = AgentRunsDB(conn_factory=_FakeConn)
    runs_db.init_schema()
    assert any("CREATE TABLE IF NOT EXISTS agent_runs" in sql for sql in executed_sql)
    assert not any("jobs" in sql.lower() or "curriculum_chunks" in sql.lower() for sql in executed_sql)

    initial = AgentRunResponse(
        run_id="r1",
        topic="Boyle's Law",
        subject="chemistry",
        grade="10",
        status="queued",
        provider="gemini",
        model="gemini-3.5-flash-lite",
        created_at="2026-12-25T10:00:00+00:00",
        updated_at="2026-12-25T10:00:00+00:00",
    )
    runs_db.save_run(initial)
    completed = initial.model_copy(
        update={
            "status": "completed",
            "video_url": "/agent/videos/r1.mp4",
            "telemetry": {"rag_queries_count": 2},
            "updated_at": "2026-12-25T10:01:00+00:00",
        }
    )
    runs_db.save_run(
        completed,
        video_path="/tmp/r1.mp4",
        trace={"run_id": "r1", "rag_queries_count": 2},
    )

    loaded = runs_db.get_run("r1")
    assert loaded is not None
    assert loaded.status == "completed"
    assert loaded.telemetry["rag_queries_count"] == 2

    record = runs_db.get_run_record("r1")
    assert record is not None
    assert record["video_path"] == "/tmp/r1.mp4"
    assert record["trace"]["rag_queries_count"] == 2
    assert len(runs_db.list_runs()) == 1


def test_agent_cli_no_db_json_output(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    fake_response = AgentRunResponse(
        run_id="cli01",
        topic="Ohm's Law",
        subject="physics",
        grade="10",
        status="completed",
        provider="gemini",
        model="gemini-3.5-flash-lite",
        created_at="2026-12-25T10:00:00+00:00",
        updated_at="2026-12-25T10:01:00+00:00",
        video_url="/agent/videos/cli01.mp4",
        telemetry={
            "rag_queries_count": 1,
            "prism_total": 0,
            "kv_cache_hit_ratio": 0.72,
            "wall_seconds": 12.3,
        },
    )
    fake_result = SimpleNamespace(
        response=fake_response,
        video_path=str(tmp_path / "cli01.mp4"),
        trace={"run_id": "cli01", "rag_queries_count": 1},
    )

    with (
        patch("agent_cli.resolve_llm_config", return_value=_make_llm_config()),
        patch("agent_cli.LessonOrchestrator.run", return_value=fake_result),
    ):
        exit_code = agent_cli.main(
            [
                "--topic",
                "Ohm's Law",
                "--subject",
                "physics",
                "--grade",
                "10",
                "--no-tts",
                "--no-db",
                "--json",
                "--runs-dir",
                str(tmp_path / "runs"),
                "--videos-dir",
                str(tmp_path / "videos"),
            ]
        )

    assert exit_code == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["run"]["run_id"] == "cli01"
    assert parsed["trace"]["rag_queries_count"] == 1


def test_retry_scenes_reuses_completed_scenes_and_runs_only_failed_scene(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch_videos)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)
    monkeypatch.setattr(tts, "is_tts_available", lambda: False)

    with pytest.raises(ValueError, match="Provide either lesson_plan or retry_scenes"):
        DelegateSceneWorkerArgs()

    plan = _sample_lesson_plan(num_scenes=3)
    scene_2_retry = dict(plan["scenes"][1])
    scene_2_retry["visual_instructions"] = "Use clean Axes.plot with safe bounds."

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "search_curriculum",
                        {"query": "Boyle's Law P1V1 = P2V2", "subject": "chemistry", "grade": "10"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[_tool_call("c2", "delegate_scene_worker", {"lesson_plan": plan})]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c3",
                        "delegate_scene_worker",
                        {"retry_scenes": [scene_2_retry]},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c4",
                        "stitch_lesson",
                        {
                            "scene_paths": [
                                "artifacts/scene_01.mp4",
                                "artifacts/scene_02.mp4",
                                "artifacts/scene_03.mp4",
                            ],
                            "output_name": "lesson.mp4",
                            "has_audio": False,
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c5",
                        "finish_lesson",
                        {
                            "video_path": "artifacts/lesson.mp4",
                            "summary": "Completed 3-scene lesson after single-scene retry.",
                        },
                    )
                ]
            ),
        ]
    )

    call_lock = threading.Lock()
    invoked_scenes: list[int] = []
    retry_goals: list[AgentGoal] = []
    scene_2_attempts = 0

    def _flaky_scene_2_worker(goal: AgentGoal, sb: RunSandbox) -> AgentLoopResult:
        nonlocal scene_2_attempts
        with call_lock:
            invoked_scenes.append(goal.scene_number or 0)
            if goal.scene_number == 2:
                scene_2_attempts += 1
                attempt = scene_2_attempts
                if attempt == 2:
                    retry_goals.append(goal)
            else:
                attempt = 1
        if goal.scene_number == 2 and attempt == 1:
            return _make_worker_result(goal, sb, status="failed", error="AttributeError: bad Axes method")
        return _make_worker_result(goal, sb)

    videos_dir = tmp_path / "videos"
    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),  # type: ignore[arg-type]
        runs_base_dir=tmp_path / "runs",
        videos_dir=videos_dir,
        max_concurrency=2,
        enable_tts=False,
        worker_runner=_flaky_scene_2_worker,
    )
    result = orchestrator.run(
        "Boyle's Law P1V1 = P2V2",
        subject="chemistry",
        grade="10",
        run_id="run_retry01",
    )

    assert result.response.status == "completed"
    assert len(invoked_scenes) == 4
    assert invoked_scenes.count(1) == 1
    assert invoked_scenes.count(2) == 2
    assert invoked_scenes.count(3) == 1
    assert invoked_scenes[-1] == 2

    assert len(retry_goals) == 1
    assert retry_goals[0].topic == plan["topic"]
    assert retry_goals[0].style_guide.background_color == "#0F172A"
    assert retry_goals[0].shared_continuity.canonical_equations == ["P_1 V_1 = P_2 V_2"]
    assert "Boyle's law" in retry_goals[0].curriculum_facts

    first_delegate_obs = result.trace["steps"][1]["observations"][0]
    assert first_delegate_obs["ok"] is False
    assert "delegate_scene_worker(retry_scenes=[...])" in first_delegate_obs["summary"]

    second_delegate_obs = result.trace["steps"][2]["observations"][0]
    assert second_delegate_obs["ok"] is True
    assert "Reused 2 completed scene(s): 1, 3" in second_delegate_obs["summary"]

    tool_messages = [m for m in result.orchestrator_messages if m.get("role") == "tool"]
    retry_tool_payload = json.loads(tool_messages[2]["content"])["payload"]
    assert retry_tool_payload["completed_scene_paths"] == [
        "artifacts/scene_01.mp4",
        "artifacts/scene_02.mp4",
        "artifacts/scene_03.mp4",
    ]
    assert retry_tool_payload["skipped_completed_scenes"] == [1, 3]

    assert [s.scene_number for s in result.response.scenes] == [1, 2, 3]
    assert all(s.status == "completed" for s in result.response.scenes)
    assert (videos_dir / "run_retry01.mp4").read_bytes() == (
        b"stitched:mp4-scene-1+mp4-scene-2+mp4-scene-3"
    )


def test_redelegating_lesson_plan_skips_already_completed_scenes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch_videos)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)
    monkeypatch.setattr(tts, "is_tts_available", lambda: False)

    plan = _sample_lesson_plan(num_scenes=3)
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "search_curriculum",
                        {"query": "Boyle's Law", "subject": "chemistry", "grade": "10"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[_tool_call("c2", "delegate_scene_worker", {"lesson_plan": plan})]
            ),
            _fake_completion(
                tool_calls=[_tool_call("c3", "delegate_scene_worker", {"lesson_plan": plan})]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c4",
                        "stitch_lesson",
                        {
                            "scene_paths": [
                                "artifacts/scene_01.mp4",
                                "artifacts/scene_02.mp4",
                                "artifacts/scene_03.mp4",
                            ],
                            "output_name": "lesson.mp4",
                            "has_audio": False,
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c5",
                        "finish_lesson",
                        {
                            "video_path": "artifacts/lesson.mp4",
                            "summary": "Completed lesson after skipping already-completed scenes.",
                        },
                    )
                ]
            ),
        ]
    )

    call_lock = threading.Lock()
    invoked_scenes: list[int] = []
    scene_2_attempts = 0

    def _flaky_scene_2_worker(goal: AgentGoal, sb: RunSandbox) -> AgentLoopResult:
        nonlocal scene_2_attempts
        with call_lock:
            invoked_scenes.append(goal.scene_number or 0)
            if goal.scene_number == 2:
                scene_2_attempts += 1
                attempt = scene_2_attempts
            else:
                attempt = 1
        if goal.scene_number == 2 and attempt == 1:
            return _make_worker_result(goal, sb, status="failed", error="RuntimeError: transient")
        return _make_worker_result(goal, sb)

    videos_dir = tmp_path / "videos"
    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),  # type: ignore[arg-type]
        runs_base_dir=tmp_path / "runs",
        videos_dir=videos_dir,
        max_concurrency=2,
        enable_tts=False,
        worker_runner=_flaky_scene_2_worker,
    )
    result = orchestrator.run(
        "Boyle's Law",
        subject="chemistry",
        grade="10",
        run_id="run_skip01",
    )

    assert result.response.status == "completed"
    assert len(invoked_scenes) == 4
    assert invoked_scenes.count(1) == 1
    assert invoked_scenes.count(2) == 2
    assert invoked_scenes.count(3) == 1
    assert invoked_scenes[-1] == 2

    tool_messages = [m for m in result.orchestrator_messages if m.get("role") == "tool"]
    second_payload = json.loads(tool_messages[2]["content"])["payload"]
    assert second_payload["skipped_completed_scenes"] == [1, 3]
    assert second_payload["completed_scene_paths"] == [
        "artifacts/scene_01.mp4",
        "artifacts/scene_02.mp4",
        "artifacts/scene_03.mp4",
    ]
    assert (videos_dir / "run_skip01.mp4").read_bytes() == (
        b"stitched:mp4-scene-1+mp4-scene-2+mp4-scene-3"
    )


def test_orchestrator_defaults_to_planner_model_chain_and_propagates_worker_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch_videos)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)
    monkeypatch.setattr(tts, "is_tts_available", lambda: False)

    plan = _sample_lesson_plan(num_scenes=3)
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call("c1", "search_curriculum", {"query": "Boyle's Law", "subject": "chemistry"})
                ]
            ),
            _fake_completion(
                tool_calls=[_tool_call("c2", "delegate_scene_worker", {"lesson_plan": plan})]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c3",
                        "stitch_lesson",
                        {
                            "scene_paths": [
                                "artifacts/scene_01.mp4",
                                "artifacts/scene_02.mp4",
                                "artifacts/scene_03.mp4",
                            ],
                            "has_audio": False,
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c4",
                        "finish_lesson",
                        {"video_path": "artifacts/lesson.mp4", "summary": "Done."},
                    )
                ]
            ),
        ]
    )

    def _escalated_worker(goal: AgentGoal, sb: RunSandbox) -> AgentLoopResult:
        res = _make_worker_result(goal, sb)
        res.trace["models_used"] = ["gemini-3.5-flash-lite", "gemini-helium"]
        res.trace["escalated_steps"] = 2
        return res

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),  # type: ignore[arg-type]
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        enable_tts=False,
        worker_runner=_escalated_worker,
    )
    assert orchestrator._effective_model_candidates() == [
        "gemini-helium",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]
    result = orchestrator.run("Boyle's Law", subject="chemistry", grade="10", run_id="run_route01")

    assert result.response.status == "completed"
    assert [req["model"] for req in scripted.recorded_requests] == ["gemini-helium"] * 4
    assert result.trace["models_used"] == ["gemini-helium"]
    assert result.response.telemetry["models_used"] == ["gemini-helium"]
    assert result.trace["worker_traces"][0]["models_used"] == [
        "gemini-3.5-flash-lite",
        "gemini-helium",
    ]
    assert result.trace["worker_traces"][0]["escalated_steps"] == 2
    assert result.trace["worker_traces"][0]["scene_badge"] == "Scene 1 / 3"
    assert result.trace["worker_traces"][1]["scene_badge"] == "Scene 2 / 3"
    assert result.trace["worker_traces"][2]["scene_badge"] == "Scene 3 / 3"


def test_orchestrator_forwards_scene_badge_and_frontier_cap_to_default_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch_videos)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)
    monkeypatch.setattr(tts, "is_tts_available", lambda: False)

    captured_worker_configs: list[dict[str, Any]] = []

    class _CapturingAgentLoop:
        def __init__(self, **kwargs: Any) -> None:
            captured_worker_configs.append(
                {
                    "max_frontier_calls_per_scene": kwargs.get("max_frontier_calls_per_scene"),
                    "scene_badge": kwargs.get("scene_badge"),
                    "tool_names": kwargs["registry"].tool_names(),
                }
            )
            self._sandbox = kwargs["registry"].sandbox

        def run(self, goal: AgentGoal, budget: AgentBudget | None = None) -> AgentLoopResult:
            _ = budget
            res = _make_worker_result(goal, self._sandbox)
            res.trace["frontier_calls_used"] = 1
            return res

    monkeypatch.setattr("kindus_agent.orchestrator.AgentLoop", _CapturingAgentLoop)

    plan = _sample_lesson_plan(num_scenes=3)
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "search_curriculum",
                        {"query": "Boyle's Law", "subject": "chemistry", "grade": "10"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[_tool_call("c2", "delegate_scene_worker", {"lesson_plan": plan})]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c3",
                        "stitch_lesson",
                        {
                            "scene_paths": [
                                "artifacts/scene_01.mp4",
                                "artifacts/scene_02.mp4",
                                "artifacts/scene_03.mp4",
                            ],
                            "has_audio": False,
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c4",
                        "finish_lesson",
                        {"video_path": "artifacts/lesson.mp4", "summary": "Done."},
                    )
                ]
            ),
        ]
    )

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),  # type: ignore[arg-type]
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        max_concurrency=1,
        enable_tts=False,
        max_frontier_calls_per_scene=2,
    )
    result = orchestrator.run(
        "Boyle's Law",
        subject="chemistry",
        grade="10",
        run_id="run_badge01",
    )

    assert result.response.status == "completed"
    assert [
        {
            "max_frontier_calls_per_scene": cfg["max_frontier_calls_per_scene"],
            "scene_badge": cfg["scene_badge"],
        }
        for cfg in captured_worker_configs
    ] == [
        {"max_frontier_calls_per_scene": 2, "scene_badge": "Scene 1 / 3"},
        {"max_frontier_calls_per_scene": 2, "scene_badge": "Scene 2 / 3"},
        {"max_frontier_calls_per_scene": 2, "scene_badge": "Scene 3 / 3"},
    ]
    assert all("validate_scene_code" not in cfg["tool_names"] for cfg in captured_worker_configs)
    assert [wt["scene_badge"] for wt in result.trace["worker_traces"]] == [
        "Scene 1 / 3",
        "Scene 2 / 3",
        "Scene 3 / 3",
    ]
    assert [wt["frontier_calls_used"] for wt in result.trace["worker_traces"]] == [1, 1, 1]


def test_orchestrator_auto_stitches_when_wall_budget_expires_after_all_scenes_complete(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import kindus_agent.orchestrator as orchestrator_mod

    plan = _sample_lesson_plan(3)
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "search_curriculum",
                        {"query": "Boyle's Law", "subject": "chemistry", "grade": "10"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c2",
                        "delegate_scene_worker",
                        {"lesson_plan": plan},
                    )
                ]
            ),
        ]
    )

    wall_clock = [0.0]

    def _worker_runner(goal, sandbox):
        res = _make_worker_result(goal, sandbox)
        if goal.scene_number == 3:
            wall_clock[0] = 950.0
        return res

    captured_scene_paths: list[list[str]] = []

    def _fake_stitch(args, sandbox):
        captured_scene_paths.append(list(args.scene_paths))
        out = sandbox.resolve_path("artifacts/lesson.mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"stitched-all-3")
        return ToolObservation(
            call_id="auto_stitch",
            tool_name="stitch_lesson",
            ok=True,
            summary="Stitched 3 scenes",
            payload={"video_path": "artifacts/lesson.mp4", "has_audio": args.has_audio},
        )

    monkeypatch.setattr(orchestrator_mod, "_handle_stitch_lesson", _fake_stitch)
    monkeypatch.setattr(orchestrator_mod.time, "monotonic", lambda: wall_clock[0])

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),  # type: ignore[arg-type]
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        max_concurrency=1,
        max_wall_seconds=900.0,
        enable_tts=False,
        worker_runner=_worker_runner,
    )
    result = orchestrator.run("Boyle's Law", subject="chemistry", grade="10", run_id="run_wall_auto")
    assert result.response.status == "completed"
    assert result.response.error is None
    assert result.video_path is not None
    assert Path(result.video_path).read_bytes() == b"stitched-all-3"
    assert captured_scene_paths == [
        ["artifacts/scene_01.mp4", "artifacts/scene_02.mp4", "artifacts/scene_03.mp4"]
    ]


def test_orchestrator_forwards_continuity_ledger_and_prior_scenes_across_initial_and_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch_videos)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)
    monkeypatch.setattr(tts, "is_tts_available", lambda: False)

    plan = _sample_lesson_plan(num_scenes=3)
    plan["scenes"][0]["transition_note"] = "Establish 1 atm at 4 L before compressing."
    plan["scenes"][0]["recommended_primitives"] = ["make_card", "Arrow"]
    plan["scenes"][1]["transition_note"] = "Plot the 1 atm -> 2 atm isotherm from Scene 1."
    plan["scenes"][1]["recommended_primitives"] = ["Axes", "Dot"]
    plan["scenes"][2]["transition_note"] = "Connect molecular collisions to Scene 2's 2 atm point."
    plan["scenes"][2]["recommended_primitives"] = ["VGroup", "Dot"]

    scene_2_retry = dict(plan["scenes"][1])
    scene_2_retry["transition_note"] = "Retry: preserve 1 atm/4 L -> 2 atm/2 L isotherm."

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "search_curriculum",
                        {"query": "Boyle's Law P1V1 = P2V2", "subject": "chemistry", "grade": "10"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[_tool_call("c2", "delegate_scene_worker", {"lesson_plan": plan})]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call("c3", "delegate_scene_worker", {"retry_scenes": [scene_2_retry]})
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c4",
                        "stitch_lesson",
                        {
                            "scene_paths": [
                                "artifacts/scene_01.mp4",
                                "artifacts/scene_02.mp4",
                                "artifacts/scene_03.mp4",
                            ],
                            "output_name": "lesson.mp4",
                            "has_audio": False,
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c5",
                        "finish_lesson",
                        {
                            "video_path": "artifacts/lesson.mp4",
                            "summary": "Completed 3-scene continuity lesson.",
                        },
                    )
                ]
            ),
        ]
    )

    captured_goals: list[tuple[int, int, AgentGoal]] = []
    attempts: dict[int, int] = {}
    lock = threading.Lock()

    def _recording_worker(goal: AgentGoal, sb: RunSandbox) -> AgentLoopResult:
        scene_num = goal.scene_number or 0
        with lock:
            attempt = attempts.get(scene_num, 0) + 1
            attempts[scene_num] = attempt
            captured_goals.append((scene_num, attempt, goal))
        if scene_num == 2 and attempt == 1:
            return _make_worker_result(goal, sb, status="failed", error="RuntimeError: retry me")
        res = _make_worker_result(goal, sb)
        if scene_num == 1:
            res = res.model_copy(
                update={
                    "state": res.state.model_copy(
                        update={"final_summary": "Showed initial 4 L volume at 1 atm."}
                    )
                }
            )
        return res

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),  # type: ignore[arg-type]
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        max_concurrency=2,
        enable_tts=False,
        worker_runner=_recording_worker,
    )
    result = orchestrator.run(
        "Boyle's Law P1V1 = P2V2",
        subject="chemistry",
        grade="10",
        run_id="run_cont01",
    )

    assert result.response.status == "completed"
    goals_by_key = {(scene_num, attempt): g for scene_num, attempt, g in captured_goals}

    g1 = goals_by_key[(1, 1)]
    assert g1.total_scenes == 3
    assert g1.prior_scenes == []
    assert g1.transition_note == "Establish 1 atm at 4 L before compressing."
    assert g1.recommended_primitives == ["make_card", "Arrow"]

    g2_initial = goals_by_key[(2, 1)]
    assert g2_initial.total_scenes == 3
    assert g2_initial.prior_scenes == ["Scene 1 (Boyle Scene 1): Scene 1: P1 V1 equals P2 V2."]
    assert g2_initial.transition_note == "Plot the 1 atm -> 2 atm isotherm from Scene 1."
    assert g2_initial.recommended_primitives == ["Axes", "Dot"]

    g3 = goals_by_key[(3, 1)]
    assert g3.total_scenes == 3
    assert g3.prior_scenes == [
        "Scene 1 (Boyle Scene 1): Scene 1: P1 V1 equals P2 V2.",
        "Scene 2 (Boyle Scene 2): Scene 2: P1 V1 equals P2 V2.",
    ]
    assert g3.transition_note == "Connect molecular collisions to Scene 2's 2 atm point."
    assert g3.recommended_primitives == ["VGroup", "Dot"]

    g2_retry = goals_by_key[(2, 2)]
    assert g2_retry.total_scenes == 3
    assert g2_retry.prior_scenes == ["Scene 1 (Boyle Scene 1): Showed initial 4 L volume at 1 atm."]
    assert g2_retry.transition_note == "Retry: preserve 1 atm/4 L -> 2 atm/2 L isotherm."
    assert g2_retry.recommended_primitives == ["Axes", "Dot"]

    assert "worked example" in ORCHESTRATOR_SYSTEM_PROMPT.lower()
    assert "transition_note" in ORCHESTRATOR_SYSTEM_PROMPT


def test_orchestrator_defaults_enable_vqa_true_and_forwards_to_tools_and_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import main as main_mod
    import kindus_agent.orchestrator as orch_mod

    sentinel_vqa_client = object()
    llm_client = AgentLLMClient(_make_llm_config(), client=_ScriptedOpenAIClient([]))
    orchestrator = LessonOrchestrator(
        llm_client=llm_client,
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        vqa_client=sentinel_vqa_client,
    )
    assert orchestrator.enable_vqa is True

    manim_calls: list[dict[str, Any]] = []
    loop_calls: list[dict[str, Any]] = []

    real_register_manim = orch_mod.register_manim_tools

    def _spy_register_manim(registry: Any, **kwargs: Any) -> None:
        manim_calls.append(dict(kwargs))
        real_register_manim(registry, **kwargs)

    class _SpyAgentLoop:
        def __init__(self, **kwargs: Any) -> None:
            loop_calls.append(dict(kwargs))
            self._sandbox = kwargs["registry"].sandbox

        def run(self, goal: AgentGoal, budget: AgentBudget | None = None) -> AgentLoopResult:
            _ = budget
            return _make_worker_result(goal, self._sandbox)

    monkeypatch.setattr(orch_mod, "register_manim_tools", _spy_register_manim)
    monkeypatch.setattr(orch_mod, "AgentLoop", _SpyAgentLoop)

    worker_sb = RunSandbox("worker_vqa_check", base_dir=tmp_path / "workers")
    goal = AgentGoal(
        run_id="r_vqa_fwd",
        topic="Boyle's Law",
        subject="chemistry",
        scene_number=1,
        scene_title="Inverse Pressure-Volume",
        visual_archetype="axes_plot",
    )
    orchestrator._run_default_worker(goal, worker_sb)

    assert len(manim_calls) == 1
    assert manim_calls[0]["enable_vqa"] is True
    assert manim_calls[0]["vqa_client"] is sentinel_vqa_client
    assert len(loop_calls) == 1
    assert loop_calls[0]["enable_vqa"] is True

    assert "finish_lesson" in ORCHESTRATOR_SYSTEM_PROMPT
    assert "underscore" in ORCHESTRATOR_SYSTEM_PROMPT.lower()

    req_default = main_mod.AgentLessonRequest(topic="Boyle's Law")
    assert req_default.enable_vqa is True
    req_opt_out = main_mod.AgentLessonRequest(topic="Boyle's Law", enable_vqa=False)
    assert req_opt_out.enable_vqa is False

    cli_parser = agent_cli.build_parser()
    assert cli_parser.parse_args(["--topic", "Boyle's Law"]).enable_vqa is True
    assert cli_parser.parse_args(["--topic", "Boyle's Law", "--enable-vqa"]).enable_vqa is True
    assert cli_parser.parse_args(["--topic", "Boyle's Law", "--no-vqa"]).enable_vqa is False


@pytest.mark.parametrize("scene3_status", ["budget_exceeded", "failed"])
def test_finish_lesson_marks_partial_success_when_planned_scene_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scene3_status: str,
) -> None:
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch_videos)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)
    monkeypatch.setattr(tts, "is_tts_available", lambda: False)

    plan = _sample_lesson_plan(num_scenes=3)
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call("c1", "search_curriculum", {"query": "Boyle's Law", "subject": "chemistry"})
                ]
            ),
            _fake_completion(
                tool_calls=[_tool_call("c2", "delegate_scene_worker", {"lesson_plan": plan})]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c3",
                        "stitch_lesson",
                        {
                            "scene_paths": ["artifacts/scene_01.mp4", "artifacts/scene_02.mp4"],
                            "has_audio": False,
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c4",
                        "finish_lesson",
                        {
                            "video_path": "artifacts/lesson.mp4",
                            "summary": "Stitched 2 of 3 scenes after scene 3 dropped.",
                        },
                    )
                ]
            ),
        ]
    )

    def _drop_scene_3_worker(goal: AgentGoal, sb: RunSandbox) -> AgentLoopResult:
        if goal.scene_number == 3:
            return _make_worker_result(
                goal,
                sb,
                status=scene3_status,
                error=f"Scene 3 ended with {scene3_status}",
            )
        return _make_worker_result(goal, sb)

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        enable_tts=False,
        worker_runner=_drop_scene_3_worker,
    )
    result = orchestrator.run(
        "Boyle's Law",
        subject="chemistry",
        grade="10",
        run_id=f"run_partial_{scene3_status}",
    )

    assert result.response.status == "partial_success"
    assert result.response.error is not None
    assert "3" in result.response.error
    assert result.video_path is not None
    assert Path(result.video_path).exists()


def test_worker_traces_include_tool_calls_total(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch_videos)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)
    monkeypatch.setattr(tts, "is_tts_available", lambda: False)

    plan = _sample_lesson_plan(num_scenes=3)
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call("c1", "search_curriculum", {"query": "Boyle's Law", "subject": "chemistry"})
                ]
            ),
            _fake_completion(
                tool_calls=[_tool_call("c2", "delegate_scene_worker", {"lesson_plan": plan})]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c3",
                        "stitch_lesson",
                        {
                            "scene_paths": [
                                "artifacts/scene_01.mp4",
                                "artifacts/scene_02.mp4",
                                "artifacts/scene_03.mp4",
                            ],
                            "has_audio": False,
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "c4",
                        "finish_lesson",
                        {"video_path": "artifacts/lesson.mp4", "summary": "All 3 done."},
                    )
                ]
            ),
        ]
    )

    def _counting_worker(goal: AgentGoal, sb: RunSandbox) -> AgentLoopResult:
        res = _make_worker_result(goal, sb)
        expected_calls = (goal.scene_number or 1) + 3
        return res.model_copy(
            update={"state": res.state.model_copy(update={"tool_calls_total": expected_calls})}
        )

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        enable_tts=False,
        worker_runner=_counting_worker,
    )
    result = orchestrator.run("Boyle's Law", subject="chemistry", grade="10", run_id="run_tools01")

    assert result.response.status == "completed"
    assert [wt["tool_calls_total"] for wt in result.trace["worker_traces"]] == [4, 5, 6]


def test_tier2_checkpoint_preserves_orchestrator_plan_and_scene_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch_videos)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)
    monkeypatch.setattr(tts, "is_tts_available", lambda: False)

    plan = _sample_lesson_plan(num_scenes=3)
    scene_attempts: dict[int, int] = {}

    def _flaky_worker(goal: AgentGoal, sb: RunSandbox) -> AgentLoopResult:
        scene_num = goal.scene_number or 1
        scene_attempts[scene_num] = scene_attempts.get(scene_num, 0) + 1
        if scene_num == 2 and scene_attempts[scene_num] == 1:
            return _make_worker_result(
                goal,
                sb,
                status="failed",
                error=(
                    "Traceback (most recent call last):\n"
                    '  File "scene_02.py", line 44, in construct\n'
                    "from manim import *; class GeneratedScene(Scene): pass\n"
                    "RuntimeError: layout failed"
                ),
            )
        res = _make_worker_result(goal, sb)
        if scene_num == 1:
            return res.model_copy(
                update={
                    "state": res.state.model_copy(
                        update={
                            "final_summary": (
                                "Rendered Boyle scene 1 cleanly. "
                                "from manim import *; class GeneratedScene(Scene): pass"
                            )
                        }
                    )
                }
            )
        return res

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                content="Step 1: Ground Boyle's law facts. " + ("g " * 3_600),
                tool_calls=[
                    _tool_call(
                        "o1",
                        "search_curriculum",
                        {"query": "Boyle's Law", "subject": "chemistry"},
                    )
                ],
            ),
            _fake_completion(
                content="Step 2: Recall episodes. " + ("r " * 2_000),
                tool_calls=[
                    _tool_call(
                        "o2",
                        "recall_episodes",
                        {"query": "Boyle's Law", "subject": "chemistry"},
                    )
                ],
            ),
            _fake_completion(
                content="Step 3: Delegate initial 3-scene lesson plan.",
                tool_calls=[_tool_call("o3", "delegate_scene_worker", {"lesson_plan": plan})],
            ),
            _fake_completion(
                content="Step 4: Retry only failed scene 2.",
                tool_calls=[
                    _tool_call(
                        "o4",
                        "delegate_scene_worker",
                        {"retry_scenes": [plan["scenes"][1]]},
                    )
                ],
            ),
            _fake_completion(
                content="Step 5: Stitch all completed scenes. " + ("s " * 3_400),
                tool_calls=[
                    _tool_call(
                        "o5",
                        "stitch_lesson",
                        {
                            "scene_paths": [
                                "artifacts/scene_01.mp4",
                                "artifacts/scene_02.mp4",
                                "artifacts/scene_03.mp4",
                            ],
                            "has_audio": False,
                        },
                    )
                ],
            ),
            _fake_completion(
                content="Step 6: Finish lesson.",
                tool_calls=[
                    _tool_call(
                        "o6",
                        "finish_lesson",
                        {
                            "video_path": "artifacts/lesson.mp4",
                            "summary": "Finished Boyle's law lesson after compaction.",
                        },
                    )
                ],
            ),
        ]
    )

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        enable_tts=False,
        working_context_tokens=10_000,
        max_compactions=3,
        worker_runner=_flaky_worker,
    )
    result = orchestrator.run(
        "Boyle's Law",
        subject="chemistry",
        grade="10",
        run_id="fix02_orch_compact",
    )

    assert result.response.status == "completed"
    assert result.trace["slot0_sha256_drift_count"] == 0

    tier2_events = [
        ev for ev in result.trace["compaction_events"] if ev["tier_used"] == "tier2"
    ]
    assert len(tier2_events) >= 2, (
        f"Expected at least 2 Tier-2 compactions (post-delegate & post-stitch), "
        f"got: {result.trace['compaction_events']}"
    )
    for ev in tier2_events:
        assert ev["dropped_pinned_fields"] == []

    checkpoints_by_turn: list[tuple[int, dict[str, Any]]] = []
    seen_epochs: set[int] = set()
    for turn_idx, req in enumerate(scripted.recorded_requests, start=1):
        slot1 = req["messages"][1]["content"]
        if isinstance(slot1, str) and slot1.startswith("[COMPACTION_CHECKPOINT epoch="):
            _, json_blob = slot1.split("\n", 1)
            cp = json.loads(json_blob)
            if cp["epoch"] not in seen_epochs:
                seen_epochs.add(cp["epoch"])
                checkpoints_by_turn.append((turn_idx, cp))

    assert len(checkpoints_by_turn) >= 2
    for (prev_turn, _), (next_turn, _) in zip(checkpoints_by_turn, checkpoints_by_turn[1:]):
        assert next_turn - prev_turn > 1, (
            f"Back-to-back compactions detected across turns {[t for t, _ in checkpoints_by_turn]}"
        )

    first_cp = checkpoints_by_turn[0][1]
    for pinned in COMPACTION_PINNED_FIELDS:
        assert pinned in first_cp
    first_gac = first_cp["goal_and_constraints"]
    assert first_gac["lesson_topic"] == "Boyle's Law P1V1 = P2V2"
    assert first_gac["rag_queries_count"] == 1
    assert first_gac["rag_filter_tiers"] == ["subject_grade"]
    assert first_gac["planned_scene_numbers"] == [1, 2, 3]
    assert first_gac["planned_specs"] == [
        {
            "scene_number": 1,
            "title": "Boyle Scene 1",
            "visual_archetype": "two_panel_comparison",
            "caption_summary": "Scene 1: P1 V1 equals P2 V2.",
        },
        {
            "scene_number": 2,
            "title": "Boyle Scene 2",
            "visual_archetype": "axes_plot",
            "caption_summary": "Scene 2: P1 V1 equals P2 V2.",
        },
        {
            "scene_number": 3,
            "title": "Boyle Scene 3",
            "visual_archetype": "particle_motion",
            "caption_summary": "Scene 3: P1 V1 equals P2 V2.",
        },
    ]
    assert len(first_gac["completed_scenes"]) == 3
    by_scene_first = {item["scene_number"]: item for item in first_gac["completed_scenes"]}
    assert by_scene_first[1]["status"] == "completed"
    assert by_scene_first[1]["video_path"] == "artifacts/scene_01.mp4"
    assert "Rendered Boyle scene 1 cleanly" in by_scene_first[1]["summary"]
    assert by_scene_first[2]["status"] == "failed"
    assert by_scene_first[2]["video_path"] is None
    assert by_scene_first[3]["status"] == "completed"
    assert by_scene_first[3]["video_path"] == "artifacts/scene_03.mp4"
    assert first_gac["latest_stitched_path"] is None

    final_cp = checkpoints_by_turn[-1][1]
    final_gac = final_cp["goal_and_constraints"]
    assert final_gac["latest_stitched_path"] == "artifacts/lesson.mp4"
    by_scene_final = {item["scene_number"]: item for item in final_gac["completed_scenes"]}
    assert [by_scene_final[i]["status"] for i in (1, 2, 3)] == [
        "completed",
        "completed",
        "completed",
    ]
    assert [by_scene_final[i]["video_path"] for i in (1, 2, 3)] == [
        "artifacts/scene_01.mp4",
        "artifacts/scene_02.mp4",
        "artifacts/scene_03.mp4",
    ]

    serialized_checkpoints = json.dumps([cp for _, cp in checkpoints_by_turn], ensure_ascii=False)
    assert "class GeneratedScene" not in serialized_checkpoints
    assert "from manim import" not in serialized_checkpoints
    assert "Traceback (most recent call last)" not in serialized_checkpoints


def test_orchestrator_computes_token_weighted_worker_kv_cache_hit_ratio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch_videos)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)
    monkeypatch.setattr(tts, "is_tts_available", lambda: False)

    plan = _sample_lesson_plan(num_scenes=3)
    two_scenes = plan["scenes"][:2]
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "w1",
                        "search_curriculum",
                        {"query": "Boyle's Law", "subject": "chemistry", "grade": "10"},
                    )
                ],
                prompt_tokens=1_000,
                cached_tokens=0,
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call("w2", "delegate_scene_worker", {"retry_scenes": two_scenes})
                ],
                prompt_tokens=2_000,
                cached_tokens=1_600,
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "w3",
                        "stitch_lesson",
                        {
                            "scene_paths": [
                                "artifacts/scene_01.mp4",
                                "artifacts/scene_02.mp4",
                            ],
                            "has_audio": False,
                        },
                    )
                ],
                prompt_tokens=2_000,
                cached_tokens=1_600,
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "w4",
                        "finish_lesson",
                        {
                            "video_path": "artifacts/lesson.mp4",
                            "summary": "Completed 2-scene lesson.",
                        },
                    )
                ],
                prompt_tokens=2_000,
                cached_tokens=1_600,
            ),
        ]
    )

    def _weighted_worker(goal: AgentGoal, sb: RunSandbox) -> AgentLoopResult:
        res = _make_worker_result(goal, sb)
        if goal.scene_number == 1:
            updated_trace = {
                **res.trace,
                "kv_cache_hit_ratio": 0.5,
                "subsequent_prompt_tokens": 10_000,
                "subsequent_cached_tokens": 5_000,
            }
        else:
            updated_trace = {
                **res.trace,
                "kv_cache_hit_ratio": 0.0,
                "subsequent_prompt_tokens": 1_000,
                "subsequent_cached_tokens": 0,
            }
        return res.model_copy(update={"trace": updated_trace})

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        max_concurrency=2,
        enable_tts=False,
        worker_runner=_weighted_worker,
    )
    result = orchestrator.run(
        "Boyle's Law",
        subject="chemistry",
        grade="10",
        run_id="fix06_weighted_kv",
    )

    assert result.response.status == "completed"
    worker_traces = result.trace["worker_traces"]
    assert len(worker_traces) == 2
    assert worker_traces[0]["subsequent_prompt_tokens"] == 10_000
    assert worker_traces[0]["subsequent_cached_tokens"] == 5_000
    assert worker_traces[1]["subsequent_prompt_tokens"] == 1_000
    assert worker_traces[1]["subsequent_cached_tokens"] == 0

    expected_weighted = round(5_000 / 11_000, 4)
    assert expected_weighted == 0.4545
    assert result.response.telemetry["worker_kv_cache_hit_ratio"] == expected_weighted
    assert result.trace["worker_kv_cache_hit_ratio"] == expected_weighted
    assert result.response.telemetry["kv_cache_hit_ratio"] == 0.8
    assert result.trace["kv_cache_hit_ratio"] == 0.8


def test_orchestrator_worker_kv_defaults_zero_on_error_and_falls_back_when_counters_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch_videos)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe_media_streams)
    monkeypatch.setattr(tts, "is_tts_available", lambda: False)

    plan = _sample_lesson_plan(num_scenes=3)
    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "e1",
                        "search_curriculum",
                        {"query": "Boyle's Law", "subject": "chemistry", "grade": "10"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[_tool_call("e2", "delegate_scene_worker", {"lesson_plan": plan})]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "e3",
                        "stitch_lesson",
                        {
                            "scene_paths": [
                                "artifacts/scene_01.mp4",
                                "artifacts/scene_03.mp4",
                            ],
                            "has_audio": False,
                        },
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "e4",
                        "finish_lesson",
                        {"video_path": "artifacts/lesson.mp4", "summary": "Partial lesson."},
                    )
                ]
            ),
        ]
    )

    def _legacy_and_error_worker(goal: AgentGoal, sb: RunSandbox) -> AgentLoopResult:
        if goal.scene_number == 2:
            raise RuntimeError("worker crashed")
        res = _make_worker_result(goal, sb)
        trace_without_counters = {
            k: v
            for k, v in res.trace.items()
            if k not in ("subsequent_prompt_tokens", "subsequent_cached_tokens")
        }
        trace_without_counters["kv_cache_hit_ratio"] = 0.65 if goal.scene_number == 1 else 0.85
        return res.model_copy(update={"trace": trace_without_counters})

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=_make_fake_semantic_memory(),
        episodic_memory=_FakeEpisodicMemory(),
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        enable_tts=False,
        worker_runner=_legacy_and_error_worker,
    )
    result = orchestrator.run(
        "Boyle's Law",
        subject="chemistry",
        grade="10",
        run_id="fix06_fallback_kv",
    )

    worker_traces = result.trace["worker_traces"]
    assert len(worker_traces) == 3
    for wt in worker_traces:
        assert wt["subsequent_prompt_tokens"] == 0
        assert wt["subsequent_cached_tokens"] == 0
    assert result.response.telemetry["worker_kv_cache_hit_ratio"] == 0.75
    assert result.trace["worker_kv_cache_hit_ratio"] == 0.75


def test_compute_worker_kv_cache_hit_ratio_includes_zero_cache_multi_step_workers_and_excludes_crashed() -> None:
    from kindus_agent.orchestrator import compute_worker_kv_cache_hit_ratio

    legacy_traces = [
        {"scene_number": 1, "status": "completed", "steps": 5, "kv_cache_hit_ratio": 0.80},
        {"scene_number": 2, "status": "completed", "steps": 5, "kv_cache_hit_ratio": 0.0},
        {"scene_number": 3, "status": "completed", "steps": 5, "kv_cache_hit_ratio": 0.0},
        {"scene_number": 4, "status": "failed", "steps": 0, "kv_cache_hit_ratio": 0.0},
    ]

    assert compute_worker_kv_cache_hit_ratio(legacy_traces) == 0.2667






