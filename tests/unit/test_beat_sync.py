"""Unit tests for PR-05b beat-level audio-visual synchronization."""

from __future__ import annotations

import copy
import json
import math
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from openai.types.chat import ChatCompletionMessageToolCall
from openai.types.chat.chat_completion_message_tool_call import Function
from openai.types.completion_usage import CompletionUsage, PromptTokensDetails
from pydantic import ValidationError

import layout_guard
import repair_context
import tts
import video_stitcher
from agent import LLMConfig
from db import CurriculumChunk
from kindus_agent.llm_client import AgentLLMClient
from kindus_agent.loop import AgentLoop, AgentLoopResult
from kindus_agent.memory.episodic import RecallEpisodesResult
from kindus_agent.memory.semantic import SemanticMemory
from kindus_agent.orchestrator import LessonOrchestrator
from kindus_agent.tools.manim_tools import RenderSceneGuardedArgs
from kindus_agent.tools.registry import RunSandbox, ToolRegistry
from kindus_agent.types import (
    AgentBudget,
    AgentGoal,
    AgentRunState,
    SceneArtifactSummary,
    SceneBeat,
    SceneSpec,
    ToolObservation,
)
from manim_layout import BeatClock
from scene_compiler import compile_axes_plot_scene
from schemas import AxesPlotSpec, PlotCurveSpec, PointOnCurve
from validator import validate_manim_code

pytestmark = pytest.mark.unit


def _write_tone_wav(path: Path, duration_s: float, freq_hz: float = 440.0, sample_rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(duration_s * sample_rate))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_frames):
            val = int(12000 * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


def _make_llm_config() -> LLMConfig:
    return LLMConfig(
        provider="gemini",
        base_url="https://example.invalid/v1",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        planner_model="gemini-helium",
        planner_fallback_model="gemini-4-hydrogen",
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
    cached_tokens: int = 400,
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


class _FakeScene:
    def __init__(self) -> None:
        self.renderer = SimpleNamespace(time=0.0)
        self.wait_calls: list[float] = []
        self.play_calls: list[float] = []

    def advance(self, seconds: float) -> None:
        self.renderer.time += seconds
        self.play_calls.append(seconds)

    def wait(self, duration: float = 1.0) -> None:
        self.wait_calls.append(duration)
        self.renderer.time += duration


class _FakeCaptionManager:
    def __init__(self, scene: _FakeScene) -> None:
        self.scene = scene
        self.shown: list[str] = []

    def show(self, text: str, run_time: float = 0.35) -> None:
        self.shown.append(text)
        self.scene.advance(run_time * (2.0 if len(self.shown) > 1 else 1.0))


def test_scene_beat_validation_and_scene_spec_backward_compat() -> None:
    legacy_spec = SceneSpec(
        scene_number=1,
        scene_title="Boyle's Law Intro",
        visual_archetype="process_flow",
        visual_instructions="Show gas compression inside a piston cylinder cleanly.",
        caption_summary="Pressure rises as volume shrinks.",
    )
    assert legacy_spec.beats == []

    beat = SceneBeat(
        beat_id=1,
        narration="When the piston pushes down, the same gas occupies half the volume.",
        caption="Halving volume compresses the gas",
        visual_action="Animate the piston moving downward and compressing gas particles.",
    )
    assert beat.audio_duration_seconds is None

    beat_with_dur = beat.model_copy(update={"audio_duration_seconds": 3.85})
    assert beat_with_dur.audio_duration_seconds == 3.85

    with pytest.raises(ValidationError):
        SceneBeat(
            beat_id=0,
            narration="Too low beat id.",
            caption="Bad id",
            visual_action="Invalid beat id zero.",
        )
    with pytest.raises(ValidationError):
        SceneBeat(
            beat_id=1,
            narration="Valid narration sentence here.",
            caption="Valid",
            visual_action="Valid visual action.",
            audio_duration_seconds=0.0,
        )


def test_beat_clock_pads_short_beats_and_records_overruns() -> None:
    scene = _FakeScene()
    captions = _FakeCaptionManager(scene)
    clock = BeatClock(scene, [3.0, 2.0, 2.5], min_tail_wait=0.25)

    with clock.beat(0, captions, "First beat caption"):
        scene.advance(1.0)

    with clock.beat(1, captions, "Second beat caption"):
        scene.advance(2.1)

    with clock.beat(2, captions, "Third beat caption"):
        scene.advance(0.8)

    assert len(clock.timings) == 3
    assert scene._beat_timings == clock.timings
    assert captions.shown == ["First beat caption", "Second beat caption", "Third beat caption"]

    t0, t1, t2 = clock.timings
    assert t0["beat_index"] == 0
    assert t0["start_s"] == pytest.approx(0.0, abs=1e-3)
    assert t0["end_s"] == pytest.approx(3.12, abs=1e-3)
    assert t0["anim_s"] == pytest.approx(1.35, abs=1e-3)
    assert t0["overrun_s"] == 0.0

    assert t1["beat_index"] == 1
    assert t1["start_s"] == pytest.approx(3.12, abs=1e-3)
    assert t1["anim_s"] == pytest.approx(2.8, abs=1e-3)
    assert t1["overrun_s"] == pytest.approx(0.8, abs=1e-3)
    assert t1["end_s"] == pytest.approx(5.92, abs=1e-3)

    assert t2["beat_index"] == 2
    assert t2["start_s"] == pytest.approx(5.92, abs=1e-3)
    assert t2["end_s"] == pytest.approx(8.54, abs=1e-3)
    assert t2["overrun_s"] == 0.0

    helper_sigs = repair_context.format_helper_signatures()
    assert "BeatClock(" in helper_sigs
    assert "BeatClock.beat(" in helper_sigs


def test_layout_guard_report_parses_beat_timings(tmp_path: Path) -> None:
    report_path = tmp_path / "layout_report.json"
    report_path.write_text(
        json.dumps(
            {
                "checkpoints": 2,
                "violations": [],
                "prism_counts": {"overlap": 0},
                "hold_intervals": [[1.0, 2.0]],
                "beat_timings": [
                    {
                        "beat_index": 0,
                        "start_s": 0.6,
                        "end_s": 4.6,
                        "target_s": 4.0,
                        "anim_s": 2.1,
                        "overrun_s": 0.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    report = layout_guard.load_layout_report(report_path)
    assert len(report["beat_timings"]) == 1
    assert report["beat_timings"][0]["beat_index"] == 0
    assert report["beat_timings"][0]["start_s"] == 0.6
    assert report["beat_timings"][0]["end_s"] == 4.6


def test_compile_axes_plot_scene_with_beat_durations_emits_valid_beat_clock_code() -> None:
    spec = AxesPlotSpec(
        title="Boyle's Law Pressure vs Volume",
        x_range=[0.5, 5.0, 1.0],
        y_range=[0.0, 5.0, 1.0],
        x_label="V (L)",
        y_label="P (atm)",
        x_ticks=[1, 2, 4],
        y_ticks=[1, 2, 4],
        curves=[PlotCurveSpec(expr="4 / x", label="P = 4/V", color="YELLOW")],
        points_on_curve=[
            PointOnCurve(curve_index=0, x=2.0, label="(2 L, 2 atm)", color="ORANGE"),
            PointOnCurve(curve_index=0, x=4.0, label="(4 L, 1 atm)", color="GREEN"),
        ],
        equation_box="P_1 V_1 = P_2 V_2 = 4",
        captions=[
            "Set up pressure and volume axes.",
            "Plot the inverse hyperbola P = 4/V.",
            "Compare compressed and expanded states.",
            "Product P times V stays constant.",
        ],
    )

    code = compile_axes_plot_scene(spec, beat_durations=[4.0, 5.0, 4.5, 3.5])
    assert "BeatClock," in code
    assert "clock = BeatClock(self, [4.0, 5.0, 4.5, 3.5])" in code
    assert "with clock.beat(0, captions," in code
    assert "with clock.beat(1, captions," in code
    assert "with clock.beat(2, captions," in code
    assert "with clock.beat(3, captions," in code
    res = validate_manim_code(code)
    assert res.valid, f"Compiled beat-synced axes code failed AST validation: {res.errors}"

    legacy_code = compile_axes_plot_scene(spec)
    assert "BeatClock" not in legacy_code
    assert validate_manim_code(legacy_code).valid


def test_assemble_beat_audio_aligns_wavs_with_overrun_safety(tmp_path: Path) -> None:
    w0 = tmp_path / "beat_01.wav"
    w1 = tmp_path / "beat_02.wav"
    w2 = tmp_path / "beat_03.wav"
    _write_tone_wav(w0, 1.2, freq_hz=330.0)
    _write_tone_wav(w1, 1.4, freq_hz=440.0)
    _write_tone_wav(w2, 1.0, freq_hz=550.0)

    # Beat 1's recorded start (1.0s) would overlap beat 0 (0.5 + 1.2 = 1.7s); must shift >= 1.78s.
    beat_timings = [
        {"beat_index": 0, "start_s": 0.5, "end_s": 1.8, "target_s": 1.2, "anim_s": 1.0, "overrun_s": 0.0},
        {"beat_index": 1, "start_s": 1.0, "end_s": 2.4, "target_s": 1.4, "anim_s": 1.4, "overrun_s": 0.0},
        {"beat_index": 2, "start_s": 3.5, "end_s": 4.8, "target_s": 1.0, "anim_s": 0.9, "overrun_s": 0.0},
    ]

    out_wav = tmp_path / "assembled.wav"
    result = video_stitcher.assemble_beat_audio([w0, w1, w2], beat_timings, out_wav)

    assert out_wav.exists()
    placements = result["placements"]
    assert len(placements) == 3
    assert placements[0]["start_s"] == pytest.approx(0.5, abs=0.01)
    assert placements[1]["start_s"] >= placements[0]["end_s"] + 0.07
    assert placements[2]["start_s"] == pytest.approx(3.5, abs=0.01)

    probed = video_stitcher.probe_media_streams(out_wav)
    assert probed["audio"] is not None
    assert int(probed["audio"]["sample_rate"]) == 24000
    assert int(probed["audio"]["channels"]) == 1
    assert float(probed["audio"]["duration"]) == pytest.approx(result["audio_duration_seconds"], abs=0.05)
    assert result["audio_duration_seconds"] >= 4.75


def test_agent_loop_timing_sync_reflexion_triggers_and_recovers(tmp_path: Path) -> None:
    sandbox = RunSandbox("pr05b_timing", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)

    render_outcomes = [
        {
            "ok": True,
            "duration_seconds": 4.0,
            "prism_counts": {"overlap": 0, "total": 0},
            "beat_timings": [],
        },
        {
            "ok": True,
            "duration_seconds": 12.2,
            "prism_counts": {"overlap": 0, "total": 0},
            "beat_timings": [
                {"beat_index": 0, "start_s": 0.6, "end_s": 4.6, "target_s": 4.0, "anim_s": 2.1, "overrun_s": 0.0},
                {"beat_index": 1, "start_s": 4.6, "end_s": 8.6, "target_s": 4.0, "anim_s": 2.4, "overrun_s": 0.0},
                {"beat_index": 2, "start_s": 8.6, "end_s": 12.6, "target_s": 4.0, "anim_s": 2.0, "overrun_s": 0.0},
            ],
        },
    ]

    def _stub_render(args: RenderSceneGuardedArgs, sb: RunSandbox) -> ToolObservation:
        outcome = render_outcomes.pop(0)
        mp4_ref = sb.write_artifact(
            "video_mp4",
            f"{args.scene_label}.mp4",
            b"\x00\x00\x00\x18ftypmp42stub",
            summary="Stub MP4",
        )
        return ToolObservation(
            call_id="",
            tool_name="render_scene_guarded",
            ok=True,
            summary="Rendered cleanly (0 PRISM violations).",
            payload={
                "exit_code": 0,
                "scene_label": args.scene_label,
                "video_path": mp4_ref.path,
                "duration_seconds": outcome["duration_seconds"],
                "prism_counts": outcome["prism_counts"],
                "violations": [],
                "violation_count": 0,
                "hold_intervals": [[1.0, 2.0]],
                "beat_timings": outcome["beat_timings"],
            },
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
                        "t1",
                        "render_scene_guarded",
                        {"code": "class GeneratedScene(Scene): pass", "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "t2",
                        "render_scene_guarded",
                        {"code": "class GeneratedScene(Scene): pass", "scene_label": "scene_01"},
                    )
                ]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "t3",
                        "finish_scene",
                        {
                            "video_path": "artifacts/scene_01.mp4",
                            "summary": "Beat-synced scene complete.",
                            "duration_seconds": 12.2,
                        },
                    )
                ]
            ),
        ]
    )

    beats = [
        SceneBeat(
            beat_id=1,
            narration="First spoken beat explains the initial state of the gas.",
            caption="Initial gas state",
            visual_action="Draw cylinder and gas particles.",
            audio_duration_seconds=4.0,
        ),
        SceneBeat(
            beat_id=2,
            narration="Second spoken beat pushes the piston down to halve volume.",
            caption="Volume cut in half",
            visual_action="Compress piston smoothly downward.",
            audio_duration_seconds=4.0,
        ),
        SceneBeat(
            beat_id=3,
            narration="Third spoken beat highlights why pressure doubles at constant temperature.",
            caption="Pressure doubles",
            visual_action="Highlight P1 V1 = P2 V2 equation.",
            audio_duration_seconds=4.0,
        ),
    ]

    loop = AgentLoop(llm_client=AgentLLMClient(_make_llm_config(), client=scripted), registry=registry)
    goal = AgentGoal(
        run_id="pr05b_timing",
        topic="Boyle's Law",
        subject="chemistry",
        scene_number=1,
        scene_title="Compression",
        visual_archetype="particle_motion",
        beats=beats,
        target_duration_seconds=12.35,
    )
    result = loop.run(goal, budget=AgentBudget(max_steps=6))

    assert result.state.phase == "COMPLETED"
    assert any(r.failure_kind == "timing_sync" for r in result.state.active_reflexions)
    assert [req["model"] for req in scripted.recorded_requests] == [
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
    ]
    assert result.scene_summary.beat_sync_metrics["beat_count"] == 3
    assert result.scene_summary.beat_sync_metrics["expected_audio_s"] == 12.0
    assert result.scene_summary.beat_sync_metrics["beat_timings_count"] == 3
    assert result.scene_summary.beat_sync_metrics["max_beat_overrun_s"] == 0.0
    assert result.trace["beat_sync_metrics"] == result.scene_summary.beat_sync_metrics

    bootstrap_msg = scripted.recorded_requests[0]["messages"][1]["content"]
    assert "audio_duration_seconds" in bootstrap_msg
    assert "target_duration_seconds" in bootstrap_msg


def test_orchestrator_pre_synthesizes_beats_before_worker_and_assembles_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_order: list[str] = []
    seen_goals: list[AgentGoal] = []
    assemble_calls: list[dict[str, Any]] = []

    def _fake_synth(text: str, out_wav: Path, voice: str | None = None, speed: float | None = None) -> float:
        call_order.append(f"tts:{out_wav.name}")
        _write_tone_wav(out_wav, 3.0)
        return 3.0

    def _fake_assemble(
        beat_wavs: list[Path],
        beat_timings: list[dict[str, Any]],
        output_wav: Path,
        **kwargs: Any,
    ) -> dict[str, Any]:
        call_order.append(f"assemble:{output_wav.name}")
        assemble_calls.append({"wavs": [w.name for w in beat_wavs], "timings": beat_timings})
        _write_tone_wav(output_wav, 9.2)
        return {
            "output_wav": str(output_wav),
            "audio_duration_seconds": 9.2,
            "placements": [],
        }

    def _fake_mux(video_path: Path, audio_path: Path, out_mp4: Path, tail_pad_seconds: float = 0.35) -> dict[str, Any]:
        call_order.append(f"mux:{out_mp4.name}")
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(video_path.read_bytes() + b"+mux")
        return {
            "video": {"codec_name": "h264", "duration": "9.55"},
            "audio": {"codec_name": "aac", "sample_rate": "24000", "channels": 1},
        }

    def _fake_probe(media_path: Path) -> dict[str, Any]:
        return {
            "video": {"codec_name": "h264", "pix_fmt": "yuv420p", "duration": "9.30"},
            "audio": {"codec_name": "aac", "sample_rate": "24000", "channels": 1, "duration": "9.55"},
        }

    def _fake_stitch(scene_paths: list[Path], output_path: Path, has_audio: bool = False) -> dict[str, str]:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"stitched")
        return {"codec": "h264", "pix_fmt": "yuv420p", "duration": "28.65", "audio_codec": "aac"}

    monkeypatch.setattr(tts, "is_tts_available", lambda: True)
    monkeypatch.setattr(tts, "synthesize_scene_audio", _fake_synth)
    monkeypatch.setattr(video_stitcher, "assemble_beat_audio", _fake_assemble)
    monkeypatch.setattr(video_stitcher, "mux_scene_audio", _fake_mux)
    monkeypatch.setattr(video_stitcher, "probe_media_streams", _fake_probe)
    monkeypatch.setattr(video_stitcher, "stitch_videos", _fake_stitch)

    def _worker_runner(goal: AgentGoal, worker_sandbox: RunSandbox) -> AgentLoopResult:
        call_order.append(f"worker:scene_{goal.scene_number:02d}")
        seen_goals.append(goal)
        assert len(goal.beats) == 3
        assert all(b.audio_duration_seconds == 3.0 for b in goal.beats)
        assert goal.target_duration_seconds == pytest.approx(9.35, abs=0.01)

        vid_ref = worker_sandbox.write_artifact(
            "video_mp4",
            f"scene_{goal.scene_number:02d}.mp4",
            f"raw-mp4-{goal.scene_number}".encode(),
            summary="Raw rendered video",
        )
        timings = [
            {"beat_index": 0, "start_s": 0.3, "end_s": 3.3, "target_s": 3.0, "anim_s": 1.8, "overrun_s": 0.0},
            {"beat_index": 1, "start_s": 3.3, "end_s": 6.3, "target_s": 3.0, "anim_s": 2.0, "overrun_s": 0.0},
            {"beat_index": 2, "start_s": 6.3, "end_s": 9.3, "target_s": 3.0, "anim_s": 1.9, "overrun_s": 0.0},
        ]
        metrics = {
            "beat_count": 3,
            "expected_audio_s": 9.0,
            "rendered_duration_s": 9.3,
            "beat_timings_count": 3,
            "max_beat_overrun_s": 0.0,
            "beat_timings": timings,
        }
        return AgentLoopResult(
            state=AgentRunState(
                run_id=goal.run_id,
                phase="COMPLETED",
                goal=goal,
                budget=AgentBudget(),
                step_count=2,
            ),
            scene_summary=SceneArtifactSummary(
                scene_number=goal.scene_number or 1,
                scene_title=goal.scene_title or "Scene",
                visual_archetype=goal.visual_archetype or "process_flow",
                status="completed",
                video_artifact=vid_ref,
                duration_seconds=9.3,
                prism_counts={"total": 0},
                beat_sync_metrics=metrics,
            ),
            trace={"beat_sync_metrics": metrics, "models_used": ["gemini-3.5-flash-lite"], "escalated_steps": 0},
        )

    plan = {
        "topic": "Boyle's Law",
        "target_grade": "10",
        "scenes": [
            {
                "scene_number": i,
                "scene_title": f"Scene {i}",
                "visual_archetype": "axes_plot" if i == 2 else "process_flow",
                "visual_instructions": f"Animate Boyle's law scene {i} with BeatClock beats.",
                "caption_summary": f"Boyle's law scene {i}.",
                "narration_script": "Beat one sentence. Beat two sentence. Beat three sentence.",
                "beats": [
                    {
                        "beat_id": b,
                        "narration": f"Scene {i} beat {b} explains pressure and volume clearly.",
                        "caption": f"Scene {i} beat {b}",
                        "visual_action": f"Animate step {b} cleanly on stage.",
                    }
                    for b in (1, 2, 3)
                ],
            }
            for i in (1, 2, 3)
        ],
    }

    scripted = _ScriptedOpenAIClient(
        [
            _fake_completion(
                tool_calls=[_tool_call("o1", "search_curriculum", {"query": "Boyle's law", "subject": "chemistry"})]
            ),
            _fake_completion(
                tool_calls=[_tool_call("o2", "delegate_scene_worker", {"lesson_plan": plan})]
            ),
            _fake_completion(
                tool_calls=[
                    _tool_call(
                        "o3",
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
                        "o4",
                        "finish_lesson",
                        {"video_path": "artifacts/lesson.mp4", "summary": "Beat-synced lesson complete."},
                    )
                ]
            ),
        ]
    )

    chunk = CurriculumChunk(
        id=1,
        source_title="OpenStax Chemistry 2e",
        section_heading="9.2 Gases",
        content="P1 V1 = P2 V2 at constant T.",
        subject="chemistry",
        grade="10",
        score=0.03,
        cosine_sim=0.92,
        filter_tier="subject_grade",
    )
    semantic = SemanticMemory(embed_fn=lambda text, mode="query": [0.1] * 8, search_fn=lambda **kw: [chunk])

    class _EmptyEpisodic:
        def recall_episodes(self, *args: Any, **kwargs: Any) -> RecallEpisodesResult:
            return RecallEpisodesResult(episodes=[], estimated_tokens=0, truncated_count=0)

        def to_tool_observation(self, call_id: str, result: RecallEpisodesResult) -> ToolObservation:
            return ToolObservation(call_id=call_id, tool_name="recall_episodes", ok=True, summary="None")

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(_make_llm_config(), client=scripted),
        semantic_memory=semantic,
        episodic_memory=_EmptyEpisodic(),  # type: ignore[arg-type]
        runs_base_dir=tmp_path / "runs",
        videos_dir=tmp_path / "videos",
        max_concurrency=1,
        enable_tts=True,
        worker_runner=_worker_runner,
    )

    result = orchestrator.run("Boyle's Law", subject="chemistry", grade="10", run_id="run_beats01")
    assert result.response.status == "completed"
    assert len(seen_goals) == 3
    assert len(assemble_calls) == 3

    # Verify per-scene ordering: beat TTS runs BEFORE worker, then assemble_beat_audio, then mux_scene_audio.
    for scene_num in (1, 2, 3):
        b1_idx = call_order.index(f"tts:scene_{scene_num:02d}_beat_01.wav")
        b3_idx = call_order.index(f"tts:scene_{scene_num:02d}_beat_03.wav")
        w_idx = call_order.index(f"worker:scene_{scene_num:02d}")
        a_idx = call_order.index(f"assemble:scene_{scene_num:02d}.wav")
        m_idx = call_order.index(f"mux:scene_{scene_num:02d}_muxed.mp4")
        assert b1_idx < b3_idx < w_idx < a_idx < m_idx

    for scene in result.response.scenes:
        assert scene.beat_sync_metrics["tpad_freeze_s"] == pytest.approx(0.25, abs=0.01)
        assert scene.beat_sync_metrics["audio_duration_s"] == pytest.approx(9.2, abs=0.01)
        assert scene.beat_sync_metrics["beat_timings_count"] == 3

    for wt in result.trace["worker_traces"]:
        assert wt["beat_sync_metrics"]["tpad_freeze_s"] == pytest.approx(0.25, abs=0.01)
