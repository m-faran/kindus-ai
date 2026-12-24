"""Unit tests for lesson_runner single-scene replan fallback and renderer repair memory."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from agent import LLMConfig
from lesson_runner import execute_lesson_scenes
from renderer import RenderResult, render_with_self_healing
from schemas import LessonPlan, SceneSpec
from visual_qa import VisualQAResult

pytestmark = pytest.mark.unit

VALID_SCENE = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        t = Text("Hello", font_size=24)
        self.add(t)
        self.wait(1.0)
"""


def _write_fake_mp4(cmd: list[str], report: dict) -> subprocess.CompletedProcess:
    media_dir = Path(cmd[cmd.index("--media_dir") + 1])
    out_mp4 = media_dir / "videos" / "_runner_scene" / "480p15" / "GuardedGeneratedScene.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_mp4.write_bytes(b"fake-mp4")
    tmp_dir = media_dir.parent
    (tmp_dir / "layout_report.json").write_text(json.dumps(report), encoding="utf-8")
    return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")


def _make_plan() -> LessonPlan:
    return LessonPlan(
        topic="Statics and torque equilibrium",
        target_grade="12",
        scenes=[
            SceneSpec(
                scene_number=1,
                scene_title="Forces on Beam",
                visual_archetype="geometric_diagram",
                visual_instructions="Draw a horizontal beam on a fulcrum with two force arrows.",
                caption_summary="Forces act at distances from the pivot.",
                narration_script="Forces applied away from the pivot create turning effects.",
            ),
            SceneSpec(
                scene_number=2,
                scene_title="Torque Balance",
                visual_archetype="geometric_diagram",
                visual_instructions="Show clockwise and counterclockwise force vectors on the beam.",
                caption_summary="Net torque equals zero at equilibrium.",
                narration_script="Equilibrium requires equal clockwise and counterclockwise torque.",
            ),
            SceneSpec(
                scene_number=3,
                scene_title="Torque Graph",
                visual_archetype="axes_plot",
                visual_instructions="Plot torque versus lever arm length.",
                caption_summary="Longer lever arm increases torque linearly.",
                narration_script="Torque grows directly with distance from the fulcrum.",
            ),
        ],
    )


def test_renderer_passes_attempt_failure_history_and_skeleton_ctx(tmp_path: Path) -> None:
    bad_ast = "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self): MathTex('x')\n"
    repair_calls: list[dict] = []

    class _MemoryAgent:
        config = LLMConfig(
            provider="gemini",
            base_url="https://example.invalid",
            api_key="k",
            model="gemini-3.5-flash-lite",
        )

        def generate_scene_code(self, topic: str, extra_context: str | None = None) -> str:
            return bad_ast

        def repair_scene_code(
            self,
            topic: str,
            broken_code: str,
            error_feedback: str,
            *,
            attempt: int = 2,
            failure_history: list[str] | None = None,
            skeleton_ctx: str | None = None,
        ) -> str:
            repair_calls.append(
                {
                    "attempt": attempt,
                    "failure_history": list(failure_history or []),
                    "skeleton_ctx": skeleton_ctx,
                }
            )
            return VALID_SCENE

    vqa_seq = [
        VisualQAResult(passed=False, issues=["Label clipped on right edge"], suggested_fix="Shift left"),
        VisualQAResult(passed=True),
    ]

    with (
        patch("renderer.subprocess.run", side_effect=lambda cmd, **kw: _write_fake_mp4(cmd, {"checkpoints": 1, "violations": [], "prism_counts": {}})),
        patch("renderer.inspect_video_keyframes", side_effect=vqa_seq),
    ):
        res = render_with_self_healing(
            topic="Torque",
            agent=_MemoryAgent(),
            output_dir=tmp_path,
            extra_context="Skeleton geometric_diagram",
            max_attempts=3,
            enable_layout_guard=True,
            enable_visual_qa=True,
        )

    assert res.success is True
    assert res.attempts == 3
    assert [c["attempt"] for c in repair_calls] == [2, 3]
    assert repair_calls[0]["failure_history"] == []
    assert repair_calls[0]["skeleton_ctx"] == "Skeleton geometric_diagram"

    assert len(repair_calls[1]["failure_history"]) == 1
    assert "Attempt 1: AST validation failed" in repair_calls[1]["failure_history"][0]
    assert repair_calls[1]["skeleton_ctx"] == "Skeleton geometric_diagram"


def test_renderer_excludes_vqa_503_skip_from_failure_history(tmp_path: Path) -> None:
    repair_calls: list[dict] = []

    class _MemoryAgent:
        config = LLMConfig(
            provider="gemini",
            base_url="https://example.invalid",
            api_key="k",
            model="gemini-3.5-flash-lite",
        )

        def generate_scene_code(self, topic: str, extra_context: str | None = None) -> str:
            return VALID_SCENE

        def repair_scene_code(
            self,
            topic: str,
            broken_code: str,
            error_feedback: str,
            *,
            attempt: int = 2,
            failure_history: list[str] | None = None,
            skeleton_ctx: str | None = None,
        ) -> str:
            repair_calls.append({"attempt": attempt, "failure_history": list(failure_history or [])})
            return VALID_SCENE

    with (
        patch("renderer.subprocess.run", side_effect=lambda cmd, **kw: _write_fake_mp4(cmd, {"checkpoints": 1, "violations": [], "prism_counts": {}})),
        patch("renderer.inspect_video_keyframes", return_value=VisualQAResult(passed=None, skipped_reason="HTTP 503")),
    ):
        res = render_with_self_healing(
            topic="Torque",
            agent=_MemoryAgent(),
            output_dir=tmp_path,
            max_attempts=3,
            enable_layout_guard=True,
            enable_visual_qa=True,
        )

    assert res.success is True
    assert res.attempts == 1
    assert repair_calls == []


def test_execute_lesson_scenes_replans_failed_scene_once_and_succeeds(tmp_path: Path) -> None:
    plan = _make_plan()
    mp4 = tmp_path / "ok.mp4"
    mp4.write_bytes(b"mp4")
    final_mp4 = tmp_path / "final.mp4"
    replan_calls: list[tuple[int, str]] = []
    finished: list[tuple[SceneSpec, RenderResult]] = []

    class _FakeCoder:
        def replan_scene(self, *, lesson_topic, scene, failure_summary, style_guide=None, shared_continuity=None):
            replan_calls.append((scene.scene_number, failure_summary))
            return scene.model_copy(
                update={
                    "visual_archetype": "two_panel_comparison",
                    "scene_title": "Torque Balance (Simplified)",
                }
            )

    render_seq = [
        RenderResult(success=True, topic="s1", provider="gemini", model="m", mp4_path=str(mp4), attempts=1, duration_seconds=2.0),
        RenderResult(
            success=False,
            topic="s2",
            provider="gemini",
            model="m",
            mp4_path=None,
            attempts=3,
            duration_seconds=9.0,
            errors=["Attempt 1: crash", "Attempt 2: overlap", "Attempt 3: overlap"],
        ),
        RenderResult(success=True, topic="s2_replan", provider="gemini", model="m", mp4_path=str(mp4), attempts=1, duration_seconds=3.5),
        RenderResult(success=True, topic="s3", provider="gemini", model="m", mp4_path=str(mp4), attempts=1, duration_seconds=2.5),
    ]

    with (
        patch("lesson_runner.render_with_self_healing", side_effect=render_seq) as mock_render,
        patch("lesson_runner.stitch_videos") as mock_stitch,
        patch("lesson_runner.probe_mp4", return_value={"duration": "12.0"}),
    ):
        res = execute_lesson_scenes(
            plan=plan,
            work_dir=tmp_path / "work",
            final_mp4_path=final_mp4,
            coder=_FakeCoder(),
            max_attempts=3,
            enable_tts=False,
            strict=True,
            on_scene_finish=lambda _i, scene, r: finished.append((scene, r)),
        )

    assert res.success is True
    assert res.scenes_passed == 3
    assert res.used_fallback_scenes == 1
    assert "two_panel_comparison" in res.used_archetypes
    assert len(replan_calls) == 1
    assert replan_calls[0][0] == 2
    assert "Attempt 1: crash" in replan_calls[0][1]
    assert mock_render.call_count == 4
    replan_call_kwargs = mock_render.call_args_list[2].kwargs
    assert replan_call_kwargs["max_attempts"] == 1
    assert replan_call_kwargs["output_name"] == "scene_02_replan"
    assert finished[1][0].visual_archetype == "two_panel_comparison"
    assert finished[1][1].used_fallback is True
    assert finished[1][1].attempts == 4
    assert mock_stitch.call_count == 1


def test_execute_lesson_scenes_propagates_failure_when_replan_raises(tmp_path: Path) -> None:
    plan = _make_plan()

    class _FailingReplanCoder:
        def replan_scene(self, **kwargs):
            raise RuntimeError("helium unavailable")

    failed = RenderResult(
        success=False,
        topic="s1",
        provider="gemini",
        model="m",
        mp4_path=None,
        attempts=3,
        duration_seconds=5.0,
        errors=["Attempt 3: Manim failed"],
    )
    with patch("lesson_runner.render_with_self_healing", return_value=failed):
        with pytest.raises(RuntimeError, match="Attempt 3: Manim failed"):
            execute_lesson_scenes(
                plan=plan,
                work_dir=tmp_path / "work",
                final_mp4_path=tmp_path / "final.mp4",
                coder=_FailingReplanCoder(),
                max_attempts=3,
                enable_tts=False,
                strict=True,
            )


def test_execute_lesson_scenes_omits_code_hints_for_axes_and_sends_concise_vqa_topic(
    tmp_path: Path,
) -> None:
    from schemas import AxesPlotSpec, PlotCurveSpec, SharedContinuity, StyleGuide

    plan = LessonPlan(
        topic="Quadratic Graphs",
        target_grade="high school",
        style_guide=StyleGuide(),
        shared_continuity=SharedContinuity(canonical_equations=["y = x^2"]),
        scenes=[
            SceneSpec(
                scene_number=1,
                scene_title="Parabola Vertex",
                visual_archetype="axes_plot",
                visual_instructions="Plot y = x^2 on [-3, 3] and highlight the vertex at (0, 0).",
                caption_summary="The vertex sits at the origin.",
                narration_script="Notice the vertex sits at the origin.",
                recommended_primitives=["Axes", "Dot"],
            )
            for _ in range(3)
        ],
    )
    for idx, sc in enumerate(plan.scenes, start=1):
        sc.scene_number = idx

    axes_prompts: list[str] = []
    render_calls: list[dict] = []
    mp4 = tmp_path / "ok.mp4"
    mp4.write_bytes(b"mp4")

    class _FakeAxesCoder:
        def generate_axes_plot_spec(self, scene_prompt: str, **kwargs) -> AxesPlotSpec:
            axes_prompts.append(scene_prompt)
            return AxesPlotSpec(
                title="Parabola Vertex",
                x_range=[-3, 3, 1],
                y_range=[-1, 9, 2],
                curves=[PlotCurveSpec(expr="x**2", label="y = x^2", color="BLUE")],
                captions=["The vertex sits at the origin."],
            )

    def _fake_render(**kwargs) -> RenderResult:
        render_calls.append(kwargs)
        return RenderResult(
            success=True,
            topic=kwargs["topic"],
            provider="gemini",
            model="m",
            mp4_path=str(mp4),
            attempts=1,
            duration_seconds=1.0,
            visual_qa_passed=True,
        )

    with (
        patch("lesson_runner.render_with_self_healing", side_effect=_fake_render),
        patch("lesson_runner.stitch_videos", side_effect=lambda mp4s, out, **kw: out.write_bytes(b"final")),
        patch("lesson_runner.probe_mp4", return_value={"duration_seconds": 10.0, "pix_fmt": "yuv420p"}),
    ):
        res = execute_lesson_scenes(
            plan=plan,
            work_dir=tmp_path / "work",
            final_mp4_path=tmp_path / "final.mp4",
            coder=_FakeAxesCoder(),
            max_attempts=3,
            enable_tts=False,
            strict=True,
        )

    assert res.success is True
    assert len(axes_prompts) == 3
    for ap in axes_prompts:
        assert "Parabola Vertex" in ap
        assert "self.wait()" not in ap
        assert "FadeOut(*self.mobjects)" not in ap
        assert "manim_layout" not in ap
        assert "Recommended Manim primitives" not in ap

    assert len(render_calls) == 3
    vqa_topic = render_calls[0].get("vqa_topic")
    assert vqa_topic is not None
    assert "Quadratic Graphs" in vqa_topic
    assert "Parabola Vertex" in vqa_topic
    assert "The vertex sits at the origin." in vqa_topic
    assert "self.wait()" not in vqa_topic
    assert "FadeOut(*self.mobjects)" not in vqa_topic
    assert "Visual Instructions:" not in vqa_topic
