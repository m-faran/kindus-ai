"""Unit and Manim-guarded tests for deterministic AxesPlotSpec validation and compilation."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from agent import LLMConfig
from lesson_runner import execute_lesson_scenes
from renderer import render_with_self_healing
from scene_compiler import (
    _compute_in_bounds_x_range,
    _compute_in_bounds_x_ranges,
    compile_axes_plot_scene,
)
from schemas import (
    AxesPlotSpec,
    LessonPlan,
    PlotCurveSpec,
    PlotPointSpec,
    PointOnCurve,
    SceneSpec,
    ShadedRegionSpec,
    validate_safe_math_expr,
)
from tests.conftest import run_guarded_scene
from validator import validate_manim_code
from visual_qa import VisualQAResult

VALID_FALLBACK_SCENE = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        t = Text("Clean", font_size=24)
        self.add(t)
        self.wait(1.0)
"""


def _fake_manim_proc(cmd: list[str], report: dict) -> subprocess.CompletedProcess:
    media_dir = Path(cmd[cmd.index("--media_dir") + 1])
    out_mp4 = media_dir / "videos" / "_runner_scene" / "480p15" / "GuardedGeneratedScene.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_mp4.write_bytes(b"fake-mp4")
    (media_dir.parent / "layout_report.json").write_text(json.dumps(report), encoding="utf-8")
    return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")


@pytest.mark.unit
def test_safe_math_expr_normalization_and_rejection() -> None:
    assert validate_safe_math_expr("0.5x^2 − 2x + 1") == "0.5*x**2 - 2*x + 1"
    assert validate_safe_math_expr("2*sin(x) + cos(pi*x)") == "2*sin(x) + cos(pi*x)"
    assert validate_safe_math_expr("log10(x)") == "log10(x)"
    assert validate_safe_math_expr("3*cos(t)", var="t") == "3*cos(t)"
    assert validate_safe_math_expr("2t + 1", var="t") == "2*t + 1"

    with pytest.raises(ValueError):
        validate_safe_math_expr("x + 1", var="t")
    with pytest.raises(ValueError):
        validate_safe_math_expr("t + 1", var="x")
    with pytest.raises(ValueError):
        validate_safe_math_expr("x + 1", var="z")
    with pytest.raises(ValueError):
        validate_safe_math_expr("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        validate_safe_math_expr("open('secret.txt')")
    with pytest.raises(ValueError):
        validate_safe_math_expr("")


@pytest.mark.unit
def test_in_bounds_clamping_multi_branch_and_validation_rules() -> None:
    lo, hi = _compute_in_bounds_x_range("x**2", -5.0, 5.0, 0.0, 9.0)
    assert lo == pytest.approx(-3.0, abs=0.1)
    assert hi == pytest.approx(3.0, abs=0.1)

    branches = _compute_in_bounds_x_ranges("1/x", -4.0, 4.0, -4.0, 4.0)
    assert len(branches) == 2
    assert branches[0][0] == pytest.approx(-4.0, abs=0.05)
    assert branches[0][1] < -0.2
    assert branches[1][0] > 0.2
    assert branches[1][1] == pytest.approx(4.0, abs=0.05)

    with pytest.raises(ValidationError):
        AxesPlotSpec(
            title="Out of view curve",
            x_range=[-2, 2, 1],
            y_range=[0, 5, 1],
            curves=[PlotCurveSpec(expr="x**2 + 50")],
            captions=["Completely off screen"],
        )

    with pytest.raises(ValidationError):
        PlotCurveSpec(expr="x**2", x_expr="cos(t)", y_expr="sin(t)", t_min=0.0, t_max=3.0)
    with pytest.raises(ValidationError):
        PlotCurveSpec(x_expr="cos(t)", y_expr="sin(t)", t_min=0.0)
    with pytest.raises(ValidationError):
        PlotCurveSpec(x_expr="cos(x)", y_expr="sin(t)", t_min=0.0, t_max=3.0)
    with pytest.raises(ValidationError):
        AxesPlotSpec(
            title="Point on parametric curve",
            x_range=[-4, 4, 1],
            y_range=[-3, 3, 1],
            curves=[PlotCurveSpec(x_expr="3*cos(t)", y_expr="2*sin(t)", t_min=0.0, t_max=6.2832)],
            points_on_curve=[PointOnCurve(curve_index=0, x=0.0, label="Top")],
            captions=["Parametric curve rejects PointOnCurve."],
        )
    with pytest.raises(ValidationError):
        ShadedRegionSpec(orientation="horizontal", y_min=10.0, y_max=8.0)
    with pytest.raises(ValidationError):
        ShadedRegionSpec(orientation="horizontal", curve_index=0, y_min=1.0, y_max=2.0)


@pytest.mark.unit
def test_compiled_axes_specs_pass_ast_validation() -> None:
    specs = [
        AxesPlotSpec(
            title="Linear System Intersection",
            x_range=[-1, 5, 1],
            y_range=[-2, 6, 1],
            x_label="x",
            y_label="y",
            x_ticks=[-1, 1, 2, 3, 4],
            y_ticks=[-1, 1, 2, 4, 5],
            curves=[
                PlotCurveSpec(expr="-x + 3", label="y = -x + 3", color="BLUE"),
                PlotCurveSpec(expr="2*x - 3", label="y = 2x - 3", color="YELLOW"),
            ],
            points=[PlotPointSpec(x=2.0, y=1.0, label="(2, 1)", color="ORANGE")],
            equation_box="y = -x + 3  |  y = 2x - 3",
            captions=["The lines intersect cleanly at (2, 1)."],
        ),
        AxesPlotSpec(
            title="Area Between Two Curves",
            x_range=[-1, 4, 1],
            y_range=[-1, 5, 1],
            x_ticks=[1, 2, 3],
            y_ticks=[1, 2, 3, 4],
            curves=[
                PlotCurveSpec(expr="x + 2", label="y = x + 2", color="BLUE"),
                PlotCurveSpec(expr="0.5*x**2", label="y = 0.5x²", color="YELLOW"),
            ],
            points=[
                PlotPointSpec(x=0.0, y=2.0, label="(0, 2)", color="ORANGE"),
                PlotPointSpec(x=2.0, y=4.0, label="(2, 4)", color="GREEN"),
            ],
            shaded_regions=[
                ShadedRegionSpec(
                    curve_index=0,
                    other_curve_index=1,
                    x_min=0.0,
                    x_max=2.0,
                    color="TEAL",
                    opacity=0.25,
                    label="Area = 8/3",
                )
            ],
            captions=["Integrate upper minus lower curve from x = 0 to 2."],
        ),
        AxesPlotSpec(
            title="Closed Ellipse and Vertical Line",
            x_range=[-4, 4, 1],
            y_range=[-3, 3, 1],
            curves=[
                PlotCurveSpec(
                    x_expr="3*cos(t)",
                    y_expr="2*sin(t)",
                    t_min=0.0,
                    t_max=round(2.0 * math.pi, 4),
                    label="Ellipse",
                    color="BLUE",
                ),
                PlotCurveSpec(
                    x_expr="2",
                    y_expr="t",
                    t_min=-2.5,
                    t_max=2.5,
                    label="x = 2",
                    color="YELLOW",
                ),
            ],
            points=[PlotPointSpec(x=2.236, y=0.0, label="Focus", color="ORANGE")],
            captions=["Parametric form draws closed ellipses and vertical lines."],
        ),
        AxesPlotSpec(
            title="Acid-Base Titration Curve",
            x_range=[0, 50, 10],
            y_range=[0, 14, 2],
            x_label="mL",
            y_label="pH",
            x_ticks=[10, 25, 40],
            y_ticks=[2, 7, 12],
            curves=[
                PlotCurveSpec(
                    expr="1 + 12 / (1 + exp(-0.8*(x - 25)))",
                    label="pH curve",
                    color="BLUE",
                )
            ],
            points_on_curve=[
                PointOnCurve(curve_index=0, x=25.0, label="Equivalence", color="ORANGE")
            ],
            shaded_regions=[
                ShadedRegionSpec(
                    orientation="horizontal",
                    y_min=8.2,
                    y_max=10.0,
                    color="PINK",
                    opacity=0.22,
                    label="pH 8.2-10",
                )
            ],
            captions=["Equivalence point computes y = f(25) = 7.0."],
        ),
    ]
    for spec in specs:
        code = compile_axes_plot_scene(spec)
        ast_res = validate_manim_code(code)
        assert ast_res.valid, f"Compiled scene failed AST guard: {ast_res.errors}"

    titration_code = compile_axes_plot_scene(specs[-1])
    assert "axes.c2p(25.0, 7.0)" in titration_code
    assert "Polygon(" in titration_code

    hyperbola_spec = AxesPlotSpec(
        title="Hyperbola Branches",
        x_range=[-4, 4, 1],
        y_range=[-4, 4, 1],
        curves=[PlotCurveSpec(expr="1/x", label="y = 1/x", color="TEAL")],
        captions=["Both branches of y = 1/x render cleanly."],
    )
    hyperbola_code = compile_axes_plot_scene(hyperbola_spec)
    assert "curve_0_0" in hyperbola_code and "curve_0_1" in hyperbola_code
    assert validate_manim_code(hyperbola_code).valid


@pytest.mark.unit
def test_vertical_line_constant_curve_coerces_to_parametric_vertical_line() -> None:
    spec = AxesPlotSpec(
        title="Quadratic Vertex and Axis of Symmetry",
        x_range=[-1, 5, 1],
        y_range=[-2, 6, 1],
        curves=[
            PlotCurveSpec(expr="x**2 - 4*x + 3", label="f(x) = x² - 4x + 3", color="BLUE"),
            PlotCurveSpec(expr="2", label="x = 2", color="YELLOW"),
        ],
        captions=["The axis of symmetry is the vertical line x = 2."],
    )

    code = compile_axes_plot_scene(spec)
    ast_res = validate_manim_code(code)
    assert ast_res.valid, f"Compiled vertical line scene failed AST guard: {ast_res.errors}"
    assert "import numpy as np" in code
    assert "axes.plot_parametric_curve(lambda t: np.array([2.0, t, 0.0]), t_range=[-2.0, 6.0," in code
    assert "axes.plot(lambda x: 2," not in code


@pytest.mark.unit
def test_horizontal_constant_curve_remains_horizontal_plot() -> None:
    spec = AxesPlotSpec(
        title="Action Potential Threshold",
        x_range=[0, 10, 2],
        y_range=[-80, 40, 20],
        curves=[
            PlotCurveSpec(expr="-55", label="Threshold y = -55", color="RED"),
            PlotCurveSpec(expr="2", label="y = 2", color="GREEN"),
            PlotCurveSpec(expr="-70", label="Resting", color="BLUE"),
        ],
        captions=["Horizontal constant reference lines stay horizontal."],
    )

    code = compile_axes_plot_scene(spec)
    ast_res = validate_manim_code(code)
    assert ast_res.valid, f"Compiled horizontal line scene failed AST guard: {ast_res.errors}"
    assert "axes.plot(lambda x: -55," in code
    assert "axes.plot(lambda x: 2," in code
    assert "axes.plot(lambda x: -70," in code
    assert "plot_parametric_curve" not in code


@pytest.mark.unit
def test_compile_axes_plot_normalizes_bare_math_scripts_in_labels() -> None:
    spec = AxesPlotSpec(
        title="Spring Energy PE_s = 0.5kx^2",
        x_range=[0, 4, 1],
        y_range=[0, 10, 2],
        x_label="x (m)",
        y_label="PE_s (J)",
        curves=[
            PlotCurveSpec(expr="0.5*x**2", label="PE_s = 0.5kx^2 (scene_01)", color="YELLOW"),
        ],
        points=[
            PlotPointSpec(x=2.0, y=2.0, label="E_A = E_a at P_1", color="ORANGE"),
        ],
        shaded_regions=[
            ShadedRegionSpec(
                curve_index=0,
                x_min=0.0,
                x_max=2.0,
                color="TEAL",
                opacity=0.25,
                label="Work W_1 (axes_plot)",
            )
        ],
        captions=["P_1 V_1 = P_2 V_2 and F_s = -kx."],
    )

    code = compile_axes_plot_scene(spec)
    assert validate_manim_code(code).valid
    assert "Text('PEₛ = 0.5kx² (scene_01)'" in code
    assert "Text('Eₐ = Eₐ at P₁'" in code
    assert "Text('Work W₁ (axes_plot)'" in code


@pytest.mark.unit
def test_renderer_recompiles_axes_plot_before_raw_repair(tmp_path: Path) -> None:
    repair_calls: list[int] = []
    recompile_feedbacks: list[str] = []

    class _FakeAgent:
        config = LLMConfig(
            provider="gemini",
            base_url="https://example.invalid",
            api_key="k",
            model="gemini-3.5-flash-lite",
        )

        def generate_scene_code(self, topic: str, extra_context: str | None = None) -> str:
            raise AssertionError("generate_scene_code should not run when initial_code is supplied")

        def repair_scene_code(self, topic: str, broken_code: str, error_feedback: str, **kwargs) -> str:
            repair_calls.append(kwargs.get("attempt", 0))
            return VALID_FALLBACK_SCENE

    def _recompile(feedback: str) -> str:
        recompile_feedbacks.append(feedback)
        return VALID_FALLBACK_SCENE

    reports = [
        {"checkpoints": 1, "violations": ["Overlapping Text at wait #1"], "prism_counts": {"overlap": 1}},
        {"checkpoints": 1, "violations": [], "prism_counts": {}},
    ]
    with (
        patch("renderer.subprocess.run", side_effect=lambda cmd, **kw: _fake_manim_proc(cmd, reports.pop(0))),
        patch("renderer.inspect_video_keyframes", return_value=VisualQAResult(passed=True)),
    ):
        res = render_with_self_healing(
            topic="Ellipse",
            agent=_FakeAgent(),
            output_dir=tmp_path,
            max_attempts=3,
            enable_layout_guard=True,
            enable_visual_qa=True,
            initial_code=VALID_FALLBACK_SCENE,
            recompile_fn=_recompile,
        )

    assert res.success is True
    assert res.attempts == 2
    assert repair_calls == []
    assert len(recompile_feedbacks) == 1
    assert "Overlapping Text at wait #1" in recompile_feedbacks[0]


@pytest.mark.unit
def test_vqa_transport_skip_does_not_trigger_recompile(tmp_path: Path) -> None:
    recompile_called = False

    class _FakeAgent:
        config = LLMConfig(
            provider="gemini",
            base_url="https://example.invalid",
            api_key="k",
            model="gemini-3.5-flash-lite",
        )

        def repair_scene_code(self, *args, **kwargs) -> str:
            raise AssertionError("repair_scene_code should not run on VQA transport skip")

    def _recompile(_feedback: str) -> str:
        nonlocal recompile_called
        recompile_called = True
        return VALID_FALLBACK_SCENE

    with (
        patch(
            "renderer.subprocess.run",
            side_effect=lambda cmd, **kw: _fake_manim_proc(cmd, {"checkpoints": 1, "violations": [], "prism_counts": {}}),
        ),
        patch("renderer.inspect_video_keyframes", return_value=VisualQAResult(passed=None, skipped_reason="HTTP 503")),
    ):
        res = render_with_self_healing(
            topic="Ellipse",
            agent=_FakeAgent(),
            output_dir=tmp_path,
            max_attempts=3,
            enable_layout_guard=True,
            enable_visual_qa=True,
            initial_code=VALID_FALLBACK_SCENE,
            recompile_fn=_recompile,
        )

    assert res.success is True
    assert res.attempts == 1
    assert recompile_called is False


@pytest.mark.unit
def test_renderer_falls_back_to_raw_repair_when_recompile_fails(tmp_path: Path) -> None:
    repair_calls: list[int] = []

    class _FakeAgent:
        config = LLMConfig(
            provider="gemini",
            base_url="https://example.invalid",
            api_key="k",
            model="gemini-3.5-flash-lite",
        )

        def repair_scene_code(self, topic: str, broken_code: str, error_feedback: str, **kwargs) -> str:
            repair_calls.append(kwargs.get("attempt", 0))
            return VALID_FALLBACK_SCENE

    with (
        patch(
            "renderer.subprocess.run",
            side_effect=lambda cmd, **kw: _fake_manim_proc(cmd, {"checkpoints": 1, "violations": [], "prism_counts": {}}),
        ),
        patch(
            "renderer.inspect_video_keyframes",
            side_effect=[
                VisualQAResult(passed=False, issues=["Label clipped"], suggested_fix="Move left"),
                VisualQAResult(passed=True),
            ],
        ),
    ):
        res = render_with_self_healing(
            topic="Ellipse",
            agent=_FakeAgent(),
            output_dir=tmp_path,
            max_attempts=3,
            enable_layout_guard=True,
            enable_visual_qa=True,
            initial_code=VALID_FALLBACK_SCENE,
            recompile_fn=lambda _fb: None,
        )

    assert res.success is True
    assert res.attempts == 2
    assert repair_calls == [2]


@pytest.mark.unit
def test_lesson_runner_wires_axes_spec_recompile_with_feedback(tmp_path: Path) -> None:
    spec_calls: list[dict] = []
    repair_calls: list[int] = []

    class _SpecCoder:
        config = LLMConfig(
            provider="gemini",
            base_url="https://example.invalid",
            api_key="k",
            model="gemini-3.5-flash-lite",
        )

        def generate_axes_plot_spec(
            self,
            scene_prompt: str,
            max_attempts: int = 2,
            *,
            feedback: str | None = None,
            previous_spec: AxesPlotSpec | None = None,
        ) -> AxesPlotSpec:
            spec_calls.append({"feedback": feedback, "has_prev": previous_spec is not None})
            return AxesPlotSpec(
                title="Linear Plot",
                x_range=[-1, 4, 1],
                y_range=[-1, 5, 1],
                curves=[PlotCurveSpec(expr="x + 1", label="y = x + 1", color="YELLOW")],
                captions=["Slope is one."],
            )

        def repair_scene_code(self, *args, **kwargs) -> str:
            repair_calls.append(kwargs.get("attempt", 0))
            return VALID_FALLBACK_SCENE

    plan = LessonPlan(
        topic="Linear functions",
        target_grade="9",
        scenes=[
            SceneSpec(
                scene_number=1,
                scene_title="Line Graph",
                visual_archetype="axes_plot",
                visual_instructions="Plot y = x + 1 cleanly on labeled axes.",
                caption_summary="Constant slope line.",
            ),
            SceneSpec(
                scene_number=2,
                scene_title="Line Slope",
                visual_archetype="axes_plot",
                visual_instructions="Highlight rise over run on y = x + 1.",
                caption_summary="Rise equals run.",
            ),
            SceneSpec(
                scene_number=3,
                scene_title="Line Intercept",
                visual_archetype="axes_plot",
                visual_instructions="Show y-intercept at (0, 1) on y = x + 1.",
                caption_summary="Crosses y-axis at 1.",
            ),
        ],
    )

    vqa_seq = [
        VisualQAResult(passed=False, issues=["Label clipped"], suggested_fix="Tighten label"),
        VisualQAResult(passed=True),
        VisualQAResult(passed=True),
        VisualQAResult(passed=True),
    ]
    with (
        patch(
            "renderer.subprocess.run",
            side_effect=lambda cmd, **kw: _fake_manim_proc(cmd, {"checkpoints": 1, "violations": [], "prism_counts": {}}),
        ),
        patch("renderer.inspect_video_keyframes", side_effect=vqa_seq),
        patch("lesson_runner.stitch_videos"),
        patch("lesson_runner.probe_mp4", return_value={"duration": "9.0"}),
    ):
        res = execute_lesson_scenes(
            plan=plan,
            work_dir=tmp_path / "work",
            final_mp4_path=tmp_path / "final.mp4",
            coder=_SpecCoder(),
            max_attempts=3,
            enable_tts=False,
            strict=True,
        )

    assert res.success is True
    assert repair_calls == []
    assert len(spec_calls) == 4
    assert spec_calls[0] == {"feedback": None, "has_prev": False}
    assert spec_calls[1]["has_prev"] is True
    assert "Label clipped" in (spec_calls[1]["feedback"] or "")


@pytest.mark.manim
def test_compiled_axes_fixtures_have_zero_layout_violations(tmp_path: Path) -> None:
    multi_curve = AxesPlotSpec(
        title="Quadratic and Line Intersection",
        x_range=[-1, 4, 1],
        y_range=[-2, 6, 1],
        x_ticks=[-1, 1, 2, 3],
        y_ticks=[-1, 1, 2, 4, 5],
        curves=[
            PlotCurveSpec(expr="x**2 - 2*x", label="y = x² - 2x", color="YELLOW"),
            PlotCurveSpec(expr="x", label="y = x", color="BLUE"),
        ],
        points=[
            PlotPointSpec(x=3.0, y=3.0, label="(3, 3)", color="ORANGE"),
        ],
        equation_box="x² - 2x = x   ->   x = 3",
        captions=["Curve and line meet cleanly at (3, 3)."],
    )

    shaded = AxesPlotSpec(
        title="Area Between Two Curves",
        x_range=[-1, 4, 1],
        y_range=[-1, 5, 1],
        x_ticks=[1, 2, 3],
        y_ticks=[1, 2, 3, 4],
        curves=[
            PlotCurveSpec(expr="x + 2", label="y = x + 2", color="BLUE"),
            PlotCurveSpec(expr="0.5*x**2", label="y = 0.5x²", color="YELLOW"),
        ],
        points=[
            PlotPointSpec(x=2.0, y=4.0, label="(2, 4)", color="ORANGE"),
        ],
        shaded_regions=[
            ShadedRegionSpec(
                curve_index=0,
                other_curve_index=1,
                x_min=0.0,
                x_max=2.0,
                color="TEAL",
                opacity=0.25,
                label="Area = 8/3",
            )
        ],
        equation_box="A = ∫₀² (x + 2 - 0.5x²) dx",
        captions=["Shaded region tracks the area between both curves."],
    )

    trig_ticked = AxesPlotSpec(
        title="Sine Wave Amplitude and Phase",
        x_range=[0, 6.5, 1],
        y_range=[-2.5, 2.5, 1],
        x_label="θ (rad)",
        y_label="sin(θ)",
        x_ticks=[1, 2, 3, 4, 5, 6],
        y_ticks=[-2, -1, 1, 2],
        curves=[
            PlotCurveSpec(expr="1.5*sin(x)", label="1.5 sin(θ)", color="TEAL"),
        ],
        points=[
            PlotPointSpec(x=1.57, y=1.5, label="Peak", color="YELLOW"),
        ],
        captions=["Amplitude sets the peak height at 1.5 units."],
    )

    closed_ellipse = AxesPlotSpec(
        title="Ellipse Conic Section",
        x_range=[-4, 4, 1],
        y_range=[-3, 3, 1],
        x_ticks=[-3, 3],
        y_ticks=[-2, 2],
        curves=[
            PlotCurveSpec(
                x_expr="3*cos(t)",
                y_expr="2*sin(t)",
                t_min=0.0,
                t_max=round(2.0 * math.pi, 4),
                label="x²/9 + y²/4 = 1",
                color="BLUE",
            ),
        ],
        points=[
            PlotPointSpec(x=-2.236, y=0.0, label="F₁", color="ORANGE"),
            PlotPointSpec(x=2.236, y=0.0, label="F₂", color="ORANGE"),
        ],
        captions=["Closed ellipse with foci along the major axis."],
    )

    hyperbola = AxesPlotSpec(
        title="Two-Branch Hyperbola",
        x_range=[-4, 4, 1],
        y_range=[-4, 4, 1],
        x_ticks=[-3, -1, 1, 3],
        y_ticks=[-3, -1, 1, 3],
        curves=[
            PlotCurveSpec(expr="1/x", label="y = 1/x", color="TEAL"),
        ],
        points_on_curve=[
            PointOnCurve(curve_index=0, x=1.0, label="(1, 1)", color="YELLOW"),
        ],
        captions=["Both branches render across the asymptote at x = 0."],
    )

    titration = AxesPlotSpec(
        title="Acid-Base Titration Curve",
        x_range=[0, 50, 10],
        y_range=[0, 14, 2],
        x_label="mL",
        y_label="pH",
        x_ticks=[10, 25, 40],
        y_ticks=[2, 7, 12],
        curves=[
            PlotCurveSpec(
                expr="1 + 12 / (1 + exp(-0.8*(x - 25)))",
                label="pH curve",
                color="BLUE",
            )
        ],
        points_on_curve=[
            PointOnCurve(curve_index=0, x=25.0, label="Eq (25, 7)", color="ORANGE"),
        ],
        shaded_regions=[
            ShadedRegionSpec(
                orientation="horizontal",
                y_min=8.2,
                y_max=10.0,
                color="PINK",
                opacity=0.22,
                label="pH 8.2-10",
            )
        ],
        captions=["Equivalence dot lies directly on the pH curve."],
    )

    normal_curve = AxesPlotSpec(
        title="Normal Distribution 68-95-99.7",
        x_range=[-3.5, 3.5, 1],
        y_range=[0, 0.5, 0.1],
        x_label="z",
        y_label="f(z)",
        x_ticks=[-3, -2, -1, 1, 2, 3],
        y_ticks=[0.2, 0.4],
        curves=[
            PlotCurveSpec(
                expr="exp(-0.5*x**2)/sqrt(2*pi)",
                label="Normal PDF",
                color="YELLOW",
            )
        ],
        shaded_regions=[
            ShadedRegionSpec(curve_index=0, x_min=-3.0, x_max=3.0, color="PURPLE", opacity=0.14, label="99.7%"),
            ShadedRegionSpec(curve_index=0, x_min=-2.0, x_max=2.0, color="TEAL", opacity=0.18, label="95%"),
            ShadedRegionSpec(curve_index=0, x_min=-1.0, x_max=1.0, color="BLUE", opacity=0.24, label="68%"),
        ],
        captions=["Empirical rule spans 1, 2, and 3 standard deviations."],
    )

    long_eq_spring = AxesPlotSpec(
        title="Damped Driven Harmonic Motion",
        x_range=[0, 6, 1],
        y_range=[-2, 2, 1],
        x_label="t (s)",
        y_label="x (m)",
        x_ticks=[1, 2, 3, 4, 5],
        y_ticks=[-1, 1],
        curves=[
            PlotCurveSpec(
                expr="1.5*exp(-0.25*x)*cos(2*x)",
                label="x(t)",
                color="BLUE",
            )
        ],
        equation_box=r"F_{net} = ma = -kx - c\dot{x} + F_0 \cos(\omega t)",
        captions=["Long equations wrap cleanly beside the plot without collisions."],
    )

    fixtures = (
        multi_curve,
        shaded,
        trig_ticked,
        closed_ellipse,
        hyperbola,
        titration,
        normal_curve,
        long_eq_spring,
    )
    for idx, spec in enumerate(fixtures):
        code = compile_axes_plot_scene(spec)
        rep = run_guarded_scene(code, tmp_path / f"fixture_{idx}", scene_badge=f"{idx + 1} / {len(fixtures)}")
        assert rep["violations"] == [], f"Fixture {idx} ({spec.title}) violations: {rep['violations']}"
        assert sum(rep["prism_counts"].values()) == 0, f"Fixture {idx} ({spec.title}) counts: {rep['prism_counts']}"


@pytest.mark.unit
def test_compile_axes_plot_strips_braced_scripts_and_escaped_spaces_in_labels() -> None:
    spec = AxesPlotSpec(
        title="Force vs. Displacement",
        x_range=[0.0, 0.25, 0.05],
        y_range=[0.0, 50.0, 10.0],
        x_label=r"Displacement x (m)",
        y_label=r"Force F_{app} (N)",
        curves=[
            PlotCurveSpec(
                expr="200 * x",
                label=r"F_{app} = kx",
                color="BLUE",
            )
        ],
        shaded_regions=[
            ShadedRegionSpec(
                curve_index=0,
                x_min=0.0,
                x_max=0.2,
                color="TEAL",
                label=r"\Work = 4.0\ J",
            )
        ],
        points_on_curve=[
            PointOnCurve(
                curve_index=0,
                x=0.2,
                label=r"(0.20\ m, 40\ N)",
                color="ORANGE",
            )
        ],
        captions=[r"PE_el = (1/2)kx^{2} = 4.0\ J at 0.20\ m"],
    )
    code = compile_axes_plot_scene(spec)
    assert "Fₐₚₚ = kx" in code
    assert "Work = 4.0 J" in code
    assert "(0.20 m, 40 N)" in code
    assert "F_{app}" not in code
    assert r"\Work" not in code
    assert r"40\ N" not in code


@pytest.mark.unit
def test_compile_axes_plot_gives_side_equation_box_breathing_room() -> None:
    spec = AxesPlotSpec(
        title="Hooke's Law Energy",
        x_range=[0, 4, 1],
        y_range=[0, 10, 2],
        curves=[PlotCurveSpec(expr="0.5*x**2", label="PE", color="BLUE")],
        equation_box=r"F = -kx\nPE = \frac{1}{2}kx^2",
        captions=["Force and potential energy stay readable beside the axes."],
    )
    code = compile_axes_plot_scene(spec)
    assert validate_manim_code(code).valid
    assert "x_length=5.2," in code
    assert "max_width=4.7," in code
    assert "buff=0.45)" in code

