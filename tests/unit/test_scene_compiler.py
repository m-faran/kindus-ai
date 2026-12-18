"""Unit and Manim-guarded tests for deterministic AxesPlotSpec validation and compilation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from scene_compiler import _compute_in_bounds_x_range, compile_axes_plot_scene
from schemas import AxesPlotSpec, PlotCurveSpec, PlotPointSpec, ShadedRegionSpec, validate_safe_math_expr
from tests.conftest import run_guarded_scene
from validator import validate_manim_code


@pytest.mark.unit
def test_safe_math_expr_normalization_and_rejection() -> None:
    assert validate_safe_math_expr("0.5x^2 − 2x + 1") == "0.5*x**2 - 2*x + 1"
    assert validate_safe_math_expr("2*sin(x) + cos(pi*x)") == "2*sin(x) + cos(pi*x)"

    with pytest.raises(ValueError):
        validate_safe_math_expr("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        validate_safe_math_expr("open('secret.txt')")
    with pytest.raises(ValueError):
        validate_safe_math_expr("")


@pytest.mark.unit
def test_in_bounds_clamping_and_validation_rules() -> None:
    lo, hi = _compute_in_bounds_x_range("x**2", -5.0, 5.0, 0.0, 9.0)
    assert lo == pytest.approx(-3.0, abs=0.1)
    assert hi == pytest.approx(3.0, abs=0.1)

    with pytest.raises(ValidationError):
        AxesPlotSpec(
            title="Out of view curve",
            x_range=[-2, 2, 1],
            y_range=[0, 5, 1],
            curves=[PlotCurveSpec(expr="x**2 + 50")],
            captions=["Completely off screen"],
        )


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
            shaded_between=ShadedRegionSpec(
                curve_index=0,
                other_curve_index=1,
                x_min=0.0,
                x_max=2.0,
                color="TEAL",
                opacity=0.25,
                label="Area = 8/3",
            ),
            captions=["Integrate upper minus lower curve from x = 0 to 2."],
        ),
    ]
    for spec in specs:
        code = compile_axes_plot_scene(spec)
        ast_res = validate_manim_code(code)
        assert ast_res.valid, f"Compiled scene failed AST guard: {ast_res.errors}"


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
        shaded_between=ShadedRegionSpec(
            curve_index=0,
            other_curve_index=1,
            x_min=0.0,
            x_max=2.0,
            color="TEAL",
            opacity=0.25,
            label="Area = 8/3",
        ),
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

    for idx, spec in enumerate((multi_curve, shaded, trig_ticked)):
        code = compile_axes_plot_scene(spec)
        rep = run_guarded_scene(code, tmp_path / f"fixture_{idx}", scene_badge=f"{idx + 1} / 3")
        assert rep["violations"] == [], f"Fixture {idx} violations: {rep['violations']}"
        assert sum(rep["prism_counts"].values()) == 0, f"Fixture {idx} counts: {rep['prism_counts']}"
