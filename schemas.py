"""Pydantic schemas for Kindus storyboards, layout archetypes, and FastAPI lesson jobs."""

from __future__ import annotations

import ast
import math
import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

VisualArchetype = Literal[
    "axes_plot",
    "two_panel_comparison",
    "process_flow",
    "energy_stack",
    "particle_motion",
    "geometric_diagram",
]


class SceneSpec(BaseModel):
    scene_number: int = Field(ge=1, le=4)
    scene_title: str = Field(min_length=2, max_length=100)
    visual_archetype: VisualArchetype = Field(default="process_flow")
    visual_instructions: str = Field(min_length=15)
    caption_summary: str = Field(min_length=5, max_length=160)
    narration_script: str = Field(default="", max_length=450)
    transition_note: str = Field(default="", max_length=250)
    recommended_primitives: list[str] = Field(default_factory=list)


class StyleGuide(BaseModel):
    primary_color: str = "BLUE"
    secondary_color: str = "YELLOW"
    accent_color: str = "ORANGE"
    muted_color: str = "GRAY_B"
    background_color: str = "#0F172A"
    font_family: str = "DejaVu Sans"
    title_font_size: int = 28
    caption_font_size: int = 22
    entity_colors: dict[str, str] = Field(default_factory=dict)
    notation_conventions: list[str] = Field(default_factory=list)


class SharedContinuity(BaseModel):
    canonical_equations: list[str] = Field(default_factory=list)
    key_values: dict[str, str] = Field(default_factory=dict)
    axes_range: str = ""
    entity_roles: dict[str, str] = Field(default_factory=dict)


class LessonPlan(BaseModel):
    topic: str = Field(min_length=2)
    target_grade: str = "high school"
    style_guide: StyleGuide = Field(default_factory=StyleGuide)
    shared_continuity: SharedContinuity = Field(default_factory=SharedContinuity)
    scenes: list[SceneSpec] = Field(min_length=3, max_length=4)


class LessonRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=300)
    subject: str = Field(default="physics", max_length=60)
    grade: str | None = Field(default=None, max_length=30)
    provider: Literal["groq", "gemini"] | None = None
    model: str | None = None
    enable_tts: bool | None = None
    voice: str | None = None


class SceneProgress(BaseModel):
    scene_number: int
    scene_title: str
    caption_summary: str
    narration_script: str | None = None
    status: Literal["pending", "rendering", "completed", "failed"] = "pending"
    attempts: int = 0
    duration_seconds: float | None = None
    error: str | None = None
    visual_qa_passed: bool | None = None
    layout_issues: list[str] = Field(default_factory=list)
    used_fallback: bool = False


class LessonStatusResponse(BaseModel):
    job_id: str
    topic: str
    subject: str
    grade: str | None = None
    provider: str
    model: str
    planner_model: str | None = None
    status: str
    created_at: str
    updated_at: str
    style_guide: StyleGuide | None = None
    scenes: list[SceneProgress] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    used_archetypes: list[str] = Field(default_factory=list)
    rag_error: str | None = None
    video_url: str | None = None
    video_path: str | None = None
    duration_seconds: float | None = None
    scene_durations: list[float] = Field(default_factory=list)
    error: str | None = None


_SAFE_MATH_FUNCS: dict[str, object] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "abs": abs,
    "min": min,
    "max": max,
}
_SAFE_MATH_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e}
_SAFE_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
)


def normalize_math_expr(expr: str) -> str:
    """Normalize common Unicode minus, caret power, and implicit digit-variable syntax."""
    cleaned = expr.strip().replace("\u2212", "-").replace("^", "**")
    cleaned = re.sub(r"(\d)(x\b|\()", r"\1*\2", cleaned)
    return cleaned


def validate_safe_math_expr(expr: str) -> str:
    """Validate that a math expression uses only safe arithmetic in variable `x`."""
    normalized = normalize_math_expr(expr)
    if not normalized:
        raise ValueError("Curve expression must not be empty.")
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid math expression {expr!r}: {exc.msg}") from exc

    for node in ast.walk(tree):
        if not isinstance(node, _SAFE_AST_NODES):
            raise ValueError(f"Disallowed construct {type(node).__name__} in expression {expr!r}.")
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                raise ValueError(f"Only numeric constants allowed in expression {expr!r}.")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_MATH_FUNCS:
                raise ValueError(f"Disallowed function call in expression {expr!r}.")
            if node.keywords:
                raise ValueError(f"Keyword arguments not allowed in expression {expr!r}.")
        elif isinstance(node, ast.Name):
            allowed = {"x", *_SAFE_MATH_FUNCS.keys(), *_SAFE_MATH_CONSTS.keys()}
            if node.id not in allowed:
                raise ValueError(f"Disallowed identifier {node.id!r} in expression {expr!r}.")
    return normalized


def eval_safe_math_expr(expr: str, x_val: float) -> float:
    """Safely evaluate a validated univariate expression in `x`."""
    normalized = validate_safe_math_expr(expr)
    env: dict[str, object] = {"x": float(x_val), **_SAFE_MATH_CONSTS, **_SAFE_MATH_FUNCS}
    val = eval(compile(normalized, "<axes_expr>", "eval"), {"__builtins__": {}}, env)  # noqa: S307
    return float(val)


class PlotCurveSpec(BaseModel):
    expr: str = Field(min_length=1, max_length=120)
    label: str = Field(default="", max_length=50)
    color: str = Field(default="YELLOW", max_length=30)
    x_min: float | None = None
    x_max: float | None = None

    @model_validator(mode="after")
    def _validate_curve(self) -> "PlotCurveSpec":
        self.expr = validate_safe_math_expr(self.expr)
        if self.x_min is not None and self.x_max is not None and self.x_min >= self.x_max:
            raise ValueError("Curve x_min must be strictly less than x_max.")
        return self


class PlotPointSpec(BaseModel):
    x: float
    y: float
    label: str = Field(default="", max_length=40)
    color: str = Field(default="ORANGE", max_length=30)


class ShadedRegionSpec(BaseModel):
    curve_index: int = Field(ge=0, le=2)
    other_curve_index: int | None = Field(default=None, ge=0, le=2)
    x_min: float
    x_max: float
    color: str = Field(default="BLUE", max_length=30)
    opacity: float = Field(default=0.25, ge=0.05, le=0.35)
    label: str = Field(default="", max_length=40)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "ShadedRegionSpec":
        if self.x_min >= self.x_max:
            raise ValueError("shaded_between.x_min must be strictly less than x_max.")
        return self


class AxesPlotSpec(BaseModel):
    title: str = Field(min_length=2, max_length=90)
    x_range: list[float] = Field(min_length=3, max_length=3)
    y_range: list[float] = Field(min_length=3, max_length=3)
    x_label: str = Field(default="x", min_length=1, max_length=24)
    y_label: str = Field(default="y", min_length=1, max_length=24)
    x_ticks: list[float] = Field(default_factory=list, max_length=8)
    y_ticks: list[float] = Field(default_factory=list, max_length=8)
    curves: list[PlotCurveSpec] = Field(min_length=1, max_length=3)
    points: list[PlotPointSpec] = Field(default_factory=list, max_length=4)
    shaded_between: ShadedRegionSpec | None = None
    equation_box: str = Field(default="", max_length=90)
    captions: list[str] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def _validate_axes_spec(self) -> "AxesPlotSpec":
        x_lo, x_hi, x_step = self.x_range
        y_lo, y_hi, y_step = self.y_range
        if x_lo >= x_hi or x_step <= 0:
            raise ValueError("x_range must be [x_min, x_max, step] with x_min < x_max and step > 0.")
        if y_lo >= y_hi or y_step <= 0:
            raise ValueError("y_range must be [y_min, y_max, step] with y_min < y_max and step > 0.")

        for idx, curve in enumerate(self.curves):
            c_lo = max(x_lo, curve.x_min) if curve.x_min is not None else x_lo
            c_hi = min(x_hi, curve.x_max) if curve.x_max is not None else x_hi
            if c_lo >= c_hi:
                raise ValueError(f"Curve {idx} x-range does not overlap axes x_range.")
            finite_pts = 0
            for step in range(41):
                xv = c_lo + (c_hi - c_lo) * (step / 40.0)
                try:
                    yv = eval_safe_math_expr(curve.expr, xv)
                except (ValueError, ZeroDivisionError, OverflowError):
                    continue
                if math.isfinite(yv) and y_lo <= yv <= y_hi:
                    finite_pts += 1
            if finite_pts < 2:
                raise ValueError(
                    f"Curve {idx} ({curve.expr}) has fewer than 2 in-bounds points in "
                    f"[{c_lo}, {c_hi}] x [{y_lo}, {y_hi}]."
                )

        if self.shaded_between is not None:
            sb = self.shaded_between
            if sb.curve_index >= len(self.curves):
                raise ValueError("shaded_between.curve_index exceeds number of curves.")
            if sb.other_curve_index is not None and sb.other_curve_index >= len(self.curves):
                raise ValueError("shaded_between.other_curve_index exceeds number of curves.")
            if sb.other_curve_index == sb.curve_index:
                raise ValueError("shaded_between.other_curve_index must differ from curve_index.")
        return self
