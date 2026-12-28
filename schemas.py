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


class SceneBeat(BaseModel):
    beat_id: int = Field(ge=1, le=8)
    narration: str = Field(min_length=3, max_length=240)
    caption: str = Field(min_length=2, max_length=90)
    visual_action: str = Field(min_length=5, max_length=260)
    audio_duration_seconds: float | None = Field(default=None, gt=0.0)


class SceneSpec(BaseModel):
    scene_number: int = Field(ge=1, le=4)
    scene_title: str = Field(min_length=2, max_length=100)
    visual_archetype: VisualArchetype = Field(default="process_flow")
    visual_instructions: str = Field(min_length=15)
    caption_summary: str = Field(min_length=5, max_length=160)
    narration_script: str = Field(default="", max_length=450)
    transition_note: str = Field(default="", max_length=250)
    recommended_primitives: list[str] = Field(default_factory=list)
    beats: list[SceneBeat] = Field(default_factory=list, max_length=6)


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


def normalize_math_expr(expr: str, var: str = "x") -> str:
    """Normalize common Unicode minus, caret power, and implicit digit-variable syntax."""
    if var not in ("x", "t"):
        raise ValueError(f"Unsupported math variable {var!r}; expected 'x' or 't'.")
    cleaned = expr.strip().replace("\u2212", "-").replace("^", "**")
    cleaned = re.sub(rf"(?<![A-Za-z_\d])(\d+(?:\.\d+)?)({re.escape(var)}\b|\()", r"\1*\2", cleaned)
    return cleaned


def validate_safe_math_expr(expr: str, *, var: str = "x") -> str:
    """Validate that a math expression uses only safe arithmetic in variable `var`."""
    if var not in ("x", "t"):
        raise ValueError(f"Unsupported math variable {var!r}; expected 'x' or 't'.")
    normalized = normalize_math_expr(expr, var=var)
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
            allowed = {var, *_SAFE_MATH_FUNCS.keys(), *_SAFE_MATH_CONSTS.keys()}
            if node.id not in allowed:
                raise ValueError(f"Disallowed identifier {node.id!r} in expression {expr!r}.")
    return normalized


def eval_safe_math_expr(expr: str, x_val: float, *, var: str = "x") -> float:
    """Safely evaluate a validated univariate expression in `var`."""
    normalized = validate_safe_math_expr(expr, var=var)
    env: dict[str, object] = {var: float(x_val), **_SAFE_MATH_CONSTS, **_SAFE_MATH_FUNCS}
    val = eval(compile(normalized, "<axes_expr>", "eval"), {"__builtins__": {}}, env)  # noqa: S307
    return float(val)


AXES_PLOT_SPEC_RULES: str = (
    "AxesPlotSpec rules:\n"
    "- Explicit curves use `expr` in variable `x` (`+`, `-`, `*`, `/`, `**`, `pi`, `e`, "
    "`sin`, `cos`, `tan`, `exp`, `log`, `log10`, `sqrt`, `abs`, e.g. `'0.5*x**2'`). "
    "Never use `np.` or `math.` prefixes, LaTeX, or `=` inside expressions.\n"
    "- Parametric curves omit `expr` and set `x_expr`, `y_expr` in variable `t` with "
    "`t_min < t_max` (never mix `expr` with `x_expr`/`y_expr`/`t_min`/`t_max`).\n"
    "- Keep `x_range` `[x_min, x_max, step]` and `y_range` `[y_min, y_max, step]` strictly "
    "increasing (`min < max`, `step > 0`) so curves and points stay in bounds.\n"
    "- Prefer `points_on_curve` (`curve_index`, `x`) for dots on an explicit `y = f(x)` curve; "
    "use standalone `points` (`x`, `y`) only for foci, intercepts, or parametric points.\n"
    "- `shaded_regions` supports `orientation='vertical'` (`curve_index`, optional distinct "
    "`other_curve_index`, `x_min < x_max`) or `orientation='horizontal'` (`y_min < y_max`, "
    "no curve_index/x bounds). Draw flat reference lines as constant `curves`, never zero-height bands.\n"
    "- Keep `equation_box` <= 90 chars and use allowed Manim colors: "
    "`BLUE`, `YELLOW`, `ORANGE`, `GREEN`, `RED`, `TEAL`, `PURPLE`, `GOLD`, `WHITE`, `GRAY_B`."
)


class PlotCurveSpec(BaseModel):
    expr: str | None = Field(
        default=None,
        max_length=120,
        description=(
            "Explicit y = f(x) math expression in `x` using only +,-,*,/,**,pi,e,sin,cos,tan,"
            "exp,log,log10,sqrt,abs (never `np.`/`math.` prefixes or `=`). Leave null for parametric curves."
        ),
    )
    x_expr: str | None = Field(
        default=None,
        max_length=120,
        description=(
            "Parametric x(t) expression in `t` using safe bare math ops/funcs (no `np.`/`math.`). "
            "Must be paired with `y_expr`, `t_min`, `t_max`, and `expr=null`."
        ),
    )
    y_expr: str | None = Field(
        default=None,
        max_length=120,
        description=(
            "Parametric y(t) expression in `t` using safe bare math ops/funcs (no `np.`/`math.`). "
            "Must be paired with `x_expr`, `t_min`, `t_max`, and `expr=null`."
        ),
    )
    t_min: float | None = Field(
        default=None,
        description="Parametric start parameter; required with `x_expr`/`y_expr` and must satisfy `t_min < t_max`.",
    )
    t_max: float | None = Field(
        default=None,
        description="Parametric end parameter; required with `x_expr`/`y_expr` and must satisfy `t_min < t_max`.",
    )
    label: str = Field(default="", max_length=50, description="Short curve legend/label (<= 50 chars).")
    color: str = Field(
        default="YELLOW",
        max_length=30,
        description="Allowed Manim color: BLUE, YELLOW, ORANGE, GREEN, RED, TEAL, PURPLE, GOLD, WHITE, or GRAY_B.",
    )
    x_min: float | None = Field(
        default=None,
        description="Optional explicit-curve domain start (`x_min < x_max`); leave null for parametric curves.",
    )
    x_max: float | None = Field(
        default=None,
        description="Optional explicit-curve domain end (`x_min < x_max`); leave null for parametric curves.",
    )

    @property
    def is_parametric(self) -> bool:
        return self.x_expr is not None

    @model_validator(mode="after")
    def _validate_curve(self) -> "PlotCurveSpec":
        has_param = any(v is not None for v in (self.x_expr, self.y_expr, self.t_min, self.t_max))
        if has_param:
            if self.expr is not None:
                raise ValueError("Specify either explicit `expr` or parametric (`x_expr`, `y_expr`, `t_min`, `t_max`), not both.")
            if self.x_min is not None or self.x_max is not None:
                raise ValueError("Parametric curves use `t_min`/`t_max`, not `x_min`/`x_max`.")
            if self.x_expr is None or self.y_expr is None or self.t_min is None or self.t_max is None:
                raise ValueError("Parametric curves require all of `x_expr`, `y_expr`, `t_min`, and `t_max`.")
            self.x_expr = validate_safe_math_expr(self.x_expr, var="t")
            self.y_expr = validate_safe_math_expr(self.y_expr, var="t")
            if self.t_min >= self.t_max:
                raise ValueError("Parametric curve t_min must be strictly less than t_max.")
            return self

        if self.expr is None:
            raise ValueError("Curve requires either `expr` or parametric (`x_expr`, `y_expr`, `t_min`, `t_max`).")
        self.expr = validate_safe_math_expr(self.expr, var="x")
        if self.x_min is not None and self.x_max is not None and self.x_min >= self.x_max:
            raise ValueError("Curve x_min must be strictly less than x_max.")
        return self


class PlotPointSpec(BaseModel):
    x: float = Field(description="Standalone point x-coordinate inside `x_range` (prefer `points_on_curve` for explicit curves).")
    y: float = Field(description="Standalone point y-coordinate inside `y_range`.")
    label: str = Field(default="", max_length=40, description="Concise point label (<= 40 chars).")
    color: str = Field(
        default="ORANGE",
        max_length=30,
        description="Allowed Manim color: BLUE, YELLOW, ORANGE, GREEN, RED, TEAL, PURPLE, GOLD, WHITE, or GRAY_B.",
    )


class PointOnCurve(BaseModel):
    """Curve-bound point whose y-coordinate is computed as y = f(x) from curves[curve_index]."""

    curve_index: int = Field(
        ge=0,
        le=2,
        description="0-based index of an explicit `y = f(x)` curve in `curves` (preferred over standalone `points`).",
    )
    x: float = Field(description="x-coordinate where y = f(x) is evaluated automatically.")
    label: str = Field(default="", max_length=40, description="Concise point label (<= 40 chars).")
    color: str = Field(
        default="ORANGE",
        max_length=30,
        description="Allowed Manim color: BLUE, YELLOW, ORANGE, GREEN, RED, TEAL, PURPLE, GOLD, WHITE, or GRAY_B.",
    )


class ShadedRegionSpec(BaseModel):
    orientation: Literal["vertical", "horizontal"] | None = Field(
        default=None,
        description="'vertical' (under/between explicit curves over `x_min < x_max`) or 'horizontal' (y-band `y_min < y_max`).",
    )
    curve_index: int | None = Field(
        default=None,
        ge=0,
        le=2,
        description="0-based explicit curve index for vertical bands; must be null for horizontal bands.",
    )
    other_curve_index: int | None = Field(
        default=None,
        ge=0,
        le=2,
        description="Optional distinct explicit curve index for between-curve vertical shading (`!= curve_index`).",
    )
    x_min: float | None = Field(
        default=None,
        description="Vertical band left bound (`x_min < x_max`); must be null for horizontal bands.",
    )
    x_max: float | None = Field(
        default=None,
        description="Vertical band right bound (`x_min < x_max`); must be null for horizontal bands.",
    )
    y_min: float | None = Field(
        default=None,
        description="Horizontal band lower bound (`y_min < y_max`, non-zero height); must be null for vertical bands.",
    )
    y_max: float | None = Field(
        default=None,
        description="Horizontal band upper bound (`y_min < y_max`, non-zero height); must be null for vertical bands.",
    )
    color: str = Field(
        default="BLUE",
        max_length=30,
        description="Allowed Manim color: BLUE, YELLOW, ORANGE, GREEN, RED, TEAL, PURPLE, GOLD, WHITE, or GRAY_B.",
    )
    opacity: float = Field(default=0.25, ge=0.05, le=0.35, description="Shading opacity in [0.05, 0.35].")
    label: str = Field(default="", max_length=40, description="Optional short region label (<= 40 chars).")

    @model_validator(mode="after")
    def _validate_bounds(self) -> "ShadedRegionSpec":
        has_y = self.y_min is not None or self.y_max is not None
        has_x_or_curve = any(
            v is not None for v in (self.curve_index, self.other_curve_index, self.x_min, self.x_max)
        )
        if self.orientation is None:
            self.orientation = "horizontal" if (has_y and not has_x_or_curve) else "vertical"

        if self.orientation == "horizontal":
            if has_x_or_curve:
                raise ValueError("Horizontal shaded region uses `y_min`/`y_max` only (no curve_index or x_min/x_max).")
            if self.y_min is None or self.y_max is None:
                raise ValueError("Horizontal shaded region requires both `y_min` and `y_max`.")
            if self.y_min >= self.y_max:
                raise ValueError("shaded_regions.y_min must be strictly less than y_max.")
            return self

        if has_y:
            raise ValueError("Vertical shaded region uses `curve_index` and `x_min`/`x_max` (no y_min/y_max).")
        if self.curve_index is None or self.x_min is None or self.x_max is None:
            raise ValueError("Vertical shaded region requires `curve_index`, `x_min`, and `x_max`.")
        if self.x_min >= self.x_max:
            raise ValueError("shaded_regions.x_min must be strictly less than x_max.")
        return self


class AxesPlotSpec(BaseModel):
    title: str = Field(min_length=2, max_length=90, description="Concise top-zone scene title (<= 90 chars).")
    x_range: list[float] = Field(
        min_length=3,
        max_length=3,
        description="[x_min, x_max, step] with strictly x_min < x_max and step > 0.",
    )
    y_range: list[float] = Field(
        min_length=3,
        max_length=3,
        description="[y_min, y_max, step] with strictly y_min < y_max and step > 0.",
    )
    x_label: str = Field(default="x", min_length=1, max_length=24, description="Short x-axis label (<= 24 chars).")
    y_label: str = Field(default="y", min_length=1, max_length=24, description="Short y-axis label (<= 24 chars).")
    x_ticks: list[float] = Field(default_factory=list, max_length=8, description="Clean numeric x-axis ticks (<= 8).")
    y_ticks: list[float] = Field(default_factory=list, max_length=8, description="Clean numeric y-axis ticks (<= 8).")
    curves: list[PlotCurveSpec] = Field(
        min_length=1,
        max_length=3,
        description="1 to 3 curves; each uses either explicit `expr` in `x` or parametric `x_expr`/`y_expr`/`t_min`/`t_max` in `t`, never both.",
    )
    points: list[PlotPointSpec] = Field(
        default_factory=list,
        max_length=4,
        description="Standalone (x, y) points (use only for foci, intercepts, or parametric points; prefer `points_on_curve` for explicit curves).",
    )
    points_on_curve: list[PointOnCurve] = Field(
        default_factory=list,
        max_length=4,
        description="Preferred for points on an explicit y = f(x) curve; y is computed automatically from curves[curve_index].",
    )
    shaded_regions: list[ShadedRegionSpec] = Field(
        default_factory=list,
        max_length=6,
        description="Up to 6 vertical (curve_index, optional distinct other_curve_index, x_min < x_max) or horizontal (y_min < y_max) bands.",
    )
    equation_box: str = Field(
        default="",
        max_length=90,
        description="Optional concise LaTeX or Unicode equation summary box (<= 90 chars).",
    )
    captions: list[str] = Field(
        min_length=1,
        max_length=6,
        description="1 to 6 short student-friendly bottom captions (match `beats` captions when beats are supplied).",
    )

    @model_validator(mode="after")
    def _validate_axes_spec(self) -> "AxesPlotSpec":
        x_lo, x_hi, x_step = self.x_range
        y_lo, y_hi, y_step = self.y_range
        if x_lo >= x_hi or x_step <= 0:
            raise ValueError("x_range must be [x_min, x_max, step] with x_min < x_max and step > 0.")
        if y_lo >= y_hi or y_step <= 0:
            raise ValueError("y_range must be [y_min, y_max, step] with y_min < y_max and step > 0.")

        for idx, curve in enumerate(self.curves):
            if curve.is_parametric:
                assert curve.x_expr is not None and curve.y_expr is not None
                assert curve.t_min is not None and curve.t_max is not None
                finite_pts = 0
                for step in range(81):
                    tv = curve.t_min + (curve.t_max - curve.t_min) * (step / 80.0)
                    try:
                        xv = eval_safe_math_expr(curve.x_expr, tv, var="t")
                        yv = eval_safe_math_expr(curve.y_expr, tv, var="t")
                    except (ValueError, ZeroDivisionError, OverflowError):
                        continue
                    if math.isfinite(xv) and math.isfinite(yv) and x_lo <= xv <= x_hi and y_lo <= yv <= y_hi:
                        finite_pts += 1
                if finite_pts < 2:
                    raise ValueError(
                        f"Parametric curve {idx} ({curve.x_expr}, {curve.y_expr}) has fewer than 2 "
                        f"in-bounds points in [{x_lo}, {x_hi}] x [{y_lo}, {y_hi}]."
                    )
                continue

            assert curve.expr is not None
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

        for pt_idx, pt in enumerate(self.points_on_curve):
            if pt.curve_index >= len(self.curves):
                raise ValueError(f"points_on_curve[{pt_idx}].curve_index exceeds number of curves.")
            target_curve = self.curves[pt.curve_index]
            if target_curve.is_parametric or target_curve.expr is None:
                raise ValueError(
                    f"points_on_curve[{pt_idx}] requires an explicit y = f(x) curve, not parametric."
                )
            try:
                yv = eval_safe_math_expr(target_curve.expr, pt.x)
            except (ValueError, ZeroDivisionError, OverflowError) as exc:
                raise ValueError(
                    f"points_on_curve[{pt_idx}] failed to evaluate at x={pt.x}: {exc}"
                ) from exc
            if not math.isfinite(yv):
                raise ValueError(
                    f"points_on_curve[{pt_idx}] evaluates to non-finite value at x={pt.x}."
                )

        for r_idx, region in enumerate(self.shaded_regions):
            if region.orientation == "horizontal":
                assert region.y_min is not None and region.y_max is not None
                if max(region.y_min, y_lo) >= min(region.y_max, y_hi):
                    raise ValueError(
                        f"shaded_regions[{r_idx}] horizontal band [{region.y_min}, {region.y_max}] "
                        f"does not overlap axes y_range [{y_lo}, {y_hi}]."
                    )
                continue

            assert region.curve_index is not None
            if region.curve_index >= len(self.curves):
                raise ValueError(f"shaded_regions[{r_idx}].curve_index exceeds number of curves.")
            if self.curves[region.curve_index].is_parametric:
                raise ValueError(
                    f"shaded_regions[{r_idx}] vertical band requires an explicit y = f(x) curve."
                )
            if region.other_curve_index is not None:
                if region.other_curve_index >= len(self.curves):
                    raise ValueError(f"shaded_regions[{r_idx}].other_curve_index exceeds number of curves.")
                if region.other_curve_index == region.curve_index:
                    raise ValueError(
                        f"shaded_regions[{r_idx}].other_curve_index must differ from curve_index."
                    )
                if self.curves[region.other_curve_index].is_parametric:
                    raise ValueError(
                        f"shaded_regions[{r_idx}].other_curve_index requires an explicit y = f(x) curve."
                    )
        return self
