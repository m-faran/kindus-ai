"""Deterministic Python scene compiler for structured visual specifications."""

from __future__ import annotations

import math
import re

from manim_layout import _normalize_inline_latex_to_unicode
from schemas import AxesPlotSpec, PlotCurveSpec, StyleGuide, eval_safe_math_expr, validate_safe_math_expr

_MATH_MODULE_FUNCS = ("sin", "cos", "tan", "exp", "log10", "log", "sqrt")
_MATH_MODULE_CONSTS = ("pi", "e")
_FUNC_RE = re.compile(r"\b(" + "|".join(_MATH_MODULE_FUNCS) + r")\b")
_CONST_RE = re.compile(r"\b(" + "|".join(_MATH_MODULE_CONSTS) + r")\b")
_NUMERIC_CONST_RE = re.compile(r"[+-]?\d+(?:\.\d+)?")
_VERTICAL_LINE_LABEL_RE = re.compile(
    r"(?:^|[^A-Za-z0-9_])x\s*=\s*([+-]?\d+(?:\.\d+)?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _coerce_vertical_line_curve(curve: PlotCurveSpec, y_lo: float, y_hi: float) -> PlotCurveSpec:
    if curve.is_parametric or curve.expr is None:
        return curve
    expr_str = curve.expr.strip()
    if not _NUMERIC_CONST_RE.fullmatch(expr_str):
        return curve
    const_val = float(expr_str)
    if not math.isfinite(const_val):
        return curve
    label_match = _VERTICAL_LINE_LABEL_RE.search(curve.label.replace("\u2212", "-"))
    if label_match is None:
        return curve
    label_val = float(label_match.group(1))
    if not math.isfinite(label_val) or abs(label_val - const_val) > 1e-6:
        return curve
    return curve.model_copy(
        update={
            "expr": None,
            "x_expr": str(const_val),
            "y_expr": "t",
            "t_min": y_lo,
            "t_max": y_hi,
            "x_min": None,
            "x_max": None,
        }
    )


def _rewrite_math_expr(expr: str, *, var: str = "x") -> str:
    normalized = validate_safe_math_expr(expr, var=var)
    rewritten = _FUNC_RE.sub(r"math.\1", normalized)
    rewritten = _CONST_RE.sub(r"math.\1", rewritten)
    return rewritten


def to_python_math_lambda(expr: str, *, var: str = "x") -> str:
    """Convert a validated AxesPlotSpec expression into a `lambda <var>: ...` Python source string."""
    return f"lambda {var}: {_rewrite_math_expr(expr, var=var)}"


def _compute_in_bounds_x_ranges(
    expr: str,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    samples: int = 240,
) -> list[tuple[float, float]]:
    """Return all contiguous sub-intervals in [x_lo, x_hi] where y stays in [y_lo, y_hi]."""
    y_tol = max(1e-6, 0.01 * (y_hi - y_lo))
    valid_runs: list[list[float]] = []
    current_run: list[float] = []

    for idx in range(samples + 1):
        xv = x_lo + (x_hi - x_lo) * (idx / float(samples))
        try:
            yv = eval_safe_math_expr(expr, xv)
        except (ValueError, ZeroDivisionError, OverflowError):
            yv = float("nan")
        if math.isfinite(yv) and (y_lo - y_tol) <= yv <= (y_hi + y_tol):
            current_run.append(xv)
        else:
            if len(current_run) >= 2:
                valid_runs.append(current_run)
            current_run = []
    if len(current_run) >= 2:
        valid_runs.append(current_run)

    if not valid_runs:
        raise ValueError(
            f"Curve '{expr}' has no contiguous visible segment inside "
            f"[{x_lo}, {x_hi}] x [{y_lo}, {y_hi}]."
        )
    branches: list[tuple[float, float]] = []
    for run in valid_runs:
        lo = x_lo if abs(run[0] - x_lo) < 1e-9 else round(run[0], 4)
        hi = x_hi if abs(run[-1] - x_hi) < 1e-9 else round(run[-1], 4)
        if hi > lo:
            branches.append((lo, hi))
    if not branches:
        raise ValueError(
            f"Curve '{expr}' has no positive-width visible segment inside "
            f"[{x_lo}, {x_hi}] x [{y_lo}, {y_hi}]."
        )
    return branches


def _compute_in_bounds_x_range(
    expr: str,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    samples: int = 200,
) -> tuple[float, float]:
    """Return the longest contiguous sub-interval in [x_lo, x_hi] where y stays in [y_lo, y_hi]."""
    branches = _compute_in_bounds_x_ranges(expr, x_lo, x_hi, y_lo, y_hi, samples=samples)
    return max(branches, key=lambda span: span[1] - span[0])


def _compute_in_bounds_t_ranges(
    x_expr: str,
    y_expr: str,
    t_min: float,
    t_max: float,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    samples: int = 240,
) -> list[tuple[float, float]]:
    """Return all contiguous sub-intervals in [t_min, t_max] where (x(t), y(t)) stays in bounds."""
    x_tol = max(1e-6, 0.01 * (x_hi - x_lo))
    y_tol = max(1e-6, 0.01 * (y_hi - y_lo))
    valid_runs: list[list[float]] = []
    current_run: list[float] = []

    for idx in range(samples + 1):
        tv = t_min + (t_max - t_min) * (idx / float(samples))
        try:
            xv = eval_safe_math_expr(x_expr, tv, var="t")
            yv = eval_safe_math_expr(y_expr, tv, var="t")
        except (ValueError, ZeroDivisionError, OverflowError):
            xv = yv = float("nan")
        if (
            math.isfinite(xv)
            and math.isfinite(yv)
            and (x_lo - x_tol) <= xv <= (x_hi + x_tol)
            and (y_lo - y_tol) <= yv <= (y_hi + y_tol)
        ):
            current_run.append(tv)
        else:
            if len(current_run) >= 2:
                valid_runs.append(current_run)
            current_run = []
    if len(current_run) >= 2:
        valid_runs.append(current_run)

    if not valid_runs:
        raise ValueError(
            f"Parametric curve ({x_expr}, {y_expr}) has no contiguous visible segment inside "
            f"[{x_lo}, {x_hi}] x [{y_lo}, {y_hi}]."
        )
    branches: list[tuple[float, float]] = []
    for run in valid_runs:
        lo = t_min if abs(run[0] - t_min) < 1e-9 else round(run[0], 4)
        hi = t_max if abs(run[-1] - t_max) < 1e-9 else round(run[-1], 4)
        if hi > lo:
            branches.append((lo, hi))
    if not branches:
        raise ValueError(
            f"Parametric curve ({x_expr}, {y_expr}) has no positive-width segment inside "
            f"[{x_lo}, {x_hi}] x [{y_lo}, {y_hi}]."
        )
    return branches


def _pick_overlapping_branch(
    branches: list[tuple[str, float, float]],
    x_min: float,
    x_max: float,
) -> tuple[str, float, float] | None:
    best: tuple[str, float, float] | None = None
    best_overlap = 0.0
    for var_name, b_lo, b_hi in branches:
        ov = min(x_max, b_hi) - max(x_min, b_lo)
        if ov > best_overlap:
            best_overlap = ov
            best = (var_name, b_lo, b_hi)
    return best


def compile_axes_plot_scene(
    spec: AxesPlotSpec,
    *,
    style_guide: StyleGuide | None = None,
    target_duration_seconds: float | None = None,
    beat_durations: list[float] | None = None,
) -> str:
    """Compile a validated AxesPlotSpec JSON object into overlap-free Manim Python code."""
    sg = style_guide or StyleGuide()
    title_color = sg.primary_color or "BLUE"
    font_family = sg.font_family or "DejaVu Sans"
    title_font_size = min(30, sg.title_font_size or 28)
    caption_font_size = sg.caption_font_size or 22

    x_lo, x_hi, x_step = [float(v) for v in spec.x_range]
    y_lo, y_hi, y_step = [float(v) for v in spec.y_range]

    curves = [_coerce_vertical_line_curve(curve, y_lo, y_hi) for curve in spec.curves]
    has_parametric = any(curve.is_parametric for curve in curves)
    curve_branches: list[list[tuple[float, float]]] = []
    for curve in curves:
        if curve.is_parametric:
            assert curve.x_expr is not None and curve.y_expr is not None
            assert curve.t_min is not None and curve.t_max is not None
            branches = _compute_in_bounds_t_ranges(
                curve.x_expr,
                curve.y_expr,
                curve.t_min,
                curve.t_max,
                x_lo,
                x_hi,
                y_lo,
                y_hi,
            )
            curve_branches.append(branches)
        else:
            assert curve.expr is not None
            c_lo = max(x_lo, curve.x_min) if curve.x_min is not None else x_lo
            c_hi = min(x_hi, curve.x_max) if curve.x_max is not None else x_hi
            curve_branches.append(_compute_in_bounds_x_ranges(curve.expr, c_lo, c_hi, y_lo, y_hi))

    clean_durs = (
        [round(max(0.5, float(d)), 3) for d in beat_durations if d is not None]
        if beat_durations
        else []
    )
    use_beats = bool(clean_durs)

    axes_w = 5.2 if spec.equation_box.strip() else 6.6
    axes_h = 3.2

    lines: list[str] = ["import math"]
    if has_parametric:
        lines.append("import numpy as np")
    layout_imports = [
        "    BeatClock," if use_beats else "",
        "    CaptionManager,",
        "    fit_to_stage,",
        "    make_equation_box,",
        "    make_labeled_axes,",
        "    make_title,",
        "    place_curve_label,",
        "    place_label_with_clearance,",
        "    prune_overlapping_ticks,",
        "    resolve_color,",
    ]
    lines.extend(
        [
            "from manim import *",
            "from manim_layout import (",
            *[imp for imp in layout_imports if imp],
            ")",
            "",
            "",
            "class GeneratedScene(Scene):",
            "    def construct(self):",
            f"        title = make_title({spec.title!r}, color=resolve_color({title_color!r}), font_size={title_font_size}, font={font_family!r})",
            f"        captions = CaptionManager(self, font_size={caption_font_size}, font={font_family!r})",
            *(
                [f"        clock = BeatClock(self, {clean_durs!r})"]
                if use_beats
                else []
            ),
            "        self.play(Write(title), run_time=0.6)",
            "",
            "        axes, axis_labels, tick_labels = make_labeled_axes(",
            f"            x_range={[x_lo, x_hi, x_step]!r},",
            f"            y_range={[y_lo, y_hi, y_step]!r},",
            f"            x_label={_normalize_inline_latex_to_unicode(spec.x_label)!r},",
            f"            y_label={_normalize_inline_latex_to_unicode(spec.y_label)!r},",
            f"            x_ticks={list(spec.x_ticks)!r},",
            f"            y_ticks={list(spec.y_ticks)!r},",
            f"            x_length={axes_w!r},",
            f"            y_length={axes_h!r},",
            f"            axis_color=resolve_color({sg.muted_color!r}),",
            f"            font={font_family!r},",
            "        )",
        ]
    )

    has_eq_box = bool(spec.equation_box.strip())
    if has_eq_box:
        lines.extend(
            [
                f"        eq_box = make_equation_box({spec.equation_box!r}, color=resolve_color({sg.secondary_color!r}), max_width=4.7, font={font_family!r})",
                "        eq_box.next_to(VGroup(axes, axis_labels, tick_labels), RIGHT, buff=0.45)",
                "        fit_to_stage(VGroup(axes, axis_labels, tick_labels, eq_box))",
            ]
        )
    else:
        lines.append("        fit_to_stage(VGroup(axes, axis_labels, tick_labels))")

    lines.extend(["        curves = []", "        curve_labels = []"])
    curve_branch_vars: list[list[tuple[str, float, float]]] = []
    for idx, (curve, branches) in enumerate(zip(curves, curve_branches)):
        bvars: list[tuple[str, float, float]] = []
        for b_idx, (p_lo, p_hi) in enumerate(branches):
            var_name = f"curve_{idx}" if len(branches) == 1 else f"curve_{idx}_{b_idx}"
            if curve.is_parametric:
                assert curve.x_expr is not None and curve.y_expr is not None
                x_rw = _rewrite_math_expr(curve.x_expr, var="t")
                y_rw = _rewrite_math_expr(curve.y_expr, var="t")
                dt = max(0.01, round((p_hi - p_lo) / 100.0, 4))
                lines.append(
                    f"        {var_name} = axes.plot_parametric_curve("
                    f"lambda t: np.array([{x_rw}, {y_rw}, 0.0]), "
                    f"t_range=[{p_lo!r}, {p_hi!r}, {dt!r}], "
                    f"color=resolve_color({curve.color!r}))"
                )
            else:
                assert curve.expr is not None
                lam = to_python_math_lambda(curve.expr)
                lines.append(
                    f"        {var_name} = axes.plot({lam}, x_range=[{p_lo!r}, {p_hi!r}], color=resolve_color({curve.color!r}))"
                )
            lines.append(f"        curves.append({var_name})")
            bvars.append((var_name, p_lo, p_hi))
        curve_branch_vars.append(bvars)

    lines.extend(["        shaded_regions = []", "        shaded_labels = []"])
    shaded_meta: list[tuple[str, str, str, str]] = []  # (var_name, label, color, direction)
    for r_idx, sb in enumerate(spec.shaded_regions):
        var_name = f"shaded_{r_idx}"
        if sb.orientation == "horizontal":
            assert sb.y_min is not None and sb.y_max is not None
            b_y_lo = max(sb.y_min, y_lo)
            b_y_hi = min(sb.y_max, y_hi)
            if b_y_hi <= b_y_lo:
                continue
            lines.append(
                f"        {var_name} = Polygon("
                f"axes.c2p({x_lo!r}, {b_y_lo!r}), "
                f"axes.c2p({x_hi!r}, {b_y_lo!r}), "
                f"axes.c2p({x_hi!r}, {b_y_hi!r}), "
                f"axes.c2p({x_lo!r}, {b_y_hi!r}), "
                f"fill_color=resolve_color({sb.color!r}), "
                f"fill_opacity={min(0.35, sb.opacity)!r}, "
                f"stroke_width=0).set_z_index(0)"
            )
            lines.append(f"        shaded_regions.append({var_name})")
            shaded_meta.append((var_name, sb.label.strip(), sb.color, "RIGHT"))
            continue

        assert sb.curve_index is not None and sb.x_min is not None and sb.x_max is not None
        if curves[sb.curve_index].is_parametric:
            continue
        if sb.other_curve_index is not None and curves[sb.other_curve_index].is_parametric:
            continue
        primary = _pick_overlapping_branch(curve_branch_vars[sb.curve_index], sb.x_min, sb.x_max)
        if primary is None:
            continue
        p_var, lo1, hi1 = primary
        s_lo = max(sb.x_min, lo1)
        s_hi = min(sb.x_max, hi1)
        bounded_kw = ""
        if sb.other_curve_index is not None:
            other = _pick_overlapping_branch(curve_branch_vars[sb.other_curve_index], s_lo, s_hi)
            if other is None:
                continue
            o_var, lo2, hi2 = other
            s_lo = max(s_lo, lo2)
            s_hi = min(s_hi, hi2)
            bounded_kw = f", bounded_graph={o_var}"
        if s_hi <= s_lo:
            continue
        lines.append(
            f"        {var_name} = axes.get_area({p_var}, x_range=[{s_lo!r}, {s_hi!r}]{bounded_kw}, "
            f"color=resolve_color({sb.color!r}), opacity={min(0.35, sb.opacity)!r}).set_z_index(0)"
        )
        lines.append(f"        shaded_regions.append({var_name})")
        shaded_meta.append((var_name, sb.label.strip(), sb.color, "UP"))

    resolved_points: list[tuple[float, float, str, str]] = []
    for pt in spec.points:
        if (x_lo - 1e-6) <= pt.x <= (x_hi + 1e-6) and (y_lo - 1e-6) <= pt.y <= (y_hi + 1e-6):
            resolved_points.append((pt.x, pt.y, pt.label, pt.color))
    for pt in spec.points_on_curve:
        target_curve = curves[pt.curve_index]
        if target_curve.expr is None:
            raise ValueError("points_on_curve cannot target a parametric or vertical curve.")
        y_val = round(eval_safe_math_expr(target_curve.expr, pt.x), 6)
        if (x_lo - 1e-6) <= pt.x <= (x_hi + 1e-6) and (y_lo - 1e-6) <= y_val <= (y_hi + 1e-6):
            resolved_points.append((pt.x, y_val, pt.label, pt.color))

    lines.extend(["        dots = []", "        dot_labels = []", "        leader_lines = []"])
    for idx, (px, py, _lbl, pcolor) in enumerate(resolved_points):
        lines.append(
            f"        dot_{idx} = Dot(axes.c2p({px!r}, {py!r}), radius=0.075, color=resolve_color({pcolor!r})).set_z_index(8)"
        )
        lines.append(f"        dots.append(dot_{idx})")

    lines.append("        prune_overlapping_ticks(tick_labels, [*curves, *shaded_regions])")

    obstacle_parts = ["axes", "axis_labels", "tick_labels", "*curves", "*dots", "*shaded_regions"]
    if has_eq_box:
        obstacle_parts.append("eq_box")
    lines.append(f"        obstacles = [{', '.join(obstacle_parts)}]")

    for idx, curve in enumerate(curves):
        if curve.label.strip():
            longest_var, _, _ = max(curve_branch_vars[idx], key=lambda item: item[2] - item[1])
            curve_label = _normalize_inline_latex_to_unicode(curve.label.strip())
            lines.append(
                f"        c_lbl_{idx} = place_curve_label("
                f"Text({curve_label!r}, font_size=18, color=resolve_color({curve.color!r}), font={font_family!r}), "
                f"{longest_var}, obstacles=obstacles, buff=0.26)"
            )
            lines.append(f"        curve_labels.append(c_lbl_{idx})")
            lines.append(f"        obstacles.append(c_lbl_{idx})")

    for idx, (s_var, s_label, s_color, s_dir) in enumerate(shaded_meta):
        if s_label:
            shaded_label = _normalize_inline_latex_to_unicode(s_label)
            lines.append(
                f"        shaded_lbl_{idx} = place_label_with_clearance("
                f"Text({shaded_label!r}, font_size=18, color=resolve_color({s_color!r}), font={font_family!r}), "
                f"{s_var}, direction={s_dir}, obstacles=obstacles, buff=0.26, leaders_out=leader_lines)"
            )
            lines.append(f"        shaded_labels.append(shaded_lbl_{idx})")
            lines.append(f"        obstacles.append(shaded_lbl_{idx})")

    for idx, (_px, _py, plabel, pcolor) in enumerate(resolved_points):
        if plabel.strip():
            point_label = _normalize_inline_latex_to_unicode(plabel.strip())
            lines.append(
                f"        d_lbl_{idx} = place_label_with_clearance("
                f"Text({point_label!r}, font_size=18, color=resolve_color({pcolor!r}), font={font_family!r}), "
                f"dot_{idx}, direction=UR, obstacles=obstacles, buff=0.24, leaders_out=leader_lines)"
            )
            lines.append(f"        dot_labels.append(d_lbl_{idx})")
            lines.append(f"        obstacles.append(d_lbl_{idx})")

    lines.append("")
    if not use_beats:
        if has_eq_box:
            lines.append("        self.play(Create(axes), Write(axis_labels), FadeIn(tick_labels), FadeIn(eq_box), run_time=1.1)")
        else:
            lines.append("        self.play(Create(axes), Write(axis_labels), FadeIn(tick_labels), run_time=1.1)")

        lines.append("        self.play(*[Create(c) for c in curves], run_time=1.0)")
        lines.append("        if curve_labels:")
        lines.append("            self.play(*[FadeIn(lbl) for lbl in curve_labels], run_time=0.5)")
        if shaded_meta:
            lines.append("        if shaded_regions:")
            lines.append("            self.play(*[FadeIn(s) for s in shaded_regions], *[FadeIn(lbl) for lbl in shaded_labels], run_time=0.7)")

        lines.append("        if dots:")
        lines.append("            self.play(*[FadeIn(d) for d in dots], *[Write(lbl) for lbl in dot_labels], run_time=0.7)")
        lines.append("        if leader_lines:")
        lines.append("            self.play(*[Create(ln) for ln in leader_lines], run_time=0.35)")

        base_anim_time = 0.6 + 1.1 + 1.0 + (0.7 if shaded_meta else 0.0) + (0.7 if resolved_points else 0.0)
        caption_anim_time = len(spec.captions) * 0.70
        remaining_wait = max(3.0, (target_duration_seconds or 7.5) - base_anim_time - caption_anim_time)
        per_caption_wait = max(1.6, round(remaining_wait / max(len(spec.captions), 1), 2))

        for cap_idx, cap in enumerate(spec.captions):
            hold = max(2.0, per_caption_wait) if cap_idx == len(spec.captions) - 1 else per_caption_wait
            lines.append(f"        captions.show({cap.strip()[:65]!r}, run_time=0.35)")
            lines.append(f"        self.wait({hold!r})")

        return "\n".join(lines) + "\n"

    raw_caps = [c.strip()[:65] for c in spec.captions if c.strip()] or [spec.title.strip()[:65]]
    n_beats = len(clean_durs)
    beat_caps = [raw_caps[i] if i < len(raw_caps) else raw_caps[-1] for i in range(n_beats)]
    axes_play_args = (
        "Create(axes), Write(axis_labels), FadeIn(tick_labels), FadeIn(eq_box)"
        if has_eq_box
        else "Create(axes), Write(axis_labels), FadeIn(tick_labels)"
    )

    def _emit_details(indent: str, *, stagger_dots: bool) -> None:
        if shaded_meta:
            lines.append(f"{indent}if shaded_regions:")
            lines.append(
                f"{indent}    self.play(*[FadeIn(s) for s in shaded_regions], *[FadeIn(lbl) for lbl in shaded_labels], run_time=0.8)"
            )
        if resolved_points:
            if stagger_dots and len(resolved_points) > 1:
                per_dot_rt = round(min(0.65, max(0.35, 1.8 / len(resolved_points))), 2)
                for idx, (_px, _py, plabel, _pcolor) in enumerate(resolved_points):
                    if plabel.strip():
                        lines.append(
                            f"{indent}self.play(FadeIn(dot_{idx}), Write(d_lbl_{idx}), run_time={per_dot_rt!r})"
                        )
                    else:
                        lines.append(
                            f"{indent}self.play(FadeIn(dot_{idx}), run_time={per_dot_rt!r})"
                        )
            else:
                lines.append(f"{indent}if dots:")
                lines.append(
                    f"{indent}    self.play(*[FadeIn(d) for d in dots], *[Write(lbl) for lbl in dot_labels], run_time=0.8)"
                )
        lines.append(f"{indent}if leader_lines:")
        lines.append(f"{indent}    self.play(*[Create(ln) for ln in leader_lines], run_time=0.35)")

    def _emit_highlight(indent: str, *, final: bool = False) -> None:
        if has_eq_box:
            anim = "Circumscribe(eq_box)" if final else "Indicate(eq_box)"
            lines.append(f"{indent}self.play({anim}, run_time=1.1)")
        elif resolved_points:
            lines.append(f"{indent}self.play(Indicate(dots[-1]), run_time=1.0)")
        else:
            lines.append(f"{indent}self.play(Indicate(curves[0]), run_time=1.0)")

    if n_beats == 1:
        lines.append(f"        with clock.beat(0, captions, {beat_caps[0]!r}):")
        lines.append(f"            self.play({axes_play_args}, run_time=1.2)")
        lines.append("            self.play(*[Create(c) for c in curves], run_time=1.2)")
        lines.append("            if curve_labels:")
        lines.append("                self.play(*[FadeIn(lbl) for lbl in curve_labels], run_time=0.5)")
        _emit_details("            ", stagger_dots=False)
    elif n_beats == 2:
        curve_rt = round(min(2.0, max(1.0, clean_durs[0] * 0.35)), 2)
        lines.append(f"        with clock.beat(0, captions, {beat_caps[0]!r}):")
        lines.append(f"            self.play({axes_play_args}, run_time=1.3)")
        lines.append(f"            self.play(*[Create(c) for c in curves], run_time={curve_rt!r})")
        lines.append("            if curve_labels:")
        lines.append("                self.play(*[FadeIn(lbl) for lbl in curve_labels], run_time=0.5)")
        lines.append(f"        with clock.beat(1, captions, {beat_caps[1]!r}):")
        if shaded_meta or resolved_points:
            _emit_details("            ", stagger_dots=True)
        else:
            _emit_highlight("            ", final=True)
    else:
        axes_rt = round(min(2.2, max(1.4, clean_durs[0] * 0.4)), 2)
        curve_rt = round(min(2.4, max(1.2, clean_durs[1] * 0.45)), 2)
        lines.append(f"        with clock.beat(0, captions, {beat_caps[0]!r}):")
        lines.append(f"            self.play({axes_play_args}, run_time={axes_rt!r})")
        lines.append(f"        with clock.beat(1, captions, {beat_caps[1]!r}):")
        lines.append(f"            self.play(*[Create(c) for c in curves], run_time={curve_rt!r})")
        lines.append("            if curve_labels:")
        lines.append("                self.play(*[FadeIn(lbl) for lbl in curve_labels], run_time=0.55)")
        lines.append(f"        with clock.beat(2, captions, {beat_caps[2]!r}):")
        if shaded_meta or resolved_points:
            _emit_details("            ", stagger_dots=True)
        else:
            _emit_highlight("            ", final=(n_beats == 3))
        for b_idx in range(3, n_beats):
            lines.append(f"        with clock.beat({b_idx}, captions, {beat_caps[b_idx]!r}):")
            _emit_highlight("            ", final=(b_idx == n_beats - 1))

    return "\n".join(lines) + "\n"
