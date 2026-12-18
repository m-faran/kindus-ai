"""Deterministic Python scene compiler for structured visual specifications."""

from __future__ import annotations

import math
import re

from schemas import AxesPlotSpec, StyleGuide, eval_safe_math_expr, validate_safe_math_expr

_MATH_MODULE_FUNCS = ("sin", "cos", "tan", "exp", "log10", "log", "sqrt")
_MATH_MODULE_CONSTS = ("pi", "e")
_FUNC_RE = re.compile(r"\b(" + "|".join(_MATH_MODULE_FUNCS) + r")\b")
_CONST_RE = re.compile(r"\b(" + "|".join(_MATH_MODULE_CONSTS) + r")\b")


def to_python_math_lambda(expr: str) -> str:
    """Convert a validated AxesPlotSpec expression into a `lambda x: ...` Python source string."""
    normalized = validate_safe_math_expr(expr)
    rewritten = _FUNC_RE.sub(r"math.\1", normalized)
    rewritten = _CONST_RE.sub(r"math.\1", rewritten)
    return f"lambda x: {rewritten}"


def _compute_in_bounds_x_range(
    expr: str,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    samples: int = 200,
) -> tuple[float, float]:
    """Return the longest contiguous sub-interval in [x_lo, x_hi] where y stays in [y_lo, y_hi]."""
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
    longest = max(valid_runs, key=lambda run: run[-1] - run[0])
    return (round(longest[0], 4), round(longest[-1], 4))


def compile_axes_plot_scene(
    spec: AxesPlotSpec,
    *,
    style_guide: StyleGuide | None = None,
    target_duration_seconds: float | None = None,
) -> str:
    """Compile a validated AxesPlotSpec JSON object into overlap-free Manim Python code."""
    sg = style_guide or StyleGuide()
    title_color = sg.primary_color or "BLUE"
    font_family = sg.font_family or "DejaVu Sans"
    title_font_size = min(30, sg.title_font_size or 28)
    caption_font_size = sg.caption_font_size or 22

    x_lo, x_hi, x_step = [float(v) for v in spec.x_range]
    y_lo, y_hi, y_step = [float(v) for v in spec.y_range]

    curve_bounds: list[tuple[float, float]] = []
    for curve in spec.curves:
        c_lo = max(x_lo, curve.x_min) if curve.x_min is not None else x_lo
        c_hi = min(x_hi, curve.x_max) if curve.x_max is not None else x_hi
        plot_lo, plot_hi = _compute_in_bounds_x_range(curve.expr, c_lo, c_hi, y_lo, y_hi)
        curve_bounds.append((plot_lo, plot_hi))

    axes_w = 5.4 if spec.equation_box.strip() else 6.6
    axes_h = 3.2

    lines: list[str] = [
        "import math",
        "from manim import *",
        "from manim_layout import (",
        "    CaptionManager,",
        "    fit_to_stage,",
        "    make_equation_box,",
        "    make_labeled_axes,",
        "    make_title,",
        "    place_curve_label,",
        "    place_label_with_clearance,",
        "    prune_overlapping_ticks,",
        "    resolve_color,",
        ")",
        "",
        "",
        "class GeneratedScene(Scene):",
        "    def construct(self):",
        f"        title = make_title({spec.title!r}, color=resolve_color({title_color!r}), font_size={title_font_size}, font={font_family!r})",
        f"        captions = CaptionManager(self, font_size={caption_font_size}, font={font_family!r})",
        "        self.play(Write(title), run_time=0.6)",
        "",
        "        axes, axis_labels, tick_labels = make_labeled_axes(",
        f"            x_range={[x_lo, x_hi, x_step]!r},",
        f"            y_range={[y_lo, y_hi, y_step]!r},",
        f"            x_label={spec.x_label!r},",
        f"            y_label={spec.y_label!r},",
        f"            x_ticks={list(spec.x_ticks)!r},",
        f"            y_ticks={list(spec.y_ticks)!r},",
        f"            x_length={axes_w!r},",
        f"            y_length={axes_h!r},",
        f"            axis_color=resolve_color({sg.muted_color!r}),",
        f"            font={font_family!r},",
        "        )",
    ]

    has_eq_box = bool(spec.equation_box.strip())
    if has_eq_box:
        lines.extend(
            [
                f"        eq_box = make_equation_box({spec.equation_box!r}, color=resolve_color({sg.secondary_color!r}), max_width=4.4, font={font_family!r})",
                "        eq_box.next_to(VGroup(axes, axis_labels, tick_labels), RIGHT, buff=0.55)",
                "        fit_to_stage(VGroup(axes, axis_labels, tick_labels, eq_box))",
            ]
        )
    else:
        lines.append("        fit_to_stage(VGroup(axes, axis_labels, tick_labels))")

    lines.extend(["        curves = []", "        curve_labels = []"])
    for idx, (curve, (p_lo, p_hi)) in enumerate(zip(spec.curves, curve_bounds)):
        lam = to_python_math_lambda(curve.expr)
        lines.append(
            f"        curve_{idx} = axes.plot({lam}, x_range=[{p_lo!r}, {p_hi!r}], color=resolve_color({curve.color!r}))"
        )
        lines.append(f"        curves.append(curve_{idx})")

    shaded_var = "None"
    shaded_label = ""
    shaded_color = "BLUE"
    if spec.shaded_between is not None:
        sb = spec.shaded_between
        lo1, hi1 = curve_bounds[sb.curve_index]
        s_lo = max(sb.x_min, lo1)
        s_hi = min(sb.x_max, hi1)
        if sb.other_curve_index is not None:
            lo2, hi2 = curve_bounds[sb.other_curve_index]
            s_lo = max(s_lo, lo2)
            s_hi = min(s_hi, hi2)
        if s_hi > s_lo:
            shaded_var = "shaded_region"
            shaded_label = sb.label.strip()
            shaded_color = sb.color
            bounded_kw = (
                f", bounded_graph=curve_{sb.other_curve_index}"
                if sb.other_curve_index is not None
                else ""
            )
            lines.append(
                f"        shaded_region = axes.get_area(curve_{sb.curve_index}, x_range=[{s_lo!r}, {s_hi!r}]{bounded_kw}, color=resolve_color({sb.color!r}), opacity={min(0.35, sb.opacity)!r}).set_z_index(0)"
            )

    in_bounds_points = [
        pt
        for pt in spec.points
        if (x_lo - 1e-6) <= pt.x <= (x_hi + 1e-6) and (y_lo - 1e-6) <= pt.y <= (y_hi + 1e-6)
    ]
    lines.extend(["        dots = []", "        dot_labels = []"])
    for idx, pt in enumerate(in_bounds_points):
        lines.append(
            f"        dot_{idx} = Dot(axes.c2p({pt.x!r}, {pt.y!r}), radius=0.075, color=resolve_color({pt.color!r})).set_z_index(8)"
        )
        lines.append(f"        dots.append(dot_{idx})")

    tick_obstacles = ["*curves"]
    if shaded_var != "None":
        tick_obstacles.append(shaded_var)
    lines.append(f"        prune_overlapping_ticks(tick_labels, [{', '.join(tick_obstacles)}])")

    obstacle_parts = ["axes", "axis_labels", "tick_labels", "*curves", "*dots"]
    if has_eq_box:
        obstacle_parts.append("eq_box")
    if shaded_var != "None":
        obstacle_parts.append(shaded_var)
    lines.append(f"        obstacles = [{', '.join(obstacle_parts)}]")

    for idx, curve in enumerate(spec.curves):
        if curve.label.strip():
            lines.append(
                f"        c_lbl_{idx} = place_curve_label("
                f"Text({curve.label.strip()!r}, font_size=18, color=resolve_color({curve.color!r}), font={font_family!r}), "
                f"curve_{idx}, obstacles=obstacles, buff=0.26)"
            )
            lines.append(f"        curve_labels.append(c_lbl_{idx})")
            lines.append(f"        obstacles.append(c_lbl_{idx})")

    if shaded_var != "None" and shaded_label:
        lines.append(
            f"        shaded_lbl = place_label_with_clearance("
            f"Text({shaded_label!r}, font_size=18, color=resolve_color({shaded_color!r}), font={font_family!r}), "
            f"shaded_region, direction=UP, obstacles=obstacles, buff=0.26)"
        )
        lines.append("        obstacles.append(shaded_lbl)")

    for idx, pt in enumerate(in_bounds_points):
        if pt.label.strip():
            lines.append(
                f"        d_lbl_{idx} = place_label_with_clearance("
                f"Text({pt.label.strip()!r}, font_size=18, color=resolve_color({pt.color!r}), font={font_family!r}), "
                f"dot_{idx}, direction=UR, obstacles=obstacles, buff=0.24)"
            )
            lines.append(f"        dot_labels.append(d_lbl_{idx})")
            lines.append(f"        obstacles.append(d_lbl_{idx})")

    lines.append("")
    if has_eq_box:
        lines.append("        self.play(Create(axes), Write(axis_labels), FadeIn(tick_labels), FadeIn(eq_box), run_time=1.1)")
    else:
        lines.append("        self.play(Create(axes), Write(axis_labels), FadeIn(tick_labels), run_time=1.1)")

    lines.append("        self.play(*[Create(c) for c in curves], run_time=1.0)")
    lines.append("        if curve_labels:")
    lines.append("            self.play(*[FadeIn(lbl) for lbl in curve_labels], run_time=0.5)")
    if shaded_var != "None":
        if shaded_label:
            lines.append("        self.play(FadeIn(shaded_region), FadeIn(shaded_lbl), run_time=0.7)")
        else:
            lines.append("        self.play(FadeIn(shaded_region), run_time=0.7)")

    lines.append("        if dots:")
    lines.append("            self.play(*[FadeIn(d) for d in dots], *[Write(lbl) for lbl in dot_labels], run_time=0.7)")

    # Compute wait cadence from captions + optional target_duration_seconds
    base_anim_time = 0.6 + 1.1 + 1.0 + (0.7 if shaded_var != "None" else 0.0) + (0.7 if in_bounds_points else 0.0)
    caption_anim_time = len(spec.captions) * 0.70
    remaining_wait = max(3.0, (target_duration_seconds or 7.5) - base_anim_time - caption_anim_time)
    per_caption_wait = max(1.6, round(remaining_wait / max(len(spec.captions), 1), 2))

    for cap_idx, cap in enumerate(spec.captions):
        hold = max(2.0, per_caption_wait) if cap_idx == len(spec.captions) - 1 else per_caption_wait
        lines.append(f"        captions.show({cap.strip()[:65]!r}, run_time=0.35)")
        lines.append(f"        self.wait({hold!r})")

    return "\n".join(lines) + "\n"
