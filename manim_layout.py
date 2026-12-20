"""Deterministic Manim layout builders for overlap-free Stage B educational scenes."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from manim import (
    Arrow,
    Axes,
    BLUE,
    DOWN,
    DR,
    DL,
    Dot,
    FadeIn,
    FadeOut,
    GOLD,
    GRAY_B,
    GREEN,
    LEFT,
    Line,
    Mobject,
    NumberLine,
    ORANGE,
    ParametricFunction,
    PINK,
    PURPLE,
    RED,
    RIGHT,
    RoundedRectangle,
    Scene,
    TEAL,
    Text,
    UL,
    UP,
    UR,
    VGroup,
    WHITE,
    YELLOW,
)

SAFE_X_MAX = 6.2
SAFE_Y_MAX = 3.4
STAGE_TOP = 2.30
STAGE_BOTTOM = -2.35
STAGE_MAX_WIDTH = 11.8
STAGE_MAX_HEIGHT = 4.35
DEFAULT_FONT = "DejaVu Sans"

_COLOR_MAP: dict[str, Any] = {
    "BLUE": BLUE,
    "YELLOW": YELLOW,
    "ORANGE": ORANGE,
    "GREEN": GREEN,
    "RED": RED,
    "WHITE": WHITE,
    "GRAY_B": GRAY_B,
    "GREY_B": GRAY_B,
    "TEAL": TEAL,
    "PURPLE": PURPLE,
    "GOLD": GOLD,
    "PINK": PINK,
}


def resolve_color(color: Any) -> Any:
    """Resolve a color name, hex code, or Manim color object into a Manim color."""
    if isinstance(color, str):
        key = color.strip().upper()
        if key in _COLOR_MAP:
            return _COLOR_MAP[key]
        return color.strip()
    return color


def make_title(
    text: str,
    color: Any = WHITE,
    font_size: int = 28,
    font: str = DEFAULT_FONT,
    max_width: float = 10.2,
) -> Text:
    """Build a bounded top title kept clear of the top-right scene badge."""
    mob = Text(text, font_size=font_size, color=resolve_color(color), font=font)
    if mob.width > max_width:
        mob.scale_to_fit_width(max_width)
    mob.to_edge(UP, buff=0.35)
    if mob.get_right()[0] > 4.9:
        mob.shift(LEFT * (mob.get_right()[0] - 4.9))
    mob.set_z_index(10)
    return mob


class CaptionManager:
    """Manage sequential bottom captions so old and new captions never overlap."""

    def __init__(
        self,
        scene: Scene,
        font_size: int = 22,
        color: Any = WHITE,
        font: str = DEFAULT_FONT,
        max_width: float = 11.8,
    ) -> None:
        self.scene = scene
        self.font_size = font_size
        self.color = resolve_color(color)
        self.font = font
        self.max_width = max_width
        self.current: Text | None = None

    def build(self, text: str) -> Text:
        """Create a fitted caption mobject positioned in the bottom caption band."""
        cap = Text(text, font_size=self.font_size, color=self.color, font=self.font)
        if cap.width > self.max_width:
            cap.scale_to_fit_width(self.max_width)
        cap.to_edge(DOWN, buff=0.3)
        cap.set_z_index(10)
        return cap

    def show(self, text: str, run_time: float = 0.35) -> Text:
        """Fade out the previous caption sequentially before fading in the next one."""
        next_cap = self.build(text)
        if self.current is not None:
            self.scene.play(FadeOut(self.current), run_time=run_time)
        self.scene.play(FadeIn(next_cap), run_time=run_time)
        self.current = next_cap
        return next_cap


def fit_to_stage(
    mob: Mobject,
    max_w: float = STAGE_MAX_WIDTH,
    max_h: float = STAGE_MAX_HEIGHT,
    center_y: float = 0.05,
) -> Mobject:
    """Proportionally scale and center a diagram inside the safe center stage."""
    scale_factors: list[float] = []
    if mob.width > max_w and mob.width > 0:
        scale_factors.append(max_w / mob.width)
    if mob.height > max_h and mob.height > 0:
        scale_factors.append(max_h / mob.height)
    if scale_factors:
        mob.scale(min(scale_factors))
    mob.move_to(np.array([0.0, center_y, 0.0]))
    return mob


def make_card(
    title: str,
    body: str = "",
    color: Any = BLUE,
    width: float = 3.6,
    min_height: float = 1.35,
    fill_opacity: float = 0.16,
    font: str = DEFAULT_FONT,
) -> VGroup:
    """Create an auto-sized card with fitted title and optional body text inside."""
    col = resolve_color(color)
    inner_max_w = max(1.2, width - 0.65)
    title_mob = Text(title, font_size=22, color=col, font=font)
    if title_mob.width > inner_max_w:
        title_mob.scale_to_fit_width(inner_max_w)
    title_mob.set_z_index(10)

    if body.strip():
        body_mob = Text(body.strip(), font_size=18, color=WHITE, font=font)
        if body_mob.width > inner_max_w:
            body_mob.scale_to_fit_width(inner_max_w)
        body_mob.set_z_index(10)
        content: Mobject = VGroup(title_mob, body_mob).arrange(DOWN, buff=0.16)
    else:
        content = title_mob

    box_w = max(width, content.width + 0.65)
    box_h = max(min_height, content.height + 0.45)
    box = RoundedRectangle(
        corner_radius=0.16,
        width=box_w,
        height=box_h,
        color=col,
        fill_color=col,
        fill_opacity=fill_opacity,
        stroke_width=2.2,
    )
    box.set_z_index(1)
    content.move_to(box.get_center())
    return VGroup(box, content)


def make_equation_box(
    equation: str,
    color: Any = YELLOW,
    font_size: int = 24,
    max_width: float = 10.2,
    fill_opacity: float = 0.14,
    font: str = DEFAULT_FONT,
) -> VGroup:
    """Create a fitted Unicode equation centered inside a rounded highlight box."""
    col = resolve_color(color)
    eq = Text(equation, font_size=font_size, color=col, font=font)
    if eq.width > max_width - 0.85:
        eq.scale_to_fit_width(max_width - 0.85)
    eq.set_z_index(10)
    box = RoundedRectangle(
        corner_radius=0.14,
        width=eq.width + 0.85,
        height=eq.height + 0.42,
        color=col,
        fill_color=col,
        fill_opacity=fill_opacity,
        stroke_width=2.2,
    )
    box.set_z_index(1)
    eq.move_to(box.get_center())
    return VGroup(box, eq)


def _bbox(mob: Mobject) -> tuple[float, float, float, float]:
    return (
        float(mob.get_left()[0]),
        float(mob.get_bottom()[1]),
        float(mob.get_right()[0]),
        float(mob.get_top()[1]),
    )


def _padded_bbox(mob: Mobject, pad: float = 0.08) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = _bbox(mob)
    return (x0 - pad, y0 - pad, x1 + pad, y1 + pad)


def _sample_curve_points(mob: Mobject, steps: int = 17) -> list[tuple[float, float]] | None:
    if not hasattr(mob, "point_from_proportion"):
        return None
    pts: list[tuple[float, float]] = []
    try:
        for t in np.linspace(0.0, 1.0, steps):
            pt = mob.point_from_proportion(float(t))
            pts.append((float(pt[0]), float(pt[1])))
    except Exception:  # noqa: BLE001
        return None
    return pts


def _overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    if dx <= 0.0 or dy <= 0.0:
        return 0.0
    return dx * dy


def _segment_intersects_rect(
    p0: Iterable[float],
    p1: Iterable[float],
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
) -> bool:
    p0_list = list(p0)
    p1_list = list(p1)
    dx = float(p1_list[0]) - float(p0_list[0])
    dy = float(p1_list[1]) - float(p0_list[1])
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, float(p0_list[0]) - rx0),
        (dx, rx1 - float(p0_list[0])),
        (-dy, float(p0_list[1]) - ry0),
        (dy, ry1 - float(p0_list[1])),
    ):
        if abs(p) < 1e-9:
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _collect_obstacle_geometry(
    mob: Mobject,
    skip: Mobject,
    obs_boxes: list[tuple[float, float, float, float]],
    segment_sets: list[list[tuple[float, float]]],
) -> None:
    if mob is skip:
        return
    if isinstance(mob, Axes):
        _collect_obstacle_geometry(mob.x_axis, skip, obs_boxes, segment_sets)
        _collect_obstacle_geometry(mob.y_axis, skip, obs_boxes, segment_sets)
        return
    if isinstance(mob, NumberLine):
        try:
            p0 = mob.get_start()
            p1 = mob.get_end()
            segment_sets.append([(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))])
        except Exception:  # noqa: BLE001
            pass
        ticks = getattr(mob, "ticks", None)
        if ticks is not None:
            for tick in ticks:
                _collect_obstacle_geometry(tick, skip, obs_boxes, segment_sets)
        return
    if isinstance(mob, (Line, Arrow)):
        try:
            p0 = mob.get_start()
            p1 = mob.get_end()
            segment_sets.append([(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))])
            return
        except Exception:  # noqa: BLE001
            pass
    if isinstance(mob, ParametricFunction):
        pts = _sample_curve_points(mob, steps=25)
        if pts:
            segment_sets.append(pts)
            return
    if isinstance(mob, VGroup) and getattr(mob, "submobjects", None):
        for sub in mob.submobjects:
            _collect_obstacle_geometry(sub, skip, obs_boxes, segment_sets)
        return
    obs_boxes.append(_padded_bbox(mob, pad=0.08))


def _closest_bbox_points(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return shortest Euclidean gap and closest points between two 2D bounding boxes."""
    acx, acy = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
    bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])

    px_a = float(np.clip(bcx, a[0], a[2]))
    py_a = float(np.clip(bcy, a[1], a[3]))
    px_b = float(np.clip(acx, b[0], b[2]))
    py_b = float(np.clip(acy, b[1], b[3]))

    # Refine for diagonally separated boxes using true box-to-box closest corners.
    if a[2] < b[0]:
        px_a, px_b = a[2], b[0]
    elif b[2] < a[0]:
        px_a, px_b = a[0], b[2]
    if a[3] < b[1]:
        py_a, py_b = a[3], b[1]
    elif b[3] < a[1]:
        py_a, py_b = a[1], b[3]

    pa = np.array([px_a, py_a, 0.0])
    pb = np.array([px_b, py_b, 0.0])
    return float(np.linalg.norm(pb - pa)), pa, pb


def _collect_text_boxes(mob: Mobject, skip: Mobject, out: list[tuple[float, float, float, float]]) -> None:
    if mob is skip:
        return
    if isinstance(mob, Text):
        out.append(_padded_bbox(mob, pad=0.06))
        return
    if isinstance(mob, VGroup) and getattr(mob, "submobjects", None):
        for sub in mob.submobjects:
            _collect_text_boxes(sub, skip, out)


def _build_leader_line(
    anchor: Mobject | np.ndarray,
    label: Mobject,
    *,
    color: Any,
    obstacles: Iterable[Mobject] | None,
    min_gap: float = 0.55,
) -> Line | None:
    """Create a thin leader line when label shifts more than `min_gap` units from anchor."""
    if isinstance(anchor, Mobject):
        a_box = _bbox(anchor)
    else:
        ax, ay = float(anchor[0]), float(anchor[1])
        a_box = (ax, ay, ax, ay)
    l_box = _bbox(label)
    gap, pa, pb = _closest_bbox_points(a_box, l_box)
    if gap <= min_gap:
        return None

    vec = pb - pa
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    unit = vec / norm

    # Trim endpoints slightly outside both anchor and label so layout_guard's 0.04 text pad stays clear.
    start = pa + unit * 0.08
    end = pb - unit * 0.12
    if float(np.linalg.norm(end - start)) < 0.14:
        return None

    text_boxes: list[tuple[float, float, float, float]] = []
    for o in obstacles or []:
        _collect_text_boxes(o, label, text_boxes)
    for tx0, ty0, tx1, ty1 in text_boxes:
        if _segment_intersects_rect(start, end, tx0, ty0, tx1, ty1):
            return None

    line = Line(
        start,
        end,
        color=resolve_color(color),
        stroke_width=1.4,
        stroke_opacity=0.65,
    )
    line.set_z_index(2)
    return line


def place_label_with_clearance(
    label: Mobject,
    anchor: Mobject,
    direction: np.ndarray = UP,
    obstacles: Iterable[Mobject] | None = None,
    buff: float = 0.28,
    attach_leader: bool = True,
    leader_threshold: float = 0.55,
    leader_color: Any = None,
    leaders_out: list[Mobject] | None = None,
) -> Mobject:
    """Place a label beside anchor avoiding obstacles, curves, axes, and stage borders.

    When `attach_leader` is True and the edge-to-edge gap exceeds `leader_threshold`
    world units, attaches a thin `Line` to `label.leader_line`; otherwise sets it to `None`.
    """
    label.set_z_index(10)
    obs_list = list(obstacles or [])
    obs_boxes: list[tuple[float, float, float, float]] = []
    segment_sets: list[list[tuple[float, float]]] = []
    for o in obs_list:
        _collect_obstacle_geometry(o, label, obs_boxes, segment_sets)

    candidate_dirs = [direction, UP, DOWN, RIGHT, LEFT, UR, UL, DR, DL]
    candidate_buffs = [buff, buff + 0.16, buff + 0.34, buff + 0.55, buff + 0.80]

    best_pos = None
    best_penalty: tuple[float, float] | None = None

    for d in candidate_dirs:
        for b in candidate_buffs:
            label.next_to(anchor, d, buff=b)
            lx0, ly0, lx1, ly1 = _bbox(label)
            out_pen = 0.0
            if lx0 < -SAFE_X_MAX:
                out_pen += -SAFE_X_MAX - lx0
            if lx1 > SAFE_X_MAX:
                out_pen += lx1 - SAFE_X_MAX
            if ly0 < STAGE_BOTTOM - 0.15:
                out_pen += (STAGE_BOTTOM - 0.15) - ly0
            if ly1 > STAGE_TOP:
                out_pen += ly1 - STAGE_TOP
            # Avoid top-right scene badge
            if lx1 > 4.9 and ly1 > 2.3:
                out_pen += 5.0

            overlap_pen = sum(_overlap_area((lx0, ly0, lx1, ly1), ob) for ob in obs_boxes)
            seg_hits = 0
            px0, py0, px1, py1 = lx0 - 0.09, ly0 - 0.09, lx1 + 0.09, ly1 + 0.09
            for pts in segment_sets:
                for idx in range(len(pts) - 1):
                    if _segment_intersects_rect(pts[idx], pts[idx + 1], px0, py0, px1, py1):
                        seg_hits += 1
            total_overlap = overlap_pen * 10.0 + seg_hits * 0.5
            penalty = (round(out_pen + total_overlap, 5), b)
            if best_penalty is None or penalty < best_penalty:
                best_penalty = penalty
                best_pos = label.get_center().copy()
            if out_pen == 0.0 and total_overlap == 0.0:
                best_pos = label.get_center().copy()
                break
        if best_penalty is not None and best_penalty[0] == 0.0:
            break

    if best_pos is not None:
        label.move_to(best_pos)

    if attach_leader:
        lcol = leader_color
        if lcol is None:
            try:
                lcol = label.get_color()
            except Exception:  # noqa: BLE001
                lcol = GRAY_B
        leader = _build_leader_line(
            anchor,
            label,
            color=lcol,
            obstacles=obs_list,
            min_gap=leader_threshold,
        )
        label.leader_line = leader  # type: ignore[attr-defined]
        if leader is not None and leaders_out is not None:
            leaders_out.append(leader)
    else:
        label.leader_line = None  # type: ignore[attr-defined]
    return label


def _format_tick_number(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def make_labeled_axes(
    x_range: tuple[float, float, float] | list[float],
    y_range: tuple[float, float, float] | list[float],
    x_label: str = "x",
    y_label: str = "y",
    x_ticks: list[float] | None = None,
    y_ticks: list[float] | None = None,
    x_length: float = 5.6,
    y_length: float = 3.3,
    axis_color: Any = GRAY_B,
    label_color: Any = WHITE,
    tick_color: Any = GRAY_B,
    label_font_size: int = 20,
    tick_font_size: int = 15,
    font: str = DEFAULT_FONT,
) -> tuple[Axes, VGroup, VGroup]:
    """Build Axes with non-LaTeX labels and numeric ticks placed strictly clear of axis strokes."""
    xr = [float(x_range[0]), float(x_range[1]), float(x_range[2])]
    yr = [float(y_range[0]), float(y_range[1]), float(y_range[2])]
    axes = Axes(
        x_range=xr,
        y_range=yr,
        x_length=x_length,
        y_length=y_length,
        axis_config={"include_numbers": False, "color": resolve_color(axis_color)},
        tips=True,
    )

    x_lbl = Text(x_label, font_size=label_font_size, color=resolve_color(label_color), font=font).set_z_index(10)
    x_lbl.next_to(axes.x_axis.get_right(), RIGHT, buff=0.20)
    y_lbl = Text(y_label, font_size=label_font_size, color=resolve_color(label_color), font=font).set_z_index(10)
    y_lbl.next_to(axes.y_axis.get_top(), UP, buff=0.20)

    tick_mobs: list[Text] = []
    placed_boxes: list[tuple[float, float, float, float]] = [
        _padded_bbox(x_lbl, pad=0.08),
        _padded_bbox(y_lbl, pad=0.08),
    ]

    y_axis_x = float(axes.y_axis.get_center()[0])
    x_axis_y = float(axes.x_axis.get_center()[1])
    x_axis_bot = float(axes.x_axis.get_bottom()[1])
    y_axis_left = float(axes.y_axis.get_left()[0])

    for xv in x_ticks or []:
        xv_f = float(xv)
        if not (xr[0] - 1e-6 <= xv_f <= xr[1] + 1e-6):
            continue
        x_px = float(axes.x_axis.n2p(xv_f)[0])
        t = Text(_format_tick_number(xv_f), font_size=tick_font_size, color=resolve_color(tick_color), font=font)
        t.set_z_index(10)
        t.next_to(np.array([x_px, x_axis_bot, 0.0]), DOWN, buff=0.18)
        tb = _padded_bbox(t, pad=0.08)
        # Keep clear of the vertical y-axis stroke and other placed labels
        if (tb[0] - 0.06) <= y_axis_x <= (tb[2] + 0.06):
            continue
        if any(_overlap_area(tb, pb) > 0.0 for pb in placed_boxes):
            continue
        placed_boxes.append(tb)
        tick_mobs.append(t)

    for yv in y_ticks or []:
        yv_f = float(yv)
        if not (yr[0] - 1e-6 <= yv_f <= yr[1] + 1e-6):
            continue
        y_py = float(axes.y_axis.n2p(yv_f)[1])
        t = Text(_format_tick_number(yv_f), font_size=tick_font_size, color=resolve_color(tick_color), font=font)
        t.set_z_index(10)
        t.next_to(np.array([y_axis_left, y_py, 0.0]), LEFT, buff=0.18)
        tb = _padded_bbox(t, pad=0.08)
        if (tb[1] - 0.06) <= x_axis_y <= (tb[3] + 0.06):
            continue
        if any(_overlap_area(tb, pb) > 0.0 for pb in placed_boxes):
            continue
        placed_boxes.append(tb)
        tick_mobs.append(t)

    return axes, VGroup(x_lbl, y_lbl), VGroup(*tick_mobs)


def _score_label_placement(
    label: Mobject,
    obs_boxes: list[tuple[float, float, float, float]],
    segment_sets: list[list[tuple[float, float]]],
) -> float:
    lx0, ly0, lx1, ly1 = _bbox(label)
    out_pen = 0.0
    if lx0 < -SAFE_X_MAX:
        out_pen += -SAFE_X_MAX - lx0
    if lx1 > SAFE_X_MAX:
        out_pen += lx1 - SAFE_X_MAX
    if ly0 < STAGE_BOTTOM - 0.15:
        out_pen += (STAGE_BOTTOM - 0.15) - ly0
    if ly1 > STAGE_TOP:
        out_pen += ly1 - STAGE_TOP
    if lx1 > 4.9 and ly1 > 2.3:
        out_pen += 5.0

    overlap_pen = sum(_overlap_area((lx0, ly0, lx1, ly1), ob) for ob in obs_boxes)
    seg_hits = 0
    px0, py0, px1, py1 = lx0 - 0.09, ly0 - 0.09, lx1 + 0.09, ly1 + 0.09
    for pts in segment_sets:
        for idx in range(len(pts) - 1):
            if _segment_intersects_rect(pts[idx], pts[idx + 1], px0, py0, px1, py1):
                seg_hits += 1
    return out_pen + overlap_pen * 10.0 + seg_hits * 0.5


def prune_overlapping_ticks(tick_labels: VGroup, obstacles: Iterable[Mobject]) -> VGroup:
    """Drop individual numeric ticks if a plotted curve or shaded area passes over them."""
    obs_boxes: list[tuple[float, float, float, float]] = []
    segment_sets: list[list[tuple[float, float]]] = []
    for o in obstacles:
        _collect_obstacle_geometry(o, tick_labels, obs_boxes, segment_sets)

    kept: list[Mobject] = []
    for tick in list(tick_labels.submobjects):
        tx0, ty0, tx1, ty1 = _bbox(tick)
        tbox = (tx0 - 0.05, ty0 - 0.05, tx1 + 0.05, ty1 + 0.05)
        box_hit = any(_overlap_area(tbox, ob) > 0.0 for ob in obs_boxes)
        seg_hit = False
        for pts in segment_sets:
            for idx in range(len(pts) - 1):
                if _segment_intersects_rect(pts[idx], pts[idx + 1], tbox[0], tbox[1], tbox[2], tbox[3]):
                    seg_hit = True
                    break
            if seg_hit:
                break
        if not box_hit and not seg_hit:
            kept.append(tick)

    tick_labels.submobjects = kept
    return tick_labels


def place_curve_label(
    label: Mobject,
    curve: ParametricFunction,
    obstacles: Iterable[Mobject] | None = None,
    proportions: tuple[float, ...] = (0.78, 0.28, 0.88, 0.18, 0.55),
    buff: float = 0.26,
) -> Mobject:
    """Place a curve label beside the cleanest point along the plotted curve."""
    label.set_z_index(10)
    obs_list = list(obstacles or [])
    obs_boxes: list[tuple[float, float, float, float]] = []
    segment_sets: list[list[tuple[float, float]]] = []
    for o in obs_list:
        _collect_obstacle_geometry(o, label, obs_boxes, segment_sets)

    best_pos = None
    best_score: float | None = None
    for prop in proportions:
        pt = curve.point_from_proportion(float(prop))
        anchor = Dot(pt, radius=0.01)
        place_label_with_clearance(
            label,
            anchor,
            direction=UR,
            obstacles=obs_list,
            buff=buff,
            attach_leader=False,
        )
        score = _score_label_placement(label, obs_boxes, segment_sets)
        if best_score is None or score < best_score:
            best_score = score
            best_pos = label.get_center().copy()
        if score == 0.0:
            return label

    if best_pos is not None:
        label.move_to(best_pos)
    return label


def layout_two_panels(left: Mobject, right: Mobject, buff: float = 0.8) -> VGroup:
    """Arrange two panels side by side and fit both cleanly inside the center stage."""
    group = VGroup(left, right).arrange(RIGHT, buff=buff)
    fit_to_stage(group)
    return group


def _layout_flow(
    items: list[Mobject],
    axis_dir: np.ndarray,
    buff: float,
    arrow_color: Any,
    labels: list[str] | None,
) -> VGroup:
    if not items:
        return VGroup()
    col = resolve_color(arrow_color)
    arranged = VGroup(*items).arrange(axis_dir, buff=buff)
    arrows: list[Mobject] = []
    label_mobs: list[Mobject] = []
    horizontal = abs(float(axis_dir[0])) >= abs(float(axis_dir[1]))
    label_dir = UP if horizontal else RIGHT

    for idx in range(len(items) - 1):
        start = items[idx].get_edge_center(axis_dir)
        end = items[idx + 1].get_edge_center(-axis_dir)
        arrow = Arrow(start, end, buff=0.08, color=col, stroke_width=3.2, max_tip_length_to_length_ratio=0.22)
        arrows.append(arrow)
        if labels and idx < len(labels) and labels[idx].strip():
            lbl = Text(labels[idx].strip(), font_size=18, color=col, font=DEFAULT_FONT)
            if horizontal:
                max_lbl_w = max(0.85, buff - 0.14)
                if lbl.width > max_lbl_w:
                    lbl.scale_to_fit_width(max_lbl_w)
            place_label_with_clearance(
                lbl,
                arrow,
                direction=label_dir,
                obstacles=[*items, *arrows, *label_mobs],
                buff=0.28,
            )
            label_mobs.append(lbl)

    group = VGroup(*arranged, *arrows, *label_mobs)
    fit_to_stage(group)
    return group


def layout_flow_row(
    items: list[Mobject],
    buff: float = 0.8,
    arrow_color: Any = WHITE,
    labels: list[str] | None = None,
) -> VGroup:
    """Arrange nodes horizontally left to right with connecting arrows and optional labels."""
    return _layout_flow(items, RIGHT, buff=buff, arrow_color=arrow_color, labels=labels)


def layout_flow_column(
    items: list[Mobject],
    buff: float = 0.65,
    arrow_color: Any = WHITE,
    labels: list[str] | None = None,
) -> VGroup:
    """Arrange nodes vertically top to bottom with connecting arrows and optional labels."""
    return _layout_flow(items, DOWN, buff=buff, arrow_color=arrow_color, labels=labels)


def layout_energy_stack(
    levels: list[tuple[str, Any]],
    line_width: float = 4.6,
    transition: tuple[int, int, str, Any] | None = None,
) -> VGroup:
    """Build horizontal energy levels ordered bottom-to-top with optional transition arrow."""
    if not levels:
        return VGroup()
    step = min(1.05, 3.4 / max(len(levels) - 1, 1))
    base_y = -0.5 * step * (len(levels) - 1)
    lines: list[Line] = []
    labels: list[Text] = []

    for idx, (label_text, color) in enumerate(levels):
        col = resolve_color(color)
        y = base_y + idx * step
        line = Line(
            np.array([-line_width * 0.4, y, 0.0]),
            np.array([line_width * 0.6, y, 0.0]),
            color=col,
            stroke_width=4.0,
        )
        lbl = Text(label_text, font_size=20, color=col, font=DEFAULT_FONT).set_z_index(10)
        lbl.next_to(line, LEFT, buff=0.35)
        lines.append(line)
        labels.append(lbl)

    parts: list[Mobject] = [*lines, *labels]
    if transition is not None:
        from_idx, to_idx, trans_text, arrow_color = transition
        col = resolve_color(arrow_color)
        y0 = lines[from_idx].get_center()[1]
        y1 = lines[to_idx].get_center()[1]
        x_arrow = line_width * 0.6 + 0.4
        arrow = Arrow(
            np.array([x_arrow, y0, 0.0]),
            np.array([x_arrow, y1, 0.0]),
            buff=0.06,
            color=col,
            stroke_width=3.5,
        )
        parts.append(arrow)
        if trans_text.strip():
            t_lbl = Text(trans_text.strip(), font_size=20, color=col, font=DEFAULT_FONT).set_z_index(10)
            t_lbl.next_to(arrow, RIGHT, buff=0.28)
            parts.append(t_lbl)

    group = VGroup(*parts)
    fit_to_stage(group)
    return group
