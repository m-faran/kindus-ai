"""Programmatic Manim bounding-box, text-overlap & PRISM leakage guard + theme enforcement."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SAFE_X = 6.6
SAFE_Y = 3.7
TITLE_ZONE_Y = 2.8
CAPTION_ZONE_Y = -2.7

_RAW_SCENE_BADGE_RE = re.compile(r"^scene[_ -]?0*(\d+)$", re.IGNORECASE)


def format_scene_badge(badge: str | None, *, total_scenes: int | None = None) -> str | None:
    """Normalize raw internal scene identifiers like 'scene_01' into clean display badges."""
    if badge is None:
        return None
    stripped = badge.strip()
    if not stripped or (stripped.startswith("[") and stripped.endswith("]")):
        return None
    match = _RAW_SCENE_BADGE_RE.match(stripped)
    if match:
        scene_num = int(match.group(1))
        if total_scenes is not None and total_scenes > 0:
            return f"Scene {scene_num} / {total_scenes}"
        return f"Scene {scene_num}"
    return stripped


def build_instrumented_runner(
    scene_script_path: Path,
    report_path: Path,
    background_color: str | None = None,
    font_family: str | None = None,
    scene_badge: str | None = None,
) -> str:
    """Generate a temporary Manim runner enforcing theme defaults and Text bounds/overlap checks."""
    script_literal = repr(str(scene_script_path.resolve()))
    report_literal = repr(str(report_path.resolve()))
    repo_root_literal = repr(str(Path(__file__).resolve().parent))
    bg_literal = repr(background_color)
    font_literal = repr(font_family)
    badge_literal = repr(format_scene_badge(scene_badge))

    return f'''import importlib.util
import json
import sys
from pathlib import Path
if {repo_root_literal} not in sys.path:
    sys.path.insert(0, {repo_root_literal})
from manim import (
    Arc,
    Arrow,
    Circle,
    CurvedArrow,
    DashedLine,
    Dot,
    DoubleArrow,
    Ellipse,
    GRAY_B,
    Line,
    MarkupText,
    MathTex,
    ParametricFunction,
    Polygon,
    Rectangle,
    RoundedRectangle,
    SingleStringMathTex,
    Square,
    SurroundingRectangle,
    Tex,
    Text,
    UR,
    Vector,
    VMobject,
)

_SPEC = importlib.util.spec_from_file_location("kindus_user_scene", {script_literal})
_MOD = importlib.util.module_from_spec(_SPEC)
assert _SPEC is not None and _SPEC.loader is not None
_SPEC.loader.exec_module(_MOD)
_UserScene = _MOD.GeneratedScene

SAFE_X = {SAFE_X}
SAFE_Y = {SAFE_Y}
TITLE_ZONE_Y = {TITLE_ZONE_Y}
CAPTION_ZONE_Y = {CAPTION_ZONE_Y}
_REPORT_PATH = Path({report_literal})
_BG_COLOR = {bg_literal}
_FONT_FAMILY = {font_literal}
_SCENE_BADGE = {badge_literal}


_CONTAINER_TYPES = (Rectangle, Square, RoundedRectangle, SurroundingRectangle)
_TEXT_TYPES = (Text, MarkupText, MathTex, SingleStringMathTex, Tex)
_LINE_TYPES = (Arrow, DoubleArrow, Vector, Line, DashedLine)
_CURVE_TYPES = (CurvedArrow, ParametricFunction)
_SHAPE_RIM_TYPES = (Circle, Ellipse, Dot, Arc, Polygon)


def _effective_text_opacity(mob):
    try:
        fill_op = float(mob.get_fill_opacity())
        stroke_op = float(mob.get_stroke_opacity())
    except Exception:
        return 1.0, 0.0
    if fill_op > 0.05 or stroke_op > 0.05:
        return fill_op, stroke_op
    try:
        members = list(mob.family_members_with_points())
    except Exception:
        return fill_op, stroke_op
    if not members:
        return fill_op, stroke_op
    max_fill = fill_op
    max_stroke = stroke_op
    for part in members:
        try:
            p_fill = float(part.get_fill_opacity())
            p_stroke = float(part.get_stroke_opacity())
        except Exception:
            continue
        if p_fill > max_fill:
            max_fill = p_fill
        if p_stroke > max_stroke:
            max_stroke = p_stroke
    return max_fill, max_stroke


def _curve_intersects_rect(mob, rx0, ry0, rx1, ry1, steps=16):
    try:
        pts = [mob.point_from_proportion(i / float(steps)) for i in range(steps + 1)]
    except Exception:
        return False
    for idx in range(len(pts) - 1):
        if _segment_intersects_rect(pts[idx], pts[idx + 1], rx0, ry0, rx1, ry1):
            return True
    return False


def _segment_intersects_rect(p0, p1, rx0, ry0, rx1, ry1):
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, float(p0[0]) - rx0),
        (dx, rx1 - float(p0[0])),
        (-dy, float(p0[1]) - ry0),
        (dy, ry1 - float(p0[1])),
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


def _collect_scene_items(mob, text_out, geom_out, counter):
    if getattr(mob, "_kindus_harness_badge", False):
        return
    if isinstance(mob, _TEXT_TYPES):
        idx = counter[0]
        counter[0] += 1
        text_out.append((idx, float(getattr(mob, "z_index", 0.0)), mob))
        return
    if isinstance(mob, _LINE_TYPES):
        idx = counter[0]
        counter[0] += 1
        geom_out.append((idx, float(getattr(mob, "z_index", 0.0)), mob))
        return
    if isinstance(mob, _CONTAINER_TYPES) or isinstance(mob, _SHAPE_RIM_TYPES) or isinstance(mob, _CURVE_TYPES):
        idx = counter[0]
        counter[0] += 1
        geom_out.append((idx, float(getattr(mob, "z_index", 0.0)), mob))
        if isinstance(mob, CurvedArrow):
            return
    elif isinstance(mob, VMobject) and not getattr(mob, "submobjects", []):
        idx = counter[0]
        counter[0] += 1
        geom_out.append((idx, float(getattr(mob, "z_index", 0.0)), mob))
    for sub in getattr(mob, "submobjects", []):
        _collect_scene_items(sub, text_out, geom_out, counter)


class GuardedGeneratedScene(_UserScene):
    def setup(self):
        if _BG_COLOR:
            self.camera.background_color = _BG_COLOR
        if _FONT_FAMILY:
            try:
                Text.set_default(font=_FONT_FAMILY)
            except Exception:
                pass
        super().setup()
        self._kindus_badge_mob = None
        if _SCENE_BADGE:
            badge = Text(_SCENE_BADGE, font_size=16, color=GRAY_B).to_corner(UR, buff=0.25)
            badge._kindus_harness_badge = True
            self._kindus_badge_mob = badge
            self.add_foreground_mobject(badge)

    def _ensure_layout_state(self):
        if not hasattr(self, "_layout_checkpoints"):
            self._layout_checkpoints = 0
        if not hasattr(self, "_layout_violations"):
            self._layout_violations = []
        if not hasattr(self, "_hold_intervals"):
            self._hold_intervals = []
        if not hasattr(self, "_prism_seen"):
            self._prism_seen = set()
        if not hasattr(self, "_prism_counts"):
            self._prism_counts = {{
                "overlap": 0,
                "out_of_bounds": 0,
                "leakage": 0,
                "occlusion": 0,
                "shape_overlap": 0,
            }}

    def _record_prism(self, category, text_snippet, target_type):
        key = (category, text_snippet, target_type)
        if key not in self._prism_seen:
            self._prism_seen.add(key)
            self._prism_counts[category] += 1

    def _check_layout(self, label):
        self._ensure_layout_state()
        self._layout_checkpoints += 1
        text_items = []
        geom_items = []
        counter = [0]
        for mob in self.mobjects:
            _collect_scene_items(mob, text_items, geom_items, counter)

        container_boxes = []
        visible_geoms = []
        for g_order, g_z, g in geom_items:
            try:
                g_fill = float(g.get_fill_opacity())
                g_stroke = float(g.get_stroke_opacity())
            except Exception:
                g_fill, g_stroke = 1.0, 1.0
            if g_fill <= 0.05 and g_stroke <= 0.05:
                continue
            try:
                gx0 = float(g.get_left()[0])
                gx1 = float(g.get_right()[0])
                gy0 = float(g.get_bottom()[1])
                gy1 = float(g.get_top()[1])
            except Exception:
                continue
            gw = gx1 - gx0
            gh = gy1 - gy0
            if (gw <= 0.01 and gh <= 0.01) or (gw >= 12.5 and gh >= 7.0):
                continue
            if isinstance(g, _CONTAINER_TYPES) and gw > 0.05 and gh > 0.05:
                container_boxes.append((gx0, gy0, gx1, gy1, type(g).__name__, gw * gh, g))
            if gy1 >= TITLE_ZONE_Y:
                self._record_prism("out_of_bounds", type(g).__name__, "title_zone")
                self._layout_violations.append(
                    f"Zone violation at {{label}}: {{type(g).__name__}} crosses title zone "
                    f"(y={{gy1:.2f}} >= {{TITLE_ZONE_Y:.1f}}; keep shapes/lines below y={{TITLE_ZONE_Y:.1f}})."
                )
            if gy0 <= CAPTION_ZONE_Y:
                self._record_prism("out_of_bounds", type(g).__name__, "caption_zone")
                self._layout_violations.append(
                    f"Zone violation at {{label}}: {{type(g).__name__}} crosses caption zone "
                    f"(y={{gy0:.2f}} <= {{CAPTION_ZONE_Y:.1f}}; keep shapes/lines above y={{CAPTION_ZONE_Y:.1f}})."
                )
            visible_geoms.append((g_order, g_z, g, g_fill, gx0, gy0, gx1, gy1, gw, gh))

        badge_box = None
        if getattr(self, "_kindus_badge_mob", None) is not None:
            try:
                b = self._kindus_badge_mob
                badge_box = (
                    float(b.get_left()[0]),
                    float(b.get_bottom()[1]),
                    float(b.get_right()[0]),
                    float(b.get_top()[1]),
                )
            except Exception:
                badge_box = None

        boxes = []
        for t_order, t_z, t in text_items:
            fill_op, stroke_op = _effective_text_opacity(t)
            if fill_op <= 0.05 and stroke_op <= 0.05:
                continue

            x0 = float(t.get_left()[0])
            x1 = float(t.get_right()[0])
            y0 = float(t.get_bottom()[1])
            y1 = float(t.get_top()[1])
            w = x1 - x0
            h = y1 - y0
            if w <= 0.01 or h <= 0.01:
                continue
            area = w * h

            snippet = repr(getattr(t, "original_text", "") or getattr(t, "tex_string", "") or getattr(t, "text", "") or "Text")
            if len(snippet) > 42:
                snippet = snippet[:39] + "..."
            boxes.append((snippet, x0, y0, x1, y1, area))

            if x0 < -SAFE_X or x1 > SAFE_X or y0 < -SAFE_Y or y1 > SAFE_Y:
                self._record_prism("out_of_bounds", snippet, "frame")
                self._layout_violations.append(
                    f"Out-of-bounds Text {{snippet}} at {{label}}: "
                    f"x=[{{x0:.2f}}, {{x1:.2f}}], y=[{{y0:.2f}}, {{y1:.2f}}] "
                    f"(must stay inside [-{{SAFE_X}}, {{SAFE_X}}] x [-{{SAFE_Y}}, {{SAFE_Y}}])."
                )

            if badge_box is not None:
                bx0, by0, bx1, by1 = badge_box
                bdx = min(x1, bx1) - max(x0, bx0)
                bdy = min(y1, by1) - max(y0, by0)
                if bdx > 0.05 and bdy > 0.05:
                    self._record_prism("overlap", snippet, "scene_badge")
                    self._layout_violations.append(
                        f"Overlapping Text {{snippet}} at {{label}}: collides with top-right scene badge "
                        f"(keep text away from UR corner)."
                    )

            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0
            for cx0, cy0, cx1, cy1, ctype, _carea, _cmob in container_boxes:
                if (cx0 - 0.15) <= cx <= (cx1 + 0.15) and (cy0 - 0.15) <= cy <= (cy1 + 0.15):
                    if x0 < (cx0 - 0.08) or x1 > (cx1 + 0.08) or y0 < (cy0 - 0.08) or y1 > (cy1 + 0.08):
                        self._record_prism("leakage", snippet, ctype)
                        self._layout_violations.append(
                            f"Layout leakage at {{label}}: Text {{snippet}} overflows its enclosing container "
                            f"(scale down text or widen box)."
                        )
                        break

            for g_order, g_z, g, g_fill, gx0, gy0, gx1, gy1, gw, gh in visible_geoms:
                dx = min(x1, gx1) - max(x0, gx0)
                dy = min(y1, gy1) - max(y0, gy0)
                if g_fill >= 0.45 and ((g_z > t_z) or (g_z == t_z and g_order > t_order)):
                    if dx > 0.05 and dy > 0.05 and ((dx * dy) / area) >= 0.35:
                        self._record_prism("occlusion", snippet, type(g).__name__)
                        self._layout_violations.append(
                            f"Occluded Text {{snippet}} at {{label}}: covered by filled {{type(g).__name__}} "
                            f"drawn on top (draw Text after shapes or set_z_index(10))."
                        )
                        continue

                if isinstance(g, _CURVE_TYPES):
                    if _curve_intersects_rect(g, x0 - 0.04, y0 - 0.04, x1 + 0.04, y1 + 0.04):
                        self._record_prism("shape_overlap", snippet, type(g).__name__)
                        self._layout_violations.append(
                            f"Geometry collision at {{label}}: {{type(g).__name__}} intersects Text {{snippet}} "
                            f"(reposition curve/arrow or move label away)."
                        )
                elif isinstance(g, _LINE_TYPES):
                    try:
                        p0 = g.get_start()
                        p1 = g.get_end()
                    except Exception:
                        continue
                    if _segment_intersects_rect(p0, p1, x0 - 0.04, y0 - 0.04, x1 + 0.04, y1 + 0.04):
                        self._record_prism("shape_overlap", snippet, type(g).__name__)
                        self._layout_violations.append(
                            f"Geometry collision at {{label}}: {{type(g).__name__}} intersects Text {{snippet}} "
                            f"(reposition arrow/line outside title/caption/label zone)."
                        )
                elif isinstance(g, _SHAPE_RIM_TYPES):
                    if dx > 0.05 and dy > 0.05:
                        inside_cleanly = (
                            x0 >= (gx0 - 0.02)
                            and x1 <= (gx1 + 0.02)
                            and y0 >= (gy0 - 0.02)
                            and y1 <= (gy1 + 0.02)
                        )
                        if not inside_cleanly:
                            is_small_dot = gw < 0.6 and gh < 0.6
                            if (is_small_dot and dx > 0.04 and dy > 0.04) or ((dx * dy) / area > 0.08):
                                self._record_prism("shape_overlap", snippet, type(g).__name__)
                                self._layout_violations.append(
                                    f"Geometry collision at {{label}}: Text {{snippet}} collides with {{type(g).__name__}} border "
                                    f"(increase buff or move label cleanly outside/inside)."
                                )

        for i in range(len(boxes)):
            s1, ax0, ay0, ax1, ay1, area1 = boxes[i]
            for j in range(i + 1, len(boxes)):
                s2, bx0, by0, bx1, by1, area2 = boxes[j]
                dx = min(ax1, bx1) - max(ax0, bx0)
                dy = min(ay1, by1) - max(ay0, by0)
                if dx > 0.05 and dy > 0.05:
                    min_area = min(area1, area2)
                    if min_area > 0 and ((dx * dy) / min_area) > 0.05:
                        a_sn, b_sn = sorted((s1, s2))
                        self._record_prism("overlap", a_sn, b_sn)
                        self._layout_violations.append(
                            f"Overlapping Text at {{label}}: {{s1}} overlaps {{s2}} "
                            f"(FadeOut old text or reposition cleanly)."
                        )

        for i in range(len(container_boxes)):
            x0_i, y0_i, x1_i, y1_i, type_i, area_i, mob_i = container_boxes[i]
            if isinstance(mob_i, SurroundingRectangle):
                continue
            for j in range(i + 1, len(container_boxes)):
                x0_j, y0_j, x1_j, y1_j, type_j, area_j, mob_j = container_boxes[j]
                if isinstance(mob_j, SurroundingRectangle):
                    continue
                dx = min(x1_i, x1_j) - max(x0_i, x0_j)
                dy = min(y1_i, y1_j) - max(y0_i, y0_j)
                if dx <= 0.08 or dy <= 0.08:
                    continue
                inter_area = dx * dy
                min_area = min(area_i, area_j)
                max_area = max(area_i, area_j)
                if min_area <= 0:
                    continue
                overlap_ratio = inter_area / min_area
                if overlap_ratio >= 0.85 and max_area >= 1.35 * min_area:
                    continue
                if overlap_ratio > 0.05:
                    self._record_prism(
                        "shape_overlap",
                        f"container:{{type_i}}#{{i}}",
                        f"container:{{type_j}}#{{j}}",
                    )
                    self._layout_violations.append(
                        f"Container overlap at {{label}}: {{type_i}} overlaps {{type_j}} "
                        f"(dx={{dx:.2f}}, dy={{dy:.2f}}; separate sibling boxes or FadeOut old cards)."
                    )

        if label == "final":
            has_stage_text = any(
                CAPTION_ZONE_Y < 0.5 * (y0 + y1) < TITLE_ZONE_Y
                for _, _, y0, _, y1, _ in boxes
            )
            if not visible_geoms and not has_stage_text:
                self._layout_violations.append(
                    f"Blank or cleared final frame at {{label}}: no visible diagram or stage text "
                    f"remains between y={{CAPTION_ZONE_Y:.1f}} and y={{TITLE_ZONE_Y:.1f}}."
                )

    def wait(self, *args, **kwargs):
        self._ensure_layout_state()
        self._check_layout(f"wait #{{self._layout_checkpoints + 1}}")
        try:
            t_start = float(self.renderer.time)
        except Exception:
            t_start = None
        result = super().wait(*args, **kwargs)
        if t_start is not None:
            try:
                t_end = float(self.renderer.time)
                if t_end - t_start >= 0.15:
                    self._hold_intervals.append([round(t_start, 3), round(t_end, 3)])
            except Exception:
                pass
        return result

    def tear_down(self):
        self._ensure_layout_state()
        self._check_layout("final")
        payload = {{
            "checkpoints": self._layout_checkpoints,
            "violations": list(dict.fromkeys(self._layout_violations)),
            "prism_counts": dict(self._prism_counts),
            "hold_intervals": list(self._hold_intervals),
            "beat_timings": list(getattr(self, "_beat_timings", [])),
        }}
        _REPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return super().tear_down()
'''


def load_layout_report(report_path: Path) -> dict[str, Any]:
    """Read structured layout violations and PRISM counts produced by GuardedGeneratedScene."""
    default = {
        "checkpoints": 0,
        "violations": [],
        "prism_counts": {
            "overlap": 0,
            "out_of_bounds": 0,
            "leakage": 0,
            "occlusion": 0,
            "shape_overlap": 0,
        },
        "hold_intervals": [],
        "beat_timings": [],
    }
    if not report_path.exists():
        return default
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default
    raw_violations = data.get("violations", [])
    violations = [str(item) for item in dict.fromkeys(raw_violations) if str(item).strip()]
    raw_counts = data.get("prism_counts", {})
    prism_counts = {
        "overlap": int(raw_counts.get("overlap", 0)),
        "out_of_bounds": int(raw_counts.get("out_of_bounds", 0)),
        "leakage": int(raw_counts.get("leakage", 0)),
        "occlusion": int(raw_counts.get("occlusion", 0)),
        "shape_overlap": int(raw_counts.get("shape_overlap", 0)),
    }
    raw_holds = data.get("hold_intervals", [])
    hold_intervals: list[tuple[float, float]] = []
    if isinstance(raw_holds, list):
        for pair in raw_holds:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                try:
                    t0, t1 = float(pair[0]), float(pair[1])
                except (TypeError, ValueError):
                    continue
                if t1 > t0:
                    hold_intervals.append((t0, t1))
    raw_beats = data.get("beat_timings", [])
    beat_timings: list[dict[str, Any]] = []
    if isinstance(raw_beats, list):
        for item in raw_beats:
            if not isinstance(item, dict):
                continue
            try:
                beat_timings.append(
                    {
                        "beat_index": int(item["beat_index"]),
                        "start_s": float(item["start_s"]),
                        "end_s": float(item["end_s"]),
                        "target_s": float(item["target_s"]),
                        "anim_s": float(item["anim_s"]),
                        "overrun_s": float(item.get("overrun_s", 0.0)),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    return {
        "checkpoints": int(data.get("checkpoints", 0)),
        "violations": violations,
        "prism_counts": prism_counts,
        "hold_intervals": hold_intervals,
        "beat_timings": beat_timings,
    }


def load_layout_violations(report_path: Path) -> list[str]:
    """Read deduplicated layout violations produced by GuardedGeneratedScene."""
    return load_layout_report(report_path)["violations"]
