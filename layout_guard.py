"""Programmatic Manim bounding-box, text-overlap & PRISM leakage guard + theme enforcement."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SAFE_X = 6.6
SAFE_Y = 3.7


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
    bg_literal = repr(background_color)
    font_literal = repr(font_family)
    badge_literal = repr(scene_badge)

    return f'''import importlib.util
import json
from pathlib import Path
from manim import GRAY_B, Rectangle, RoundedRectangle, Square, SurroundingRectangle, Text, UR

_SPEC = importlib.util.spec_from_file_location("kindus_user_scene", {script_literal})
_MOD = importlib.util.module_from_spec(_SPEC)
assert _SPEC is not None and _SPEC.loader is not None
_SPEC.loader.exec_module(_MOD)
_UserScene = _MOD.GeneratedScene

SAFE_X = {SAFE_X}
SAFE_Y = {SAFE_Y}
_REPORT_PATH = Path({report_literal})
_BG_COLOR = {bg_literal}
_FONT_FAMILY = {font_literal}
_SCENE_BADGE = {badge_literal}


_CONTAINER_TYPES = (Rectangle, Square, RoundedRectangle, SurroundingRectangle)


def _collect_text_mobjects(mob, out):
    if getattr(mob, "_kindus_harness_badge", False):
        return
    if isinstance(mob, Text):
        out.append(mob)
        return
    for sub in getattr(mob, "submobjects", []):
        _collect_text_mobjects(sub, out)


def _collect_container_mobjects(mob, out):
    if getattr(mob, "_kindus_harness_badge", False) or isinstance(mob, Text):
        return
    if isinstance(mob, _CONTAINER_TYPES):
        out.append(mob)
    for sub in getattr(mob, "submobjects", []):
        _collect_container_mobjects(sub, out)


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
        if _SCENE_BADGE:
            badge = Text(_SCENE_BADGE, font_size=16, color=GRAY_B).to_corner(UR, buff=0.25)
            badge._kindus_harness_badge = True
            self.add_foreground_mobject(badge)

    def _ensure_layout_state(self):
        if not hasattr(self, "_layout_checkpoints"):
            self._layout_checkpoints = 0
        if not hasattr(self, "_layout_violations"):
            self._layout_violations = []
        if not hasattr(self, "_prism_counts"):
            self._prism_counts = {{"overlap": 0, "out_of_bounds": 0, "leakage": 0}}

    def _check_layout(self, label):
        self._ensure_layout_state()
        self._layout_checkpoints += 1
        texts = []
        containers = []
        for mob in self.mobjects:
            _collect_text_mobjects(mob, texts)
            _collect_container_mobjects(mob, containers)

        container_boxes = []
        for c in containers:
            try:
                c_fill = float(c.get_fill_opacity())
                c_stroke = float(c.get_stroke_opacity())
            except Exception:
                c_fill, c_stroke = 1.0, 1.0
            if c_fill <= 0.05 and c_stroke <= 0.05:
                continue
            cx0 = float(c.get_left()[0])
            cx1 = float(c.get_right()[0])
            cy0 = float(c.get_bottom()[1])
            cy1 = float(c.get_top()[1])
            cw = cx1 - cx0
            ch = cy1 - cy0
            if cw <= 0.05 or ch <= 0.05 or (cw >= 12.5 and ch >= 7.0):
                continue
            container_boxes.append((cx0, cy0, cx1, cy1))

        boxes = []
        for t in texts:
            try:
                fill_op = float(t.get_fill_opacity())
                stroke_op = float(t.get_stroke_opacity())
            except Exception:
                fill_op, stroke_op = 1.0, 0.0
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

            snippet = repr(getattr(t, "original_text", "") or getattr(t, "text", "") or "Text")
            if len(snippet) > 42:
                snippet = snippet[:39] + "..."
            boxes.append((snippet, x0, y0, x1, y1, w * h))

            if x0 < -SAFE_X or x1 > SAFE_X or y0 < -SAFE_Y or y1 > SAFE_Y:
                self._prism_counts["out_of_bounds"] += 1
                self._layout_violations.append(
                    f"Out-of-bounds Text {{snippet}} at {{label}}: "
                    f"x=[{{x0:.2f}}, {{x1:.2f}}], y=[{{y0:.2f}}, {{y1:.2f}}] "
                    f"(must stay inside [-{{SAFE_X}}, {{SAFE_X}}] x [-{{SAFE_Y}}, {{SAFE_Y}}])."
                )

            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0
            for cx0, cy0, cx1, cy1 in container_boxes:
                if (cx0 - 0.15) <= cx <= (cx1 + 0.15) and (cy0 - 0.15) <= cy <= (cy1 + 0.15):
                    if x0 < (cx0 - 0.08) or x1 > (cx1 + 0.08) or y0 < (cy0 - 0.08) or y1 > (cy1 + 0.08):
                        self._prism_counts["leakage"] += 1
                        self._layout_violations.append(
                            f"Layout leakage at {{label}}: Text {{snippet}} overflows its enclosing container "
                            f"(scale down text or widen box)."
                        )
                        break

        for i in range(len(boxes)):
            s1, ax0, ay0, ax1, ay1, area1 = boxes[i]
            for j in range(i + 1, len(boxes)):
                s2, bx0, by0, bx1, by1, area2 = boxes[j]
                dx = min(ax1, bx1) - max(ax0, bx0)
                dy = min(ay1, by1) - max(ay0, by0)
                if dx > 0.05 and dy > 0.05:
                    min_area = min(area1, area2)
                    if min_area > 0 and ((dx * dy) / min_area) > 0.05:
                        self._prism_counts["overlap"] += 1
                        self._layout_violations.append(
                            f"Overlapping Text at {{label}}: {{s1}} overlaps {{s2}} "
                            f"(FadeOut old text or reposition cleanly)."
                        )

    def wait(self, *args, **kwargs):
        self._ensure_layout_state()
        self._check_layout(f"wait #{{self._layout_checkpoints + 1}}")
        return super().wait(*args, **kwargs)

    def tear_down(self):
        self._ensure_layout_state()
        self._check_layout("final")
        payload = {{
            "checkpoints": self._layout_checkpoints,
            "violations": list(dict.fromkeys(self._layout_violations)),
            "prism_counts": dict(self._prism_counts),
        }}
        _REPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return super().tear_down()
'''


def load_layout_report(report_path: Path) -> dict[str, Any]:
    """Read structured layout violations and PRISM counts produced by GuardedGeneratedScene."""
    default = {
        "checkpoints": 0,
        "violations": [],
        "prism_counts": {"overlap": 0, "out_of_bounds": 0, "leakage": 0},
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
    }
    return {
        "checkpoints": int(data.get("checkpoints", 0)),
        "violations": violations,
        "prism_counts": prism_counts,
    }


def load_layout_violations(report_path: Path) -> list[str]:
    """Read deduplicated layout violations produced by GuardedGeneratedScene."""
    return load_layout_report(report_path)["violations"]
