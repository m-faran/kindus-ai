"""Manim integration tests for layout_guard checks: overlap, bounds, leakage, occlusion, curves, badge."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import run_guarded_scene

pytestmark = pytest.mark.manim


def test_detects_overlapping_text_and_passes_clean_layout(tmp_path: Path) -> None:
    overlapping = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        self.add(Text("Alpha Equation", font_size=30), Text("Beta Collision", font_size=30))
        self.wait(0.2)
"""
    clean = """from manim import *
from manim_layout import CaptionManager, make_title
class GeneratedScene(Scene):
    def construct(self):
        captions = CaptionManager(self)
        self.add(make_title("Top Header", color=BLUE))
        self.add(Square(side_length=1.4, color=TEAL))
        captions.show("Bottom Caption", run_time=0.2)
        self.wait(0.2)
"""
    bad_rep = run_guarded_scene(overlapping, tmp_path / "overlap")
    assert bad_rep["prism_counts"]["overlap"] >= 1

    good_rep = run_guarded_scene(clean, tmp_path / "clean")
    assert good_rep["violations"] == []


def test_detects_out_of_bounds_and_leakage(tmp_path: Path) -> None:
    oob = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        self.add(Text("Edge Overflow", font_size=30).shift(RIGHT * 6.0))
        self.wait(0.2)
"""
    leak = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        box = RoundedRectangle(width=1.4, height=0.8, color=BLUE)
        lbl = Text("Overflowing container label text", font_size=28).move_to(box.get_center())
        self.add(box, lbl)
        self.wait(0.2)
"""
    oob_rep = run_guarded_scene(oob, tmp_path / "oob")
    assert oob_rep["prism_counts"]["out_of_bounds"] >= 1

    leak_rep = run_guarded_scene(leak, tmp_path / "leak")
    assert leak_rep["prism_counts"]["leakage"] >= 1


def test_z_order_occlusion_arrow_circle_rim_and_badge(tmp_path: Path) -> None:
    occluded = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        lbl = Text("Nucleus (A*)", font_size=24)
        cover = Circle(radius=1.2, fill_color=YELLOW, fill_opacity=0.9).move_to(lbl.get_center())
        self.add(lbl, cover)
        self.wait(0.2)
"""
    foreground = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        lbl = Text("Nucleus (A*)", font_size=24).set_z_index(10)
        cover = Circle(radius=1.2, fill_color=YELLOW, fill_opacity=0.9).move_to(lbl.get_center())
        self.add(lbl, cover)
        self.wait(0.2)
"""
    arrow_pierce = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        title = Text("Ion Exchange Mechanism", font_size=28).to_edge(UP, buff=0.35)
        self.add(title, Arrow(LEFT * 2 + UP * 1.5, UP * 3.6))
        self.wait(0.2)
"""
    circle_rim = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        c = Circle(radius=1.2)
        self.add(c, Text("Nucleus (X*)", font_size=24).move_to(c.get_top()))
        self.wait(0.2)
"""
    badge_hit = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        self.add(Text("Badge clash", font_size=22).to_corner(UR, buff=0.2))
        self.wait(0.2)
"""
    assert run_guarded_scene(occluded, tmp_path / "occ")["prism_counts"]["occlusion"] >= 1
    assert run_guarded_scene(foreground, tmp_path / "fg")["violations"] == []
    assert run_guarded_scene(arrow_pierce, tmp_path / "arr")["prism_counts"]["shape_overlap"] >= 1
    assert run_guarded_scene(circle_rim, tmp_path / "rim")["prism_counts"]["shape_overlap"] >= 1
    assert run_guarded_scene(badge_hit, tmp_path / "bdg", scene_badge="1 / 3")["prism_counts"]["overlap"] >= 1


def test_curved_arrow_interior_clear_and_parametric_curve_collision_detected(tmp_path: Path) -> None:
    curved_ok = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        arc = CurvedArrow(LEFT * 2.5, RIGHT * 2.5, angle=-TAU / 3, color=YELLOW)
        lbl = Text("Inside Arc", font_size=22).set_z_index(10).move_to(DOWN * 0.2)
        self.add(arc, lbl)
        self.wait(0.2)
"""
    curve_hit = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        ax = Axes(x_range=[-3, 3, 1], y_range=[-1, 5, 1], x_length=6.0, y_length=3.5, axis_config={"include_numbers": False})
        curve = ax.plot(lambda x: 0.5 * x * x, x_range=[-2.5, 2.5], color=YELLOW)
        lbl = Text("Curve cuts here", font_size=24).set_z_index(10).move_to(ax.c2p(2.0, 2.0))
        self.add(ax, curve, lbl)
        self.wait(0.2)
"""
    curved_rep = run_guarded_scene(curved_ok, tmp_path / "curved_ok")
    assert curved_rep["violations"] == []

    curve_rep = run_guarded_scene(curve_hit, tmp_path / "curve_hit")
    assert curve_rep["prism_counts"]["shape_overlap"] >= 1


def test_prism_counts_deduplicates_static_collisions_across_wait_checkpoints(tmp_path: Path) -> None:
    static_collision = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        c = Circle(radius=1.2)
        self.add(c, Text("Static Collision", font_size=24).move_to(c.get_top()))
        self.wait(0.2)
        self.wait(0.2)
        self.wait(0.2)
"""
    rep = run_guarded_scene(static_collision, tmp_path / "dedup_waits")
    assert rep["checkpoints"] >= 4
    assert rep["prism_counts"]["shape_overlap"] == 1
    assert len(rep["violations"]) >= 3


def test_rejects_blank_and_cleared_final_frames(tmp_path: Path) -> None:
    blank = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        self.wait(0.2)
"""
    cleared = """from manim import *
from manim_layout import CaptionManager, make_title
class GeneratedScene(Scene):
    def construct(self):
        captions = CaptionManager(self)
        title = make_title("Cleared Scene", color=BLUE)
        dot = Circle(radius=0.8, color=YELLOW)
        self.add(title, dot)
        captions.show("Now clear the stage.", run_time=0.2)
        self.play(FadeOut(dot), run_time=0.2)
        self.wait(0.2)
"""
    blank_rep = run_guarded_scene(blank, tmp_path / "blank")
    assert any("Blank or cleared final frame" in v for v in blank_rep["violations"])

    cleared_rep = run_guarded_scene(cleared, tmp_path / "cleared")
    assert any("Blank or cleared final frame" in v for v in cleared_rep["violations"])


def test_detects_title_and_caption_zone_violations_and_dashed_line_collision(tmp_path: Path) -> None:
    title_zone = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        self.add(Rectangle(width=2.0, height=1.0, color=RED).move_to(UP * 2.6))
        self.wait(0.2)
"""
    caption_zone = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        self.add(Line(LEFT * 2 + DOWN * 1.5, DOWN * 3.0, color=ORANGE))
        self.wait(0.2)
"""
    dashed_hit = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        dline = DashedLine(LEFT * 2, RIGHT * 2, color=YELLOW)
        lbl = Text("Crosses dash", font_size=24).set_z_index(10).move_to(ORIGIN)
        self.add(dline, lbl)
        self.wait(0.2)
"""
    t_rep = run_guarded_scene(title_zone, tmp_path / "title_zone")
    assert t_rep["prism_counts"]["out_of_bounds"] >= 1
    assert any("title zone" in v for v in t_rep["violations"])

    c_rep = run_guarded_scene(caption_zone, tmp_path / "caption_zone")
    assert c_rep["prism_counts"]["out_of_bounds"] >= 1
    assert any("caption zone" in v for v in c_rep["violations"])

    d_rep = run_guarded_scene(dashed_hit, tmp_path / "dashed_hit")
    assert d_rep["prism_counts"]["shape_overlap"] >= 1


def test_records_hold_intervals_for_wait_calls(tmp_path: Path) -> None:
    scene = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        self.add(Circle(radius=0.8, color=BLUE))
        self.wait(0.4)
        self.wait(0.6)
"""
    rep = run_guarded_scene(scene, tmp_path / "holds")
    holds = rep["hold_intervals"]
    assert len(holds) == 2
    assert holds[0][1] > holds[0][0]
    assert holds[1][0] >= holds[0][1] - 0.05
    assert abs((holds[0][1] - holds[0][0]) - 0.4) < 0.15
    assert abs((holds[1][1] - holds[1][0]) - 0.6) < 0.15
