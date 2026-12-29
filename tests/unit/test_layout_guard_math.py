from __future__ import annotations

from pathlib import Path

import pytest

from layout_guard import build_instrumented_runner, format_scene_badge
from tests.conftest import run_guarded_scene

pytestmark = pytest.mark.unit


def test_layout_guard_clears_clean_make_math_and_skips_faded_math(tmp_path: Path) -> None:
    clean_scene = """from manim import *
from manim_layout import CaptionManager, make_equation_box, make_math, make_title

class GeneratedScene(Scene):
    def construct(self):
        captions = CaptionManager(self)
        title = make_title("Quadratic Formula", color=BLUE)
        eq_box = make_equation_box(r"x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}", color=YELLOW)
        faded = make_math(r"a^2 + b^2 = c^2", color=GREEN).move_to(eq_box.get_center())
        faded.set_opacity(0)
        self.add(title, eq_box, faded)
        captions.show("Real roots follow from the discriminant.", run_time=0.2)
        self.wait(0.2)
"""
    report = run_guarded_scene(clean_scene, tmp_path / "clean_math")
    assert report["violations"] == []
    assert all(count == 0 for count in report["prism_counts"].values())


def test_layout_guard_detects_overlapping_and_out_of_bounds_make_math(tmp_path: Path) -> None:
    overlapping_scene = """from manim import *
from manim_layout import make_math

class GeneratedScene(Scene):
    def construct(self):
        eq1 = make_math(r"\\int_0^\\pi \\sin^2(x)\\,dx", color=YELLOW)
        eq2 = make_math(r"\\ce{H2O + CO2 -> H2CO3}", color=BLUE).move_to(eq1.get_center())
        self.add(eq1, eq2)
        self.wait(0.2)
"""
    oob_scene = """from manim import *
from manim_layout import make_math

class GeneratedScene(Scene):
    def construct(self):
        eq = make_math(r"E = mc^2", color=YELLOW).shift(RIGHT * 6.5)
        self.add(eq)
        self.wait(0.2)
"""
    overlap_report = run_guarded_scene(overlapping_scene, tmp_path / "overlap_math")
    assert overlap_report["prism_counts"]["overlap"] >= 1
    assert any("sin^2(x)" in v or "H2CO3" in v for v in overlap_report["violations"])

    oob_report = run_guarded_scene(oob_scene, tmp_path / "oob_math")
    assert oob_report["prism_counts"]["out_of_bounds"] >= 1
    assert any("E = mc^2" in v for v in oob_report["violations"])


def test_format_scene_badge_normalizes_raw_scene_ids_and_preserves_clean_badges(
    tmp_path: Path,
) -> None:
    assert format_scene_badge("scene_01") == "Scene 1"
    assert format_scene_badge("scene_02") == "Scene 2"
    assert format_scene_badge("scene-3") == "Scene 3"
    assert format_scene_badge("SCENE_010") == "Scene 10"
    assert format_scene_badge("scene_01", total_scenes=3) == "Scene 1 / 3"
    assert format_scene_badge("scene_01", total_scenes=0) == "Scene 1"
    assert format_scene_badge("1 / 3") == "1 / 3"
    assert format_scene_badge("Scene 1 / 3") == "Scene 1 / 3"
    assert format_scene_badge("Scene 2") == "Scene 2"
    assert format_scene_badge("   ") is None
    assert format_scene_badge(None) is None

    runner_src = build_instrumented_runner(
        tmp_path / "scene.py",
        tmp_path / "report.json",
        scene_badge="scene_01",
    )
    assert "_SCENE_BADGE = 'Scene 1'" in runner_src
    assert "_SCENE_BADGE = 'scene_01'" not in runner_src


def test_layout_guard_detects_sibling_container_overlap(tmp_path: Path) -> None:
    colliding_scene = """from manim import *
from manim_layout import CaptionManager, make_card, make_equation_box, make_title

class GeneratedScene(Scene):
    def construct(self):
        captions = CaptionManager(self)
        title = make_title("Ohm's Law Comparison", color=BLUE)
        card_a = make_card("Circuit A", "V = 12 V\\nR = 4 Ω", color=BLUE, width=4.0, min_height=1.8)
        card_b = make_card("Circuit B", "V = 12 V\\nR = 8 Ω", color=TEAL, width=4.0, min_height=1.8)
        card_a.move_to(LEFT * 2.3 + UP * 0.5)
        card_b.move_to(RIGHT * 2.3 + UP * 0.5)
        eq_box = make_equation_box("I = V / R  ->  Double R halves current I", color=YELLOW)
        eq_box.move_to(DOWN * 0.55)
        self.add(title, card_a, card_b, eq_box)
        captions.show("Higher resistance cuts current in half.", run_time=0.2)
        self.wait(0.2)
"""
    report = run_guarded_scene(colliding_scene, tmp_path / "sibling_container_overlap")
    assert report["prism_counts"]["shape_overlap"] >= 1
    assert any("container overlap" in v.lower() for v in report["violations"])


def test_layout_guard_clears_clean_separated_containers(tmp_path: Path) -> None:
    clean_scene = """from manim import *
from manim_layout import CaptionManager, make_card, make_equation_box, make_title

class GeneratedScene(Scene):
    def construct(self):
        captions = CaptionManager(self)
        title = make_title("Ohm's Law Comparison", color=BLUE)
        card_a = make_card("Circuit A", "V = 12 V\\nR = 4 Ω", color=BLUE, width=4.0, min_height=1.8)
        card_b = make_card("Circuit B", "V = 12 V\\nR = 8 Ω", color=TEAL, width=4.0, min_height=1.8)
        card_a.move_to(LEFT * 2.3 + UP * 0.9)
        card_b.move_to(RIGHT * 2.3 + UP * 0.9)
        eq_box = make_equation_box("I = V / R  ->  Double R halves current I", color=YELLOW)
        eq_box.move_to(DOWN * 1.15)
        self.add(title, card_a, card_b, eq_box)
        captions.show("Clean spacing keeps cards and equation box separate.", run_time=0.2)
        self.wait(0.2)
"""
    report = run_guarded_scene(clean_scene, tmp_path / "clean_containers")
    assert report["violations"] == []
    assert all(count == 0 for count in report["prism_counts"].values())


def test_layout_guard_allows_intentional_container_nesting_and_surrounding_rect(
    tmp_path: Path,
) -> None:
    nested_scene = """from manim import *
from manim_layout import CaptionManager, make_title

class GeneratedScene(Scene):
    def construct(self):
        captions = CaptionManager(self)
        title = make_title("Nested Panel Layout", color=BLUE)
        panel = RoundedRectangle(
            corner_radius=0.18, width=5.0, height=2.6, color=BLUE, fill_color=BLUE, fill_opacity=0.12
        ).move_to(LEFT * 2.4 + UP * 0.1)
        badge = RoundedRectangle(
            corner_radius=0.12, width=1.8, height=0.7, color=YELLOW, fill_color=YELLOW, fill_opacity=0.16
        ).move_to(panel.get_center() + UP * 0.55)
        badge_lbl = Text("Active", font_size=18, color=YELLOW).set_z_index(10).move_to(badge.get_center())

        target = RoundedRectangle(
            corner_radius=0.14, width=3.0, height=1.2, color=TEAL, fill_color=TEAL, fill_opacity=0.14
        ).move_to(RIGHT * 3.1 + UP * 0.1)
        target_lbl = Text("Highlighted", font_size=20, color=WHITE).set_z_index(10).move_to(target.get_center())
        highlight = SurroundingRectangle(target, color=GOLD, buff=0.15)

        self.add(title, panel, badge, badge_lbl, target, target_lbl, highlight)
        captions.show("Nested badges and SurroundingRectangle highlights are valid.", run_time=0.2)
        self.wait(0.2)
"""
    report = run_guarded_scene(nested_scene, tmp_path / "intentional_nesting")
    assert report["violations"] == []
    assert all(count == 0 for count in report["prism_counts"].values())


def test_layout_guard_detects_stacked_duplicate_container(tmp_path: Path) -> None:
    stacked_scene = """from manim import *
from manim_layout import CaptionManager, make_title

class GeneratedScene(Scene):
    def construct(self):
        captions = CaptionManager(self)
        title = make_title("Forgotten FadeOut", color=BLUE)
        old_card = RoundedRectangle(
            corner_radius=0.16, width=3.8, height=1.6, color=BLUE, fill_color=BLUE, fill_opacity=0.16
        ).move_to(ORIGIN)
        new_card = RoundedRectangle(
            corner_radius=0.16, width=3.7, height=1.55, color=YELLOW, fill_color=YELLOW, fill_opacity=0.16
        ).move_to(ORIGIN + RIGHT * 0.04 + DOWN * 0.02)
        self.add(title, old_card, new_card)
        captions.show("Old card was never faded out before adding the replacement.", run_time=0.2)
        self.wait(0.2)
"""
    report = run_guarded_scene(stacked_scene, tmp_path / "stacked_duplicate_container")
    assert report["prism_counts"]["shape_overlap"] >= 1
    assert any("container overlap" in v.lower() for v in report["violations"])
