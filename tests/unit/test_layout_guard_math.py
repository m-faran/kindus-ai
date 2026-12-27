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
