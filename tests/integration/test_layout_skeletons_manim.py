"""Manim integration tests proving all 6 layout skeletons render cleanly under layout_guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from manim_layout import resolve_color
from templates.layout_skeletons import LAYOUT_SKELETONS
from tests.conftest import run_guarded_scene

pytestmark = pytest.mark.manim


def test_resolve_color_accepts_names_and_hex() -> None:
    assert resolve_color("#0F172A") == "#0F172A"
    assert resolve_color("blue") is not None


@pytest.mark.parametrize("archetype", sorted(LAYOUT_SKELETONS))
def test_layout_skeleton_renders_with_zero_guard_violations(archetype: str, tmp_path: Path) -> None:
    skeleton = LAYOUT_SKELETONS[archetype]
    report = run_guarded_scene(
        skeleton.code,
        tmp_path / archetype,
        background_color="#0F172A",
        font_family="DejaVu Sans",
        scene_badge="1 / 3",
    )
    assert report["checkpoints"] >= 1
    assert report["violations"] == []
