"""Unit tests for deterministic layout skeletons and VisualArchetype coverage."""

from __future__ import annotations

from typing import get_args

from manim import Axes, Dot, RIGHT, Text, UP
import numpy as np
import pytest

from manim_layout import STAGE_TOP, _sample_curve_points, make_card, make_equation_box, place_label_with_clearance
from schemas import VisualArchetype
from templates.layout_skeletons import LAYOUT_SKELETONS, format_skeleton_context
from validator import validate_manim_code

pytestmark = pytest.mark.unit


def test_every_visual_archetype_has_valid_ast_skeleton() -> None:
    archetypes = set(get_args(VisualArchetype))
    assert set(LAYOUT_SKELETONS.keys()) == archetypes

    for arch, skel in LAYOUT_SKELETONS.items():
        res = validate_manim_code(skel.code)
        assert res.valid, f"Skeleton {arch} failed AST validation: {res.errors}"
        ctx = format_skeleton_context(arch)
        assert "manim_layout" in ctx
        assert arch in ctx


def test_layout_clearance_avoids_curve_and_preserves_box_padding() -> None:
    assert STAGE_TOP == pytest.approx(2.30)

    axes = Axes(x_range=[0, 3, 1], y_range=[0, 6, 1], x_length=4.5, y_length=3.0)
    curve = axes.plot(lambda x: 2 ** x, x_range=[0, 2.3])
    dot = Dot(axes.c2p(1, 2))
    lbl = Text("(1, 2)", font_size=20)
    place_label_with_clearance(lbl, dot, direction=UP, obstacles=[axes, curve, dot])

    pts = _sample_curve_points(curve, steps=17) or []
    x0 = float(lbl.get_left()[0]) - 0.08
    y0 = float(lbl.get_bottom()[1]) - 0.08
    x1 = float(lbl.get_right()[0]) + 0.08
    y1 = float(lbl.get_top()[1]) + 0.08
    hits = sum(1 for px, py in pts if x0 <= px <= x1 and y0 <= py <= y1)
    assert hits == 0

    card = make_card("1. Input", "Short body", width=2.5)
    assert card[0].width >= card[1].width + 0.65 - 1e-6
    eq_box = make_equation_box("Light -> ATP")
    assert eq_box[0].width >= eq_box[1].width + 0.85 - 1e-6
