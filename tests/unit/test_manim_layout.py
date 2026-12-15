"""Unit tests for deterministic layout skeletons and VisualArchetype coverage."""

from __future__ import annotations

from typing import get_args

import pytest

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
