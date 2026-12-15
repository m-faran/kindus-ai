"""Unit tests for Kokoro TTS speech text cleaning across math, trig, and chemistry notation."""

from __future__ import annotations

import pytest

from tts import clean_narration_for_speech

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("raw", "expected_fragments", "forbidden_fragments"),
    [
        (
            "sin(2θ) = 2 sin(θ) cos(θ)",
            ["sine of (2 theta)", "sine of (theta)", "cosine of (theta)"],
            [" )", "( "],
        ),
        (
            "cos²(θ) − sin²(θ) = cos(2θ)",
            ["cosine squared of (theta) minus sine squared of (theta)", "cosine of (2 theta)"],
            [" )", "squared("],
        ),
        (
            "Ca²⁺ + 2Cl⁻ → CaCl₂",
            ["Ca two plus", "minus", "yields", "CaCl 2"],
            ["squared", "approaches"],
        ),
        (
            "Fe³⁺ + 3e⁻ → Fe",
            ["Fe three plus", "electron", "yields Fe"],
            ["cubed", "approaches"],
        ),
        (
            "x² + y² ≈ r² → 0",
            ["x squared", "y squared", "is approximately r squared", "approaches 0"],
            [],
        ),
    ],
)
def test_clean_narration_for_speech_handles_trig_and_chemistry(
    raw: str,
    expected_fragments: list[str],
    forbidden_fragments: list[str],
) -> None:
    spoken = clean_narration_for_speech(raw)
    for frag in expected_fragments:
        assert frag in spoken, f"Expected {frag!r} in {spoken!r}"
    for bad in forbidden_fragments:
        assert bad not in spoken, f"Unexpected {bad!r} in {spoken!r}"
