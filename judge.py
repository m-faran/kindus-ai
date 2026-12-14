"""Automated static & Vision-LLM benchmark judges for ManiBench, TEB, PRISM, and EduVisBench."""

from __future__ import annotations

import base64
import json
import os
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from openai import (
    APITimeoutError,
    APIStatusError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, Field

from agent import parse_first_json_object
from visual_qa import DEFAULT_VISION_MODEL, VISION_BASE_URL, extract_contact_sheet

DEFAULT_JUDGE_MODEL = "gemini-2.5-pro"


def resolve_judge_config(model: str | None = None) -> dict[str, Any]:
    """Resolve judge model/endpoint config and report whether it is cross-family."""
    base_url = os.getenv("JUDGE_BASE_URL", "").strip() or VISION_BASE_URL
    api_key = (
        os.getenv("JUDGE_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )
    chosen_model = (
        (model or "").strip()
        or os.getenv("JUDGE_MODEL", "").strip()
        or DEFAULT_JUDGE_MODEL
    )
    cross_family = (base_url != VISION_BASE_URL) or (
        not chosen_model.lower().startswith("gemini")
    )
    return {
        "base_url": base_url,
        "api_key": api_key,
        "model": chosen_model,
        "cross_family": cross_family,
    }

_MANIMGL_CONFLICT_PATTERNS: list[tuple[str, str]] = [
    (r"\bfrom\s+manimlib\b|\bimport\s+manimlib\b", "Legacy ManimGL import 'manimlib' (must use 'from manim import *')"),
    (r"\bmanim_imports_ext\b", "Legacy ManimGL import 'manim_imports_ext'"),
    (r"\bShowCreation\b", "Removed ManimGL API 'ShowCreation' (use 'Create')"),
    (r"\bFadeInFrom\b|\bFadeInFromDown\b", "Removed ManimGL API 'FadeInFrom*' (use 'FadeIn(..., shift=...)')"),
    (r"\bFadeOutAndShift\b|\bFadeOutAndShiftDown\b", "Removed ManimGL API 'FadeOutAndShift*' (use 'FadeOut(..., shift=...)')"),
    (r"\bTextMobject\b|\bTexMobject\b", "Removed ManimGL API 'TextMobject/TexMobject' (use 'Text')"),
    (r"\bGraphScene\b", "Removed ManimGL class 'GraphScene' (use 'Scene' with 'Axes')"),
    (r"\bCONFIG\s*=", "Legacy ManimGL 'CONFIG = {...}' class attribute (use __init__/construct parameters)"),
]


class ManiBenchAlignmentScore(BaseModel):
    alignment_score: float = 0.0
    matched_events: list[str] = Field(default_factory=list)
    missing_events: list[str] = Field(default_factory=list)
    rationale: str = ""


class TEBScore(BaseModel):
    accuracy: float = 0.0
    depth: float = 0.0
    logical_flow: float = 0.0
    visual_relevance: float = 0.0
    element_layout: float = 0.0
    eduvis_clarity: float = 0.0
    eduvis_scaffolding: float = 0.0
    teb_overall: float = 0.0
    eduvis_overall: float = 0.0
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)


class CurriculumAlignmentScore(BaseModel):
    curriculum_alignment: float = 0.0
    grade_appropriateness: float = 0.0
    visual_pedagogy: float = 0.0
    overall: float = 0.0
    grounded_concepts: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


class _TEBJudgePayload(BaseModel):
    accuracy: float
    depth: float
    logical_flow: float
    visual_relevance: float
    element_layout: float
    eduvis_clarity: float
    eduvis_scaffolding: float
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)


class _CurriculumJudgePayload(BaseModel):
    curriculum_alignment: float
    grade_appropriateness: float
    visual_pedagogy: float
    grounded_concepts: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


def detect_version_conflicts(code: str) -> list[str]:
    """Detect legacy ManimGL vs Manim Community Edition API hallucinations in generated code."""
    conflicts: list[str] = []
    for pattern, message in _MANIMGL_CONFLICT_PATTERNS:
        if re.search(pattern, code):
            conflicts.append(message)
    return conflicts


def compute_manibench_coverage(code: str) -> dict[str, Any]:
    """Check ManiBench structural signals: annotations, arrows/color, numeric axes, VGroup+wait."""
    has_annotations = bool(re.search(r"\b(?:Text|Title|MarkupText)\s*\(", code))
    has_color_or_arrow = bool(
        re.search(r"\b(?:Arrow|Vector|DoubleArrow)\s*\(|\bcolor\s*=|\.set_color\s*\(", code)
    )
    has_numeric_evidence = bool(
        re.search(
            r"\b(?:Axes|NumberLine|NumberPlane|DecimalNumber|ValueTracker|BarChart)\s*\(",
            code,
        )
    )
    has_pacing_grouping = bool(
        re.search(r"\bVGroup\s*\(|\.arrange\s*\(", code)
        and re.search(r"\bself\.wait\s*\(", code)
    )
    checks = {
        "has_annotations": has_annotations,
        "has_color_or_arrow": has_color_or_arrow,
        "has_numeric_evidence": has_numeric_evidence,
        "has_pacing_grouping": has_pacing_grouping,
    }
    coverage_score = round(sum(checks.values()) / 4.0, 2)
    return {**checks, "coverage_score": coverage_score}


def _clamp_score(value: Any, low: float, high: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return low
    return round(max(low, min(high, num)), 2)


def _call_vision_json(
    mp4_path: Path,
    prompt: str,
    model: str | None = None,
    client: Any | None = None,
    schema_model: type[BaseModel] | None = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Extract a 2x2 contact sheet from MP4 and evaluate it with Vision JSON + retries."""
    jcfg = resolve_judge_config(model=model)
    api_key = jcfg["api_key"]
    if client is None and (not api_key or api_key.startswith("your_")):
        raise RuntimeError("Missing JUDGE_API_KEY/GEMINI_API_KEY/OPENAI_API_KEY for Vision benchmark judge.")

    with tempfile.TemporaryDirectory(prefix="kindus_judge_") as tmp_dir:
        sheet = Path(tmp_dir) / "contact_sheet.png"
        extract_contact_sheet(mp4_path, sheet)
        b64_png = base64.b64encode(sheet.read_bytes()).decode("ascii")

    vision_client = client or OpenAI(
        base_url=jcfg["base_url"],
        api_key=api_key,
        timeout=60,
        max_retries=1,
    )
    vision_model = jcfg["model"]

    response_format: dict[str, Any] = (
        {
            "type": "json_schema",
            "json_schema": {
                "name": schema_model.__name__,
                "schema": schema_model.model_json_schema(),
            },
        }
        if schema_model is not None
        else {"type": "json_object"}
    )

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = vision_client.chat.completions.create(
                model=vision_model,
                temperature=0.0,
                response_format=response_format,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                            },
                        ],
                    }
                ],
            )
            return parse_first_json_object(resp.choices[0].message.content or "")
        except NotFoundError as exc:
            if vision_model != DEFAULT_VISION_MODEL:
                vision_model = DEFAULT_VISION_MODEL
                last_exc = exc
                continue
            raise
        except BadRequestError as exc:
            if response_format.get("type") == "json_schema":
                response_format = {"type": "json_object"}
                last_exc = exc
                continue
            raise
        except (json.JSONDecodeError, ValueError, RateLimitError, APITimeoutError) as exc:
            last_exc = exc
        except APIStatusError as exc:
            if exc.status_code < 500:
                raise
            last_exc = exc

        if attempt < max_retries - 1:
            time.sleep(min(8.0, (2 ** attempt) + random.uniform(0.2, 0.6)))

    assert last_exc is not None
    raise last_exc


def evaluate_manibench_alignment(
    mp4_path: Path,
    title: str,
    full_prompt: str,
    required_events: list[str] | None = None,
    model: str | None = None,
    client: Any | None = None,
) -> ManiBenchAlignmentScore:
    """Grade how faithfully a rendered video satisfies a ManiBench prompt & visual events (0-5)."""
    events_block = "\n".join(f"- {ev}" for ev in (required_events or [])[:8]) or "- Accurate visual animation matching the prompt"
    prompt = (
        "You are grading a Manim animation benchmark sample for ManiBench Visual Alignment.\n"
        f"Title: {title}\n"
        f"Prompt:\n{full_prompt[:1200]}\n\n"
        f"Required Visual Events:\n{events_block}\n\n"
        "The attached image is a 2x2 keyframe contact sheet (at 20%, 45%, 70%, 90% duration).\n"
        "Grade alignment_score from 0.0 to 5.0 (5.0 = all required visual events clearly visible, readable, "
        "mathematically faithful, and well arranged; 0.0 = blank or completely unrelated).\n"
        "Output ONLY valid JSON:\n"
        '{"alignment_score": 0.0, "matched_events": ["..."], "missing_events": ["..."], "rationale": "..."}'
    )
    data = _call_vision_json(
        mp4_path,
        prompt,
        model=model,
        client=client,
        schema_model=ManiBenchAlignmentScore,
    )
    return ManiBenchAlignmentScore(
        alignment_score=_clamp_score(data.get("alignment_score", 0.0), 0.0, 5.0),
        matched_events=[str(x) for x in data.get("matched_events", []) if str(x).strip()],
        missing_events=[str(x) for x in data.get("missing_events", []) if str(x).strip()],
        rationale=str(data.get("rationale", "")),
    )


def evaluate_teb_video(
    mp4_path: Path,
    theorem: str,
    subject: str,
    description: str,
    model: str | None = None,
    client: Any | None = None,
) -> TEBScore:
    """Grade an end-to-end STEM video across TheoremExplainBench (5 axes) + EduVisBench (1-5 scale)."""
    prompt = (
        "You are an expert STEM pedagogy & animation evaluator grading a 2x2 keyframe contact sheet "
        "(20%, 45%, 70%, 90% of a multi-scene explainer video) on TheoremExplainBench + EduVisBench.\n"
        f"Subject: {subject}\n"
        f"Theorem/Concept: {theorem}\n"
        f"Reference Description: {description}\n\n"
        "Score EACH dimension strictly from 1 (very poor) to 5 (excellent):\n"
        "- accuracy: Mathematical/scientific correctness of equations, diagrams, and relationships.\n"
        "- depth: Conceptual richness beyond superficial definitions (intuition + derivation/application).\n"
        "- logical_flow: Clear progression across scenes (intuitive hook -> mechanism -> example -> synthesis).\n"
        "- visual_relevance: Visuals actually illustrate the theorem geometrically/physically rather than decorative text.\n"
        "- element_layout: Clean spacing, zero clipped labels, zero unreadable collisions.\n"
        "- eduvis_clarity: Cognitive load control, crisp typography, learner-friendly labeling.\n"
        "- eduvis_scaffolding: Step-by-step instructional progression suitable for students.\n\n"
        "Output ONLY valid JSON:\n"
        '{"accuracy": 4, "depth": 4, "logical_flow": 4, "visual_relevance": 4, "element_layout": 4, '
        '"eduvis_clarity": 4, "eduvis_scaffolding": 4, "strengths": ["..."], "weaknesses": ["..."]}'
    )
    data = _call_vision_json(
        mp4_path,
        prompt,
        model=model,
        client=client,
        schema_model=_TEBJudgePayload,
    )
    accuracy = _clamp_score(data.get("accuracy", 1), 1.0, 5.0)
    depth = _clamp_score(data.get("depth", 1), 1.0, 5.0)
    logical_flow = _clamp_score(data.get("logical_flow", 1), 1.0, 5.0)
    visual_relevance = _clamp_score(data.get("visual_relevance", 1), 1.0, 5.0)
    element_layout = _clamp_score(data.get("element_layout", 1), 1.0, 5.0)
    eduvis_clarity = _clamp_score(data.get("eduvis_clarity", 1), 1.0, 5.0)
    eduvis_scaffolding = _clamp_score(data.get("eduvis_scaffolding", 1), 1.0, 5.0)

    teb_overall = round((accuracy + depth + logical_flow + visual_relevance + element_layout) / 5.0, 2)
    eduvis_overall = round((eduvis_clarity + eduvis_scaffolding + logical_flow) / 3.0, 2)
    return TEBScore(
        accuracy=accuracy,
        depth=depth,
        logical_flow=logical_flow,
        visual_relevance=visual_relevance,
        element_layout=element_layout,
        eduvis_clarity=eduvis_clarity,
        eduvis_scaffolding=eduvis_scaffolding,
        teb_overall=teb_overall,
        eduvis_overall=eduvis_overall,
        strengths=[str(x) for x in data.get("strengths", []) if str(x).strip()],
        weaknesses=[str(x) for x in data.get("weaknesses", []) if str(x).strip()],
    )


def evaluate_curriculum_alignment(
    mp4_path: Path,
    topic: str,
    grade: str,
    subject: str,
    expected_concepts: list[str],
    reference_excerpt: str,
    model: str | None = None,
    client: Any | None = None,
) -> CurriculumAlignmentScore:
    """Grade curriculum faithfulness and Grade 9-12 appropriateness against OpenStax text."""
    concepts_block = "\n".join(f"- {c}" for c in expected_concepts) or "- Core textbook definitions"
    prompt = (
        "You are an expert high school STEM curriculum evaluator grading a 2x2 keyframe contact sheet "
        "(20%, 45%, 70%, 90% of a multi-scene explainer video).\n"
        f"Target Grade: Grade {grade}\n"
        f"Subject: {subject}\n"
        f"Topic: {topic}\n\n"
        f"Reference OpenStax Curriculum Excerpt:\n{reference_excerpt[:1000]}\n\n"
        f"Expected Curriculum Concepts:\n{concepts_block}\n\n"
        "Score EACH dimension strictly from 1 (very poor) to 5 (excellent):\n"
        "- curriculum_alignment: Fidelity to the exact textbook formulas, terminology, and key concepts.\n"
        "- grade_appropriateness: Clarity, prerequisite pacing, and notation fit for Grade "
        f"{grade} students (neither too trivial nor jumping ahead to unmotivated college formalism).\n"
        "- visual_pedagogy: Clear visual intuition, diagram-text pairing, and uncluttered layout.\n\n"
        "Output ONLY valid JSON:\n"
        '{"curriculum_alignment": 4, "grade_appropriateness": 4, "visual_pedagogy": 4, '
        '"grounded_concepts": ["..."], "gaps": ["..."]}'
    )
    data = _call_vision_json(
        mp4_path,
        prompt,
        model=model,
        client=client,
        schema_model=_CurriculumJudgePayload,
    )
    curriculum_alignment = _clamp_score(data.get("curriculum_alignment", 1), 1.0, 5.0)
    grade_appropriateness = _clamp_score(data.get("grade_appropriateness", 1), 1.0, 5.0)
    visual_pedagogy = _clamp_score(data.get("visual_pedagogy", 1), 1.0, 5.0)
    overall = round(
        (curriculum_alignment + grade_appropriateness + visual_pedagogy) / 3.0, 2
    )
    return CurriculumAlignmentScore(
        curriculum_alignment=curriculum_alignment,
        grade_appropriateness=grade_appropriateness,
        visual_pedagogy=visual_pedagogy,
        overall=overall,
        grounded_concepts=[
            str(x) for x in data.get("grounded_concepts", []) if str(x).strip()
        ],
        gaps=[str(x) for x in data.get("gaps", []) if str(x).strip()],
    )
