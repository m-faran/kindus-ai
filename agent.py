"""LLM agent for generating and repairing no-LaTeX Manim Community scenes."""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from typing import Any

from openai import (
    APITimeoutError,
    APIStatusError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from repair_context import build_repair_context
from schemas import AxesPlotSpec, LessonPlan, SceneSpec, SharedContinuity, StyleGuide

logger = logging.getLogger(__name__)

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "openai/gpt-oss-120b",
        "default_planner_model": "openai/gpt-oss-120b",
        "key_env": "GROQ_API_KEY",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-3.5-flash-lite",
        "default_planner_model": "gemini-4-hydrogen",
        "default_planner_fallback_model": "gemini-helium",
        "default_planner_tertiary_model": "gemini-3.8-flash",
        "default_repair_model": "gemini-3.5-flash-lite",
        "key_env": "GEMINI_API_KEY",
    },
}

SYSTEM_PROMPT = """You are an expert Manim Community (v0.18+) Python developer who creates clear, silent math and science animations.

Output ONLY raw, valid Python code defining a Manim Scene subclass named `GeneratedScene`.
Do NOT wrap your output in markdown code fences (no ```python or ```), and do NOT include any prose, explanations, or commentary outside the Python code.

STRICT RULES (NON-NEGOTIABLE):
1. ZERO LATEX: NEVER use `MathTex`, `Tex`, `SingleStringMathTex`, `Title`, `BulletedList`, `TexTemplate`, `DecimalNumber`, `Integer`, `Variable`, `Matrix`, `.add_coordinates()`, `.add_numbers()`, `include_numbers=True`, or `axes.get_graph_label(...)` (all of these invoke LaTeX).
2. TEXT & UNICODE: Use `Text(...)` for ALL titles, equations, coordinate labels, captions, and axis labels. Format math, chemistry, and nuclear notation cleanly with Unicode symbols (`⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻`, `₀₁₂₃₄₅₆₇₈₉`, `√`, `π`, `θ`, `ω`, `Δ`, `α`, `β`, `γ`, `→`, `−`, `×`, `÷`, `≈`, `≤`, `≥`) — e.g., `Ca²⁺`, `Mg²⁺`, `Na⁺`, `R₂Ca`, `X* → X + γ`. NEVER write flat ASCII charges or nucleides like `Ca2+` or `A Z X*`.
3. AXES & LABELS: When using `Axes(...)`, NEVER pass `include_numbers=True` and NEVER call `.add_coordinates()`. Explicitly set `axis_config={"include_numbers": False}`. Always pass explicit `Text(...)` objects to `axes.get_axis_labels(x_label=Text("x", font_size=22), y_label=Text("y", font_size=22))`.
4. MODERN MANIM COMMUNITY API ONLY:
   - Start with `from manim import *` and optionally import deterministic layout builders from `manim_layout` (`make_title`, `CaptionManager`, `make_card`, `make_equation_box`, `layout_two_panels`, `layout_flow_row`, `layout_flow_column`, `layout_energy_stack`, `place_label_with_clearance`, `fit_to_stage`). NEVER import `os`, `sys`, `subprocess`, etc.
   - Subclass `Scene` (NEVER `GraphScene`).
   - Use `Create(...)` (NEVER `ShowCreation(...)`).
   - Use `axes.plot(...)` (NEVER `get_graph(...)`).
   - Use `axes.c2p(x, y)` to place dots, arrows, and dashed projection lines on axes.
   - NEVER add vectors to a Mobject directly (e.g., `dot + RIGHT` raises `NotImplementedError`); always use `dot.get_center() + RIGHT` or `.next_to(dot, RIGHT)`.
   - Use `Rotate(mobject, angle=..., about_point=...)` instead of `mobject.animate.rotate(...)` for swinging/pivoting motion.
   - Prefer `always_redraw(lambda: ...)` or `TracedPath(dot.get_center)` over `add_updater`; remember `self.add_updater` takes `fn(dt)` while `mobject.add_updater` takes `fn(mob, dt)`.
5. FRAME BOUNDARIES, DETERMINISTIC LAYOUT BUILDERS & 3-ZONE CONTRACT:
   - Prefer `manim_layout` builders (`make_title`, `CaptionManager`, `make_card`, `make_equation_box`, `layout_two_panels`, `layout_flow_row`, `layout_flow_column`, `layout_energy_stack`, `place_label_with_clearance`, `fit_to_stage`) instead of guessing raw `[x, y, 0]` coordinates.
   - Keep ALL mobjects strictly inside safe frame bounds: `x` in `[-6.2, 6.2]`, `y` in `[-3.4, 3.4]` (a 0.4-unit safety cushion inside the outer screen limits).
   - Use 3 strictly non-overlapping vertical zones:
     * Top Title Zone (`y` in `[2.9, 3.4]`): short title via `make_title(..., font_size=28)` or `font_size <= 30` (max width 10.2 so it stays clear of the UR scene badge).
     * Center Visual Zone (`y` in `[-2.2, 2.5]`): compact, centered diagrams/axes (`Axes(x_length=5.6, y_length=3.4)` or `fit_to_stage(...)`).
     * Bottom Caption Zone (`y` in `[-3.4, -2.8]`): concise single-line captions (<= 65 chars) managed via `CaptionManager(self)` or sequential `FadeOut` then `FadeIn`.
   - SCALE TO FIT WIDTH: On every wide equation, formula, or caption `mob`, explicitly call `mob.scale_to_fit_width(min(mob.width, 11.8))` so nothing ever exceeds `x in [-6.2, 6.2]`.
   - STRICT ANTI-OVERLAP CAPTION & Z-ORDER DISCIPLINE: ALWAYS fade out the old caption BEFORE fading in the new one sequentially (`CaptionManager.show(...)`, or `self.play(FadeOut(current_caption), run_time=0.35)` then `self.play(FadeIn(new_cap), run_time=0.35)` — NEVER pass `FadeOut(old)` and `FadeIn(new)` to the same `self.play(...)` call). Always draw `Text` labels AFTER filled shapes or call `.set_z_index(10)` on text so filled shapes never occlude text, and keep arrows, lines, and curves clear of labels.
   - NO EMPTY OPENING CARDS OR BLANK ENDING FRAMES: In Scene 1 (and standalone scenes), draw the primary geometric/physical diagram immediately alongside the title (never a text-only title slide). Keep the culminating diagram and final caption visible during the final `self.wait(2)` — NEVER call `FadeOut(*self.mobjects)` right before the end of `construct()`.
   - Include `self.wait(2)` pauses after captions and key visual steps so viewers can read.
"""

REPAIR_SYSTEM_PROMPT = """You are repairing a broken Manim Community (v0.18+) Python script.

Fix ONLY the exact error shown in the validation or Manim traceback while strictly preserving:
1. ZERO LATEX: NEVER use `MathTex`, `Tex`, `Title`, `DecimalNumber`, `Integer`, `Variable`, `.add_coordinates()`, `include_numbers=True`, or `axes.get_graph_label(...)`. Pass explicit `Text(...)` objects to `axes.get_axis_labels(...)`. Format math/chemistry/nuclear symbols with Unicode (`⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻`, `₀₁₂₃₄₅₆₇₈₉`, `α`, `β`, `γ`, `→`), never flat ASCII like `Ca2+` or `A Z X*`.
2. SAFE IMPORTS ONLY: Only import from `manim`, `manim_layout`, `numpy`, `math`, `typing`, or `random`.
3. MODERN MANIM API: `class GeneratedScene(Scene):`, `Create`, `axes.plot(...)`, `axes.c2p(x, y)`, `dot.get_center() + RIGHT`. Prefer `always_redraw(lambda: ...)` or `TracedPath(dot.get_center)` over `add_updater`; remember `self.add_updater` takes `fn(dt)` while `mobject.add_updater` takes `fn(mob, dt)`.
4. 3-ZONE SAFE FRAME & NO TEXT OVERLAP: Reserve Top Title `y ∈ [2.9, 3.4]` (`font_size <= 30`), Diagram `y ∈ [-2.2, 2.5]`, Bottom Caption `y ∈ [-3.4, -2.8]` (`font_size=22`, `to_edge(DOWN, buff=0.3)`), keep all `x ∈ [-6.2, 6.2]` using `.scale_to_fit_width(min(mob.width, 11.8))` on wide text, keep arrows/shapes out of Title/Caption/top-right badge zones, draw `Text` after filled shapes or `.set_z_index(10)` so shapes never cover text, ALWAYS `FadeOut` old captions sequentially (`run_time=0.35`) BEFORE `FadeIn` of the new caption, keep diagrams visible on opening/final frames (NEVER `FadeOut(*self.mobjects)` before final `self.wait`), and keep `self.wait(2)` pauses.
5. PRESERVE ALL VISUALS: Fix layout/API errors by adjusting positions, font sizes, scale, or `FadeOut` timing. NEVER delete requested diagrams, axes, grids, vectors, equations, or mathematical steps to bypass a layout check.
6. CONTAINER OVERFLOW (`Layout leakage`): If a `RoundedRectangle` or box has `Layout leakage`, wrap the label and box with `make_card(...)` or `make_equation_box(...)` from `manim_layout` instead of manually sizing a `RoundedRectangle`.

Output ONLY the complete, fixed raw Python script (no markdown fences, no commentary).
"""

AXES_PLOT_SPEC_SYSTEM_PROMPT = """You are an expert STEM visualization designer outputting a compact typed JSON specification for a deterministic Manim `axes_plot` compiler.

Output ONLY valid JSON matching the exact schema below (no markdown fences, no Python code, no commentary).

Rules:
- `curves[].expr` must be a valid Python arithmetic expression in variable `x` using only `+`, `-`, `*`, `/`, `**`, `pi`, `e`, and math functions `sin`, `cos`, `tan`, `exp`, `log`, `log10`, `sqrt`, `abs` (e.g., `"0.5*x**2"`, `"-x + 3"`, `"2*sin(x)"`). Never write LaTeX or implicit `=` equations inside `expr`.
- Keep `x_range` `[x_min, x_max, step]` and `y_range` `[y_min, y_max, step]` tight around the key curves and points so every listed point lies inside the range.
- List clean key integers in `x_ticks` and `y_ticks` (<= 6 ticks per axis).
- Include up to 2 curve formulas, up to 3 annotated `points`, optional `shaded_between`, optional concise Unicode `equation_box`, and 1 to 2 student-friendly `captions` (each <= 65 chars).
- Use allowed Manim colors: `"BLUE"`, `"YELLOW"`, `"ORANGE"`, `"GREEN"`, `"RED"`, `"TEAL"`, `"PURPLE"`, `"GOLD"`, `"WHITE"`, `"GRAY_B"`.

Schema:
{
  "title": "string",
  "x_range": [-2, 4, 1],
  "y_range": [-1, 6, 1],
  "x_label": "x",
  "y_label": "y",
  "x_ticks": [0, 1, 2, 3],
  "y_ticks": [1, 2, 3, 4],
  "curves": [{"expr": "0.5*x**2", "label": "y = 0.5x²", "color": "YELLOW", "x_min": null, "x_max": null}],
  "points": [{"x": 2, "y": 2, "label": "(2, 2)", "color": "ORANGE"}],
  "shaded_between": {"curve_index": 0, "other_curve_index": null, "x_min": 0, "x_max": 2, "color": "BLUE", "opacity": 0.25, "label": "Area"},
  "equation_box": "y = 0.5x²",
  "captions": ["short takeaway <= 65 chars"]
}
"""

STORYBOARD_SYSTEM_PROMPT = """You are an expert STEM curriculum designer and Manim storyboard planner.

Split the requested math or science topic into sequential, visually intuitive silent animation scenes suitable for Manim Community (Cairo/Pango only, ZERO LaTeX). Default to 3 scenes and add a 4th scene only when distinct physical stages genuinely require one.

Design progression:
- Scene 1: Immediate visual setup and core intuition — draw the primary geometric/physical diagram right alongside the title (NEVER a text-only title card).
- Scene 2: Core animated mechanism (show movement, transformation, oscillation, or geometric relationship).
- Scene 3: Key quantitative relationship, graph, or formula in Unicode (e.g., F = ma, a² + b² = c², T = 2π√(L/g)).
- Optional Scene 4: Comparison, real-world summary, or takeaway (include only when the physical process requires a 4th distinct stage) — keep the culminating diagram and final takeaway visible on the ending frame.

STRICT OUTPUT RULES:
- Output ONLY valid JSON matching the exact schema below (no markdown fences, no commentary).
- Default to 3 scenes; cap each scene at 4 labeled visual elements in the center stage so diagrams stay clean and uncluttered.
- Include a cohesive `style_guide` with `"background_color": "#0F172A"`, `"font_family": "DejaVu Sans"`, `"title_font_size": 28` (`<= 30`), `"caption_font_size": 22`, up to 3 accent Manim colors (`BLUE`, `YELLOW`, `ORANGE`, `GREEN`, `RED`, plus `GRAY_B` muted color), `entity_colors` mapping key concepts/objects to fixed colors across all scenes (e.g., `{"unit_circle": "BLUE", "sine_segment": "RED", "cosine_segment": "GREEN", "angle_arc": "YELLOW"}`), and concise `notation_conventions`.
- Include `"shared_continuity"` locking ONE consistent worked example (`canonical_equations`, `key_values`, `axes_range`, `entity_roles`) reused unchanged across every scene so equations, numerical examples, and curve shapes never drift or contradict between scenes. Prefer clean small integer worked examples in `shared_continuity` (such as intersections `(2, 1)` or `(4, -1)` instead of irrational bounds like `±√3`) unless the textbook question specifies exact constants.
- Each scene's `visual_instructions` must specify concrete shapes, axes, vectors, colors from `style_guide.entity_colors`, and step-by-step animations following the 3-zone canvas (Title `y ∈ [2.9, 3.4]`, Diagram `y ∈ [-2.2, 2.5]`, Caption `y ∈ [-3.4, -2.8]`) inside `x ∈ [-6.2, 6.2]`, with zero LaTeX and no blank ending frames.
- Each scene's `caption_summary` must be a short student-friendly summary (<= 65 chars ideal for bottom-screen `Text()`).
- Each scene's `narration_script` must be 1 to 2 crisp spoken teacher sentences (~15-28 words) written for natural speech (e.g., "sine of two theta equals two sine theta cosine theta"), synchronized with the visual steps.
- Each scene's `transition_note` must explain how this scene visually connects to the previous/next scene using the same colors and notation.
- Each scene MUST set `visual_archetype` to one of: `"axes_plot"`, `"two_panel_comparison"`, `"process_flow"`, `"energy_stack"`, `"particle_motion"`, or `"geometric_diagram"`.
- `recommended_primitives` should list Manim objects to use (e.g., ["Axes", "Dot", "Arrow", "DashedLine", "Text"]).

Schema:
{
  "topic": "string",
  "target_grade": "string",
  "style_guide": {
    "primary_color": "BLUE",
    "secondary_color": "YELLOW",
    "accent_color": "ORANGE",
    "muted_color": "GRAY_B",
    "background_color": "#0F172A",
    "font_family": "DejaVu Sans",
    "title_font_size": 28,
    "caption_font_size": 22,
    "entity_colors": {"entity_name": "COLOR_NAME"},
    "notation_conventions": ["string"]
  },
  "shared_continuity": {
    "canonical_equations": ["string"],
    "key_values": {"key": "value"},
    "axes_range": "string",
    "entity_roles": {"entity": "role"}
  },
  "scenes": [
    {
      "scene_number": 1,
      "scene_title": "string",
      "visual_archetype": "axes_plot | two_panel_comparison | process_flow | energy_stack | particle_motion | geometric_diagram",
      "visual_instructions": "string",
      "caption_summary": "string",
      "narration_script": "string",
      "transition_note": "string",
      "recommended_primitives": ["string"]
    }
  ]
}
"""


class LLMConfig(BaseModel):
    provider: str
    base_url: str
    api_key: str
    model: str
    planner_model: str | None = None
    planner_fallback_model: str | None = None
    planner_tertiary_model: str | None = None
    repair_model: str | None = None


DEFAULT_PLANNER_PRIMARY_TIMEOUT = 600.0
DEFAULT_PLANNER_FALLBACK_TIMEOUT = 600.0
DEFAULT_CODER_TIMEOUT = 45.0
DEFAULT_MODEL_COOLDOWN_SECONDS = 600.0

_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}
_MODEL_FAILURE_STREAK: dict[str, int] = {}


def reset_model_cooldowns() -> None:
    """Clear in-process per-model circuit breaker cooldown and failure streak state."""
    _MODEL_COOLDOWN_UNTIL.clear()
    _MODEL_FAILURE_STREAK.clear()


def _parse_timeout_env(var_name: str, default: float) -> float:
    raw = os.getenv(var_name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def resolve_llm_config(
    provider: str | None = None,
    model: str | None = None,
) -> LLMConfig:
    """Resolve OpenAI-compatible base URL, API key, and tiered coder/planner models."""
    explicit_base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    explicit_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    explicit_coder_model = (
        os.getenv("CODER_MODEL", "").strip() or os.getenv("LLM_MODEL", "").strip()
    )
    explicit_planner_model = os.getenv("PLANNER_MODEL", "").strip()
    explicit_planner_fallback = os.getenv("PLANNER_FALLBACK_MODEL", "").strip()
    explicit_planner_tertiary = os.getenv("PLANNER_TERTIARY_MODEL", "").strip()
    explicit_repair_model = os.getenv("REPAIR_MODEL", "").strip()

    if provider is None and explicit_base_url:
        if not explicit_api_key:
            raise SystemExit(
                "OPENAI_BASE_URL is set, but OPENAI_API_KEY is missing. "
                "Copy .env.example to .env and configure your API key."
            )
        resolved_model = model or explicit_coder_model or PROVIDER_PRESETS["groq"]["default_model"]
        return LLMConfig(
            provider="custom",
            base_url=explicit_base_url,
            api_key=explicit_api_key,
            model=resolved_model,
            planner_model=explicit_planner_model or resolved_model,
            planner_fallback_model=explicit_planner_fallback or None,
            planner_tertiary_model=explicit_planner_tertiary or None,
            repair_model=explicit_repair_model or resolved_model,
        )

    chosen_provider = (provider or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
    if chosen_provider not in PROVIDER_PRESETS:
        raise SystemExit(
            f"Unsupported provider '{chosen_provider}'. Choose 'groq' or 'gemini'."
        )

    preset = PROVIDER_PRESETS[chosen_provider]
    api_key = os.getenv(preset["key_env"], "").strip() or explicit_api_key
    if not api_key or api_key.startswith("your_"):
        raise SystemExit(
            f"No API key found for provider '{chosen_provider}'. "
            f"Copy .env.example to .env and set {preset['key_env']} (or OPENAI_API_KEY)."
        )

    resolved_model = model or explicit_coder_model or preset["default_model"]
    resolved_planner = (
        explicit_planner_model
        or model
        or preset.get("default_planner_model")
        or resolved_model
    )
    resolved_planner_fallback = (
        explicit_planner_fallback
        or (None if model else preset.get("default_planner_fallback_model"))
    )
    resolved_planner_tertiary = (
        explicit_planner_tertiary
        or (None if model else preset.get("default_planner_tertiary_model"))
    )
    resolved_repair = (
        explicit_repair_model
        or (None if model else preset.get("default_repair_model"))
        or resolved_model
    )
    return LLMConfig(
        provider=chosen_provider,
        base_url=preset["base_url"],
        api_key=api_key,
        model=resolved_model,
        planner_model=resolved_planner,
        planner_fallback_model=resolved_planner_fallback,
        planner_tertiary_model=resolved_planner_tertiary,
        repair_model=resolved_repair,
    )


def strip_code_fences(raw_text: str) -> str:
    """Remove accidental reasoning tags and markdown code fences from generated code."""
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence_match = re.match(
        r"^```(?:python|py)?\s*\n(.*?)\n?```\s*$",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        return fence_match.group(1).strip() + "\n"

    text = re.sub(r"^```(?:python|py)?\s*\n?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip() + "\n"


def strip_json_fences(raw_text: str) -> str:
    """Remove accidental reasoning tags and markdown JSON fences."""
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence_match = re.match(
        r"^```(?:json)?\s*\n(.*?)\n?```\s*$",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        return fence_match.group(1).strip()

    text = re.sub(r"^```(?:json)?\s*\n?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def parse_first_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse the first complete JSON object, ignoring stray trailing characters."""
    cleaned = strip_json_fences(raw_text)
    start = cleaned.find("{")
    if start == -1:
        raise ValueError("No JSON object found in model response.")
    obj, _ = json.JSONDecoder().raw_decode(cleaned, start)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object from model, got {type(obj).__name__}.")
    return obj


def build_scene_prompt(
    lesson_topic: str,
    scene: SceneSpec,
    total_scenes: int,
    previous_summary: str | None = None,
    style_guide: StyleGuide | None = None,
    target_duration_seconds: float | None = None,
    shared_continuity: SharedContinuity | None = None,
    previous_summaries: list[str] | None = None,
) -> str:
    """Build a focused Stage B codegen prompt from a Stage A SceneSpec, StyleGuide, and continuity state."""
    primitives = ", ".join(scene.recommended_primitives) if scene.recommended_primitives else "Text, Dot, Arrow"
    parts = [
        f"Lesson Topic: {lesson_topic}",
        f"Scene {scene.scene_number} of {total_scenes}: {scene.scene_title}",
        f"Layout Archetype: {scene.visual_archetype} (prefer `manim_layout` builders matching the skeleton)",
        f"Visual Instructions: {scene.visual_instructions}",
        f"Key Caption / Takeaway to display cleanly at the bottom: {scene.caption_summary}",
        f"Recommended Manim primitives: {primitives}",
    ]
    if scene.narration_script:
        parts.append(f"Voiceover Narration Script (visuals must illustrate this): {scene.narration_script}")
    if scene.transition_note:
        parts.append(f"Continuity Note: {scene.transition_note}")
    if style_guide is not None:
        conventions = "; ".join(style_guide.notation_conventions) if style_guide.notation_conventions else "Unicode math symbols"
        entity_map = ", ".join(f"{k}={v}" for k, v in style_guide.entity_colors.items())
        parts.append(
            "Shared Visual Style Contract (match across all scenes): "
            f"primary={style_guide.primary_color}, secondary={style_guide.secondary_color}, "
            f"accent={style_guide.accent_color}, muted={style_guide.muted_color}, "
            f"font={style_guide.font_family!r}, title_font_size={style_guide.title_font_size}, "
            f"caption_font_size={style_guide.caption_font_size}, "
            + (f"entity_colors=[{entity_map}], " if entity_map else "")
            + f"notation=[{conventions}]."
        )
    if shared_continuity is not None:
        sc_bits: list[str] = []
        if shared_continuity.canonical_equations:
            sc_bits.append("equations=[" + "; ".join(shared_continuity.canonical_equations) + "]")
        if shared_continuity.key_values:
            sc_bits.append(
                "key_values=[" + ", ".join(f"{k}={v}" for k, v in shared_continuity.key_values.items()) + "]"
            )
        if shared_continuity.axes_range:
            sc_bits.append(f"axes_range={shared_continuity.axes_range}")
        if shared_continuity.entity_roles:
            sc_bits.append(
                "entity_roles=[" + ", ".join(f"{k}:{v}" for k, v in shared_continuity.entity_roles.items()) + "]"
            )
        if sc_bits:
            parts.append(
                "Shared Continuity Contract (keep these exact equations, values, and roles across scenes): "
                + "; ".join(sc_bits)
            )
    if previous_summaries:
        ledger_lines = "\n".join(f"- {item}" for item in previous_summaries)
        parts.append(f"Prior Scenes Ledger:\n{ledger_lines}")
    elif previous_summary:
        parts.append(f"Context from previous scene: {previous_summary}")
    if target_duration_seconds is not None:
        parts.append(
            f"Target animation duration: pace your animations and self.wait() pauses to total "
            f"approximately {target_duration_seconds:.1f} seconds so the visuals align smoothly with the voiceover, "
            "and keep the culminating visual diagram and final takeaway caption visible during the final self.wait() "
            "(NEVER call FadeOut(*self.mobjects) at the end of the scene)."
        )
    else:
        parts.append(
            "Keep this scene self-contained, 6-10 seconds long, visually uncluttered, "
            "and keep the culminating visual diagram and final takeaway caption visible during the final self.wait() "
            "(NEVER call FadeOut(*self.mobjects) at the end of the scene)."
        )
    return "\n".join(parts)


def format_curriculum_context(chunks: list[Any]) -> str:
    """Format retrieved OpenStax curriculum chunks for Stage A storyboard grounding."""
    if not chunks:
        return ""
    lines = ["Reference Textbook Curriculum Context (use for grade-appropriate accuracy):"]
    for idx, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[{idx}] {chunk.source_title} — {chunk.section_heading} "
            f"(subject={chunk.subject}, grade={chunk.grade}):\n{chunk.content.strip()}"
        )
    return "\n\n".join(lines)


class ManimAgent:
    """LLM wrapper for storyboarding, generating, and self-healing Manim scripts."""

    def __init__(self, config: LLMConfig, client: Any | None = None) -> None:
        self.config = config
        self.client = client or OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=DEFAULT_CODER_TIMEOUT,
            max_retries=0,
        )

    def _complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_retries: int = 4,
        response_format: dict[str, Any] | None = None,
        strip_code: bool = True,
        model_override: str | None = None,
        timeout_override: float | None = None,
    ) -> str:
        last_exc: Exception | None = None
        active_response_format = response_format
        target_model = model_override or self.config.model

        for attempt in range(max_retries):
            try:
                kwargs: dict[str, Any] = {
                    "model": target_model,
                    "temperature": temperature,
                    "messages": messages,
                }
                if active_response_format is not None:
                    kwargs["response_format"] = active_response_format
                if timeout_override is not None:
                    kwargs["timeout"] = timeout_override

                response = self.client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content or ""
                return strip_code_fences(content) if strip_code else strip_json_fences(content)
            except BadRequestError:
                if active_response_format is not None:
                    active_response_format = None
                    continue
                raise
            except (RateLimitError, APITimeoutError) as exc:
                last_exc = exc
            except APIStatusError as exc:
                if exc.status_code < 500:
                    raise
                last_exc = exc

            if attempt < max_retries - 1:
                delay = min(30.0, (2 ** attempt) + random.uniform(0.2, 0.8))
                time.sleep(delay)

        assert last_exc is not None
        raise last_exc

    def _complete_with_fallback(
        self,
        candidates: list[str | None],
        messages: list[dict[str, str]],
        *,
        role_label: str,
        temperature: float,
        response_format: dict[str, Any] | None = None,
        strip_code: bool = True,
    ) -> str:
        """Try ordered candidate models, failing fast on transient errors before the final fallback."""
        chain: list[str] = []
        for cand in candidates:
            if cand and cand not in chain:
                chain.append(cand)
        assert chain, "Model candidate chain must not be empty."

        for idx, candidate in enumerate(chain):
            is_last = idx == len(chain) - 1
            if not is_last and _MODEL_COOLDOWN_UNTIL.get(candidate, 0.0) > time.monotonic():
                logger.warning(
                    "%s model '%s' is in cooldown; skipping immediately to '%s'.",
                    role_label,
                    candidate,
                    chain[idx + 1],
                )
                continue

            if is_last:
                tier_timeout = _parse_timeout_env("CODER_TIMEOUT", DEFAULT_CODER_TIMEOUT)
                tier_retries = 4
            elif role_label == "Planner" and idx == 0:
                tier_timeout = _parse_timeout_env(
                    "PLANNER_PRIMARY_TIMEOUT", DEFAULT_PLANNER_PRIMARY_TIMEOUT
                )
                tier_retries = 1
            elif role_label == "Planner":
                tier_timeout = _parse_timeout_env(
                    "PLANNER_FALLBACK_TIMEOUT", DEFAULT_PLANNER_FALLBACK_TIMEOUT
                )
                tier_retries = 1
            else:
                tier_timeout = _parse_timeout_env("CODER_TIMEOUT", DEFAULT_CODER_TIMEOUT)
                tier_retries = 1

            try:
                result = self._complete(
                    messages=messages,
                    temperature=temperature,
                    max_retries=tier_retries,
                    response_format=response_format,
                    strip_code=strip_code,
                    model_override=candidate,
                    timeout_override=tier_timeout,
                )
                _MODEL_FAILURE_STREAK.pop(candidate, None)
                _MODEL_COOLDOWN_UNTIL.pop(candidate, None)
                return result
            except (RateLimitError, APITimeoutError, NotFoundError, APIStatusError) as exc:
                if is_last:
                    raise
                if isinstance(exc, APIStatusError) and exc.status_code < 500 and exc.status_code not in (404, 429):
                    raise

                if isinstance(exc, RateLimitError) or (
                    isinstance(exc, APIStatusError) and exc.status_code == 429
                ):
                    _MODEL_COOLDOWN_UNTIL[candidate] = (
                        time.monotonic() + DEFAULT_MODEL_COOLDOWN_SECONDS
                    )
                    _MODEL_FAILURE_STREAK[candidate] = 0
                elif isinstance(exc, APITimeoutError) or (
                    isinstance(exc, APIStatusError) and exc.status_code >= 500
                ):
                    streak = _MODEL_FAILURE_STREAK.get(candidate, 0) + 1
                    _MODEL_FAILURE_STREAK[candidate] = streak
                    if streak >= 2:
                        _MODEL_COOLDOWN_UNTIL[candidate] = (
                            time.monotonic() + DEFAULT_MODEL_COOLDOWN_SECONDS
                        )

                logger.warning(
                    "%s model '%s' unavailable (%s); falling back to '%s'.",
                    role_label,
                    candidate,
                    type(exc).__name__,
                    chain[idx + 1],
                )

        raise RuntimeError(f"Exhausted {role_label} candidate chain: {chain}")

    def plan_lesson(
        self,
        topic: str,
        subject: str = "physics",
        grade: str | None = None,
        extra_context: str | None = None,
        max_attempts: int = 2,
    ) -> LessonPlan:
        """Stage A: Generate a validated 3-4 scene LessonPlan using tiered planner with fallback."""
        grade_display = grade if grade else "high school (Grades 9-12)"
        user_prompt = (
            f"Topic: {topic}\n"
            f"Subject: {subject}\n"
            f"Target Grade: {grade_display}\n\n"
            "Split this topic into 3 to 4 sequential visual scenes with a shared `style_guide`, `shared_continuity`, and `visual_archetype`. "
            "Output ONLY valid JSON matching the schema."
        )
        if extra_context:
            user_prompt = f"{extra_context.strip()}\n\n{user_prompt}"

        messages: list[dict[str, str]] = [
            {"role": "system", "content": STORYBOARD_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        planner_chain = [
            self.config.planner_model,
            self.config.planner_fallback_model,
            self.config.planner_tertiary_model,
            self.config.model,
        ]
        last_err: Exception | None = None
        for attempt in range(max_attempts):
            raw_json = self._complete_with_fallback(
                planner_chain,
                messages,
                role_label="Planner",
                temperature=0.2,
                response_format={"type": "json_object"},
                strip_code=False,
            )

            try:
                return LessonPlan.model_validate_json(raw_json)
            except (ValidationError, ValueError) as exc:
                last_err = exc
                if attempt < max_attempts - 1:
                    messages = [
                        {"role": "system", "content": STORYBOARD_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Fix this JSON so it satisfies the LessonPlan schema "
                                f"(must have 3-4 scenes and style_guide).\n"
                                f"Validation error:\n{exc}\n\n"
                                f"Invalid JSON:\n{raw_json}"
                            ),
                        },
                    ]

        assert last_err is not None
        raise ValueError(f"Failed to generate valid LessonPlan JSON: {last_err}") from last_err

    def generate_axes_plot_spec(self, scene_prompt: str, max_attempts: int = 2) -> AxesPlotSpec:
        """Compile a typed AxesPlotSpec JSON specification from a Stage B scene prompt."""
        messages: list[dict[str, str]] = [
            {"role": "system", "content": AXES_PLOT_SPEC_SYSTEM_PROMPT},
            {"role": "user", "content": scene_prompt},
        ]
        last_err: Exception | None = None
        for attempt in range(max_attempts):
            raw_json = self._complete(
                messages=messages,
                temperature=0.2,
                response_format={"type": "json_object"},
                strip_code=False,
                model_override=self.config.model,
            )
            try:
                return AxesPlotSpec.model_validate_json(raw_json)
            except (ValidationError, ValueError) as exc:
                last_err = exc
                if attempt < max_attempts - 1:
                    messages = [
                        {"role": "system", "content": AXES_PLOT_SPEC_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"Fix this AxesPlotSpec JSON so it satisfies the schema.\n"
                                f"Validation error:\n{exc}\n\nInvalid JSON:\n{raw_json}"
                            ),
                        },
                    ]
        assert last_err is not None
        raise ValueError(f"Failed to generate valid AxesPlotSpec JSON: {last_err}") from last_err

    def generate_scene_code(self, topic: str, extra_context: str | None = None) -> str:
        """Generate initial Manim Scene code for a math/science topic."""
        user_prompt = (
            f"Create a clear, step-by-step silent Manim animation explaining: {topic}\n\n"
            "Include:\n"
            "- A concise top title using Text()\n"
            "- Labeled axes or clean geometric visuals centered within safe bounds\n"
            "- Highlighted key features with coordinates/values (Dots, Arrows, DashedLines, Text labels)\n"
            "- 2 to 3 sequential bottom captions (each <= 65 chars, FadeOut previous before next) with self.wait(2) pauses\n\n"
            "Remember: output ONLY raw Python code for `class GeneratedScene(Scene):`."
        )
        if extra_context:
            user_prompt = f"{extra_context.strip()}\n\n{user_prompt}"

        return self._complete(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )

    def repair_scene_code(
        self,
        topic: str,
        broken_code: str,
        error_feedback: str,
    ) -> str:
        """Patch a broken Manim Scene script using tiered repair escalation with fallback."""
        smart_context = build_repair_context(broken_code, error_feedback)
        user_prompt = (
            f"Topic: {topic}\n\n"
            f"{smart_context}\n\n"
            "Fix ONLY the reported error while preserving all existing diagrams, axes, grids, vectors, "
            "and mathematical steps, and output ONLY the complete corrected raw Python script."
        )
        return self._complete_with_fallback(
            [self.config.repair_model, self.config.model],
            messages=[
                {"role": "system", "content": REPAIR_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            role_label="Repair",
            temperature=0.1,
            strip_code=True,
        )
