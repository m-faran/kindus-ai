"""Phase 1: Single-shot text-to-Manim silent visual generator."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "openai/gpt-oss-120b",
        "key_env": "GROQ_API_KEY",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-3.5-flash-lite",
        "key_env": "GEMINI_API_KEY",
    },
}

SYSTEM_PROMPT = """You are an expert Manim Community (v0.18+) Python developer who creates clear, silent math and science animations.

Output ONLY raw, valid Python code defining a Manim Scene subclass named `GeneratedScene`.
Do NOT wrap your output in markdown code fences (no ```python or ```), and do NOT include any prose, explanations, or comments outside the Python code.

STRICT RULES (NON-NEGOTIABLE):
1. ZERO LATEX: NEVER use `MathTex`, `Tex`, `Title`, `.add_coordinates()`, `include_numbers=True`, `DecimalNumber`, `Integer`, `Variable`, or `axes.get_graph_label(...)` (all of these invoke LaTeX).
2. TEXT & UNICODE: Use `Text(...)` for ALL titles, equations, coordinate labels, captions, and axis labels. Format math cleanly with Unicode symbols such as `²`, `³`, `√`, `π`, `θ`, `Δ`, `→`, `−`, `×`, `÷`, `≈`, `≤`, `≥`.
3. AXES & LABELS: When using `Axes(...)`, NEVER pass `include_numbers=True` and NEVER call `.add_coordinates()`. Explicitly set `axis_config={"include_numbers": False}`. Always pass explicit `Text` objects to `axes.get_axis_labels(x_label=Text("x", font_size=24), y_label=Text("y", font_size=24))`.
4. MODERN MANIM COMMUNITY API ONLY:
   - Start with `from manim import *`
   - Subclass `Scene` (NEVER `GraphScene`)
   - Use `Create(...)` (NEVER `ShowCreation(...)`)
   - Use `axes.plot(...)` (NEVER `get_graph(...)`)
   - Use `axes.c2p(x, y)` to place dots, labels, and dashed projection lines on axes.
   - NEVER add vectors to a Mobject directly (e.g., `dot + RIGHT` raises `NotImplementedError`); always use `dot.get_center() + RIGHT` or `.next_to(dot, RIGHT)`. Use `Rotate(mobject, angle=..., about_point=...)` rather than `mobject.animate.rotate(...)` for swinging/pivoting motion.
5. 4-PART SCENE LAYOUT & PACING:
   - Top Header: Place a short title at the top using `Text(..., font_size=34).to_edge(UP, buff=0.35)`.
   - Center Visual: Keep axes/diagrams compact (`x_length=6.5, y_length=4.0`) and centered (or shifted slightly up by `UP * 0.1`) so nothing touches the top title or bottom caption.
   - Step-by-Step Highlighting: Animate construction sequentially (`Create`), highlight key mathematical features (e.g., vertex, intercepts, special points) with a colored `Dot`, optional `DashedLine` projections, and a concise `Text(..., font_size=24).next_to(..., buff=0.2)` label.
   - Bottom Captions & Pacing: Place concise single-line captions at the bottom edge (`Text(..., font_size=24).to_edge(DOWN, buff=0.35)`), always `FadeOut` the previous caption before showing the next, and include `self.wait(2)` pauses after each key step so viewers can read.
   - Keep all visual elements comfortably inside the standard frame (`x` in `[-6, 6]`, `y` in `[-3.2, 3.2]`).
"""


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    base_url: str
    api_key: str
    model: str


def resolve_llm_config(
    provider: str | None = None,
    model: str | None = None,
) -> LLMConfig:
    """Resolve OpenAI-compatible base URL, API key, and model from CLI args and env vars."""
    explicit_base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    explicit_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    explicit_model = os.getenv("LLM_MODEL", "").strip()

    if provider is None and explicit_base_url:
        if not explicit_api_key:
            raise SystemExit(
                "OPENAI_BASE_URL is set, but OPENAI_API_KEY is missing. "
                "Copy .env.example to .env and configure your API key."
            )
        resolved_model = model or explicit_model or PROVIDER_PRESETS["groq"]["default_model"]
        return LLMConfig(
            provider="custom",
            base_url=explicit_base_url,
            api_key=explicit_api_key,
            model=resolved_model,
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

    resolved_model = model or explicit_model or preset["default_model"]
    return LLMConfig(
        provider=chosen_provider,
        base_url=preset["base_url"],
        api_key=api_key,
        model=resolved_model,
    )


def strip_code_fences(raw_text: str) -> str:
    """Remove accidental reasoning tags and markdown code fences from generated Python code."""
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


def generate_scene_code(topic: str, config: LLMConfig) -> str:
    """Prompt the configured LLM to generate a no-LaTeX Manim Scene script."""
    client = OpenAI(base_url=config.base_url, api_key=config.api_key)
    response = client.chat.completions.create(
        model=config.model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Create a clear, step-by-step silent Manim animation explaining: {topic}\n\n"
                    "Include:\n"
                    "- A concise top title using Text()\n"
                    "- Labeled axes or clean geometric visuals in the center of the frame\n"
                    "- Highlighted key features with coordinates/values (Dots, DashedLines, Text labels)\n"
                    "- 2 to 3 sequential bottom captions (fading each out before the next) with self.wait(2) pauses\n\n"
                    "Remember: output ONLY raw Python code for `class GeneratedScene(Scene):`."
                ),
            },
        ],
    )
    content = response.choices[0].message.content or ""
    code = strip_code_fences(content)
    if "class GeneratedScene" not in code:
        raise RuntimeError(
            "Generated code did not define `class GeneratedScene`. "
            "Try re-running or switching models."
        )
    return code


def render_scene(script_path: Path) -> Path:
    """Render GeneratedScene in the given script via Manim and return the MP4 path."""
    cmd = [
        sys.executable,
        "-m",
        "manim",
        "-ql",
        "--fps",
        "15",
        "-r",
        "854,480",
        str(script_path),
        "GeneratedScene",
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(f"Manim render timed out after {exc.timeout}s.") from exc

    if result.returncode != 0:
        stderr_lines = result.stderr.strip().splitlines()
        tail = "\n".join(stderr_lines[-25:]) if stderr_lines else result.stdout.strip()
        print("Manim render failed. Last 25 lines of stderr:\n" + tail, file=sys.stderr)
        raise SystemExit(result.returncode)

    script_stem = script_path.stem
    expected_mp4 = Path("media") / "videos" / script_stem / "480p15" / "GeneratedScene.mp4"
    if expected_mp4.exists():
        return expected_mp4.resolve()

    matches = sorted((Path("media") / "videos" / script_stem).glob("**/GeneratedScene.mp4"))
    if matches:
        return matches[0].resolve()

    raise SystemExit(
        f"Manim exited 0, but GeneratedScene.mp4 was not found under media/videos/{script_stem}."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 1: Generate and render a silent Manim animation for a math/science topic."
    )
    parser.add_argument(
        "topic",
        nargs="?",
        help="Math or science topic to visualize (required unless --render-only is set).",
    )
    parser.add_argument(
        "--provider",
        choices=["groq", "gemini"],
        default=None,
        help="LLM provider preset ('groq' or 'gemini'). Overrides LLM_PROVIDER env var.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name override (e.g., openai/gpt-oss-120b or gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--script-path",
        default="temp_scene.py",
        help="Path to write/read the generated Manim Python script (default: temp_scene.py).",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Skip LLM generation and render --script-path directly.",
    )
    return parser


def main() -> None:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args()

    script_path = Path(args.script_path)

    if not args.render_only:
        if not args.topic:
            parser.error("topic is required unless --render-only is specified.")
        config = resolve_llm_config(provider=args.provider, model=args.model)
        print(f"Generating Manim script via {config.provider} ({config.model})...")
        code = generate_scene_code(args.topic, config)
        script_path.write_text(code, encoding="utf-8")
        print(f"Saved generated script to {script_path.resolve()}")
    elif not script_path.exists():
        raise SystemExit(f"--render-only set, but script does not exist: {script_path}")

    print(f"Rendering GeneratedScene from {script_path}...")
    mp4_path = render_scene(script_path)
    print(f"MP4_PATH={mp4_path}")


if __name__ == "__main__":
    main()
