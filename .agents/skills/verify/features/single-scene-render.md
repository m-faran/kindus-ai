# Single-Scene Self-Healing Render CLI

The Single-Scene Self-Healing Render CLI generates a standalone no-LaTeX Manim Community script grounded in `manim_layout` deterministic builders, enforces AST safety and zero-LaTeX constraints, runs programmatic PRISM bounding-box, curve, and z-order checks, and repairs failures using line-numbered tracebacks and live Manim API signatures up to `--max-attempts`.

## Sub-features

- `render-cli` generates and renders (or accepts precompiled `initial_code` programmatically) a single Manim `GeneratedScene` MP4 (`854x480 @ 15fps`) with `PYTHONPATH` propagated so temp scenes resolve `manim_layout`.
- `render-axes-compiler` deterministically compiles typed `AxesPlotSpec` JSON (`schemas.py`) via `scene_compiler.compile_axes_plot_scene` using `manim_layout.make_labeled_axes`, `prune_overlapping_ticks`, and `place_curve_label` (used by `lesson_runner.py` for `axes_plot` scenes before falling back to raw LLM code).
- `render-ast-guard` allowlists `manim_layout` alongside `manim`/`numpy`/`math`/`typing`/`random` while blocking LaTeX classes (`MathTex`, `Tex`, `Table`, `BarChart`, `DecimalNumber`), non-`False` `include_numbers` (including dict/kwarg unpacks), non-`Text` axis labels, aliased/attribute/reflection bypasses (`getattr`, `__builtins__`, numpy file I/O), and top-level executable calls.
- `render-layout-guard` instruments `GeneratedScene` at runtime to enforce theme defaults (`#0F172A`, `DejaVu Sans`, optional `scene_badge`) and detect 5 deduplicated PRISM categories (deduped per `(category, text_snippet, target_type)`) across `_TEXT_TYPES` and scene geometry: `overlap` (Text-Text and UR badge), `out_of_bounds` (`[-6.6, 6.6] x [-3.7, 3.7]`), `leakage`, `occlusion` (`fill_opacity >= 0.45`), and `shape_overlap` (16-step curve sampling on `CurvedArrow`/`ParametricFunction`, segment checks on `_LINE_TYPES`, and rim checks on `_SHAPE_RIM_TYPES`).
- `render-probe` confirms the output MP4 is non-empty H.264 `854x480` with positive duration.

## How to get to it (user POV)

- Run `.venv/bin/python renderer.py "<topic>" [--provider gemini|groq] [--model <model>] [--max-attempts 3] [--output-dir <dir>]` in a terminal.
- Call `validate_manim_code(...)` from `validator.py`, `build_instrumented_runner(...)` from `layout_guard.py`, `get_skeleton(...)` from `templates/layout_skeletons.py`, or builders from `manim_layout.py`.

## Driving it with control-kindus

Preconditions:

- An active verification run exists (`launch` + `doctor` passed with `manim_version` and `ffprobe` present).
- For live LLM render (`render-cli`), `gemini_api_key_present` or `groq_api_key_present` is `true` in `doctor`.

- **Prove AST zero-LaTeX, bypass rejection, and `manim_layout` allowlist.** Run `validator.validate_manim_code` against an adversarial snippet and a `manim_layout` scene. Run `.venv/bin/python -c "from validator import validate_manim_code; bad=validate_manim_code('from manim import MathTex as MT\nclass GeneratedScene(Scene):\n def construct(self): getattr(__builtins__, \"open\")(\"/etc/passwd\")'); good=validate_manim_code('from manim import *\nfrom manim_layout import make_title\nclass GeneratedScene(Scene):\n def construct(self):\n  t=make_title(\"F = ma\")\n  self.play(Write(t))\n  self.wait(1)'); print('bad_valid=', bad.valid, 'errors=', bad.errors); print('good_valid=', good.valid)"`. `bad_valid= False` rejects both `MathTex` and `getattr`/`__builtins__`, while `good_valid= True`.
- **Render layout skeletons and compiled `AxesPlotSpec` fixtures.** Prove deterministic `manim_layout` skeletons, `make_labeled_axes`, `compile_axes_plot_scene`, and `initial_code` render cleanly with `0` violations. Run `.venv/bin/python -m pytest tests/unit/test_renderer.py tests/unit/test_scene_compiler.py tests/unit/test_manim_layout.py tests/integration/test_layout_skeletons_manim.py tests/integration/test_layout_guard_manim.py -v`. All tests pass with `violations == []` on the 6 `VisualArchetype` skeletons and 3 `AxesPlotSpec` fixtures.
- **Render a standalone scene via CLI and probe MP4.** Execute `renderer.py` targeting an isolated temp directory (never repo `output/`), then inspect with `probe-media`. Run `mkdir -p /tmp/kindus-verify-evidence/single-scene && .venv/bin/python renderer.py "Visualize Newton's Second Law F = ma with two boxes" --provider gemini --max-attempts 3 --output-dir /tmp/kindus-verify-evidence/single-scene` and `".agents/skills/verify/scripts/control-kindus" probe-media /tmp/kindus-verify-evidence/single-scene/visualize_newton_s_second_law_f_ma_with.mp4 --save-evidence single-scene-probe`. `ffprobe` reports `codec_name: "h264"`, `width: 854`, `height: 480`, and `duration > 0`.

## Gotchas

- `renderer.py` writes directly to `--output-dir` (defaulting to `output/`). Always pass a scratch or evidence directory so verification does not pollute the repository's `output/` folder.
- `ENABLE_VISUAL_QA` defaults to `"true"` in `renderer.py`; `visual_qa.py` defaults to `gemini-3.5-flash-lite` (`VISION_QA_MODEL`) using `GEMINI_API_KEY` or `OPENAI_API_KEY` (returning `passed=True` when keys are absent, and failing closed with `passed=False` on API/parse errors). Standalone renders pass no `scene_durations`, so `_pick_steady_timestamps` scans four late-biased quartile bands `(0.15-0.30, 0.40-0.55, 0.65-0.80, 0.85-0.96)`.
- `repair_scene_code` routes `[repair_model, model]` (`gemini-3.5-flash-lite` default for Gemini) and `REPAIR_SYSTEM_PROMPT` directs `Layout leakage` fixes to wrap text inside `make_card` or `make_equation_box`.
- `render_with_self_healing(..., initial_code=...)` is programmatic only (`lesson_runner.py`), not exposed as a `renderer.py` CLI flag.
- Candidate ranking uses `_compute_rank` `(layout_pen, vqa_pen, len(issues), sum(prism_counts))` using deduplicated `prism_counts` so clean-layout candidates are never overridden by a later layout-failed attempt; if an earlier fallback or remaining warning is returned, `used_fallback` is `True`.
