# Single-Scene Self-Healing Render CLI

The Single-Scene Self-Healing Render CLI generates a standalone no-LaTeX Manim Community script for a STEM prompt, enforces AST safety and zero-LaTeX constraints, runs programmatic bounding-box and overlap checks, and repairs failures up to the configured attempt limit before producing a verified MP4.

## Sub-features

- `render-cli` generates and renders a single Manim `GeneratedScene` MP4 to a caller-specified `--output-dir`.
- `render-ast-guard` rejects LaTeX constructs (`MathTex`, `Tex`, `Title`, `DecimalNumber`, `add_coordinates`, `include_numbers=True`) and unsafe imports (`os`, `subprocess`, `eval`) before executing Manim.
- `render-layout-guard` instruments `GeneratedScene` at runtime to detect text overlap, out-of-bounds mobjects outside `[-6.6, 6.6] x [-3.7, 3.7]`, and container leakage.
- `render-probe` confirms the output MP4 is non-empty H.264 `854x480` with positive duration.

## How to get to it (user POV)

- Run `.venv/bin/python renderer.py "<topic>" [--provider gemini|groq] [--model <model>] [--max-attempts 3] [--output-dir <dir>]` in a terminal.
- Call `validate_manim_code(...)` from `validator.py` or `build_instrumented_runner(...)` from `layout_guard.py`.

## Driving it with control-kindus

Preconditions:

- An active verification run exists (`launch` + `doctor` passed with `manim_version` and `ffprobe` present).
- For live LLM render (`render-cli`), `gemini_api_key_present` or `groq_api_key_present` is `true` in `doctor`.

- **Prove AST zero-LaTeX and import rejection.** Run `validator.validate_manim_code` against a banned `MathTex`/`os` snippet and a clean `Text` scene. Run `.venv/bin/python -c "from validator import validate_manim_code; bad=validate_manim_code('import os\nfrom manim import *\nclass GeneratedScene(Scene):\n def construct(self): self.add(MathTex(\"x\"))'); good=validate_manim_code('from manim import *\nclass GeneratedScene(Scene):\n def construct(self):\n  t=Text(\"F = ma\")\n  self.play(Write(t))\n  self.wait(1)'); print('bad_valid=', bad.valid, 'errors=', bad.errors); print('good_valid=', good.valid)"`. `bad_valid= False` lists both disallowed import `os` and banned `MathTex`, while `good_valid= True`.
- **Render a standalone scene via CLI.** Execute `renderer.py` targeting an isolated temp directory inside the active run's `work_dir` (never the repo's `output/`). Run `mkdir -p /tmp/kindus-verify-evidence/single-scene && .venv/bin/python renderer.py "Visualize Newton's Second Law F = ma with two boxes" --provider gemini --max-attempts 3 --output-dir /tmp/kindus-verify-evidence/single-scene`. Stdout prints `Success in <N> attempt(s)` and `MP4_PATH=/tmp/kindus-verify-evidence/single-scene/<slug>.mp4`.
- **Verify rendered MP4 metadata.** Inspect the produced MP4 with `probe-media`. Run `".agents/skills/verify/scripts/control-kindus" probe-media /tmp/kindus-verify-evidence/single-scene/<slug>.mp4 --save-evidence single-scene-probe`. `ffprobe` reports `codec_name: "h264"`, `width: 854`, `height: 480`, and `duration > 0`.

## Gotchas

- `renderer.py` writes directly to `--output-dir` (defaulting to `output/`). Always pass a scratch or evidence directory so verification does not pollute the repository's `output/` folder.
- When `ENABLE_VISUAL_QA` is `true` in `.env` and Gemini is active, `renderer.py` builds a 2x2 keyframe contact sheet via `ffmpeg` and calls Gemini Vision to check layout quality, adding latency and API usage.
- On the final attempt (`attempt == max_attempts`), `renderer.py` falls back to the best previously rendered clip (`_record_candidate`) if a later repair still triggers layout/QA warnings.
