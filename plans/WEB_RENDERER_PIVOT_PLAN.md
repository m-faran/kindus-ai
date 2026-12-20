# Kindus web renderer pivot plan

This plan migrates Kindus scene rendering from Manim CE to a deterministic HTML, CSS Grid, KaTeX, and SVG browser renderer while keeping OpenStax RAG enabled. It leaves [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md), [HARNESS_V3_PLAN.md](HARNESS_V3_PLAN.md), and [HARNESS_V4_PLAN.md](HARNESS_V4_PLAN.md) unchanged.

## Scope and baseline

Every baseline figure below comes from commit `110de0f` and [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md). Run these commands from the repository root to verify the baseline before you start PR-01.

```bash
	git rev-parse --short HEAD
	.venv/bin/pytest --collect-only -q
	which node npm chromium ffmpeg
```

At commit `110de0f`, `.venv/bin/pytest --collect-only -q` collects `80` tests. On this host, `node` is `v22.23.1`, `chromium` is at `/home/faran/.local/bin/chromium`, `ffmpeg` is at `/usr/bin/ffmpeg`, and `playwright` is not yet installed in `.venv`. In the v3 evaluation at commit `0936c9f`, main execution reached `9` of `10` videos, Scene Pass@1 was `37.1%`, Zero-Fallback was `48.6%`, single-scene VQA pass rate was `65.7%`, and Element Layout was `2.67`. In that same run, paired `RAG-ON` minus `RAG-OFF` scored `+0.25` on Curriculum Overall, `-0.10` on TEB Overall, and `-0.25` on Element Layout.

This pivot keeps roughly `5,500` lines of renderer-agnostic code untouched across `db.py`, `embeddings.py`, `ingest.py`, `fetch_openstax.py`, `tts.py`, `main.py`, `visual_qa.py`, and `video_stitcher.py`. It uses plain HTML, CSS Grid, local KaTeX fonts, structured SVG, and only MIT-licensed utility packages (`@remotion/paths` and `@remotion/layout-utils`). Do not install Remotion-licensed packages (`remotion`, `@remotion/renderer`, `@remotion/cli`, `@remotion/google-fonts`) or copy files from `remotion-dev/skills`.

## Landing order and dependency graph

Land the six PRs in this order.

1. `PR-01`: Fix VQA sampling, ranking, RAG prompt density, and ablation reporting.
2. `PR-02`: Extract the `SceneRenderer` protocol and decouple media utilities.
3. `PR-03`: Build the deterministic browser renderer, readiness barrier, and DOM layout guard.
4. `PR-04`: Add typed web plot and panel compilers plus Stage B model escalation.
5. `PR-05`: Run the blinded Manim versus web bakeoff and add Grade 9 to 12 web benchmarks. Review-gated.
6. `PR-06`: Switch default rendering to the web backend, delete Manim modules, and update the verify skill. Review-gated.

The dependency graph defines which PRs can branch from `main` in parallel and which PRs wait for prior merges.

```text
	main
	├── PR-01 (VQA, rank, RAG prompt cap, benchmark reporting)
	│     └── waits for none, touches visual_qa.py, renderer.py, agent.py, benchmark.py
	└── PR-02 (SceneRenderer seam, media_utils.py, fps param)
	      └── PR-03 (web_renderer core, Playwright, DOM guard, FFmpeg pipe)
	            └── PR-04 (depends on PR-01 and PR-03, compilers and Stage B escalation)
	                  └── PR-05 [REVIEW GATE] (bakeoff, EduVisBench, TEB Easy, TeachQuiz)
	                        └── PR-06 [REVIEW GATE] (cutover, delete Manim, update verify skill)
```

## PR-01: Fix VQA sampling, ranking, RAG prompt density, and ablation reporting

This PR removes the renderer-independent defects that caused `13` of `17` v3 VQA rejections, `5` rank inversions, and layout clutter under OpenStax RAG.

- [ ] Depends on: none (branches from `main`).
- [ ] Files edited: `visual_qa.py`, `renderer.py`, `agent.py`, `benchmark.py`, `tests/unit/test_renderer.py`, `tests/unit/test_agent.py`, `tests/unit/test_benchmarks.py`.
- [ ] One change built:
	- Sample single-scene VQA frames on steady post-animation holds in `visual_qa.py` and `renderer.py`, and align the VQA prompt text with the actual timestamps.
	- Return `visual_qa_passed=None` on VQA HTTP `503` or timeout errors so `renderer.py` never sends a transport error to `repair_scene_code`.
	- Update `_compute_rank` in `renderer.py` so a skipped-VQA render never outranks an evaluated render, and a blank frame never outranks a diagram.
	- Keep OpenStax RAG enabled in `agent.py`, cap `format_curriculum_context` to at most `3` concise chunks (canonical equations, grade terms, and worked-example constants), and instruct Stage A to keep on-screen visual density at `3` to `4` labeled elements.
	- Update `run_rag_ablation` and `write_benchmark_markdown` in `benchmark.py` to aggregate and print `eduvis_overall`, `eduvis_clarity`, `eduvis_scaffolding`, and all five TEB axes, and fix `"computer science"` to `"comp_sci"` in `fetch_teb_theorems`.
- [ ] Visible result: Single-scene VQA inspects finished frames instead of mid-stroke `Write` animations, VQA transport errors do not trigger code rewrites, RAG-ON keeps OpenStax accuracy without extra screen clutter, and ablation reports show EduVis and Element Layout deltas.
- [ ] Unit verification: Run `.venv/bin/pytest -v tests/unit/test_renderer.py tests/unit/test_agent.py tests/unit/test_benchmarks.py` and confirm all tests pass.
- [ ] Live verification: Launch an isolated instance with `.venv/bin/python .agents/skills/verify/scripts/control_kindus.py launch --run-id pr01_check --seed fixture`, submit one `POST /lessons` request on an `axes_plot` topic (for example, factoring quadratics for Grade 9), inspect the job status and VQA contact sheet, confirm `visual_qa_passed` is `true` on Attempt 1 with zero mid-stroke label rejections, and run `cleanup`.
- [ ] Perf verification: Measure `axes_plot` Attempt 1 VQA false-rejection rate across `5` compiled scenes using the isolated runner. Trunk baseline at `0936c9f` is `10` of `24` (`41.7%`) false VQA rejections. Fail if false VQA rejections exceed `0` of `5`.

## PR-02: Extract the `SceneRenderer` protocol and decouple media utilities

This PR establishes a clean pluggable seam in `lesson_runner.py` so both Manim and the new browser renderer share Stage A, RAG, Kokoro TTS, and FFmpeg stitching.

- [ ] Depends on: none (branches from `main`).
- [ ] Files edited: `media_utils.py`, `video_stitcher.py`, `renderer.py`, `lesson_runner.py`, `schemas.py`, `agent.py`, `tests/unit/test_lesson_runner.py`, `tests/unit/test_media_stitch_tts.py`.
- [ ] One change built:
	- Move `probe_mp4` and `extract_stderr_tail` from `renderer.py` into `media_utils.py`, and remove `video_stitcher.py`'s import of `renderer.py`.
	- Add an `fps: int = 15` parameter to `mux_scene_audio` in `video_stitcher.py` so `24` fps or `30` fps web videos do not get forced down to `15` fps.
	- Define a `SceneRenderer` protocol and a `renderer_backend` selector (`"manim"` default, `"web"` opt-in) in `lesson_runner.py` returning `RenderResult` with `mp4_path`, `layout_issues`, `visual_qa_passed`, and `used_fallback`.
	- Allow hex color strings and KaTeX expressions in `StyleGuide` and `STORYBOARD_SYSTEM_PROMPT` when `renderer_backend="web"` while keeping `"manim"` behavior unchanged.
- [ ] Visible result: `lesson_runner.py` dispatches scene rendering through the `SceneRenderer` protocol, `video_stitcher.py` has zero Manim dependencies, and `mux_scene_audio` preserves caller-specified frame rates.
- [ ] Unit verification: Run `.venv/bin/pytest -v tests/unit/test_lesson_runner.py tests/unit/test_media_stitch_tts.py` and confirm zero imports from `renderer.py` inside `video_stitcher.py`.
- [ ] Live verification: Run `control_kindus.py launch --run-id pr02_check --seed fixture`, run `tts-stitch` and `probe-media` at `15` fps and `24` fps, confirm `ffprobe` reports matching frame rates with H.264 and AAC 24 kHz mono streams, and run `cleanup`.
- [ ] Perf verification: Measure `mux_scene_audio` wall-clock time on a `10`-second clip at `15` fps versus trunk `110de0f`. Fail if median mux latency regresses by more than `15%`.

## PR-03: Build the deterministic browser renderer, readiness barrier, and DOM layout guard

This PR implements the clean-room HTML, CSS Grid, KaTeX, and SVG video engine using Remotion's public architectural lessons without any Remotion-licensed dependencies.

- [ ] Depends on: `PR-02`.
- [ ] Files edited: `pyproject.toml`, `web_renderer/__init__.py`, `web_renderer/runtime.js`, `web_renderer/browser_runner.py`, `web_renderer/dom_guard.py`, `web_renderer/web_validator.py`, `web_renderer/assets/` (local KaTeX CSS, local KaTeX fonts, and MIT `@remotion/paths` and `@remotion/layout-utils` bundles), `tests/unit/test_web_validator.py`, `tests/integration/test_web_renderer.py`.
- [ ] One change built:
	- Add `playwright` to `pyproject.toml` and bundle local KaTeX assets plus MIT `@remotion/paths` (`evolvePath`) and `@remotion/layout-utils` (`fitText`, `measureText`) under `web_renderer/assets/` so runtime rendering needs zero CDN access.
	- Build `web_renderer/runtime.js` exposing `interpolate`, `spring`, easing helpers, `seededRandom`, `fitText`, `evolvePath`, and a `delayRender` style readiness barrier awaiting `document.fonts.ready`, KaTeX completion, and `img.decode()` with a `30`-second timeout.
	- Build `web_renderer/web_validator.py` rejecting CSS `transition`, CSS `animation`, `requestAnimationFrame`, `setInterval`, `Date.now`, `Math.random`, and external `http` or `https` URLs before launching Chromium.
	- Build `web_renderer/dom_guard.py` sampling hold frames via `window.renderFrame(frame, fps)` and inspecting `getBoundingClientRect()`, `scrollWidth > clientWidth`, `.katex-error` count, minimum text height, non-blank visual count, and sibling overlap before capturing video.
	- Build `web_renderer/browser_runner.py` driving Chrome Headless Shell (`--gl=swangle` on CPU servers, browser recycled per scene) across configurable worker tabs, capturing JPEG frames at `24` fps (`1280x720` or `854x480`) piped straight into FFmpeg `image2pipe`, and returning `RenderResult`.
- [ ] Visible result: Given a self-contained HTML scene implementing `window.renderFrame(frame, fps)` and a `target_duration_seconds` budget, `browser_runner.py` validates the DOM layout in milliseconds, renders a deterministic silent H.264 MP4 with crisp KaTeX formulas and zero font pop-in, and flags overlapping or clipped elements with exact pixel coordinates.
- [ ] Unit verification: Run `.venv/bin/pytest -v tests/unit/test_web_validator.py tests/integration/test_web_renderer.py` covering banned timers, KaTeX error detection, intentional DOM overlap detection, blank-frame rejection, and deterministic two-run frame-hash equality.
- [ ] Live verification: Launch `control_kindus.py launch --run-id pr03_check --seed fixture` with a fixture HTML scene rendered through `browser_runner.py`, mux with Kokoro audio via `video_stitcher.py`, inspect rendered frames directly with `read_file`, confirm crisp KaTeX equations with zero overlaps and valid H.264 plus AAC output via `probe-media`, and run `cleanup`.
- [ ] Perf verification: Measure render wall-clock time and peak RSS memory on a `10`-second `854x480` scene at `24` fps across `1`, `2`, and `4` Chromium tabs. Measure the trunk Manim Cairo median on the `6` layout skeletons first (historical Manim `-ql` baseline is `8` to `15` seconds per scene). Fail if a `10`-second scene takes more than `20` seconds median or peak RSS exceeds `2.5` GB per worker.

## PR-04: Add typed web plot and panel compilers plus Stage B model escalation

This PR solves Bucket B (2D plot and diagram accuracy) and removes the `gemini-3.5-flash-lite` single-tier bottleneck for Stage B generation and repair.

- [ ] Depends on: `PR-01` and `PR-03`.
- [ ] Files edited: `web_renderer/plot_compiler.py`, `web_renderer/scene_templates.py`, `web_renderer/prompts.py`, `agent.py`, `lesson_runner.py`, `schemas.py`, `tests/unit/test_web_plot_compiler.py`, `tests/unit/test_agent.py`.
- [ ] One change built:
	- Fix `agent.py` so `default_repair_model` escalates off `gemini-3.5-flash-lite` onto `gemini-3.8-flash` and `gemini-helium` for raw scene generation and repair, and separate `503` backoff from model fallback.
	- Build `web_renderer/plot_compiler.py` compiling `AxesPlotSpec` into deterministic animated SVG (`evolvePath` curve drawing) with parametric `(x(t), y(t))` curves, multi-branch plotting (rendering every valid in-bounds segment instead of only `max(valid_runs)`), computed `PointOnCurve(curve_index, x)` coordinates, list-based vertical and horizontal shaded bands, and automatic leader lines when a label shifts away from its dot.
	- Build `web_renderer/scene_templates.py` providing CSS Grid layouts with fixed title, center stage, and caption zones, plus composable two-panel slots (`PlotPanel`, `DiagramPanel`, and `CardPanel`) so visual comparisons render real side-by-side plots or diagrams instead of text-only slides.
	- Build `web_renderer/prompts.py` wiring Stage B web codegen and DOM-diff repair (`dom_guard.py` pixel coordinates fed back to the escalated repair model) for `geometric_diagram`, `particle_motion`, `process_flow`, and `energy_stack` scenes behind `lesson_runner.py` when `renderer_backend="web"`.
- [ ] Visible result: Full ellipses, hyperbolas, horizontal pH indicator bands, multi-band normal curves, and side-by-side shaded integrals compile cleanly with attached leader-line labels and KaTeX equations, while custom physics and biology diagrams get DOM-verified repair on an escalated coding model.
- [ ] Unit verification: Run `.venv/bin/pytest -v tests/unit/test_web_plot_compiler.py tests/unit/test_agent.py` confirming full two-branch hyperbola and closed ellipse output, zero `dom_guard` violations on titration horizontal bands and 68-95-99.7% normal bands, leader lines on crowded dots, and real repair-tier escalation in `agent.py`.
- [ ] Live verification: Run `control_kindus.py launch --run-id pr04_check --seed fixture` with `KINDUS_RENDERER=web`, trigger live `POST /lessons` on `Ellipse conics` (Grade 10) and `Acid-base titration` (Grade 10), inspect the rendered MP4 frames directly with `read_file` to verify closed ellipse curves, on-curve equivalence dot, horizontal phenolphthalein band, attached labels, and crisp KaTeX formulas, and run `cleanup`.
- [ ] Perf verification: Measure Pass@1, average repair attempts, and total lesson latency on `4` live lessons (`Area between curves`, `Ellipse`, `Titration`, and `Torque`) with `KINDUS_RENDERER=web` versus trunk `0936c9f` baseline (`37.1%` Pass@1, `1.54` repair calls per scene). Fail if Pass@1 is below `65%` or average repair attempts exceed `0.8` per scene.

## PR-05: Run the blinded Manim versus web bakeoff and add Grade 9 to 12 web benchmarks

This PR proves whether the web renderer beats Manim on identical Grade 9 to 12 topics and verifies that OpenStax RAG lifts Curriculum Alignment without hurting layout. Merge waits for operator review.

- [ ] Depends on: `PR-04`.
- [ ] Review gate: **Operator review required before merge and before starting PR-06.**
- [ ] Files edited: `benchmark.py`, `judge.py`, `BENCHMARK_REPORT.md`, `tests/unit/test_benchmarks.py`.
- [ ] One change built:
	- Add standardized Grade 9 to 12 prompt loaders in `benchmark.py` for a stratified slice of `EduVisBench` (`Haonian/EduVisBench`, Math, Physics, and Chemistry) and the `80` Easy High School theorems from `TheoremExplainBench`, alongside the OpenStax RAG-coverage set (`n >= 8` paired `RAG-ON` versus `RAG-OFF` topics).
	- Add deterministic web quality metrics (`dom_overlap_count`, `katex_error_count`, `blank_frame_count`, `static_hold_ratio`) and renderer-agnostic `TeachQuiz` comprehension evaluation to `judge.py` and `benchmark.py` alongside TEB, EduVis, and OpenStax Curriculum Alignment.
	- Run a blinded head-to-head bakeoff comparing `renderer_backend="manim"` (with `PR-01` fixes) against `renderer_backend="web"` on the `10` OpenStax v3 topics plus `10` external Grade 9 to 12 prompts (`6` EduVisBench and `4` TEB Easy). Save outputs to `output/videos_web_v1/` without modifying `output/videos/` or `output/videos_h3/`, and record all results in `BENCHMARK_REPORT.md`.
- [ ] Visible result: `BENCHMARK_REPORT.md` contains a direct blinded comparison of Manim versus web rendering across execution, Pass@1, DOM and PRISM layout defects, TEB, Element Layout, EduVis, `TeachQuiz`, and `n >= 8` OpenStax RAG-ON versus RAG-OFF deltas.
- [ ] Unit verification: Run `.venv/bin/pytest -v tests/unit/test_benchmarks.py` confirming EduVisBench and TEB Easy loaders, deterministic metric aggregation, and full EduVis plus TEB sub-axis reporting in `run_rag_ablation`.
- [ ] Live verification: Inspect rendered frames from at least `5` bakeoff MP4s (`Area between curves`, `Double-slit`, `DNA`, `Torque`, and `Neuron`) directly with `read_file` to verify that blind judge scores match real visual quality, and confirm dev `kindus` tables stayed unmodified.
- [ ] Perf verification: Compare web bakeoff metrics against trunk `0936c9f` baseline (`90%` exec, `37.1%` Pass@1, `2.67` Element Layout, `47` main PRISM issues, RAG-ON Element Layout delta `-0.25`). Fail the cutover gate if web rendering scores below `95%` execution, below `3.40` Element Layout, cuts layout violations by less than `50%`, drops RAG-ON Curriculum Alignment below `+0.25`, or regresses RAG-ON Element Layout below `0.00`.

## PR-06: Cut over default rendering to the web backend, delete Manim modules, and update the verify skill

This PR completes the migration after operator sign-off on PR-05 by deleting the Manim backend in one wave and updating the project verification skill. Merge waits for operator review.

- [ ] Depends on: `PR-05` (and explicit operator approval of bakeoff results).
- [ ] Review gate: **Operator review required before merge.**
- [ ] Files edited: `main.py`, `lesson_runner.py`, `pyproject.toml`, `.agents/skills/verify/SKILL.md`, `.agents/skills/verify/scripts/control_kindus.py`, `.agents/skills/verify/features/lesson-api.md`, `.agents/skills/verify/features/single-scene-render.md`, `.agents/skills/verify/features/tts-and-stitching.md`, `.agents/skills/verify/features/openstax-and-benchmarks.md`, plus deletion of `manim_layout.py`, `layout_guard.py`, `validator.py`, `scene_compiler.py`, `repair_context.py`, `renderer.py`, `templates/layout_skeletons.py`, `phase1_generate.py`, `eval.py`, `pendulum_scene.py`, `shm_scene.py`, `temp_scene.py`, and Manim-only test files.
- [ ] One change built:
	- Make `web_renderer` the sole scene renderer in `main.py` and `lesson_runner.py`, remove `"manim>=0.18.0"` from `pyproject.toml`, delete all legacy Manim modules and scripts in one wave, and update `.agents/skills/verify/` docs and `control_kindus.py` to test the web renderer end-to-end.
- [ ] Visible result: Kindus ships a single deterministic HTML, CSS, KaTeX, and SVG video pipeline with zero Manim runtime dependencies, a passing full `pytest` suite, and an updated `/verify` skill backed by live evidence.
- [ ] Unit verification: Run `.venv/bin/pytest -v` from the repository root and confirm `100%` pass rate with zero references to deleted Manim modules (`grep -rn "from manim\|import manim" . --exclude-dir=.venv --exclude-dir=.git --exclude-dir=output` returns zero matches in Python source).
- [ ] Live verification: Run the updated `.agents/skills/verify/` suite end-to-end on an isolated instance (`launch --run-id web_cutover --seed fixture`, `doctor`, live `POST /lessons`, `poll-lesson`, `probe-media`, `rag-search`, `tts-stitch`, and `cleanup`), confirm `runs: []`, and preserve evidence under `/tmp/kindus-verify-evidence/web_cutover/`.
- [ ] Perf verification: Measure end-to-end `POST /lessons` wall-clock duration and peak memory across `3` live lessons against the PR-05 bakeoff baseline. Fail if median end-to-end lesson time exceeds `180` seconds or peak worker RSS exceeds `2.5` GB.

## Unproven assumptions to watch during execution

- Multi-tab Chromium render throughput and RAM usage on this Linux host are estimated from external benchmarks and stay unproven until PR-03 measures `1`, `2`, and `4` tabs locally.
- Escalated Stage B SVG diagram quality on complex physics and biology scenes (`Double-slit`, `DNA translation`, `Torque`, and `Neuron`) stays unproven until PR-05 grades rendered MP4s blindly against Manim.
- Whether `n >= 8` compressed OpenStax RAG chunks keep RAG-ON Element Layout delta at or above `0.00` while holding Curriculum Alignment at or above `+0.25` stays unproven until PR-05 runs the expanded paired ablation.
