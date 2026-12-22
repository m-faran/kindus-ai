# Kindus web renderer pivot plan

This plan migrates fragile non-axes scene rendering from freehand Manim Python to a deterministic HTML, CSS Grid, KaTeX, and SVG browser renderer while keeping OpenStax RAG enabled. It supersedes the pre-v4 draft that targeted commit `110de0f`, incorporates the v4 upgrades through commit `b950ad1`, and addresses all six design critiques in [WEB_RENDERER_PIVOT_ATTACKED.md](WEB_RENDERER_PIVOT_ATTACKED.md). It leaves [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md), [HARNESS_V3_PLAN.md](HARNESS_V3_PLAN.md), [HARNESS_V4_PLAN.md](HARNESS_V4_PLAN.md), and [HARNESS_V4_V2_PLAN.md](HARNESS_V4_V2_PLAN.md) unchanged.

## Scope and v4 baseline

Every baseline figure below comes from local commit `b950ad1` (`origin/main` is at `1b08707`, and v4 product code is at `b51061e`) and [BENCHMARK_REPORT.md](../BENCHMARK_REPORT.md). Run these commands from the repository root to regenerate every count before you start `PR-00`.

```bash
	git rev-parse --short HEAD
	git rev-parse --short origin/main
	.venv/bin/pytest --collect-only -q
	which node npm chromium ffmpeg
	node -v
	/home/faran/.local/bin/chromium --version
	free -h
	nproc
	wc -l db.py embeddings.py ingest.py fetch_openstax.py tts.py main.py visual_qa.py video_stitcher.py judge.py benchmark.py lesson_runner.py schemas.py agent.py
	wc -l renderer.py manim_layout.py layout_guard.py validator.py scene_compiler.py repair_context.py templates/layout_skeletons.py phase1_generate.py eval.py pendulum_scene.py shm_scene.py temp_scene.py
```

At commit `b950ad1`, `.venv/bin/pytest --collect-only -q` collects `130` tests (`108` unit tests across `10` files under `tests/unit/` and `22` integration tests across `4` files under `tests/integration/`). On this host, `node` is `v22.23.1`, `npm` is `10.9.8`, `/usr/bin/ffmpeg` is installed, and `/home/faran/.local/bin/chromium` runs full `Google Chrome for Testing 156.0.8078.4` rather than Chrome Headless Shell. The host has `15 GiB` of total RAM (`13 GiB` available at idle) and `12` CPU cores. Neither `playwright` in `.venv` nor a repository `package.json` exists yet.

In the v4 `10`-video `RAG-ON` evaluation (`31` scenes saved in `output/videos_h4/`, with `RAG-OFF` skipped by operator ruling), execution reached `10` of `10` videos (`100%`), Scene Pass@1 reached `51.6%` (`16` of `31`), Zero-Fallback reached `67.7%` (`21` of `31`), single-scene VQA reached `86.7%` (`26` of `30`, with `1` transport skip), and total PRISM layout violations dropped to `25` (`46.8%` below the `47` violations in v3). Blind rubric averages across all `10` videos were `3.30` on TEB Overall, `2.70` on Element Layout, `3.50` on Curriculum Alignment, and `3.05` on two-term EduVis. Because `judge.py` computes `eduvis_overall` as a three-term mean (`eduvis_clarity`, `eduvis_scaffolding`, and `logical_flow`, which yields `3.22` on the `9` videos matched to v3), `PR-01` reconciles that reporting mismatch.

The v4 results split cleanly by scene archetype and expose one severe model confound:

- **Deterministic `axes_plot` works in Manim.** Across `15` scenes compiled by `scene_compiler.py`, `axes_plot` achieved `86.7%` Pass@1 (`13` of `15`), `100%` Zero-Fallback, `100%` VQA, `3.50` axes-heavy Element Layout, and `0` PRISM violations.
- **Freehand non-axes scenes drive every layout failure.** Across `16` scenes (`two_panel_comparison`, `process_flow`, `energy_stack`, `particle_motion`, and `geometric_diagram`), freehand LLM Manim Python dropped to `18.8%` Pass@1 (`3` of `16`), `37.5%` Zero-Fallback (`6` of `16`), `73.3%` VQA (`11` of `15`), `1.50` Element Layout, and all `25` PRISM violations (`11` Shape-Overlap, `9` Leakage, `3` Text-Overlap, and `2` Out-of-Bounds).
- **Planner outages confounded topics `#3` through `#10`.** Every call to `gemini-4-hydrogen` returned HTTP `503`. Only topics `#1` and `#2` ran on `gemini-helium` (`4.80` TEB, `4.50` Layout, `0` PRISM) before `600`-second `503` cooldowns routed topics `#3` through `#10` onto `gemini-3.8-flash` (`5` videos, `2.40` Layout) and `gemini-3.5-flash-lite` (`3` videos, `2.00` Layout).

Because the v4 exit gate failed on Pass@1 (`51.6% < 70.0%`), overall Element Layout (`2.70 < 3.30`), and non-axes Element Layout (`1.50 < 2.50`), [HARNESS_V4_V2_PLAN.md](HARNESS_V4_V2_PLAN.md) triggers a `1`-day, `3`-topic controlled prototype bakeoff before any multi-PR renderer rewrite.

This plan preserves `2,974` lines of core service and media code (`db.py`, `embeddings.py`, `ingest.py`, `fetch_openstax.py`, `tts.py`, `main.py`, `visual_qa.py`, and `video_stitcher.py`), `1,731` lines of benchmark and judge code (`benchmark.py` and `judge.py`), and `1,748` lines of shared orchestration and schema code (`lesson_runner.py`, `schemas.py`, and `agent.py`), totaling `6,453` lines. The `12` Manim-coupled modules (`renderer.py`, `manim_layout.py`, `layout_guard.py`, `validator.py`, `scene_compiler.py`, `repair_context.py`, `templates/layout_skeletons.py`, `phase1_generate.py`, `eval.py`, `pendulum_scene.py`, `shm_scene.py`, and `temp_scene.py`) total `4,586` lines. Under the default hybrid path, Kindus keeps deterministic `scene_compiler.py` for `axes_plot` and moves the `5` non-axes archetypes to the web renderer. Kindus deletes all `12` Manim modules only if `PR-00` proves that the web stack also beats `scene_compiler.py` on `axes_plot` at equal model tier.

## Work already completed in v4

Do not re-implement the renderer-independent upgrades that already landed on `main` across commits `b7e41e2`, `0f98ceb`, `6a26121`, and `b51061e`. Each item below is complete and covered by the `130`-test suite:

- **Steady VQA sampling and transport separation (`b7e41e2`).** `layout_guard.py` records `hold_intervals`, `visual_qa.py` selects steady frames via `_sample_hold_timestamps` and `_pick_steady_timestamps`, and `_is_transport_error` returns `VisualQAResult(passed=None)` so HTTP `503` errors never trigger `repair_scene_code`.
- **Ranking, zone bounds, and blank-frame guards (`b7e41e2`).** `_compute_rank` in `renderer.py` penalizes skipped VQA worse than evaluated renders, and `layout_guard.py` enforces `TITLE_ZONE_Y = 2.8`, `CAPTION_ZONE_Y = -2.7`, and cleared final-frame detection.
- **Live API introspection (`0f98ceb`).** `validator.py` (`_NamespaceCache` and `_LiveApiChecker`) and `repair_context.py` (`format_helper_signatures` and `build_repair_context`) inject live signatures into repair prompts.
- **Repair memory, Helium escalation, replan rescue, and `503` cooldowns (`6a26121`).** `agent.py` provides `format_failure_ledger`, Attempt-3 escalation via `default_repair_escalation_model="gemini-helium"`, single-scene `replan_scene` fallback in `lesson_runner.py`, and `600`-second `503` cooldowns in `_complete_with_fallback`.
- **Structured OpenStax RAG compaction and EduVis ablation keys (`6a26121`).** `main.py` retrieves `top_k=3`, `agent.py` compacts each chunk through `_compact_chunk_facts` and `format_curriculum_context` (`max_chars_per_chunk=550`) with the `3` to `4` element stage rule, and `benchmark.py` aggregates `_TEB_ABLATION_KEYS` and uses `"comp_sci"` in `fetch_teb_theorems`.
- **Deterministic `AxesPlotSpec` recompilation (`b51061e`).** `schemas.py`, `scene_compiler.py`, `manim_layout.py`, `lesson_runner.py`, and `renderer.py` support `PlotCurveSpec.is_parametric`, multi-branch `_compute_in_bounds_x_ranges`, `PointOnCurve`, up to `6` `ShadedRegionSpec` bands, obstacle-avoiding leader lines (`_build_leader_line`), and `recompile_fn` retries.

## Design rules corrected from the critique

Apply these five technical constraints across every PR so the web renderer does not repeat Manim failure modes:

- **Step standard Web Animations instead of a custom frame DSL.** Use CSS `@keyframes` and Web Animations API stepping (`document.getAnimations()`, `.pause()`, and `.currentTime = tMs`) so LLMs write standard HTML, CSS, and SVG rather than procedural `window.renderFrame(frame, fps)` math against a custom helper library.
- **Ship zero npm build steps.** Vendor pre-built local KaTeX CSS and WOFF2 fonts under `web_renderer/assets/katex/` with no `package.json`, no TypeScript bundler, and no Remotion packages (`remotion`, `@remotion/renderer`, `@remotion/cli`, `@remotion/google-fonts`, `@remotion/paths`, or `@remotion/layout-utils`).
- **Scope `dom_guard.py` to what DOM geometry measures accurately.** Enforce hard CSS Grid tracks for the title, stage, and caption zones, check HTML text containers for `scrollWidth > clientWidth` and `scrollHeight > clientHeight`, verify `.katex-error` count is `0`, check SVG `viewBox` clipping via `getBBox()`, and check SVG `<text>` against `<text>` collisions. Do not run axis-aligned `getBoundingClientRect()` overlap checks against diagonal `<svg><path>` or `<line>` strokes.
- **Fit Chromium inside the `15 GiB` host.** Drive `/home/faran/.local/bin/chromium` (`Google Chrome for Testing 156.0.8078.4`) with `1` to `2` worker tabs maximum and fail any scene process that exceeds `1.5 GiB` RSS (`3.0 GiB` total browser cap alongside PostgreSQL, fastembed, Kokoro ONNX, and FastAPI).
- **Keep Stage B escalation latency bounded.** Keep `gemini-3.5-flash-lite` as the default Stage B coder and `gemini-helium` as the repair escalation tier from `agent.py`. Do not place `gemini-3.8-flash` ahead of `gemini-helium` in Stage B escalation, because `gemini-3.8-flash` measured `108.41` seconds per call in v3 and breaks the `180`-second lesson budget.

## Landing order and dependency graph

Land the six phases in this order. Stop after `PR-00` if the controlled prototype fails its decision gate.

1. `PR-00`. Run a `1`-day, `3`-topic equal-tier prototype bakeoff and choose hybrid, full web, or stop. Review-gated.
2. `PR-01`. Extract the `SceneRenderer` protocol, move media utilities, add `fps` to audio muxing, and align the `eduvis_overall` formula.
3. `PR-02`. Build the deterministic Playwright web renderer, WAAPI frame stepper, vendored KaTeX assets, and scoped DOM layout guard.
4. `PR-03`. Add HTML, CSS Grid, and SVG templates for non-axes scenes, wire DOM-guided repair, and add an optional web `AxesPlotSpec` compiler only if `PR-00` selects full web.
5. `PR-04`. Run the blinded `10`-topic Manim versus web bakeoff and paired `RAG-ON` versus `RAG-OFF` ablation. Review-gated.
6. `PR-05`. Cut over default rendering (hybrid or full web) and update `.agents/skills/verify/`. Review-gated.

The dependency graph shows the exact merge sequence and review gates.

```text
	main (b950ad1)
	└── PR-00 [REVIEW GATE] (1-day 3-topic equal-tier prototype bakeoff; zero repo refactor)
	      └── PR-01 (SceneRenderer protocol, media_utils.py, mux fps param, EduVis 3-term fix)
	            └── PR-02 (web_renderer core, Playwright Chrome for Testing, WAAPI stepper, dom_guard)
	                  └── PR-03 (non-axes web templates, DOM repair loop, optional web plot compiler)
	                        └── PR-04 [REVIEW GATE] (10-topic blinded bakeoff + RAG ablation)
	                              └── PR-05 [REVIEW GATE] (cutover, cleanup, update verify skill)
```

Keep external benchmark loaders (`EduVisBench`, `TheoremExplainBench Easy`, and `TeachQuiz`) in a separate follow-up PR after `PR-05` so the cutover bakeoff stays focused and fast.

## PR-00. Run a 1-day, 3-topic equal-tier prototype bakeoff

This prototype isolates whether HTML, CSS Grid, KaTeX, and SVG actually beat v4 Manim when both renderers use the exact same planner and coder model tier. Do not modify production Kindus modules during this gate.

- [ ] **Depends on.** None. Run from a throwaway script under `/tmp/kindus_web_proto/` (or a scratch branch).
- [ ] **Review gate.** Operator review is required before starting `PR-01`. Pick hybrid cutover (keep Manim `scene_compiler.py` for `axes_plot` and move non-axes scenes to web), full web cutover, or stop.
- [ ] **Scope built.**
	- Install `playwright` in `.venv` (or run a temporary virtual environment) pointing at `/home/faran/.local/bin/chromium` with local KaTeX CSS and fonts.
	- Write one self-contained `~150`-line prototype runner that steps CSS `@keyframes` and Web Animations via `document.getAnimations()` in a single Chromium tab and pipes JPEG frames into `/usr/bin/ffmpeg`.
	- Render `3` topics (`#4` Young's double-slit, `#8` Weak acid and strong base titration, and `#9` Statics and torque equilibrium) with both v4 Manim (`b51061e`) and the web prototype, holding the planner model and Stage B coder model strictly identical across each pair (test `gemini-3.5-flash-lite` explicitly, and test `gemini-helium` as a separate pair if `503` cooldowns clear).
- [ ] **Visible result.** Three paired MP4 comparisons saved under `/tmp/kindus_web_proto/videos/` with side-by-side contact sheets, blind grades using `judge.py` three-term `eduvis_overall`, per-scene wall-clock latency, and peak Chromium RSS measured with `/usr/bin/time -v` or `ps`.
- [ ] **Live verification.** Inspect all `6` contact sheets directly with `read_file` and confirm zero KaTeX errors, zero text container overflow, and accurate physics or chemistry labels.
- [ ] **Decision gate.** Proceed to `PR-01` under the hybrid path if the web prototype raises non-axes Element Layout on `#4` and `#9` by at least `+1.0` point over equal-tier v4 Manim while keeping single-tab Chromium peak RSS at or below `1.5 GiB` and `10`-second clip render time at or below `20` seconds. Select the full web path only if the prototype also matches or beats Manim `scene_compiler.py` (`Layout 4`, `0` PRISM) on `#8` Titration at equal model tier. Stop the pivot if neither threshold holds.

## PR-01. Extract the `SceneRenderer` protocol, decouple media utilities, and align EduVis reporting

This PR creates a clean renderer boundary in `lesson_runner.py`, removes `video_stitcher.py`'s dependency on `renderer.py`, and fixes the `eduvis_overall` aggregation mismatch before any web renderer code lands.

- [ ] **Depends on.** `PR-00` operator approval.
- [ ] **Files edited.** `media_utils.py`, `video_stitcher.py`, `renderer.py`, `lesson_runner.py`, `schemas.py`, `agent.py`, `benchmark.py`, `BENCHMARK_REPORT.md`, `tests/unit/test_lesson_runner.py`, `tests/unit/test_benchmarks.py`, and `tests/integration/test_media_stitch_tts.py`.
- [ ] **Scope built.**
	- Move `probe_mp4` and `extract_stderr_tail` from `renderer.py` into `media_utils.py`, and remove `video_stitcher.py`'s import of `renderer.py`.
	- Add an `fps: int = 15` parameter to `mux_scene_audio` in `video_stitcher.py` so `24` fps web clips do not get forced down to `15` fps.
	- Define a `SceneRenderer` protocol and a `renderer_backend` selector (`"manim"` default, `"hybrid"` and `"web"` opt-in) in `lesson_runner.py` returning `RenderResult` with `mp4_path`, `layout_issues`, `visual_qa_passed`, and `used_fallback`.
	- Allow hex color strings and KaTeX expressions in `StyleGuide` (`schemas.py`) and `STORYBOARD_SYSTEM_PROMPT` (`agent.py`) when `renderer_backend` uses web scenes while keeping `"manim"` behavior unchanged.
	- Align `benchmark.py` and `BENCHMARK_REPORT.md` with `judge.py`'s three-term `eduvis_overall` formula (`eduvis_clarity`, `eduvis_scaffolding`, and `logical_flow`) and fix the stale `origin/main` commit header on line `3` of `BENCHMARK_REPORT.md`.
- [ ] **Visible result.** `lesson_runner.py` dispatches rendering through `SceneRenderer`, `video_stitcher.py` has zero imports from `renderer.py`, `mux_scene_audio` honors caller frame rates, and EduVis reports match `judge.py`.
- [ ] **Unit and integration verification.** Run `.venv/bin/pytest -v tests/unit/test_lesson_runner.py tests/unit/test_benchmarks.py tests/integration/test_media_stitch_tts.py` and confirm zero imports from `renderer` in `video_stitcher.py`.
- [ ] **Live verification.** Run `.venv/bin/python .agents/skills/verify/scripts/control_kindus.py launch --run-id pr01_check --seed fixture`, verify `tts-stitch` and `probe-media` at `15` fps and `24` fps with H.264 and AAC `24` kHz mono streams, and run `cleanup`.
- [ ] **Perf verification.** Measure `mux_scene_audio` wall-clock time on a `10`-second clip at `15` fps against commit `b51061e`. Fail if median mux latency regresses by more than `15%`.

## PR-02. Build the deterministic browser renderer, WAAPI stepper, and scoped DOM guard

This PR implements the production HTML, CSS Grid, KaTeX, and SVG engine using standard browser APIs and vendored static assets.

- [ ] **Depends on.** `PR-01`.
- [ ] **Files edited.** `pyproject.toml`, `web_renderer/__init__.py`, `web_renderer/runtime.js`, `web_renderer/web_validator.py`, `web_renderer/dom_guard.py`, `web_renderer/browser_runner.py`, `web_renderer/assets/katex/` (vendored KaTeX CSS and WOFF2 fonts), `tests/unit/test_web_validator.py`, and `tests/integration/test_web_renderer.py`.
- [ ] **Scope built.**
	- Add `playwright` to `pyproject.toml` and vendor static KaTeX CSS and WOFF2 fonts under `web_renderer/assets/katex/` so rendering needs zero network calls and zero Node build tools.
	- Build `web_renderer/runtime.js` providing a readiness barrier (`document.fonts.ready`, KaTeX render completion, and `img.decode()` with a `30`-second timeout) and deterministic WAAPI stepping (`window.__stepToTime(tMs)` pausing `document.getAnimations()` and seeking every animation to `tMs`).
	- Build `web_renderer/web_validator.py` rejecting `requestAnimationFrame`, `setInterval`, `setTimeout`, `Date.now`, `Math.random`, and external `http` or `https` URLs before launching Chromium, while allowing standard CSS `@keyframes` and WAAPI timelines.
	- Build `web_renderer/dom_guard.py` sampling steady hold frames via `window.__stepToTime(tMs)` and inspecting HTML container overflow (`scrollWidth > clientWidth` and `scrollHeight > clientHeight`), title and caption zone bounds, `.katex-error` count, minimum font size, non-blank element count, SVG `viewBox` clipping via `getBBox()`, and SVG `<text>` against `<text>` collisions. Exclude `<svg><path>` and `<line>` strokes from AABB overlap checks.
	- Build `web_renderer/browser_runner.py` driving `/home/faran/.local/bin/chromium` (`--gl=swangle`, recycled per scene, `1` to `2` worker tabs max), capturing `24` fps JPEG frames (`854x480` default or `1280x720`) piped directly into `/usr/bin/ffmpeg` `image2pipe`, and returning `RenderResult`.
- [ ] **Visible result.** Given a self-contained HTML scene and a `target_duration_seconds` budget, `browser_runner.py` checks DOM layout in milliseconds, renders a deterministic silent H.264 MP4 with crisp KaTeX formulas and zero font pop-in, and reports exact pixel coordinates for overflow or text collisions.
- [ ] **Unit and integration verification.** Run `.venv/bin/pytest -v tests/unit/test_web_validator.py tests/integration/test_web_renderer.py` covering banned nondeterministic APIs, KaTeX error detection, intentional container overflow and SVG `<text>` overlap detection, blank-frame rejection, and identical frame hashes across two runs.
- [ ] **Live verification.** Launch `control_kindus.py launch --run-id pr02_check --seed fixture`, render a fixture HTML scene through `browser_runner.py`, mux with Kokoro audio via `video_stitcher.py`, inspect rendered frames directly with `read_file`, verify H.264 and AAC output via `probe-media`, and run `cleanup`.
- [ ] **Perf verification.** Measure wall-clock render time and peak RSS on a `10`-second `854x480` scene at `24` fps with `1` and `2` Chromium tabs. Fail if median render time exceeds `20` seconds or peak Chromium RSS exceeds `1.5 GiB` per worker (`3.0 GiB` combined).

## PR-03. Add non-axes web templates, DOM-guided repair, and optional web plot compiler

This PR wires the `5` non-axes archetypes into the web renderer using v4's existing repair memory and `gemini-helium` escalation, and adds a web `AxesPlotSpec` compiler only if `PR-00` chose full web cutover.

- [ ] **Depends on.** `PR-02`.
- [ ] **Files edited.** `web_renderer/scene_templates.py`, `web_renderer/prompts.py`, `lesson_runner.py`, `agent.py`, `tests/unit/test_web_templates.py`, `tests/unit/test_lesson_runner.py`, plus `web_renderer/plot_compiler.py` and `tests/unit/test_web_plot_compiler.py` only if `PR-00` selected full web cutover.
- [ ] **Scope built.**
	- Build `web_renderer/scene_templates.py` providing locked CSS Grid shells (`title`, `stage`, and `caption` tracks) and starter layouts for `two_panel_comparison`, `process_flow`, `energy_stack`, `particle_motion`, and `geometric_diagram`.
	- Build `web_renderer/prompts.py` generating self-contained HTML, CSS Grid, KaTeX, and SVG scenes and feeding `dom_guard.py` pixel coordinates into v4's `format_failure_ledger`, Attempt-3 `gemini-helium` escalation, and `replan_scene` fallback without altering v4's `503` cooldown logic.
	- Route `axes_plot` to `scene_compiler.py` and the `5` non-axes archetypes to `web_renderer` when `renderer_backend="hybrid"`.
	- Only if `PR-00` approved full web cutover, build `web_renderer/plot_compiler.py` mirroring v4's `AxesPlotSpec` schema (`is_parametric`, multi-branch curves, `PointOnCurve`, up to `6` `ShadedRegionSpec` bands, and leader lines) in deterministic SVG and route all `6` archetypes to `web_renderer` when `renderer_backend="web"`.
- [ ] **Visible result.** Non-axes physics, biology, and chemistry scenes render inside locked CSS Grid zones with auto-sizing text boxes, KaTeX equations, and DOM-verified repair while `axes_plot` retains deterministic zero-PRISM compilation.
- [ ] **Unit verification.** Run `.venv/bin/pytest -v tests/unit/test_web_templates.py tests/unit/test_lesson_runner.py` (plus `tests/unit/test_web_plot_compiler.py` if full web is active) confirming archetype routing, DOM feedback formatting, and `gemini-helium` repair escalation.
- [ ] **Live verification.** Launch `control_kindus.py launch --run-id pr03_check --seed fixture` with `KINDUS_RENDERER=hybrid` (or `web`), run live `POST /lessons` on `Young's double-slit` (Grade 12) and `Statics and torque equilibrium` (Grade 12), inspect rendered frames directly with `read_file` to verify zero text leakage and clean diagram separation, and run `cleanup`.
- [ ] **Perf verification.** Measure Pass@1, average repair attempts, and total lesson duration across `4` live lessons (`Double-slit`, `DNA transcription`, `Torque`, and `Neuron`) against the v4 `b51061e` non-axes baseline (`18.8%` Pass@1, `25` PRISM violations). Fail if non-axes Pass@1 is below `60%` or median lesson time exceeds `180` seconds.

## PR-04. Run the blinded 10-topic bakeoff and paired RAG ablation

This PR compares v4 Manim (`b51061e`) directly against the new renderer on the same `10` Grade 9 to 12 topics, records the exact planner model used on every video, and runs the paired OpenStax `RAG-ON` versus `RAG-OFF` ablation that was skipped in v4. Merge waits for operator review.

- [ ] **Depends on.** `PR-03`.
- [ ] **Review gate.** Operator review is required before merge and before starting `PR-05`.
- [ ] **Files edited.** `benchmark.py`, `BENCHMARK_REPORT.md`, and `tests/unit/test_benchmarks.py`.
- [ ] **Scope built.**
	- Add deterministic web layout telemetry (`dom_overflow_count`, `svg_text_overlap_count`, `katex_error_count`, and `blank_frame_count`) alongside per-video planner and coder tier tracking in `benchmark.py`.
	- Run the `10` OpenStax v4 benchmark topics (`h3_topics_v2.json`) with `renderer_backend="hybrid"` (or `"web"` per `PR-00`) and save outputs to `output/videos_web_v1/` without modifying `output/videos/`, `output/videos_h3/`, or `output/videos_h4/`.
	- Run paired `RAG-ON` versus `RAG-OFF` ablation on `5` topics spanning Math, Physics, Chemistry, and Biology using the same planner tier on both arms, and record all results using three-term `eduvis_overall` in `BENCHMARK_REPORT.md`.
- [ ] **Visible result.** `BENCHMARK_REPORT.md` reports a fair, tier-stratified comparison of v4 Manim (`b51061e`) versus the web backend across execution, Pass@1, layout defects, TEB, Element Layout, three-term EduVis, and paired OpenStax RAG deltas.
- [ ] **Unit verification.** Run `.venv/bin/pytest -v tests/unit/test_benchmarks.py` confirming web telemetry aggregation and three-term EduVis reporting.
- [ ] **Live verification.** Inspect contact sheets from all `5` non-axes-heavy bakeoff MP4s (`Double-slit`, `DNA`, `Ellipse`, `Torque`, and `Neuron`) directly with `read_file`, and confirm dev `kindus` `jobs` and `curriculum_chunks` counts stay unchanged.
- [ ] **Cutover gate.** Compare against the v4 `b51061e` baseline (`10` of `10` exec, `51.6%` Pass@1, `2.70` overall Layout, `1.50` non-axes Layout, `25` PRISM violations). Fail the cutover gate if execution drops below `10` of `10`, overall Scene Pass@1 is below `70%`, overall Element Layout is below `3.30`, non-axes Element Layout is below `2.75`, layout violations drop by less than `60%`, RAG-ON Curriculum Alignment gain is below `+0.25`, or RAG-ON Element Layout delta is below `0.00`.

## PR-05. Cut over default rendering and update the verify skill

This PR switches the production default after operator sign-off on `PR-04`, removes retired modules in one wave, and brings `.agents/skills/verify/` up to date. Merge waits for operator review.

- [ ] **Depends on.** `PR-04` and explicit operator approval of bakeoff results.
- [ ] **Review gate.** Operator review is required before merge.
- [ ] **Files edited.** `main.py`, `lesson_runner.py`, `pyproject.toml`, `.agents/skills/verify/SKILL.md`, `.agents/skills/verify/scripts/control_kindus.py`, `.agents/skills/verify/features/lesson-api.md`, `.agents/skills/verify/features/single-scene-render.md`, `.agents/skills/verify/features/tts-and-stitching.md`, and `.agents/skills/verify/features/openstax-and-benchmarks.md`, plus retired modules matching the chosen cutover mode.
- [ ] **Scope built.**
	- **Hybrid cutover (default).** Make `renderer_backend="hybrid"` the default in `main.py` and `lesson_runner.py`, delete unused freehand Manim skeletons and legacy scripts (`templates/layout_skeletons.py`, `phase1_generate.py`, `eval.py`, `pendulum_scene.py`, `shm_scene.py`, and `temp_scene.py`), retain `scene_compiler.py`, `manim_layout.py`, `layout_guard.py`, `validator.py`, `repair_context.py`, and `renderer.py` strictly for deterministic `axes_plot`, and update `.agents/skills/verify/` to test both `axes_plot` and web non-axes paths.
	- **Full web cutover (only if chosen at `PR-00` and passed at `PR-04`).** Make `web_renderer` the sole renderer in `main.py` and `lesson_runner.py`, remove `"manim>=0.18.0"` from `pyproject.toml`, delete all `12` Manim modules (`renderer.py`, `manim_layout.py`, `layout_guard.py`, `validator.py`, `scene_compiler.py`, `repair_context.py`, `templates/layout_skeletons.py`, `phase1_generate.py`, `eval.py`, `pendulum_scene.py`, `shm_scene.py`, and `temp_scene.py`) plus Manim-only tests in one wave, and update `.agents/skills/verify/` for the web-only pipeline.
- [ ] **Visible result.** Kindus ships the verified default renderer with zero dead legacy scripts, a passing full `pytest` suite, and an updated `.agents/skills/verify/` suite backed by live evidence.
- [ ] **Unit verification.** Run `.venv/bin/pytest -v` from the repository root and confirm `100%` pass rate. Under full web cutover, confirm `grep -rn "from manim\|import manim" . --exclude-dir=.venv --exclude-dir=.git --exclude-dir=output` returns zero matches in Python source.
- [ ] **Live verification.** Run the updated `.agents/skills/verify/` suite on an isolated instance (`launch --run-id web_cutover --seed fixture`, `doctor`, live `POST /lessons`, `poll-lesson`, `probe-media`, `rag-search`, `tts-stitch`, and `cleanup`), confirm `control-kindus status` reports `runs: []`, and preserve evidence under `/tmp/kindus-verify-evidence/web_cutover/`.
- [ ] **Perf verification.** Measure end-to-end `POST /lessons` wall-clock duration and peak worker memory across `3` live lessons against the `PR-04` baseline. Fail if median end-to-end lesson time exceeds `180` seconds or peak Chromium RSS exceeds `1.5 GiB` per worker (`3.0 GiB` combined).

## Unproven assumptions to watch during execution

- Single-tab and two-tab `Google Chrome for Testing 156.0.8078.4` render speed and RSS on this `15 GiB` host stay unproven until `PR-00` and `PR-02` measure them directly.
- Whether `gemini-3.5-flash-lite` generates semantically accurate physics and biology SVG diagrams (such as proportional lever arms in `#9` Torque or aligned anticodons in `#5` DNA) under WAAPI and CSS Grid stays unproven until `PR-00` grades equal-tier MP4s blindly against v4 Manim.
- Whether v4's `550`-character compacted OpenStax chunks keep `RAG-ON` Element Layout delta at or above `0.00` while holding Curriculum Alignment at or above `+0.25` stays unproven until `PR-04` completes the paired ablation that v4 skipped.
- Whether `gemini-4-hydrogen` and `gemini-helium` recover from `503` quota outages stays external to Kindus, so every benchmark gate must record the exact planner and coder tier used per video.
