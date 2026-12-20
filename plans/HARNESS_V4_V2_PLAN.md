# Kindus Harness v4 revised plan (v2)

This plan replaces [HARNESS_V4_PLAN.md](HARNESS_V4_PLAN.md) with a focused Manim v4 pass backed by a pre-committed stay-or-pivot exit gate. It fixes the Action Loop regressions, adds only the Planning and Memory capabilities proven by v3 failure telemetry, keeps OpenStax RAG enabled, and leaves [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md), [HARNESS_V3_PLAN.md](HARNESS_V3_PLAN.md), [HARNESS_V4_PLAN.md](HARNESS_V4_PLAN.md), and [WEB_RENDERER_PIVOT_PLAN.md](WEB_RENDERER_PIVOT_PLAN.md) unchanged.

## Scope and baseline

Every baseline figure below comes from commit `110de0f` and [BENCHMARK_REPORT.md](../BENCHMARK_REPORT.md). Run these commands from the repository root to verify the baseline before you start `PR-01`.

```bash
	git rev-parse --short HEAD
	.venv/bin/pytest --collect-only -q
```

At commit `110de0f`, `.venv/bin/pytest --collect-only -q` collects `80` tests. In the v3 evaluation at commit `0936c9f`, main execution reached `9` of `10` videos (`4` of `5` `RAG-OFF`), Scene Pass@1 was `37.1%`, Zero-Fallback was `48.6%`, single-scene VQA pass rate was `65.7%`, and Element Layout was `2.67` (`3.80` on axes-heavy topics and `1.25` on non-axes topics). Across all `15` v3 runs, `13` of `17` VQA rejections were false mid-stroke rejections on compiled `axes_plot` scenes, `5` scenes suffered `_compute_rank` inversions, `7` of `21` crashes were guessed keyword arguments on `manim_layout.py` helpers, and paired `RAG-ON` minus `RAG-OFF` scored `+0.25` on Curriculum Overall, `-0.10` on TEB Overall, and `-0.25` on Element Layout.

## Landing order and dependency graph

Land the five PRs in this order.

1. `PR-01`: Fix VQA steady sampling, VQA `503` separation, `_compute_rank`, and blank plus zone layout checks.
2. `PR-02`: Replace static API blocklists with live `manim` and `manim_layout` signature introspection.
3. `PR-03`: Add multi-attempt repair memory, Attempt-3 `gemini-helium` escalation, single-scene replan fallback, structured OpenStax RAG compaction, and full EduVis ablation reporting.
4. `PR-04`: Recompile `AxesPlotSpec` on failure and fix plot curves, computed points, bands, and leader lines.
5. `PR-05`: Run the v4 evaluation batch and apply the stay-or-pivot exit gate. Review-gated.

The dependency graph shows which PRs branch from `main` in parallel with disjoint file ownership and which PRs wait for prior merges.

```text
	main
	├── PR-01 (visual_qa.py, renderer.py, layout_guard.py)
	│     └── waits for none
	└── PR-02 (validator.py, repair_context.py, manim_layout.py)
	      └── waits for none
	            └── PR-03 (depends on PR-01 and PR-02, edits agent.py, renderer.py, lesson_runner.py, benchmark.py)
	                  └── PR-04 (depends on PR-03, edits schemas.py, scene_compiler.py, manim_layout.py, agent.py, lesson_runner.py, renderer.py)
	                        └── PR-05 [REVIEW GATE] (v4 eval batch, BENCHMARK_REPORT.md, stay-or-pivot decision)
```

## PR-01: Fix VQA steady sampling, VQA `503` separation, `_compute_rank`, and blank plus zone layout checks

This PR removes the self-inflicted Action Loop regressions that caused `13` of `17` v3 VQA rejections and `5` candidate-rank inversions.

- [ ] Depends on: none (branches from `main`).
- [ ] Files edited: `visual_qa.py`, `renderer.py`, `layout_guard.py`, `tests/unit/test_renderer.py`, `tests/integration/test_layout_guard_manim.py`.
- [ ] One change built:
	- Sample single-scene VQA frames on steady post-animation holds in `visual_qa.py` and `renderer.py` so compiled `axes_plot` scenes are never photographed mid-stroke during `Write(lbl)`, and update VQA prompt wording to match the real sampled timestamps.
	- Return `visual_qa_passed=None` on VQA HTTP `503` or timeout exceptions in `visual_qa.py` so `renderer.py` never passes a transport error string to `repair_scene_code`.
	- Fix `_compute_rank` in `renderer.py` so an earlier attempt with skipped VQA (`vqa=None`) never outranks an evaluated Attempt 3.
	- Add a non-empty diagram check in `layout_guard.py` (rejecting blank or cleared final frames) and flag shapes or lines crossing the title zone (`y >= 2.8`) or caption zone (`y <= -2.7`).
- [ ] Visible result: Single-scene VQA inspects finished frames, VQA network errors do not rewrite clean scripts, Attempt 3 is not silently overwritten by worse earlier drafts, and blank frames never win with `0` violations.
- [ ] Unit verification: Run `.venv/bin/pytest -v tests/unit/test_renderer.py tests/integration/test_layout_guard_manim.py` and confirm all tests pass.
- [ ] Live verification: Launch an isolated instance with `.venv/bin/python .agents/skills/verify/scripts/control_kindus.py launch --run-id v4_pr01 --seed fixture`, submit `POST /lessons` on `Factoring quadratics` (Grade 9), confirm `axes_plot` passes VQA on Attempt 1 with zero mid-stroke label rejections, inspect the contact sheet with `read_file`, and run `cleanup`.
- [ ] Perf verification: Measure Attempt 1 false VQA rejection rate across `5` compiled `axes_plot` scenes against the `0936c9f` trunk baseline (`10` of `24`, or `41.7%`). Fail if false VQA rejections exceed `0` of `5`.

## PR-02: Replace static API blocklists with live `manim` and `manim_layout` signature introspection

This PR eliminates the `21` Manim and custom-helper crashes seen in v3 (`7` of `21` on guessed `manim_layout.py` kwargs, plus `bottom_curve=`, `lower_curve=`, `get_under_graph`, `GrowFromBottom`, and `Text.find`) before Manim runs.

- [ ] Depends on: none (branches from `main`).
- [ ] Files edited: `validator.py`, `repair_context.py`, `manim_layout.py`, `tests/unit/test_validator.py`.
- [ ] One change built:
	- Inspect the installed `manim` and `manim_layout` namespaces via `inspect.signature` inside `validator.py` to reject undefined Manim classes, nonexistent methods (including `get_under_graph` and `Text.find`), banned animations (`GrowFromBottom` with replacement hint `GrowFromEdge(mobject, DOWN)`), invalid keyword arguments on `manim_layout.py` helpers (`fit_to_stage`, `make_equation_box`, `make_card`, `place_label_with_clearance`), and invalid `Polygon` curve kwargs (`bottom_curve`, `lower_curve` with hint to pass vertices or call `axes.get_area`).
	- Export a compact helper signature summary from `repair_context.py` covering all public `manim_layout.py` functions and `Axes.get_area` so prompts and repair calls share one exact source of truth.
- [ ] Visible result: Hallucinated Manim classes, methods, and custom `manim_layout.py` keyword arguments fail fast in `validator.py` with exact replacement signatures instead of crashing Manim subprocesses.
- [ ] Unit verification: Run `.venv/bin/pytest -v tests/unit/test_validator.py` confirming all `14` v3 crash classes return `valid=False` with exact fix hints while valid scenes and all `6` layout skeletons pass.
- [ ] Live verification: Run `.venv/bin/python .agents/skills/verify/scripts/control_kindus.py launch --run-id v4_pr02 --seed fixture`, run the adversarial AST validation check plus live `test_layout_skeletons_manim.py`, confirm `6` of `6` skeletons render with `0` violations, and run `cleanup`.
- [ ] Perf verification: Measure `validate_manim_code` median latency across `20` scripts against trunk `110de0f`. Fail if median validation time exceeds `50` milliseconds per script.

## PR-03: Add multi-attempt repair memory, Attempt-3 `gemini-helium` escalation, single-scene replan fallback, RAG compaction, and EduVis ablation reporting

This PR wires the Planning, Memory, and Action Loop fixes that directly cut repeat repair loops, rescue fatal scene crashes, and remove RAG-ON layout clutter.

- [ ] Depends on: `PR-01` and `PR-02`.
- [ ] Files edited: `agent.py`, `renderer.py`, `lesson_runner.py`, `benchmark.py`, `tests/unit/test_agent.py`, `tests/unit/test_benchmarks.py`, `tests/unit/test_lesson_runner.py`.
- [ ] One change built:
	- Inject the `manim_layout.py` helper signatures from `PR-02` into `SYSTEM_PROMPT` and `repair_scene_code`, and pass a compact per-attempt failure ledger (`Attempt 1: ...`, `Attempt 2: ...`) plus `skeleton_ctx` into `repair_scene_code` so Attempt 3 stops repeating earlier errors.
	- Fix `default_repair_model` and `_complete_with_fallback` in `agent.py` to keep Attempts 1 and 2 on `gemini-3.5-flash-lite` (with capped `503` backoff `min(45.0, (2 ** attempt) * 1.5 + U(0.5, 2.0))` and `max_retries=5`) and escalate Attempt 3 only to `gemini-helium`.
	- Add an optional single-scene replan fallback in `lesson_runner.py` and `agent.py`: if one scene still returns `success=False` after `3` attempts, call `gemini-helium` once to simplify or switch `visual_archetype` for that single `SceneSpec` and retry rendering once.
	- Keep OpenStax RAG enabled and replace raw `1,200`-token textbook dumps in `format_curriculum_context` with a compact structured OpenStax fact block (canonical equations, key grade terms, and worked-example constants) paired with a rule separating spoken narration detail from the `3` to `4` element visual stage budget.
	- Update `run_rag_ablation` and `write_benchmark_markdown` in `benchmark.py` to aggregate and print `eduvis_overall`, `eduvis_clarity`, `eduvis_scaffolding`, and all five TEB axes, and fix `"computer science"` to `"comp_sci"` in `fetch_teb_theorems`.
- [ ] Visible result: Repair attempts stop repeating Attempt 1 crashes, failed Attempt 2 scenes get one `gemini-helium` repair pass, fatal single-scene failures get one targeted replan rescue, RAG-ON preserves OpenStax accuracy without crowding diagrams, and ablation reports expose EduVis and Element Layout deltas.
- [ ] Unit verification: Run `.venv/bin/pytest -v tests/unit/test_agent.py tests/unit/test_benchmarks.py tests/unit/test_lesson_runner.py` confirming failure-ledger formatting, Attempt-3 `gemini-helium` escalation, single-scene replan trigger on `success=False`, structured RAG formatting, and full EduVis ablation aggregation.
- [ ] Live verification: Launch `control_kindus.py launch --run-id v4_pr03 --seed fixture`, run live `POST /lessons` on `Area enclosed between two curves` (Grade 12) and `Statics and torque equilibrium` (Grade 12), inspect rendered frames with `read_file`, confirm both lessons finish with `100%` scene execution and clean layout reports, and run `cleanup`.
- [ ] Perf verification: Measure median lesson wall-clock duration and repair call count across those `2` live lessons against trunk `0936c9f` (`1.54` repair calls per scene). Fail if median lesson time exceeds `180` seconds or average repair calls exceed `1.0` per scene.

## PR-04: Recompile `AxesPlotSpec` on failure and fix plot curves, computed points, bands, and leader lines

This PR closes every visible defect audited across compiled `axes_plot` videos (`h3_01`, `h3_07`, `h3_08`, `h3_09`, and `h3_10`) and stops failed compiled scenes from leaking into raw Python patching.

- [ ] Depends on: `PR-03`.
- [ ] Files edited: `schemas.py`, `scene_compiler.py`, `manim_layout.py`, `agent.py`, `lesson_runner.py`, `renderer.py`, `tests/unit/test_scene_compiler.py`, `tests/unit/test_manim_layout.py`.
- [ ] One change built:
	- When a compiled `axes_plot` scene fails Attempt 1, retry `generate_axes_plot_spec` and `compile_axes_plot_scene` with the structured layout or VQA feedback before ever falling back to raw Python repair.
	- Add parametric `(x(t), y(t), t_min, t_max)` curve support to `PlotCurveSpec` (drawing closed ellipses, circles, and vertical lines natively) and update `_compute_in_bounds_x_range` in `scene_compiler.py` to plot every contiguous valid branch instead of only `max(valid_runs)` so hyperbolas draw both halves.
	- Add computed `PointOnCurve(curve_index, x)` support in `schemas.py` and `scene_compiler.py` so curve-bound points compute `y = f(x)` automatically instead of trusting hand-typed floats.
	- Replace single `shaded_between` with a list of shaded regions supporting both vertical under-curve bands (`68-95-99.7%` normal bands) and horizontal y-interval bands (phenolphthalein pH `8.2` to `10.0`).
	- Update `place_label_with_clearance` in `manim_layout.py` to draw a thin leader line whenever a point or region label shifts more than `0.55` world units from its anchor dot, preventing floating detached labels.
- [ ] Visible result: Closed ellipses, two-branch hyperbolas, on-curve titration equivalence dots, horizontal pH indicator bands, multi-band normal curves, and leader-lined point labels all compile deterministically with zero detached labels.
- [ ] Unit verification: Run `.venv/bin/pytest -v tests/unit/test_scene_compiler.py tests/unit/test_manim_layout.py` verifying closed ellipse, two-branch hyperbola, computed `PointOnCurve` titration dot, horizontal pH band, three-band normal curve, leader-line attachment, and `AxesPlotSpec` recompile-on-failure.
- [ ] Live verification: Launch `control_kindus.py launch --run-id v4_pr04 --seed fixture`, run live `POST /lessons` on `Ellipse conics` (Grade 10) and `Acid-base titration` (Grade 10), inspect rendered MP4 frames directly with `read_file` to verify both ellipse halves, on-curve equivalence dot, horizontal phenolphthalein band, and attached labels, and run `cleanup`.
- [ ] Perf verification: Measure compiled `axes_plot` `shape_overlap` and Attempt 1 Pass@1 across the `2` live lessons against trunk `0936c9f` (`45.8%` `axes_plot` Pass@1, `0.11` `shape_overlap`). Fail if `axes_plot` Pass@1 is below `80%` or `shape_overlap` exceeds `0.10` per scene.

## PR-05: Run the v4 evaluation batch and apply the stay-or-pivot exit gate

This PR measures Manim v4 end-to-end on the exact v3 benchmark suite and decides whether Manim stays or whether Kindus runs the 3-topic HTML, CSS, KaTeX, and SVG prototype bakeoff. Merge waits for operator review.

- [ ] Depends on: `PR-04`.
- [ ] Review gate: **Operator review required before merge and before choosing stay-on-Manim versus web prototype.**
- [ ] Files edited: `BENCHMARK_REPORT.md`, `decisions.tsv`.
- [ ] One change built:
	- Run the full test suite (`.venv/bin/pytest -v`) and full isolated `.agents/skills/verify/` live pass (`v4_v2_check`) with zero mutations to dev `kindus` tables.
	- Re-run all `10` OpenStax v3 topics plus the `5` paired `RAG-OFF` runs, saving v4 MP4s to `output/videos_h4/` while keeping `output/videos/` and `output/videos_h3/` unchanged.
	- Extract scene-aware steady contact sheets, grade all completed sheets blindly (keeping each `RAG-ON` and `RAG-OFF` pair with one judge), inspect frames from at least `5` MP4s directly with `read_file`, and log the updated report in `BENCHMARK_REPORT.md` and `decisions.tsv`.
- [ ] Visible result: `BENCHMARK_REPORT.md` reports full v4 execution, Pass@1, Zero-Fallback, PRISM, TEB, Element Layout (overall, axes-heavy, and non-axes), EduVis, and paired OpenStax RAG-ON versus RAG-OFF deltas.
- [ ] Unit verification: Run `.venv/bin/pytest -v` and confirm `100%` of tests pass.
- [ ] Live verification: Run the isolated `verify` suite (`launch --run-id v4_v2_check --seed fixture`, `doctor`, live `POST /lessons`, `poll-lesson`, `probe-media`, `rag-search`, `tts-stitch`, and `cleanup`), confirm `runs: []`, and inspect frames from `Area between curves`, `Double-slit`, `Ellipse`, `Titration`, `Torque`, and `Neuron` directly with `read_file`.
- [ ] Perf verification (pre-committed stay-or-pivot kill switch): Compare v4 results against trunk `0936c9f` (`9/10` main exec, `4/5` `RAG-OFF`, `37.1%` Pass@1, `2.67` Element Layout, `1.25` non-axes Layout, `-0.25` RAG-ON Layout delta). Stay on Manim only if all five bars pass:
	- Execution reaches `10` of `10` main videos and `5` of `5` `RAG-OFF` videos.
	- Scene Pass@1 reaches `70%` or higher.
	- Overall Element Layout reaches `3.30` or higher.
	- Non-axes Element Layout reaches `2.50` or higher (up from `1.25`).
	- Paired `RAG-ON` minus `RAG-OFF` keeps Curriculum Alignment at `+0.25` or higher and Element Layout delta at `0.00` or higher.
	If non-axes Element Layout stays below `2.50` or overall Element Layout stays below `3.20`, stop Manim tuning and run a 1-day 3-topic HTML, CSS, KaTeX, and SVG prototype bakeoff (`Double-slit`, `Titration`, and `Torque`) at equal model tier.

## Explicitly cut from this plan

The following items do not earn their place in this pass and must stay out of `PR-01` through `PR-05`.

- Setting `reasoning_effort`, adding `<think>` prose scratchpads, or adding Best-of-N tree search (inflates latency, quota, and CPU load without fixing 2D coordinates).
- Full multi-turn raw script chat history (compact failure ledgers beat repeating 200-line scripts across turns).
- Cross-lesson episodic script retrieval from `jobs` (recreates the off-topic script contamination deleted with `manim_templates` in `8da9d78`).
- Crash-recovery job sweepers (production ops plumbing unrelated to video quality).
- Text-only `two_panel_comparison` and `process_flow` card compilers from [HARNESS_V4_PLAN.md](HARNESS_V4_PLAN.md) Phase 2 (strips visual diagrams into static bullet slides).
- Tools and tool-call lifecycle changes, container sandboxing, and authentication (explicitly deferred by operator scope for this pass).

## Unproven assumptions to watch during execution

- Whether Attempt-3 `gemini-helium` escalation plus multi-attempt failure memory lifts non-axes Element Layout (`Double-slit`, `DNA`, `Torque`, and `Neuron`) from `1.25` to `2.50` or higher stays unproven until `PR-05` grades the rendered MP4s blindly.
- Whether structured OpenStax fact compaction keeps `RAG-ON` Element Layout delta at or above `0.00` while holding Curriculum Alignment at or above `+0.25` stays unproven until `PR-05` completes the paired ablation.
- Whether live `manim` and `manim_layout` introspection in `validator.py` catches `100%` of API crashes without false positives on valid Manim kwargs (`**kwargs` forwarding) stays unproven until `PR-02` runs against the full skeleton and unit suites.
