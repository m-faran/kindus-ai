# Kindus v4 implementation plan

This plan fixes the five failure classes from the v3 evaluation at commit `0936c9f`. It leaves [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) and [HARNESS_V3_PLAN.md](HARNESS_V3_PLAN.md) unchanged.

## Verified baseline at commit `0936c9f`

Every figure below comes from commit `0936c9f` and [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).

- Running `.venv/bin/pytest --collect-only -q` collects `80` tests across the unit and integration suites.
- The v3 batch rendered `9` of `10` main videos (`34` of `35` scenes) and `4` of `5` paired `RAG-OFF` videos.
- Both arms of `Area between curves` failed in Scene 3 (`two_panel_comparison`) because `gemini-3.5-flash-lite` generated `Polygon(..., bottom_curve=...)` and `axes.get_under_graph(..., x_range=...)`.
- Scene 3 of `main_05_biology_g11` crashed once with `NameError` on `GrowFromBottom`.
- Deduplicated PRISM totals fell from `106` to `47`, and `shape_overlap` fell from `88` to `31`.
- Compiled `axes_plot` scenes (`n=18`) averaged `0.11` `shape_overlap` per scene, while non-axes raw scenes (`n=17`) averaged `1.71` per scene.
- `Element Layout` reached `2.67`, missing the `3.20` goal. Heavy `axes_plot` topics averaged `3.80`, and non-axes topics (`main_04`, `main_05`, `main_09`, and `main_10`) averaged `1.25`.
- `main_07_math_g10` (Ellipse) emitted only the upper curve `3 * sqrt(max(0.0, 1.0 - (x**2 / 25.0)))` because `AxesPlotSpec` nudges models toward single `y = f(x)` functions.
- `main_08_chemistry_g10` (Titration) plotted the equivalence dot at `(25.0, 8.72)` while its curve formula evaluated to `7.545` at `x = 25.0`.
- Across `182` API calls, the batch logged zero `429` errors. However, `gemini-4-hydrogen` failed `7` of `7` calls with `503`, and `gemini-3.5-flash-lite` failed `42` Stage B calls with `503`.

Run these commands from the repository root to verify the baseline.

```bash
	git rev-parse --short HEAD
	.venv/bin/pytest -q
```

## Phase 1: Ban hallucinated Manim APIs in the AST validator

Stop recurring crashes before Manim runs by rejecting invalid names and keyword arguments in [validator.py](validator.py).

1. Add `GrowFromBottom` to `BANNED_CALL_NAMES` in [validator.py](validator.py). Return a message naming `GrowFromEdge(mobject, DOWN)` as the replacement.
2. Add `get_under_graph` to `BANNED_ATTR_NAMES` in [validator.py](validator.py). Return a message naming `axes.get_area(curve, x_range=[a, b])` as the replacement.
3. Add a call-node check in `validate_manim_code` that rejects the keyword argument `bottom_curve` on `Polygon` calls. Return a message directing the model to pass vertices or call `axes.get_area(...)`.
4. Add unit tests in [tests/unit/test_validator.py](tests/unit/test_validator.py) confirming all three hallucinations return `valid=False` with exact fix hints.

Run the validator tests to confirm Phase 1.

```bash
	.venv/bin/pytest -v tests/unit/test_validator.py
```

## Phase 2: Compile `two_panel_comparison` and `process_flow` scenes

Replace raw Manim coordinate guessing for card and step layouts with typed JSON specs compiled by [scene_compiler.py](scene_compiler.py). This mirrors the existing `AxesPlotSpec` path that lifted `axes_plot` layout scores to `3.80`.

1. Add `ComparisonPanelSpec`, `TwoPanelComparisonSpec`, `ProcessStepSpec`, and `ProcessFlowSpec` to [schemas.py](schemas.py). Cap each panel or step at short bounded text lengths and at most `4` items.
2. Add `compile_two_panel_scene(spec: TwoPanelComparisonSpec) -> str` and `compile_process_flow_scene(spec: ProcessFlowSpec) -> str` to [scene_compiler.py](scene_compiler.py). Build output strictly from `make_title`, `make_card`, `make_equation_box`, `layout_two_panels`, `layout_flow_row`, `fit_to_stage`, and `CaptionManager` in [manim_layout.py](manim_layout.py).
3. Add `generate_two_panel_spec` and `generate_process_flow_spec` to `ManimAgent` in [agent.py](agent.py), routing both through `self.config.model` (`gemini-3.5-flash-lite`) with `max_attempts=2`.
4. Update `execute_lesson_scenes` in [lesson_runner.py](lesson_runner.py) to compile `two_panel_comparison` and `process_flow` scenes through the new compilers before calling `render_with_self_healing(..., initial_code=...)`. Fall back to raw Manim generation only if JSON validation fails twice.
5. Add unit and render tests in [tests/unit/test_scene_compiler.py](tests/unit/test_scene_compiler.py) and [tests/unit/test_agent.py](tests/unit/test_agent.py) verifying AST validity and zero `layout_guard` violations on comparison and flow fixtures.

Run the compiler and agent tests to confirm Phase 2.

```bash
	.venv/bin/pytest -v tests/unit/test_scene_compiler.py tests/unit/test_agent.py
```

## Phase 3: Support closed curves and point residuals in `AxesPlotSpec`

Fix the half-ellipse and fake-point bugs found on `main_07_math_g10` and `main_08_chemistry_g10` without widening raw Manim freedom.

1. Add an optional `mirror_y: bool = False` field (or an optional `ParametricCurveSpec` with `x_expr`, `y_expr`, `t_min`, and `t_max` validated by `validate_safe_math_expr`) to `PlotCurveSpec` in [schemas.py](schemas.py). When `mirror_y` is `True`, compile both the upper branch and the negated lower branch in `compile_axes_plot_scene` so ellipses, circles, and hyperbolas draw both halves.
2. Add an optional `curve_index: int | None = None` field to `PlotPointSpec` in [schemas.py](schemas.py). When `curve_index` is set, validate inside `_validate_axes_spec` that `abs(eval_safe_math_expr(curve.expr, pt.x) - pt.y)` stays within `max(0.15, 0.08 * (y_hi - y_lo))`. Leave points with `curve_index=None` unchecked so foci like `(4, 0)` remain valid.
3. Update `AXES_PLOT_SPEC_SYSTEM_PROMPT` in [agent.py](agent.py) to document `mirror_y` for closed symmetric curves and `curve_index` for points that must lie on a plotted curve.
4. Add unit tests in [tests/unit/test_scene_compiler.py](tests/unit/test_scene_compiler.py) verifying a full ellipse (`x^2/25 + y^2/9 = 1`) renders both halves with zero `layout_guard` violations and that a mismatched titration point (`y=8.72` against a curve at `7.545`) raises `ValidationError`.

Run the compiler tests to confirm Phase 3.

```bash
	.venv/bin/pytest -v tests/unit/test_scene_compiler.py
```

## Phase 4: Tighten non-axes layout bounds and Stage B `503` backoff

Address the remaining raw geometry collisions (`main_04_physics_g12` and `main_09_physics_g12`) and reduce transient Stage B `503` failures.

1. Update `_check_layout` in [layout_guard.py](layout_guard.py) so any shape or line crossing the title zone (`y >= 2.8`) or the caption zone (`y <= -2.7`) records a `layout_issues` entry and fails the layout rank check.
2. Remove the `and not isinstance(mob, DashedLine)` exclusion in `_collect_scene_items` in [layout_guard.py](layout_guard.py) so dashed lever-arm and projection lines follow the same line collision check as solid lines.
3. Update `SYSTEM_PROMPT` in [agent.py](agent.py) and the `geometric_diagram` and `particle_motion` skeletons in [templates/layout_skeletons.py](templates/layout_skeletons.py) to wrap custom diagrams in `fit_to_stage` and use `make_labeled_axes` for coordinate plots.
4. Raise Stage B retry backoff in `_complete` in [agent.py](agent.py) for `503` `APIStatusError` responses from `min(30.0, (2 ** attempt) + random.uniform(0.2, 0.8))` to capped exponential backoff with wider jitter (`min(45.0, (2 ** attempt) * 1.5 + random.uniform(0.5, 2.0))`) and allow `max_retries=5` on the final `gemini-3.5-flash-lite` tier.
5. Add tests in [tests/integration/test_layout_guard_manim.py](tests/integration/test_layout_guard_manim.py) and [tests/unit/test_agent.py](tests/unit/test_agent.py) confirming title-zone line crossings are flagged and Stage B `503` retries back off with jitter.

Run the layout guard and agent tests to confirm Phase 4.

```bash
	.venv/bin/pytest -v tests/integration/test_layout_guard_manim.py tests/unit/test_agent.py
```

## Verification and v4 evaluation gate

Complete every check below before updating [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).

1. Run the full test suite and verify every test passes with no edits to dev `kindus` tables.

```bash
	.venv/bin/pytest -v
```

2. Run the `verify` skill end-to-end against an isolated database (`control-kindus launch --run-id v4_check --seed fixture`, `doctor`, live `POST /lessons`, `poll-lesson`, `probe-media`, and `cleanup`).
3. Re-run the `10` v3 topics (including the failed `Area between curves` topic and the `4` low-layout non-axes topics) plus the `5` paired `RAG-OFF` runs. Keep `output/videos/` and `output/videos_h3/` unchanged and save v4 outputs separately.
4. Extract scene-aware late-hold contact sheets and grade all completed sheets blindly with `antigravity-flash` subagents (`cross_family=False`), keeping each `RAG-ON` and `RAG-OFF` pair with one judge.
5. Confirm all five exit criteria in the updated report.
	- Video execution reaches `10` of `10` main videos and `5` of `5` `RAG-OFF` videos (`0` `Polygon bottom_curve=`, `get_under_graph`, or `GrowFromBottom` crashes).
	- `Element Layout` reaches `3.20` or higher on the main batch (up from `2.67`).
	- Non-axes `shape_overlap` drops by at least `50%` from `1.71` per scene.
	- `main_07` (Ellipse) draws both upper and lower halves, and `main_08` (Titration) keeps plotted curve points within tolerance.
	- Paired `RAG-ON` minus `RAG-OFF` `Curriculum Overall` delta stays at `0.00` or higher.

## Out of scope for this plan

Three observability gaps surfaced during `/maintain-verification-skill` are tracked separately from these five fixes.

- `main.py` records the configured primary `config.planner_model` on `jobs.planner_model` instead of the fallback tier that succeeded.
- `benchmark.py` logs `planner_cfg.model` instead of `planner_cfg.planner_model` inside `run_teb` and `run_rag_ablation`, and `judge.py` does not pass `scene_durations` to `extract_contact_sheet`.
- `eval.py` hardcodes the `Pass@3` table header even when `--max-attempts` is not `3`, and Vision prompts in `judge.py` and `visual_qa.py` still state `20%, 45%, 70%, 90%`.
