# Harness v3 implementation plan

Harness v3 fixes four failure modes exposed by the Harness 2.0 audit without altering [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). This plan fixes SDK retry ownership, adds late-hold scene-aware contact sheets, compiles `axes_plot` scenes deterministically from typed JSON, and constrains Stage A example complexity without truncating textbook equations.

## Locked decisions

Four engineering rules bound every change in this plan.

- **Preserve prior planning docs.** Leave [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) unchanged as the completed record for Phases 1 through 4.
- **Keep high reasoning on planners.** Leave `reasoning_effort` unset for `gemini-4-hydrogen` and `gemini-3.8-flash` so both models run at their default high reasoning setting. Do not pass `"medium"` or `"low"` for `reasoning_effort`.
- **Reserve 20-request-per-day models for planning.** Route all Stage B generation, Stage B repairs, and Visual QA to `gemini-3.5-flash-lite` (`500` daily requests). Reserve `gemini-4-hydrogen` and `gemini-3.8-flash` exclusively for Stage A planning (`40` daily requests combined).
- **Replace optional layout prompts with deterministic compilation.** Do not add extra optional helper hints to `SYSTEM_PROMPT`. Compile `axes_plot` scenes in Python from a typed `AxesPlotSpec` JSON contract and keep retrieved OpenStax equations untruncated.
- **Grade evaluations blindly without judge API spend.** Evaluate contact sheets with blinded `antigravity-flash` subagents using the rubrics in [judge.py](judge.py).

## Verified baseline and audit findings at commit `0ee34ae`

Every figure below comes directly from repository inspection, local `kindus` PostgreSQL, and the Harness 2.0 logs and benchmark reports at commit `0ee34ae`.

- Git HEAD sits at commit `0ee34ae`.
- Running `.venv/bin/pytest -v` passes all `67` unit and integration tests.
- Local `kindus` PostgreSQL stores `9,681` OpenStax chunks across `9` textbooks with `embedding_signature` set to `local:BAAI/bge-base-en-v1.5:768`.
- The Harness 2.0 batch (`10` videos across `33` scenes plus `4` paired `RAG-OFF` renders) achieved `100.0%` video execution, `30.3%` (`10` of `33`) scene Pass@1, `63.6%` (`21` of `33`) scene zero-fallback, and `93.9%` (`31` of `33`) Visual QA.
- Blinded `antigravity-flash` grading scored `2.88` Visual Alignment, `3.34` TEB (`2.50` Element Layout, `3.90` Accuracy, `3.20` Depth), `3.23` EduVisBench, and `3.67` Curriculum Overall.
- Distributional inspection of all `106` PRISM issues showed `ParametricFunction` (`44`), `NumberLine` (`19`), `Layout leakage` (`11`), `RoundedRectangle` (`9`), `Arrow` (`8`), `Line` (`5`), `Out-of-bounds` (`4`), `Overlapping` (`3`), and `Circle` (`3`).
- Two scenes (`Putting A, B, and C Together` with `24` issues and `Ribosome Binding and Initiation` with `18` issues) generated `40%` of all `106` violations. `layout_guard.py` incremented `prism_counts` on every `self.wait()` and `tear_down`, counting each static collided label multiple times.
- Steady-frame quartile sampling in `_pick_steady_timestamps` bunched Panels 2 and 3 within `2` to `4` seconds (`[0.29, 0.55, 0.66, 0.98]` on DNA Transcription and `[0.27, 0.57, 0.64, 0.97]` on Le Chatelier), skipping scenes and capturing early `wait()` frames before climax diagrams finished.
- Word counts from `format_curriculum_context` averaged `742.0` words in Harness 1.0 (where `RAG-ON` won by `+0.83` Curriculum and `+0.88` Visual Pedagogy) and `753.5` words in Harness 2.0 (where `RAG-ON` lost by `-0.50` Curriculum and `-1.00` Visual Pedagogy). On `Areas between Curves`, `RAG-ON` picked irrational `±sqrt(3)` bounds from the text whereas `RAG-OFF` picked clean integers `(1, 2)` and `(4, 5)`.
- Across `14` Harness 2.0 renders, `gemini-4-hydrogen` succeeded `2` times (`7` timeouts at `25` seconds, `4` `503` errors, and `2` `429` errors). The `gemini-3.8-flash` planner succeeded `1` time (`1` timeout, `1` `503`, `10` `429`), and `gemini-3.8-flash` repairs succeeded `0` of `46` times (`5` timeouts, `6` `503`, `35` `429`).
- `ManimAgent.__init__` in [agent.py](agent.py) currently passes `max_retries=1` to `OpenAI(...)`, which silently fires a second HTTP request after each timeout and doubles wasted quota.

Run these commands from the repository root to verify the baseline state.

```bash
	git rev-parse --short HEAD
	.venv/bin/pytest -v
	set -a && . ./.env && set +a
	psql "$DATABASE_URL" -tAc "SELECT count(*) FROM curriculum_chunks"
```

## Phase 1: Retry ownership, repair routing, circuit breaker, and measured timeouts

Update [agent.py](agent.py) so timeouts never fire hidden SDK retries, Stage B repairs use `gemini-3.5-flash-lite`, exhausted tiers trip immediately, and final planner timeouts match measured server latency.

1. Set `max_retries=0` inside `OpenAI(...)` in `ManimAgent.__init__` in [agent.py](agent.py).
2. Set `default_repair_model` to `"gemini-3.5-flash-lite"` inside `PROVIDER_PRESETS["gemini"]`. Keep `default_planner_model` as `"gemini-4-hydrogen"` and `default_planner_fallback_model` as `"gemini-3.8-flash"`.
3. Keep `reasoning_effort` unset on all requests so both planning tiers preserve high reasoning.
4. Add an in-process cooldown tracker (`_MODEL_COOLDOWN_UNTIL: dict[str, float]`) and consecutive failure counter inside `_complete_with_fallback`. Trip a `600`-second cooldown immediately after `1` `RateLimitError` (`429`), or after `2` consecutive `InternalServerError` (`503`) or `APITimeoutError` failures. Skip cooled-down non-final tiers in `0` milliseconds.
5. Expose env-configurable planner timeouts (`PLANNER_PRIMARY_TIMEOUT` defaulting to `75.0` seconds for `gemini-4-hydrogen`, `PLANNER_FALLBACK_TIMEOUT` defaulting to `60.0` seconds for `gemini-3.8-flash`, and `45.0` seconds with `4` retries for `gemini-3.5-flash-lite`).
6. After the Pacific midnight quota reset, run a `2`-call latency probe (`timeout=120.0`, `max_retries=0`) against `gemini-4-hydrogen` and `gemini-3.8-flash` on a real Stage A storyboard prompt. Set final default timeouts between `60.0` and `90.0` seconds based on those measurements before launching full batches.
7. Update [tests/unit/test_agent.py](tests/unit/test_agent.py) to verify `max_retries=0`, `"gemini-3.5-flash-lite"` repair routing, per-tier timeout overrides, and immediate `429` plus `2`-strike `503` cooldown skipping.

Run the agent unit tests to verify Phase 1.

```bash
	.venv/bin/pytest -v tests/unit/test_agent.py
```

## Phase 2: Late-hold scene-aware contact-sheet extraction

Update [schemas.py](schemas.py), [lesson_runner.py](lesson_runner.py), [main.py](main.py), and [visual_qa.py](visual_qa.py) to sample late hold frames per scene without relying on pixel-threshold scene-cut detection.

1. Add `scene_durations: list[float] = Field(default_factory=list)` to `LessonExecutionResult` in [lesson_runner.py](lesson_runner.py) and `LessonStatusResponse` in [schemas.py](schemas.py).
2. Record each muxed or rendered clip duration using `probe_mp4` inside `execute_lesson_scenes` in [lesson_runner.py](lesson_runner.py), and persist `scene_durations` inside `run_lesson_job` in [main.py](main.py).
3. Add `scene_durations: list[float] | None = None` to `_pick_steady_timestamps` and `extract_contact_sheet` in [visual_qa.py](visual_qa.py). Do not add FFmpeg `select='gt(scene,0.30)'` cut detection because dark `#0F172A` canvases suppress pixel-delta scores across scene cuts.
4. When `scene_durations` is provided, sample the late steady hold (`70%` to `95%` of each scene window) using minimum inter-frame motion and foreground richness. Map `4`-scene lessons to `1` late hold per scene. Map `3`-scene lessons to Scene 1 late hold, Scene 2 late hold, Scene 3 mid hold (`45%` to `65%`), and Scene 3 final hold (`80%` to `96%`).
5. When `scene_durations` is `None` (standalone single-scene Visual QA in [renderer.py](renderer.py) or unannotated MP4s), scan four non-overlapping late-biased quartile bands (`[0.15, 0.30]`, `[0.40, 0.55]`, `[0.65, 0.80]`, `[0.85, 0.96]`) so adjacent keyframes never collapse within `2` seconds of each other.
6. Add integration tests in [tests/integration/test_media_stitch_tts.py](tests/integration/test_media_stitch_tts.py) proving that `scene_durations=[3.0, 3.0, 3.0, 3.0]` yields one late timestamp inside each `3.0`-second window and that `scene_durations=None` spreads timestamps across the four separated quartile bands.

Run the media integration tests to verify Phase 2.

```bash
	.venv/bin/pytest -v tests/integration/test_media_stitch_tts.py
```

## Phase 3: Deduplicated PRISM counts and deterministic axes compilation

Update [layout_guard.py](layout_guard.py), [schemas.py](schemas.py), [manim_layout.py](manim_layout.py), [lesson_runner.py](lesson_runner.py), [agent.py](agent.py), and create `scene_compiler.py` so `axes_plot` scenes stop guessing curve, tick, and border coordinates.

1. Update `_check_layout` and `tear_down` in [layout_guard.py](layout_guard.py) to deduplicate `prism_counts` by unique `(category, text_snippet, target_type)` per scene render instead of incrementing counters again on every `self.wait()`. Keep per-checkpoint location details in `violations`.
2. Add `make_labeled_axes(...)` to [manim_layout.py](manim_layout.py) so `Axes` titles and numeric tick `Text` objects are placed outside axis strokes with `z_index=10`.
3. Add a typed `AxesPlotSpec` schema to [schemas.py](schemas.py) (`title`, `x_range`, `y_range`, `x_label`, `y_label`, `x_ticks`, `y_ticks`, `curves`, `points`, `shaded_between`, `equation_box`, `captions`).
4. Create `scene_compiler.py` implementing `compile_axes_plot_scene(spec: AxesPlotSpec) -> str`. Build complete Manim Community Python code using `manim_layout.py` primitives (`make_title`, `make_labeled_axes`, `CaptionManager`, `make_equation_box`, `fit_to_stage`, and `place_label_with_clearance` with `[axes, *curves, *dots, *ticks]` passed automatically as obstacles).
5. Update `execute_lesson_scenes` in [lesson_runner.py](lesson_runner.py) so scenes with `visual_archetype == "axes_plot"` request an `AxesPlotSpec` JSON object from Stage B (retried once on schema failure), compile it deterministically with `compile_axes_plot_scene`, and pass the compiled script through `validator.py`, `layout_guard.py`, and `visual_qa.py`. Fall back to raw Manim code generation only if spec validation fails twice.
6. Update `REPAIR_SYSTEM_PROMPT` in [agent.py](agent.py) so any `Layout leakage` violation on a `RoundedRectangle` wraps text inside `make_card` or `make_equation_box`.
7. Add unit tests in [tests/unit/test_scene_compiler.py](tests/unit/test_scene_compiler.py) verifying AST validity via `validate_manim_code` and `0` `layout_guard` violations for multi-curve, shaded-area, and ticked `AxesPlotSpec` fixtures, plus deduplication tests in [tests/integration/test_layout_guard_manim.py](tests/integration/test_layout_guard_manim.py).

Run the compiler, layout, and guard tests to verify Phase 3.

```bash
	.venv/bin/pytest -v tests/unit/test_scene_compiler.py tests/unit/test_manim_layout.py tests/integration/test_layout_guard_manim.py
```

## Phase 4: Planner complexity guardrails without RAG truncation

Keep OpenStax equations untruncated in `format_curriculum_context` while guiding Stage A to produce clean, bounded worked examples that `gemini-3.5-flash-lite` renders cleanly.

1. Keep `format_curriculum_context` in [agent.py](agent.py) intact with no `400`-word truncation so equations and physical constants remain complete.
2. Update `STORYBOARD_SYSTEM_PROMPT` in [agent.py](agent.py) with three planning constraints. Default to `3` scenes and add a `4`th scene only when distinct physical stages require one. Cap each scene at `4` labeled visual elements in the center stage. Prefer clean small integer worked examples in `shared_continuity` (such as intersections `(2, 1)` or `(4, -1)` instead of `±sqrt(3)`) unless the textbook question specifies exact constants.
3. Update [tests/unit/test_agent.py](tests/unit/test_agent.py) to verify that `STORYBOARD_SYSTEM_PROMPT` includes the `3`-scene default, the `4`-element cap, and clean integer continuity guidance, and that `format_curriculum_context` preserves full equations across `800`-word chunk inputs.

Run the agent unit tests to verify Phase 4.

```bash
	.venv/bin/pytest -v tests/unit/test_agent.py
```

## Final verification and Harness v3 evaluation gate

Execute all checks in sequence before running the Harness v3 evaluation batch.

1. Run the full `pytest` suite and verify all unit and integration tests pass without touching dev `kindus` tables.

```bash
	.venv/bin/pytest -v
```

2. Run the `verify` skill against an isolated database cloned from the `9,681`-chunk OpenStax corpus (`control-kindus launch --run-id harness_v3 --seed clone`, `doctor`, live `POST /lessons` covering an `axes_plot` topic, `poll-lesson`, `probe-media`, and `cleanup`).
3. Wait for the Pacific midnight quota reset, run the `2`-call planner latency probe from Phase 1 step 6, and lock final `gemini-4-hydrogen` and `gemini-3.8-flash` timeouts.
4. Generate the `10`-video Harness v3 batch (`2` regression anchors plus `8` OpenStax edge cases) and `4` paired `RAG-OFF` renders, extract late-hold scene-aware contact sheets with recorded `scene_durations`, and score all `14` sheets blindly using `antigravity-flash`.
5. Confirm all five exit criteria in the updated [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).
   - Every contact sheet shows all scenes (`0` skipped scenes and `0` premature blank hold frames).
   - `gemini-4-hydrogen` and `gemini-3.8-flash` complete Stage A planning without premature SDK retries or wasted `429` probes.
   - Deduplicated `axes_plot` `shape_overlap` drops by at least `70%` relative to raw non-compiled `axes_plot` scenes.
   - `Element Layout` reaches `3.20` or higher (up from `2.50`).
   - Paired `RAG-ON` versus `RAG-OFF` `Curriculum Overall` delta returns to `>= 0.00` (reversing the `-0.50` regression).
