# How the Kindus agent loop works

The Kindus autonomous agent is a bounded two-level tool-calling loop. It plans a multi-scene STEM lesson, builds each Manim scene in isolation, repairs failures from structured feedback, and stitches the verified clips into one MP4 video. It lives under `kindus_agent/` and runs beside the legacy linear pipeline in `agent.py` and `lesson_runner.py`.

## Why Kindus split planning from scene building

A single loop that plans a lesson and also debugs Manim Python tracebacks fills its context window with code retries. Kindus avoids that failure by running two distinct loops with a strict firewall between them.

```mermaid
flowchart LR
	Caller["API, CLI, or benchmark"] --> Orch["Level 1 LessonOrchestrator"]
	Orch -->|"Goal, OpenStax facts, beat durations"| Worker["Level 2 AgentLoop per scene"]
	Worker -->|"Sanitized status, MP4 path, PRISM counts"| Orch
	Orch --> Stitch["Audio mux and FFmpeg stitch"]
```

Level 1 is `LessonOrchestrator.run` in `kindus_agent/orchestrator.py`. Every caller enters here, including `POST /agent/lessons` in `main.py`, `main` in `agent_cli.py`, and the evaluation runner in `benchmark.py`. The orchestrator runs a plain `while True` tool loop on frontier planner models. Its default budget allows 12 steps, 180,000 tokens, 900 seconds of wall time, and a 24,000-token working context. It owns active OpenStax retrieval, lesson planning, per-beat Kokoro TTS audio synthesis, worker delegation, audio muxing, and final video stitching.

Level 2 is `AgentLoop.run` in `kindus_agent/loop.py`. The orchestrator spawns one `AgentLoop` per scene inside an isolated child `RunSandbox` under `workers/scene_XX`, using a `ThreadPoolExecutor` clamped to at most two concurrent workers. Workers default to a cheaper model with a 16-step limit, a 16,000-token working context, and orchestrator overrides of 220,000 tokens and 420 wall seconds.

Four boundary contracts keep the two levels decoupled.

- **Single upfront RAG grounding.** The orchestrator must call `search_curriculum` before `delegate_scene_worker`, or the tool rejects the call with `grounding_required`. It compacts retrieved OpenStax facts to 3,500 characters in `AgentGoal.curriculum_facts`, and `AgentLoop.run` unregisters `search_curriculum` when those facts are present.
- **Orchestrator-owned audio and beat timing.** When Kokoro TTS is available, the orchestrator synthesizes beat WAV files before spawning the worker. It passes exact beat durations and `target_duration_seconds` into `AgentGoal`. Workers run with `enable_tts=False`, and the orchestrator muxes the finished scene MP4 with the recorded beat timings afterward.
- **Strict context firewall.** `_sanitize_for_orchestrator` strips code fences, `from manim import`, `class GeneratedScene`, `def construct`, and Python tracebacks from worker errors and truncates them to 180 characters. Worker source code never enters the orchestrator's message history.
- **Selective retry with continuity.** `delegate_scene_worker` caches completed scenes in `ctx.completed_scene_results` and accepts `retry_scenes` so failed scenes re-run without re-rendering completed scenes. Each worker receives `style_guide`, `shared_continuity`, `transition_note`, `recommended_primitives`, `total_scenes`, and `prior_scenes`.

## How one scene worker turn runs

Unlike the orchestrator's plain `while True` loop, `AgentLoop` enforces a finite-state machine over `AgentPhase` in `kindus_agent/types.py`. Every transition passes through `advance_phase` and `_PHASE_TRANSITIONS` in `kindus_agent/loop.py`. Any unlisted transition raises `ValueError`, and every legal transition appends to `phase_history`.

Start with the happy path of a single turn.

```mermaid
stateDiagram-v2
	[*] --> INIT
	INIT --> ACTING: start
	ACTING --> OBSERVING: act_complete
	OBSERVING --> ACTING: observe_complete
	OBSERVING --> COMPLETED: complete
	ACTING --> COMPLETED: complete
```

At the top of each iteration, `AgentLoop` checks the step, token, and wall-clock budgets. If budget remains, the loop moves into `ACTING` and sends the current `ContextLedger` messages to `AgentLLMClient.chat_with_tools`.

If the model returns tool calls, the loop moves to `OBSERVING` and runs each call through `ToolRegistry.dispatch` in `kindus_agent/tools/registry.py`. The registry validates JSON against the tool's Pydantic schema, enforces path confinement inside `RunSandbox`, runs the handler, and caps the serialized `ToolObservation` at 2,400 characters and 4,000 bytes. Larger payloads spill to `artifacts/` on disk and return an overflow reference that internal consumers recover with `_recover_overflow_payload`.

Five core worker tools handle scene creation and verification.

1. `get_layout_skeleton` writes a starter template for the scene's visual archetype and marks `skeleton_fetched = True`.
2. `inspect_manim_api` returns helper signatures from `manim_layout.py` and live Manim classes.
3. `compile_axes_plot` deterministically compiles `axes_plot` specs into `compiled_axes_scene.py` without freehand Manim codegen.
4. `render_scene_guarded` checks Python syntax and AST rules via `validator.validate_manim_code`, wraps the scene with `layout_guard.py` using the Python-bound `scene_badge`, and runs Manim in a subprocess. It then parses PRISM layout violations and beat timings, and runs inline Visual QA automatically when `enable_vqa=True` and PRISM violations equal zero.
5. `finish_scene` verifies that the requested video file exists inside the sandbox and registers final `ArtifactRef` entries.

When a turn does not finish the scene, two recovery states sit between `OBSERVING` and the next `ACTING` turn.

```mermaid
stateDiagram-v2
	[*] --> INIT
	INIT --> ACTING: start
	ACTING --> OBSERVING: act_complete
	OBSERVING --> REFLECTING: reflect
	OBSERVING --> COMPACTING: compact
	REFLECTING --> COMPACTING: compact
	REFLECTING --> ACTING: observe_complete
	COMPACTING --> ACTING: observe_complete
	OBSERVING --> ACTING: observe_complete
	OBSERVING --> COMPLETED: complete
	ACTING --> COMPLETED: complete
	ACTING --> FAILED: fail
	ACTING --> BUDGET_EXCEEDED: budget_exceeded
```

## How reflexion and error routing prevent wasted retries

After recording tool observations, `_build_reflexion_note` inspects every observation and converts failures into structured `ReflexionNote` objects with `failure_kind`, `root_cause`, `do_not_repeat`, and `next_action`. If any note is created, the loop enters `REFLECTING`, deduplicates notes into `state.active_reflexions`, and appends one `[REFLEXION]` user message.

`_sanitize_episode_text` scrubs six raw Manim code patterns listed in `_RAW_MANIM_REDACTIONS` and truncates each field to 440 characters. That rule keeps both in-loop reflexions and persisted PostgreSQL episodes declarative rather than pasting brittle code snippets across scenes.

The loop splits every failure kind into two routing buckets in `kindus_agent/loop.py`.

- **`SCHEMA_ERROR_KINDS`** contains `validation_error`, `invalid_json`, `ast_validation`, `unknown_tool`, `path_violation`, and `compile_axes_plot_error`. These mistakes stay on the cheap worker model so syntax and schema bugs do not burn frontier quota.
- **`FRONTIER_ESCALATION_KINDS`** contains `render_runtime`, `render_timeout`, `prism_layout`, `timing_sync`, and `vqa_visual`. These failures allow escalation to stronger models on the next turn.

`_should_use_frontier` caps frontier usage at `max_frontier_calls_per_scene`, which defaults to two. Normal turns stay on `cfg.model`, which is `gemini-3.5-flash-lite` on the Gemini preset. Escalated turns try `gemini-4-hydrogen`, then `gemini-3.8-flash`, then `gemini-3.5-flash-lite`. Non-`axes_plot` scenes also get one proactive frontier call for their first custom Manim script once `skeleton_fetched` is true or `step_index >= 2`.

To prevent infinite retries during frontier outages, `AgentLoopState` counts both `frontier_calls_used` and `frontier_fallback_attempts` against the same cap. If a requested frontier call falls back to the cheap model, the fallback attempt still consumes one escalation slot.

## How context compaction protects KV cache and pinned state

`ContextLedger` in `kindus_agent/context_engine.py` manages the message list for both loops and protects prompt prefix caching.

- **Slot 0 is immutable.** It holds the system prompt and canonically sorted tool schemas hashed as `slot0_sha256`. Both loops verify that hash on every turn and record any drift in `slot0_sha256_drift_count`.
- **Slot 1 holds the task bootstrap.** It is written once per epoch and capped at half of `working_context_tokens` up to 2,000 tokens. `_build_bootstrap_message` splits that cap between valid `[SCENE_TASK]` JSON and `curriculum_facts` so large multi-beat specs never slice JSON syntax or drop OpenStax facts.
- **History is append-only.** Assistant turns, tool observations, `[REFLEXION]` blocks, and one `[BUDGET_WARNING]` at 75 percent of any budget append in order. Ephemeral keyframe images sit at the tail and clear first on compaction.

When estimated tokens reach 70 percent of `working_context_tokens`, the loop enters `COMPACTING` up to `max_compactions` times. Compaction uses two tiers with hysteresis down to 35 percent.

1. **Tier 1 stays in the same epoch.** It clears ephemeral images and keeps the last two turns intact. Older tool payloads above 320 characters shrink to compact summaries under 240 characters plus artifact IDs.
2. **Tier 2 rolls the epoch.** If tokens remain above 35 percent, the ledger increments the epoch, drops older history, and keeps the last two turns. It then rewrites Slot 1 with a validated `[COMPACTION_CHECKPOINT]` JSON payload capped by `_fit_checkpoint_payload` to stay within `low_water` while preserving worker beats, continuity fields, and orchestrator scene progress.

`CompactionCheckpoint` enforces six mandatory `COMPACTION_PINNED_FIELDS` in `kindus_agent/types.py`: `goal_and_constraints`, `shared_continuity`, `verified_artifacts`, `open_work`, `active_reflexions`, and `curriculum_facts`. Compaction cannot drop continuity equations, sandbox file paths, remaining checklist work, `do_not_repeat` rules, or grounded OpenStax facts.

## How completion gates, budgets, and memory close the loop

A scene worker cannot exit cleanly just by emitting text or calling `finish_scene`. Two gates guard completion before the final step `max_steps`.

- **Timing gate.** If spoken beat audio exists and rendered duration falls below 72 percent of `expected_audio_s`, `premature_timing_finish` rejects `finish_scene` and injects a `timing_sync` reflexion note.
- **Visual QA gate.** When `enable_vqa=True`, `premature_vqa_finish` rejects `finish_scene` when `latest_vqa_passed is False`, when the target render has non-zero PRISM violations, or when no Visual QA result exists for that render. When a zero-PRISM render hits a Vision API outage with `passed is None`, a recorded `skipped_reason` for that exact video path, and no prior `passed=False` failure on the same video, `finish_scene` and no-tool-call `vqa_ready` accept completion and record `vqa_skipped_reason` in the scene trace.

If the model stops calling tools, `AgentLoop` checks four conditions before accepting implicit completion. `best_render` must have zero PRISM violations, TTS must be ready when enabled, Visual QA must have passed when enabled, and timing must pass. Otherwise the loop appends a nudge message and stays in `ACTING` until the model acts or hits `max_steps`.

When a scene worker finishes or exhausts its budget, it writes `<scene_label>_trace.json`. When `persist_episode=True`, it also stores a sanitized `EpisodeRecord` in the PostgreSQL `agent_episodes` table via `EpisodicMemory` in `kindus_agent/memory/episodic.py`. Future runs query that table with `recall_episodes`, which packs recalled episodes within 1,200 tokens.

At the lesson level, `LessonOrchestrator` runs two final checks. If the orchestrator hits `budget_exceeded` after every scene in `ctx.scenes` already completed with a video artifact, it deterministically stitches the video and promotes status to `completed`. Conversely, if `finish_lesson` ran while any planned scene is missing or failed, the orchestrator downgrades `completed` to `partial_success` or `failed`.

## Why the loop evolved this way

Git commits and evaluation logs record how each major loop feature solved a specific production failure. Each item below states whether the claim is recorded in the repo, inferred from the diffs, or unrecorded.

- **Moving beyond a fixed linear pipeline.** Recorded in `decisions.tsv` row `eval-h4-10video` from 2026-12-21, the linear workflow in `agent.py` and `lesson_runner.py` failed its exit gate on ten hard OpenStax topics. Non-axes scenes scored 1.50 on Layout, passed on the first attempt 18.8 percent of the time, and caused all 25 PRISM violations. After an adversarial audit in `984164a` rejected an immediate pivot to a Chromium renderer, `kindus_agent/` landed in six staged commits from `2f9a0c1` through `b90bf09` on 2026-12-25 and 2026-12-26. Commit `dee87f6` added `paired_eval` in `benchmark.py` for direct side-by-side comparison. Whether `lesson_runner.py` is scheduled for deletion is unrecorded.
- **Capping and narrowing frontier escalation.** Recorded in `faca89a`, the first escalation design routed every worker step to frontier models after any reflexion note. Commit `0dd8707` replaced blanket escalation with `SCHEMA_ERROR_KINDS`, `FRONTIER_ESCALATION_KINDS`, `max_frontier_calls_per_scene=2`, RPD session exhaustion, and per-model RPM pacing of 13.0 seconds for frontier models and 4.5 seconds for `gemini-3.5-flash-lite`. By inference, blanket escalation spent scarce frontier quota on mechanical JSON and AST mistakes. Commit `6bb459f` stopped spending a frontier call before `get_layout_skeleton`. Commit `99160ec` moved validation errors ahead of the render branch so `render_scene_guarded` schema errors stay off frontier. Commit `68d0d26` added `frontier_fallback_attempts` so failed frontier fallbacks still count against the cap.
- **Cutting wasted turns and fixing placeholder bugs structurally.** Recorded in `BENCHMARK_REPORT.md` at `16467b4`, blind evaluation caught literal `[SCENE_TASK]` badges and mid-lesson equation switching from `x^2 - 4x + 3` to `2x^2 - 8x + 6`. Commits `4452534` and `93d0fe2` bound `scene_badge` in Python on `RunSandbox` and removed it from the LLM schema. Commit `93d0fe2` also folded AST validation into `render_scene_guarded` and unregistered redundant worker `search_curriculum` calls. Commit `6e6c8cf` forwarded `transition_note` and `prior_scenes`. By inference, folding AST validation and skipping worker RAG saved two full LLM turns per scene on workers that had hit `max_steps=16`.
- **Shifting Visual QA and telemetry checks left in `68d0d26`.** Recorded in `BENCHMARK_REPORT.md` at `ee475ac`, earlier agent runs executed with `enable_vqa=False` and trailed workflow by 0.50 `TEB5` and 1.17 `Math` on visual and LaTeX defects invisible to PRISM. Commit `68d0d26` ran `run_keyframe_vqa` directly inside `render_scene_guarded` at `PRISM == 0` and added `premature_vqa_finish`. That commit also doubled LLM timeouts to 90 seconds and 180 seconds, shared `exhausted_models` across batch runs, fixed the `budget_exceeded` auto-stitch path bug, and added the `partial_success` downgrade.
- **Hardening compaction, bootstrap budgets, VQA outages, and telemetry in `be9ff4b` through `dcd4d09`.** Recorded in commits `be9ff4b` through `dcd4d09`, six targeted fixes plus a review-hardening pass capped Tier-2 Slot 1 JSON via `_fit_checkpoint_payload`, restored worker beats and orchestrator scene progress inside `_build_checkpoint`, split `[SCENE_TASK]` and `curriculum_facts` bootstrap budgets, added per-path VQA outage bypass in `finish_scene`, cached per-model `_strip_strict_fields` mode in `AgentLLMClient`, and exposed token-weighted `worker_kv_cache_hit_ratio` in `benchmark.py`.
- **Initial tuning constants remain unrecorded.** Recorded commits `7deb32b` and `4452534` explain later budget raises for beat sync and sequential runs. No recorded experiment explains the initial choices for `max_steps=16`, working context limits of 16,000 and 24,000 tokens, or the 70 percent and 35 percent compaction watermarks.

## Known tradeoffs and open tensions

The latest evaluation in `BENCHMARK_REPORT.md` at `17eab2e` and the code in `kindus_agent/` expose four active engineering tensions.

- **Quality gains versus wall time.** Recorded in `BENCHMARK_REPORT.md` at `17eab2e`, the four topics regenerated at `68d0d26` beat workflow at 3.65 versus 3.55 `TEB5` and 4.00 versus 3.75 `Math` with zero PRISM violations. Those runs still took 611 to 1,948 seconds per video. `10_enzyme_activation` hit `budget_exceeded` twice after finishing two of three scenes and produced no MP4 because orchestrator auto-stitch triggers only when every scene completed.
- **Timeout cooldown gap in `AgentLLMClient`.** Recorded in `kindus_agent/llm_client.py`, failure cooldowns key on `(role_label, candidate)`, require `streak >= 2`, and expire after 60 seconds. Because a single frontier timeout takes 180 seconds, cooldowns can expire before the next turn and allow repeated frontier timeouts to burn half the wall budget.
- **Concurrency design versus API rate limits.** Recorded in `11ef372` and `BENCHMARK_REPORT.md` at `17eab2e`, `LessonOrchestrator` supports two concurrent scene workers, yet `benchmark.py` serializes to `--max-concurrency 1` and `main.py` serializes top-level jobs with a semaphore. Even serialized batches logged heavy upstream HTTP 503 errors and timeouts.
- **KV-cache stability versus model switching.** Recorded in `BENCHMARK_REPORT.md` at `ee475ac`, three of six `16467b4` topics measured orchestrator `kv_cache_hit_ratio = 0.0` despite zero Slot 0 drift. Commits `ad6d06e` and `dcd4d09` added token-weighted `worker_kv_cache_hit_ratio` in `benchmark.py`, yet live worker hit rates remain unmeasured and mid-run frontier escalation, fallback switching, and Tier 2 Slot 1 rewrites still break provider prefix caches.
