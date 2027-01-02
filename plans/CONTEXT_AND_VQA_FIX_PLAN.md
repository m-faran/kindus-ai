# Context engineering and Visual QA outage fix plan

This plan fixes six targeted issues in `kindus_agent/` and `benchmark.py` without adding new branches or changing the three-branch repository layout. Every unit lands sequentially as one verifiable commit directly on `main`, starting with a failing test before each fix. No code changes are made until you approve execution.

## Summary of changes and landing order

1. `FIX-01` adds a structured JSON token cap to Tier-2 Slot 1 in `kindus_agent/context_engine.py`.
2. `FIX-02` preserves missing worker and orchestrator task fields inside Tier-2 `_build_checkpoint` in `kindus_agent/loop.py` and `kindus_agent/orchestrator.py`.
3. `FIX-03` gives `[SCENE_TASK]` and `curriculum_facts` separate token budgets in `_build_bootstrap_message` inside `kindus_agent/loop.py`.
4. `FIX-04` stops `premature_vqa_finish` in `kindus_agent/loop.py` from trapping zero-PRISM scenes when Visual QA returns `passed=None` with a `skipped_reason` outage.
5. `FIX-05` caches per-model `_strip_strict_fields` mode in `kindus_agent/llm_client.py`.
6. `FIX-06` exposes token-weighted worker `kv_cache_hit_ratio` in `kindus_agent/loop.py`, `kindus_agent/orchestrator.py`, and `benchmark.py`.

## Dependency graph and file ownership

```mermaid
flowchart LR
	F1["FIX-01 Tier-2 Slot 1 cap"] --> F2["FIX-02 Checkpoint task fields"]
	F2 --> F3["FIX-03 Bootstrap split budgets"]
	F3 --> F4["FIX-04 VQA outage finish gate"]
	F4 --> F6["FIX-06 Worker KV cache telemetry"]
	F5["FIX-05 LLM strict-strip cache"]
```

| Unit | Depends on | Branch policy | Files allowed to touch | Review gate |
| --- | --- | --- | --- | --- |
| `FIX-01` | None | Commit on `main` | `kindus_agent/context_engine.py`, `tests/unit/test_agent_context_engine.py` | Standard |
| `FIX-02` | `FIX-01` | Commit on `main` | `kindus_agent/loop.py`, `kindus_agent/orchestrator.py`, `tests/unit/test_agent_loop.py`, `tests/unit/test_agent_orchestrator.py` | Standard |
| `FIX-03` | `FIX-02` | Commit on `main` | `kindus_agent/loop.py`, `tests/unit/test_agent_loop.py` | Standard |
| `FIX-04` | `FIX-03` | Commit on `main` | `kindus_agent/loop.py`, `tests/unit/test_agent_loop.py` | Operator review required |
| `FIX-05` | None | Commit on `main` | `kindus_agent/llm_client.py`, `tests/unit/test_agent_llm_client.py` | Standard |
| `FIX-06` | `FIX-04` | Commit on `main` | `kindus_agent/loop.py`, `kindus_agent/orchestrator.py`, `benchmark.py`, `tests/unit/test_agent_loop.py`, `tests/unit/test_agent_orchestrator.py`, `tests/unit/test_benchmarks.py` | Standard |

`FIX-01` lands before `FIX-02` so expanding Tier-2 checkpoints can never push Slot 1 above `low_water`. `FIX-05` touches only `llm_client.py` and can land at any point in the sequence. `FIX-04` changes the completion policy when Visual QA is unavailable, so it waits for operator review before landing.

## Unit FIX-01 Cap Tier-2 Slot 1 checkpoint JSON

- [x] **Depends on.** None.
- [x] **Files edited.** `kindus_agent/context_engine.py`, `tests/unit/test_agent_context_engine.py`.
- [x] **Data shape and one change.** Add a pure helper `_fit_checkpoint_payload(payload: dict[str, Any], max_tokens: int) -> dict[str, Any]` inside `kindus_agent/context_engine.py` and call it before building `self._slot1_message` in `ContextLedger.compact`. Compute `slot1_budget = min(self.bootstrap_max_tokens, max(256, low_water // 2))`. When `_canonical_json(payload)` exceeds `slot1_budget`, trim bulky inner values in deterministic priority order: older `curriculum_facts` strings, verbose `verified_artifacts` summaries, older `active_reflexions` entries, and long string fields inside `goal_and_constraints`. Never delete any top-level key in `COMPACTION_PINNED_FIELDS` and never slice raw JSON text.
- [x] **Visible result.** Tier-2 compaction always writes valid JSON after `[COMPACTION_CHECKPOINT epoch=N]`, keeps `dropped_pinned_fields == []`, and keeps Slot 1 inside `slot1_budget` so `tokens_after <= low_water` holds even with rich checkpoints.
- [x] **Unit verification.** Add a failing test in `tests/unit/test_agent_context_engine.py` with oversized `curriculum_facts`, `verified_artifacts`, and `goal_and_constraints` inside a Tier-2 rollover, then run `.venv/bin/pytest tests/unit/test_agent_context_engine.py` until green.
- [x] **Live verification.** Run a local Python probe using `ContextLedger` with a real 16,000-token worker budget and a large 4-beat `CompactionCheckpoint`. Confirm `json.loads` succeeds on Slot 1, all six pinned keys exist, and `ledger.needs_compaction()` returns `False` immediately after compaction.
- [x] **Perf and counter check.** Metric is post-compaction token ratio `tokens_after / working_context_tokens`. Measure baseline before the edit on an oversized checkpoint that currently exceeds `low_water` of `0.35`. Fail the unit if `tokens_after` exceeds `low_water` or if `compact()` takes more than 50 ms.

## Unit FIX-02 Preserve task and plan fields in Tier-2 checkpoints

- [x] **Depends on.** `FIX-01`.
- [x] **Files edited.** `kindus_agent/loop.py`, `kindus_agent/orchestrator.py`, `tests/unit/test_agent_loop.py`, `tests/unit/test_agent_orchestrator.py`.
- [x] **Data shape and one change.** Keep `CompactionCheckpoint` with `extra="forbid"` and all six `COMPACTION_PINNED_FIELDS` unchanged. In `kindus_agent/loop.py` `_build_checkpoint`, populate `goal_and_constraints` with the missing `AgentGoal` fields: `scene_label`, `visual_instructions`, `caption_summary`, `narration_script`, `beats`, `target_duration_seconds`, `transition_note`, `recommended_primitives`, `prior_scenes`, and `total_scenes`. In `kindus_agent/orchestrator.py` `_build_checkpoint`, populate `goal_and_constraints` with `lesson_topic`, `rag_queries_count`, `rag_filter_tiers`, `planned_scene_numbers`, compact `planned_specs`, compact `completed_scenes` containing `scene_number`, `status`, `video_path`, and sanitized summary, and `latest_stitched_path`.
- [x] **Visible result.** After a Tier-2 epoch rollover, a scene worker retains its exact `beats` durations and continuity rules, and the orchestrator retains which scenes finished and which scenes need retry.
- [x] **Unit verification.** Add failing tests in `tests/unit/test_agent_loop.py` and `tests/unit/test_agent_orchestrator.py` that force Tier-2 compaction and assert every listed field survives in `messages[1]["content"]` JSON. Run `.venv/bin/pytest tests/unit/test_agent_loop.py tests/unit/test_agent_orchestrator.py`.
- [x] **Live verification.** Drive a multi-turn mocked worker and orchestrator run through `AgentLoop.run` and `LessonOrchestrator.run` with low `working_context_tokens` to trigger real Tier-2 rollover mid-run. Confirm the next LLM request payload still contains `beats`, `target_duration_seconds`, and `completed_scenes`.
- [x] **Perf and counter check.** Metric is `compaction_events` count and `slot0_sha256_drift_count` during the forced-compaction run. Baseline on `main` loses all 10 worker fields on rollover. Fail the unit if `slot0_sha256_drift_count > 0` or if back-to-back compactions occur on consecutive turns.

## Unit FIX-03 Separate bootstrap budgets for scene task and curriculum facts

- [x] **Depends on.** `FIX-02`.
- [x] **Files edited.** `kindus_agent/loop.py`, `tests/unit/test_agent_loop.py`.
- [x] **Data shape and one change.** Update `_build_bootstrap_message` in `kindus_agent/loop.py` to accept `bootstrap_max_tokens: int` and split the budget between `[SCENE_TASK]` JSON and `curriculum_facts`. Reserve a dedicated token slice for `curriculum_facts` when non-empty, such as 30 percent up to 700 tokens, and trim `curriculum_facts` cleanly on sentence or line boundaries. Fit `[SCENE_TASK]` inside the remaining budget by switching to compact JSON or trimming long secondary strings before ever truncating JSON syntax. Preserve the exact `"[SCENE_TASK]\n\n<json>"` layout when `curriculum_facts` is empty so existing JSON parsing tests pass.
- [x] **Visible result.** A 4-beat scene with full continuity metadata and 3,500 characters of OpenStax facts fits inside `bootstrap_max_tokens` with valid `[SCENE_TASK]` JSON and intact OpenStax facts instead of silently clipping the tail.
- [x] **Unit verification.** Add a failing test in `tests/unit/test_agent_loop.py` with a large 4-beat `AgentGoal` plus 3,500-character `curriculum_facts` at `bootstrap_max_tokens = 2_000`. Assert `[SCENE_TASK]` parses as valid JSON and non-empty `curriculum_facts` survive in Slot 1. Run `.venv/bin/pytest tests/unit/test_agent_loop.py`.
- [x] **Live verification.** Construct a real multi-beat `AgentGoal` from a recorded benchmark prompt and call `ledger.set_bootstrap(_build_bootstrap_message(...))`. Confirm `"\n...[truncated to bootstrap budget]"` never cuts through `[SCENE_TASK]` JSON or wipes `curriculum_facts`.
- [x] **Perf and counter check.** Metric is Slot 1 token count `estimate_tokens(messages[1])` and preserved `curriculum_facts` character count. Baseline on `main` clips `curriculum_facts` to 0 characters on heavy 4-beat goals. Fail the unit if Slot 1 exceeds `bootstrap_max_tokens` or drops `curriculum_facts` below 400 characters when supplied.

## Unit FIX-04 Handle Visual QA outages in finish_scene without re-render loops

- [x] **Depends on.** `FIX-03`.
- [x] **Files edited.** `kindus_agent/loop.py`, `tests/unit/test_agent_loop.py`.
- [x] **Data shape and one change.** Track `latest_vqa_skipped_reason: str | None = None` alongside `latest_vqa_passed` and `latest_vqa_issues` in `AgentLoop.run`. Populate it from inline `obs.payload["vqa"].get("skipped_reason")` and standalone `inspect_keyframes_vqa` observations whenever `passed is None`. Reset `latest_vqa_skipped_reason = None` whenever a fresh `render_scene_guarded` observation lacks a `"vqa"` key or whenever `passed` is `True` or `False`. Update `premature_vqa_finish` and no-tool-call `vqa_ready` to accept completion when `latest_vqa_passed is True` or when `best_render.prism_total == 0` and `latest_vqa_passed is None` with non-empty `latest_vqa_skipped_reason`. Keep blocking `finish_scene` when `latest_vqa_passed is False`, when `best_render.prism_total > 0`, or when `latest_vqa_passed is None` with no `skipped_reason` so unverified renders stay blocked. Record `vqa_skipped_reason` in the scene `trace` dict.
- [x] **Visible result.** A clean zero-PRISM render whose Vision API call fails with HTTP 503 or timeout completes cleanly on `finish_scene` with `vqa_skipped_reason` logged, while real VQA defects with `passed is False` and renders with no `"vqa"` payload stay blocked.
- [x] **Unit verification.** Keep `test_finish_scene_blocked_when_enable_vqa_and_latest_vqa_is_none` passing unchanged. Add failing tests in `tests/unit/test_agent_loop.py` covering `passed=None` with `skipped_reason` at `PRISM == 0` accepted, `passed=None` with `skipped_reason` at `PRISM > 0` rejected, and `passed=False` rejected. Run `.venv/bin/pytest tests/unit/test_agent_loop.py`.
- [x] **Live verification.** Launch an isolated verification stack via `./.agents/skills/verify/scripts/control-kindus launch --run-id fix04_vqa --seed fixture`, run a mocked-VQA-outage scene via `AgentLoop.run` with a real Manim render, confirm `status == "completed"` with `vqa_skipped_reason` present in `<scene_label>_trace.json`, and tear down with `./.agents/skills/verify/scripts/control-kindus cleanup --run-id fix04_vqa`.
- [x] **Perf and counter check.** Metric is worker `step_count` and `frontier_calls_used` on a clean 0-PRISM scene during a simulated VQA outage. Baseline on `main` spins to `max_steps = 16` and burns `max_frontier_calls_per_scene = 2`. Fail the unit if `step_count` exceeds one post-render `finish_scene` turn or if `frontier_calls_used` increments after the outage.
- [x] **Operator review gate.** Pause for explicit operator approval of the fail-open-on-outage policy before committing `FIX-04` to `main`.

## Unit FIX-05 Cache per-model strict tool stripping in AgentLLMClient

- [x] **Depends on.** None.
- [x] **Files edited.** `kindus_agent/llm_client.py`, `tests/unit/test_agent_llm_client.py`.
- [x] **Data shape and one change.** Define `ToolStripMode = Literal["strict", "strict_and_additional_properties"]` and add `self._model_tool_strip_mode: dict[str, ToolStripMode] = {}` inside `AgentLLMClient.__init__`, cleared in `reset_cooldowns()`. In `chat_with_tools`, read the cached mode for `candidate` under `self._lock` before sending the first request and apply `_strip_strict_fields` up front when present. On a `BadRequestError` mentioning `strict` or `additionalProperties`, record or upgrade the cached mode for `candidate` under `self._lock` from `"strict"` to `"strict_and_additional_properties"` before retrying.
- [x] **Visible result.** A model endpoint that rejects `strict` or `additionalProperties` pays at most one `BadRequestError` probe on turn 1 and sends compatible stripped schemas directly on every later turn across all worker threads.
- [x] **Unit verification.** Add failing tests in `tests/unit/test_agent_llm_client.py` verifying a 3-turn call sequence triggers only one `BadRequestError`, verifying mode upgrade from `"strict"` to `"strict_and_additional_properties"`, verifying thread-safe sharing under concurrent calls, and verifying `reset_cooldowns()` clears the cache. Run `.venv/bin/pytest tests/unit/test_agent_llm_client.py`.
- [x] **Live verification.** Drive a multi-turn `AgentLoop.run` backed by a fake OpenAI client that rejects `strict` and `additionalProperties` on every call and confirm turn 2 and turn 3 succeed on the first API request without throwing `BadRequestError`.
- [x] **Perf and counter check.** Metric is total `chat.completions.create` calls across 5 turns against a non-strict endpoint. Baseline on `main` makes 10 API calls for 5 turns. Fail the unit if total calls exceed 6 for 5 turns.

## Unit FIX-06 Expose token-weighted worker KV cache hit ratio in benchmark

- [x] **Depends on.** `FIX-04`.
- [x] **Files edited.** `kindus_agent/loop.py`, `kindus_agent/orchestrator.py`, `benchmark.py`, `tests/unit/test_agent_loop.py`, `tests/unit/test_agent_orchestrator.py`, `tests/unit/test_benchmarks.py`.
- [x] **Data shape and one change.** In `kindus_agent/loop.py`, add `"subsequent_prompt_tokens": subsequent_prompt` and `"subsequent_cached_tokens": subsequent_cached` to the returned `trace` dict. In `kindus_agent/orchestrator.py`, forward both counters into each `worker_traces` entry, compute token-weighted `worker_kv_cache_hit_ratio = round(sum_cached / sum_prompt, 4) if sum_prompt > 0 else 0.0`, and include it in top-level `telemetry` and `trace`. In `benchmark.py`, add `"worker_kv_cache_hit_ratio": 0.0` to `_empty_agent_telemetry`, extract it in `_extract_agent_telemetry`, and compute `"mean_worker_kv_cache_hit_ratio"` in `_aggregate_agent_telemetry` without changing existing `"kv_cache_hit_ratio"` or `"mean_kv_cache_hit_ratio"` keys.
- [x] **Visible result.** Benchmark JSON outputs expose both orchestrator and token-weighted worker KV-cache hit ratios side by side so you can judge worker prefix caching from real numbers.
- [x] **Unit verification.** Add failing tests in `tests/unit/test_agent_loop.py`, `tests/unit/test_agent_orchestrator.py`, and `tests/unit/test_benchmarks.py` checking weighted worker KV-cache math across multi-scene runs and verifying existing telemetry keys stay intact. Run `.venv/bin/pytest tests/unit/test_agent_loop.py tests/unit/test_agent_orchestrator.py tests/unit/test_benchmarks.py`.
- [x] **Live verification.** Run a dry-run or mocked `LessonOrchestrator.run` and pass its result into `benchmark._extract_agent_telemetry` and `_aggregate_agent_telemetry`. Confirm `worker_kv_cache_hit_ratio` equals exact `sum(subsequent_cached_tokens) / sum(subsequent_prompt_tokens)` across all child workers.
- [x] **Perf and counter check.** Metric is token-weighted ratio accuracy against unweighted mean when Scene 1 has 10x more prompt tokens than Scene 2. Baseline on `main` reports `0.0` or omits worker cache hits altogether in `benchmark.py`. Fail the unit if weighted math diverges from exact summed ratios by more than `0.0001`.

## Final suite verification and what stays unproven

- [x] Run the full unit test suite with `.venv/bin/pytest tests/unit/` and confirm zero failures and zero skipped regressions beyond the existing baseline.
- [x] Confirm `git branch -a` still contains only `main`, `legacy-workflow`, and `feat/kindus-autonomous-agent`, and verify `./.agents/skills/verify/scripts/control-kindus status` reports no leaked verification runs.
- [ ] **Unproven until live API evaluation.** Live Gemini provider KV-cache hit ratios on workers under real frontier escalation, real HTTP 503 Visual QA outage frequency, and end-to-end `TEB5` or `Math` score impact remain unproven until you choose to run an isolated `paired_eval` batch via `control-kindus` against live APIs.
