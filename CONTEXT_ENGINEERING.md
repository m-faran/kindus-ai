# Context engineering in the Kindus agent

Kindus manages context through an in-memory, append-only `ContextLedger` paired with sandboxed tool projection, external memory stores, and parent-to-child isolation. It implements four of the five standard context management patterns. It uses context isolation, observation masking, memory offloading, and deterministic state-snapshot compaction. It does not implement a persistent event log that rebuilds context from stored events.

## How a Kindus context window is assembled

Three diagrams build the context architecture one layer at a time. Start with the message layout inside one `ContextLedger` in `kindus_agent/context_engine.py`.

```mermaid
flowchart LR
	S0["Slot 0 immutable system prompt plus sorted tool schemas"] --> S1["Slot 1 task bootstrap capped at 2,000 tokens"]
	S1 --> H["Append-only turn history plus one 75 percent budget warning"]
	H --> LLM["AgentLLMClient chat_with_tools"]
```

`Slot0Prefix.create` recursively sorts tool JSON keys, hashes the system prompt and tool list into `slot0_sha256`, and freezes them before turn one. `AgentLoop` and `LessonOrchestrator` verify that hash on every turn and increment `slot0_sha256_drift_count` if it ever changes. Assistant messages preserve `extra_content`, which keeps Gemini `thought_signature` fields intact across turns.

Now add observation masking and memory offloading around the ledger.

```mermaid
flowchart TD
	S0["Slot 0 frozen prefix"] --> S1["Slot 1 task bootstrap"]
	S1 --> H["Append-only history"]
	Tool["ToolRegistry dispatch"] -->|"under 2,400 chars and 4,000 bytes"| H
	Tool -->|"over limit"| Disk["Spill full JSON to artifacts/ on disk"]
	Disk -->|"small overflow_path stub"| H
	Disk -->|"_recover_overflow_payload"| Py["Internal Python RAG and Reflexion readers"]
	RAG["OpenStax curriculum_chunks via SemanticMemory"] -->|"550-char chunks, 3,500-char handoff"| S1
	Ep["PostgreSQL agent_episodes via EpisodicMemory"] -->|"max 1,200 tokens, no raw Manim code"| H
```

Every tool call passes through `ToolRegistry._project_observation` in `kindus_agent/tools/registry.py`. Oversized tool outputs spill to `<sandbox>/artifacts/<tool>_<call>_overflow.json` so raw dumps stay out of the prompt.

Finally, add two-tier compaction and parent-child context isolation.

```mermaid
flowchart TD
	Orch["LessonOrchestrator ledger 24,000-token working window"] -->|"Goal, 3,500-char facts, beat durations"| Worker["Per-scene AgentLoop ledger 16,000-token working window"]
	Worker -->|"180-char sanitized status and MP4 path"| Orch
	Worker --> Check{"Estimated tokens >= 70 percent"}
	Check -->|"Tier 1 same epoch"| T1["Mask older tool payloads over 320 chars, keep last 2 turns"]
	T1 -->|"still > 35 percent"| T2["Tier 2 bump epoch, rewrite Slot 1 with CompactionCheckpoint"]
	T1 -->|"<= 35 percent"| Worker
	T2 --> Worker
```

Compaction runs deterministically in Python with zero LLM summarization calls. It triggers at 70 percent of `working_context_tokens` and aims down to 35 percent while preserving the last two non-warning turns.

## Pattern composition audit

The table below maps Kindus directly against the five context management patterns.

| Pattern | Implemented | How Kindus builds it | Main gap |
| --- | --- | --- | --- |
| Context isolation | Yes | Separate `ContextLedger` and `RunSandbox` per scene worker, plus `_sanitize_for_orchestrator` firewall | Parallel wave limits `prior_scenes` to planned captions until retries |
| Observation masking | Yes | Dispatch cap in `ToolRegistry._project_observation` plus Tier 1 `_externalize_message` | Tier 1 mutates older history in place, breaking prefix KV caches |
| Memory offloading | Yes | Sandbox `artifacts/` disk files, PostgreSQL `agent_episodes`, and OpenStax `curriculum_chunks` | LLM has no tool to read spilled `*_overflow.json` files back |
| Compaction | Yes, deterministic | Tier 2 writes a bounded Pydantic `CompactionCheckpoint` with 6 pinned fields into Slot 1 | Rewrites Slot 1 on epoch rollover, invalidating prefix caches after Slot 0 |
| Persistent event log | No | `agent_runs` in `runs_db.py` and `*_trace.json` store write-only status summaries | `ContextLedger` lives in RAM only and cannot replay or rebuild context |

### Context isolation

`LessonOrchestrator` owns a 24,000-token ledger and exposes only five high-level tools: `search_curriculum`, `recall_episodes`, `delegate_scene_worker`, `stitch_lesson`, and `finish_lesson`. Each scene runs inside an isolated `AgentLoop` with a 16,000-token ledger and a child `RunSandbox` under `workers/scene_XX`. `_sanitize_for_orchestrator` in `kindus_agent/orchestrator.py` strips code fences, `from manim import`, `class GeneratedScene`, `def construct`, and Python tracebacks down to 180 characters before worker results enter the orchestrator's ledger.

### Observation masking

Kindus masks tool observations in two stages. At dispatch time, `_project_observation` enforces `max_observation_chars = 2,400` and `_HARD_MAX_OBSERVATION_BYTES = 4,000`, spilling larger payloads to `artifacts/` and leaving only `truncated_keys`, `overflow_artifact_id`, and `overflow_path`. Later, when estimated tokens cross 70 percent, Tier 1 compaction runs `_externalize_message` on older turns outside the last two turns. It strips non-empty `payload` fields from tool messages above 320 characters and shrinks summaries to 240 characters while keeping `call_id`, `tool_name`, `ok`, `error_code`, and `artifacts`.

### Memory offloading

Kindus offloads heavy state across three external stores. Local sandbox files under `artifacts/` hold Manim scripts, render logs, PRISM JSON reports, MP4s, WAVs, contact sheets, and `*_overflow.json` dumps referenced by `ArtifactRef`. PostgreSQL `agent_episodes` in `kindus_agent/memory/episodic.py` stores cross-run `EpisodeRecord` rows indexed by `pgvector` HNSW. It rejects raw Manim code via `validate_no_raw_manim_code` and packs `recall_episodes` within 1,200 tokens. PostgreSQL `curriculum_chunks` in `kindus_agent/memory/semantic.py` serves OpenStax passages on demand via hybrid `pgvector` and full-text search, truncated to 550 characters per chunk. One gap stands out. Python code reads spilled `*_overflow.json` files through `_recover_overflow_payload`, yet neither orchestrator nor workers expose a file-reading tool for the LLM to inspect spilled data directly.

### Compaction

Kindus uses deterministic state-snapshot compaction rather than LLM-written summaries. When Tier 1 cannot drop estimated tokens to or below 35 percent, Tier 2 increments `_epoch`, discards older turns, and keeps the last two turns. It then overwrites Slot 1 with a validated `CompactionCheckpoint` built directly from Python state variables in `loop.py` and `orchestrator.py` and bounded by `_fit_checkpoint_payload` to stay within `low_water` while preserving protected paths, worker `beats`, and orchestrator scene progress. That costs zero extra LLM calls and keeps all six `COMPACTION_PINNED_FIELDS` from `kindus_agent/types.py`: `goal_and_constraints`, `shared_continuity`, `verified_artifacts`, `open_work`, `active_reflexions`, and `curriculum_facts`.

### Persistent event log

Kindus does not use a persistent event log for context management. `ContextLedger` holds `_slot0`, `_slot1_message`, `_history`, and `_ephemeral_images` purely in Python memory with no event replay or restore constructor. `AgentRunsDB` in `kindus_agent/runs_db.py` writes run status and compact trace summaries to PostgreSQL `agent_runs`, and both loops write `*_trace.json` files. Those records omit assistant text, tool arguments, tool payloads, Slot 1 bootstrap text, and checkpoints, so a crashed process cannot rebuild its context from them.

## Audit against the two context engineering principles

### Focus the context

Kindus closely follows this principle, with one remaining minor token duplication path.

Kindus actively trims irrelevant context before and during every turn. Tool lists shrink before Slot 0 freezes. Workers omit `validate_scene_code` because `render_scene_guarded` validates AST inline, and `AgentLoop.run` unregisters `search_curriculum` whenever the orchestrator already supplies `goal.curriculum_facts`. OpenStax facts compress to 550 characters per chunk and 3,500 characters for the orchestrator-to-worker handoff. `manim_tools._focused_repair_lines` strips Rich terminal borders and progress bars down to 25 lines and 1,350 characters while writing full logs to disk. `_build_bootstrap_message` splits Slot 1's 2,000-token budget between valid `[SCENE_TASK]` JSON and `curriculum_facts` so heavy multi-beat goals never slice JSON syntax or drop OpenStax facts. `_fit_checkpoint_payload` enforces a matching structured budget on Tier-2 Slot 1 checkpoints, and `maybe_append_budget_warning` emits at most one `[BUDGET_WARNING]` per epoch at 75 percent budget utilization.

One minor code path still adds duplicate tokens.

- **Duplicate error tokens.** On every failed tool call or defect, `loop.py` appends the full `ToolObservation`. It then immediately appends a `[REFLEXION]` user message that wraps the same error line in boilerplate.

### Preserve continuity

Kindus enforces state continuity cleanly across epochs and scenes, while KV-cache preservation still faces three runtime limits.

Kindus explicitly models cross-scene continuity and prompt prefix stability. `Slot0Prefix` freezes system prompts and canonicalized tool schemas, and `AgentLLMClient` caches per-model `_strip_strict_fields` modes under `self._lock` so non-strict endpoints send identical tool schemas after the first turn. `LessonPlan` carries `StyleGuide` and `SharedContinuity` across scenes, and `LessonOrchestrator` forwards `transition_note`, `recommended_primitives`, `prior_scenes`, and exact beat durations into each worker's `AgentGoal`. Tier-2 `_build_checkpoint` preserves those worker `beats` and continuity fields plus orchestrator `planned_specs`, `completed_scenes`, and `latest_stitched_path` alongside all six `COMPACTION_PINNED_FIELDS`. `EpisodicMemory` carries redacted `do_not_repeat` rules across runs.

Three runtime behaviors still limit KV-cache hits or leave unused hooks.

- **Tier-1 in-place history mutation breaks KV cache.** `_externalize_message` in `context_engine.py` overwrites `message["content"]` inside `_history` on older turns while leaving `_epoch` unchanged. Any provider prefix cache misses from the first modified tool message onward.
- **Mid-loop model switching resets provider KV caches.** Workers switch from `gemini-3.5-flash-lite` to frontier models and back during escalation or HTTP 503 fallback. Commits `ad6d06e` and `dcd4d09` added token-weighted `worker_kv_cache_hit_ratio` and `mean_worker_kv_cache_hit_ratio` in `benchmark.py`, yet live worker hit rates have not been re-measured on real Gemini traffic yet.
- **Unused ephemeral image hooks.** `attach_ephemeral_image` and `retire_ephemeral_images` in `context_engine.py` run only in unit tests. Production Visual QA runs out of band inside `run_keyframe_vqa` and returns text JSON.

## Why this context layer evolved from the git record

Each point below distinguishes recorded repository history from inference and unrecorded gaps.

- **Core ledger and sandbox projection landed together.** Recorded in `2f9a0c1` on 2026-12-25, the initial PR introduced `ContextLedger`, `Slot0Prefix`, two-tier hysteresis compaction, and `COMPACTION_PINNED_FIELDS`. Commit `d13e17a` added `ToolRegistry._project_observation` with 2,400-character and 4,000-byte limits. Commit `c9c06b8` preserved Gemini `thought_signature` in `extra_content` and wired `_recover_overflow_payload` ahead of `_build_reflexion_note` so Reflexion could read spilled failure details.
- **OpenStax 550-character chunk compaction came from measured RAG bloat.** Recorded in `decisions.tsv` row `eval-h2-blinded` and `0ee34ae` on 2026-12-17, denser RAG prompts dropped Visual Pedagogy by 1.00 and Curriculum by 0.50 on Flash Lite layouts. Commit `0936c9f` still trailed RAG-OFF by 0.25 on Element Layout. Commit `6a26121` compacted chunks to 550 characters, and `20206da` cut duplicate section parts from 7 of 12 queries to 0 of 12. Commit `abb9779` adopted that 550-character formatter inside `SemanticMemory`. A paired post-compaction RAG-ON versus RAG-OFF ablation remained unmeasured per `BENCHMARK_REPORT.md` at `2a5b7f0`.
- **Firewall, tool pruning, and continuity fields fixed benchmark failures.** Recorded in `16893ff`, the orchestrator added `_ORCHESTRATOR_REDACTIONS` and `_MAX_CURRICULUM_HANDOFF_CHARS = 3,500`. Blind grading at `16467b4` later caught literal `[SCENE_TASK]` badges, equation switching from `x^2 - 4x + 3` to `2x^2 - 8x + 6`, and `max_steps=16` exhaustion on `06_hookes_law`. Commits `93d0fe2`, `99160ec`, and `6e6c8cf` bound `scene_badge` in Python, folded AST checks into `render_scene_guarded`, unregistered redundant worker `search_curriculum` calls, and forwarded `prior_scenes` and `transition_note`. By inference, removing those redundant tools shrank Slot 0 and saved two turns per scene.
- **Measured KV-cache hit ratios and compaction counts.** Recorded in `BENCHMARK_REPORT.md` at `ee475ac`, six `16467b4` topics ran 1 to 10 total compactions per lesson. Orchestrator `kv_cache_hit_ratio` measured `0.0000` on `03_derivative_tangent`, `04_ohms_law`, and `01_linear_slope`. It measured `0.2504` on `08_ph_scale`, `0.3442` on `09_population_growth`, and `0.5139` on `05_velocity_time`. KV-cache hit ratios and compaction counts were not reported in the later `68d0d26` table at `17eab2e`.
- **Context and telemetry hardening in `be9ff4b` through `dcd4d09`.** Recorded in `be9ff4b`, `c0310ee`, `8b1e436`, `532327c`, `ad6d06e`, and `dcd4d09`, Kindus added structured Tier-2 Slot 1 JSON capping via `_fit_checkpoint_payload`, restored worker `beats` and orchestrator scene-progress fields in `_build_checkpoint`, split `[SCENE_TASK]` and `curriculum_facts` bootstrap token budgets, cached per-model `_strip_strict_fields` mode in `AgentLLMClient`, and exposed token-weighted `worker_kv_cache_hit_ratio` via `compute_worker_kv_cache_hit_ratio` in `benchmark.py`.
- **Initial threshold values remain unrecorded.** No commit or experiment log explains why the initial thresholds were set to `high_water_ratio = 0.70`, `low_water_ratio = 0.35`, `_BUDGET_WARNING_THRESHOLD = 0.75`, or `keep_recent_turns = 2`. The same gap covers `16,000` and `24,000` working tokens, `2,400` observation characters, `4,000` observation bytes, `550` chunk characters, and `1,200` episodic recall tokens.
