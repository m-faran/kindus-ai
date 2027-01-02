# Kindus agent architecture diagrams

Kindus uses an orchestrator-workers architecture where an outer `LessonOrchestrator` coordinates planning, grounding, audio, and stitching while inner per-scene `AgentLoop` workers run bounded finite-state ReAct and Reflexion loops. The three diagrams below build that architecture one layer at a time.

## Layer 1 orchestrator and scene workers

Every request enters `LessonOrchestrator` in `kindus_agent/orchestrator.py`. The orchestrator queries OpenStax once, synthesizes per-beat Kokoro TTS audio, delegates scenes to isolated workers, and stitches the completed clips into one MP4 file.

```mermaid
flowchart LR
	Caller["API, CLI, or benchmark"] --> Orch["Outer loop LessonOrchestrator"]
	Orch --> RAG["OpenStax RAG search_curriculum"]
	Orch --> TTS["Kokoro TTS beat audio"]
	Orch -->|"Goal, OpenStax facts, beat durations"| Pool["Worker pool up to 2 threads"]
	Pool --> W1["Inner loop AgentLoop Scene 1"]
	Pool --> W2["Inner loop AgentLoop Scene 2"]
	W1 -->|"Sanitized status and MP4 path"| Orch
	W2 -->|"Sanitized status and MP4 path"| Orch
	Orch --> Stitch["FFmpeg audio mux and stitch"]
	Stitch --> Out["Final lesson MP4"]
```

A context firewall strips Manim code and Python tracebacks before worker results return to `LessonOrchestrator`.

## Layer 2 inside one scene worker loop

Zoom into one `AgentLoop` box from Layer 1. Each worker runs a bounded ReAct and Reflexion state machine in `kindus_agent/loop.py`, backed by `ContextLedger` in `kindus_agent/context_engine.py` and `AgentLLMClient` in `kindus_agent/llm_client.py`.

```mermaid
flowchart TD
	OrchIn["Goal, OpenStax facts, beat durations from LessonOrchestrator"] --> Init["INIT"]
	Init -->|"start"| Act["ACTING"]
	Ledger["ContextLedger immutable Slot 0, Slot 1, append-only history"] --> Act
	Act -->|"chat_with_tools"| Router["AgentLLMClient cheap model or capped frontier escalation"]
	Router -->|"tool calls"| Obs["OBSERVING"]
	Obs -->|"error or defect"| Refl["REFLECTING"]
	Refl -->|"append ReflexionNote"| Ledger
	Refl -->|"tokens >= 70 percent"| Comp["COMPACTING"]
	Obs -->|"tokens >= 70 percent"| Comp
	Comp -->|"Tier 1 shrink or Tier 2 pinned Slot 1"| Ledger
	Obs -->|"next turn"| Act
	Refl -->|"next turn"| Act
	Comp -->|"next turn"| Act
	Obs -->|"gates passed"| Done["COMPLETED"]
	Act -->|"error or cap hit"| Stop["FAILED or BUDGET_EXCEEDED"]
```

`SCHEMA_ERROR_KINDS` keep syntax and JSON errors on the cheap worker model. `FRONTIER_ESCALATION_KINDS` route runtime, PRISM layout, timing, and visual defects to frontier models up to `max_frontier_calls_per_scene`.

## Layer 3 sandbox tools, shift-left gates, and memory

Now attach the concrete execution environment to `OBSERVING`, `REFLECTING`, and `COMPLETED`. Every tool runs inside `ToolRegistry` and `RunSandbox` in `kindus_agent/tools/registry.py`, while `EpisodicMemory` connects runs through PostgreSQL and `pgvector`.

```mermaid
flowchart TD
	Obs["OBSERVING in AgentLoop"] --> Reg["ToolRegistry schema check and RunSandbox path guard"]
	Reg -->|"payload > 4,000 bytes"| Spill["Claim-check spill to artifacts/ JSON on disk"]
	Spill -->|"small overflow_path stub"| Obs
	Spill -->|"full JSON via _recover_overflow_payload"| Refl["REFLECTING"]
	Reg --> Render["render_scene_guarded"]
	Render --> AST["1 AST static validation"]
	AST --> Manim["2 Manim render plus layout_guard PRISM check"]
	Manim -->|"PRISM == 0 and enable_vqa"| VQA["3 Inline Visual QA contact sheet"]
	VQA --> Gate["finish_scene timing and VQA gates"]
	Gate -->|"passed"| Done["COMPLETED -> sanitized summary to LessonOrchestrator"]
	Gate -->|"rejected"| Refl
	Done --> EpWrite["Write sanitized EpisodeRecord to PostgreSQL agent_episodes"]
	EpRead["recall_episodes from PostgreSQL agent_episodes"] --> Obs
```

Together, the three layers form one system. `LessonOrchestrator` owns cross-scene planning and media assembly, `AgentLoop` owns bounded per-scene repair inside a finite-state machine, and `ToolRegistry` plus `render_scene_guarded` enforce path safety, payload limits, AST rules, PRISM layout checks, and Visual QA before a scene can finish.
