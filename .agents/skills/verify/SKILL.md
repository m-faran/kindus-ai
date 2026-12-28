---
name: verify
description: "Verify Kindus end-to-end against an isolated FastAPI backend, disposable PostgreSQL + pgvector database, local fastembed Hybrid RAG, Kokoro ONNX TTS + FFmpeg stitcher, and Manim self-healing renderer CLI. Use whenever proving API endpoints, RAG retrieval/ingestion, video rendering, TTS/audio muxing, OpenStax conversion, or benchmarks."
---

# Verify Kindus

Drive the real Kindus application stack without touching the development database (`kindus`) or repository `output/` artifacts. Every feature recipe lives under [features/README.md](./features/README.md).

## Surfaces & Isolation

- **Primary surface:** FastAPI REST API (`main.py` via Uvicorn): `GET /health`, `POST /lessons`, `GET /lessons`, `GET /lessons/{job_id}`, `GET /videos/{job_id}.mp4`, `POST /agent/lessons`, `GET /agent/lessons`, `GET /agent/lessons/{run_id}`, `GET /agent/lessons/{run_id}/trace`, `GET /agent/videos/{run_id}.mp4`, and `/docs` / `/openapi.json`.
- **Secondary CLI surfaces:**
  - `agent_cli.py` runs the autonomous Lead Orchestrator and bounded-concurrency Scene Workers with beat-level narration sync and optional PostgreSQL `agent_runs` and `agent_episodes` persistence.
  - `ingest.py` — OpenStax token-bounded Markdown chunking, stale-row pruning, and `fastembed` (`BAAI/bge-base-en-v1.5`) Postgres ingestion.
  - `renderer.py` runs the single-scene self-healing Manim Community (`854x480 @ 15fps`) CLI with `manim_layout.py` (sanitized TinyTeX `make_math`, multi-line `make_equation_box` wrapping with outer math-delimiter stripping, and inline LaTeX Unicode normalization), `scene_compiler.py` (`AxesPlotSpec` parametric curves, bands, leader lines, `BeatClock` compilation, and attempt-2 recompile), `validator.py` plus `repair_context.py` (AST raw-LaTeX bans and live Manim API introspection), and `layout_guard.py` (deduplicated PRISM checks, leaf-opacity `MathTex` tracking, `format_scene_badge`, title and caption zones, blank final-frame checks, `hold_intervals`, and `beat_timings` recording).
  - `tts.py`, `video_stitcher.py`, and `lesson_runner.py` run local Kokoro ONNX (`24 kHz`) speech synthesis, `assemble_beat_audio` per-beat audio assembly, FFmpeg `tpad` and `apad` zero-drift audio-video muxing and stitching, and `scene_durations` recording with an `expected_scenes` fallback for scene-aware contact sheets in `visual_qa.py`.
  - `fetch_openstax.py`, `eval.py`, and `benchmark.py` run OpenStax CNXML-to-Markdown conversion and STEM video and RAG benchmark suites, including `--suite paired_eval`, `--engine workflow|agent`, and `--no-write-markdown`.
- **Side-by-side isolation:** Each `control-kindus launch` creates:
  - A disposable PostgreSQL database `kindus_verify_<run_id>` (with `pgvector`).
  - An ephemeral `127.0.0.1:<port>` Uvicorn instance started with `cwd=/tmp/kindus-verify-<run_id>/work` (isolating `main.py`'s relative `output/videos` and `output/jobs` directories).
  - A separate persistent evidence directory `/tmp/kindus-verify-evidence/<run_id>/`.
  - Never drive a server on port `8000` or the `kindus` dev database unless you launched it with `control-kindus`. Pass `--run-id <id>` or export `KINDUS_VERIFY_RUN_ID=<id>` when running concurrent verification sessions.

## Launch

Start an isolated verification instance from an empty disposable Postgres database and seed it:

```bash
".agents/skills/verify/scripts/control-kindus" launch
```

Seed modes (`--seed`):
- `fixture` (default): initializes schema via `ingest.py` and embeds the 3 deterministic Markdown fixtures in `.agents/skills/verify/fixtures/curriculum/` (`6` chunks across Physics Grades 9–10 and Math Grade 11). Ready in ~3–5 seconds offline.
- `clone`: initializes schema and copies `curriculum_chunks` and `rag_metadata` from the local dev database via `pg_dump`/`psql`, leaving `jobs` empty.
- `empty`: initializes empty `curriculum_chunks`, `rag_metadata`, and `jobs` tables only (`db.init_db()`).

Ready means:
1. `ingest.py` / `init_db()` completed cleanly and the disposable Postgres tables are populated.
2. Uvicorn is listening on `http://127.0.0.1:<port>` and `GET /health` returned HTTP `200` `{"status": "ok"}`.

## Doctor

Run this read-only check before driving any feature or whenever a run behaves unexpectedly:

```bash
".agents/skills/verify/scripts/control-kindus" doctor
```

Doctor verifies:
- Tracked PID is alive and `/proc/<pid>/cmdline` owns `uvicorn main:app` on the recorded `--port`.
- `GET /health` returns HTTP `200` `{"status": "ok"}`.
- `GET /openapi.json` returns HTTP `200` with title `Kindus API` and expected lesson, video, and `/agent/lessons` routes (`agent_routes_present`).
- Disposable Postgres DB `kindus_verify_<run_id>` has `vector` extension installed and reports row counts for `curriculum_chunks`, `jobs`, `agent_runs`, and `agent_episodes`, plus `embedding_signature` from `rag_metadata`.
- `git` HEAD matches the SHA recorded at `launch`.
- `ffmpeg`, `ffprobe`, and `manim` are runnable. Doctor also reports TinyTeX availability (`latex`, `dvisvgm`, `latex_available`, and `texmf_cnf_hardening` for `shell_escape = f` and `openout_any = p`), `tts_available`, active `embedding_provider` and `embedding_model`, and boolean presence of `GEMINI_API_KEY` and `GROQ_API_KEY` (never values).

## Drive

Read [features/README.md](./features/README.md) and follow the matching feature recipe:

- [Lesson Generation & Video API](./features/lesson-api.md) — `control-kindus api` and `control-kindus poll-lesson` for `POST /lessons`, `GET /lessons/{job_id}`, `GET /videos/{job_id}.mp4`, error codes, and Postgres `jobs` persistence.
- [Autonomous Agent Lesson API & CLI](./features/autonomous-agent.md) covers `POST /agent/lessons`, `control-kindus poll-agent`, `GET /agent/lessons/{run_id}/trace`, `GET /agent/videos/{run_id}.mp4`, `db-query --table agent_runs|agent_episodes`, `agent_cli.py`, and beat-level sync metrics.
- [Curriculum Ingestion & Hybrid RAG](./features/rag-pipeline.md) covers `control-kindus ingest`, `control-kindus db-query`, and `control-kindus rag-search` for incremental SHA-256 skipping, stale-row pruning, `--force`, token-bounded chunking, `build_curriculum_query`, subject alias normalization, base-section `(Part N)` deduplication, progressive `filter_tier` fallback, and `<curriculum_facts>` compaction.
- [Single-Scene Self-Healing Render CLI](./features/single-scene-render.md) covers direct `renderer.py` CLI invocation, `manim_layout.py` deterministic builders and sanitized TinyTeX `make_math`, `scene_compiler.py` `AxesPlotSpec` compilation, `templates/layout_skeletons.py` archetypes, `validator.py` AST and live-API introspection guardrails, `layout_guard.py` bounds, zone, and leaf-opacity checks, and `control-kindus probe-media`.
- [Voiceover TTS & Audio-Video Stitching](./features/tts-and-stitching.md) — `control-kindus tts-stitch` and `control-kindus probe-media` for Kokoro ONNX speech normalization and FFmpeg `tpad`/`apad` + `yuv420p` + `aac` stitching.
- [OpenStax Conversion & Benchmark Suites](./features/openstax-and-benchmarks.md) — `fetch_openstax.py`, `benchmark.py --suite rag_retrieval`, and `eval.py`.

Common driver invocations:

```bash
".agents/skills/verify/scripts/control-kindus" api GET /lessons --expect-status 200 --save-evidence lessons-list
".agents/skills/verify/scripts/control-kindus" db-query --table summary --save-evidence db-summary
".agents/skills/verify/scripts/control-kindus" rag-search --kind curriculum --query "sin(2θ) double angle" --subject trig --grade 11 --save-evidence rag-trig
".agents/skills/verify/scripts/control-kindus" tts-stitch --text "Newton's second law says F equals m a." --save-evidence tts-stitch
```

## Evidence

- Default evidence directory: `/tmp/kindus-verify-evidence/<run_id>/` (override at launch via `--evidence-dir`).
- Proof standards:
  - Exercise the real user path (HTTP API, CLI script, real Postgres + `fastembed` + `ffmpeg` + Kokoro); never inject internal test setters or fake DB rows to simulate success.
  - Capture both the action and the resulting state (`--save-evidence <name>` records request/command, HTTP status or exit code, stdout/body, and DB/media side effects).
  - Verify persistence and media side effects independently: confirm `POST /lessons` via `GET /lessons/{job_id}`, `db-query --table jobs --job-id <id>`, and `probe-media` on the downloaded `.mp4`.
  - If an LLM key or external precondition is absent, report the journey as failed/blocked in the feature's `Gotchas` — never weaken assertions to force a pass.
  - Verify what any offline/mocked/dry-run mode actually skips by inspecting disk, DB counts, and output artifacts.

## Cleanup

Tear down the instance you launched when finished (and after any failed iteration):

```bash
".agents/skills/verify/scripts/control-kindus" cleanup
```

Cleanup:
- Verifies `/proc/<pid>/cmdline` belongs to this run's `uvicorn` + port before signaling the process group (`SIGTERM`, then `SIGKILL` only if still alive). Never kills by process name.
- Drops only the `kindus_verify_<run_id>` database (after terminating active connections to it).
- Removes `/tmp/kindus-verify-<run_id>/` scratch state and clears `/tmp/kindus-verify-current` if it points to `<run_id>`.
- **Never removes `/tmp/kindus-verify-evidence/<run_id>/`** — all captured proof artifacts survive teardown.

## Helpers

Executable wrapper: `.agents/skills/verify/scripts/control-kindus` (invokes `.venv/bin/python .agents/skills/verify/scripts/control_kindus.py`).

Subcommands:
- `launch [--run-id ID] [--port PORT] [--seed fixture|clone|empty] [--evidence-dir PATH]`
- `doctor [--run-id ID]`
- `status`
- `api <METHOD> <PATH> [--json BODY] [--out FILE] [--expect-status CODE] [--save-evidence NAME] [--run-id ID]`
- `poll-lesson <JOB_ID> [--timeout 900] [--interval 3] [--save-evidence NAME] [--run-id ID]`
- `poll-agent <AGENT_RUN_ID> [--timeout 900] [--interval 3] [--save-evidence NAME] [--run-id ID]`
- `db-query [--table summary|jobs|curriculum_chunks|agent_runs|agent_episodes] [--job-id ID] [--agent-run-id ID] [--limit 20] [--save-evidence NAME] [--run-id ID]`
- `rag-search [--kind curriculum] --query TEXT [--subject S] [--grade G] [--top-k 3] [--save-evidence NAME] [--run-id ID]`
- `ingest [--curriculum-dir PATH] [--force] [--batch-size 128] [--save-evidence NAME] [--run-id ID]`
- `probe-media <FILE_PATH> [--save-evidence NAME] [--run-id ID]`
- `tts-stitch --text TEXT [--voice VOICE] [--save-evidence NAME] [--run-id ID]`
- `cleanup [--run-id ID]`
