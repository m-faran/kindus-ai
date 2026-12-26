# Kindus verification map

This directory is the maintained source for verifying the user-facing behavior of Kindus. Read this index before driving the app, then follow the matching feature recipe.

## Baseline preconditions

- Launch an isolated Kindus instance with `".agents/skills/verify/scripts/control-kindus" launch` (default `--seed fixture` creates a disposable `kindus_verify_<run_id>` Postgres database, seeds 6 curriculum chunks, and starts Uvicorn on an isolated `127.0.0.1:<port>` with its own working directory).
- Run `".agents/skills/verify/scripts/control-kindus" doctor` and require `"ok": true`, process ownership, `GET /health` HTTP `200`, `pgvector` availability, `ffmpeg`/`ffprobe`/`manim` availability, TinyTeX tooling visibility (`latex_available` and `texmf_cnf_hardening`), and seeded table counts.
- Never drive a server on port `8000` or the development `kindus` database unless it was started by the active verification run.
- Use `--run-id <id>` or `KINDUS_VERIFY_RUN_ID=<id>` when running concurrent verification sessions.

## Driving conventions

- Start every recipe from the baseline launched state unless its preconditions specify `--seed clone` or `--seed empty`.
- Run API, Postgres, RAG, ingest, probe, and TTS/stitch actions through `".agents/skills/verify/scripts/control-kindus"`.
- Run standalone CLI tools (`renderer.py`, `agent_cli.py`, `fetch_openstax.py`, `eval.py`, `benchmark.py`) inside a temporary `--output-dir`, `--runs-dir`/`--videos-dir`, or `--out-dir` with `DATABASE_URL` pointing to the active run's disposable database, never overwriting repo `output/` or dev DB rows.
- Treat every command and JSON payload as literal. Keep quoted flags unchanged.
- Do not remove `/tmp/kindus-verify-evidence/<run_id>/` during cleanup.

## Proof and skip reporting

- Capture both the user action and the resulting observable state, not only a final status code.
- API mutation proof includes the `POST` response (`202`), status polling transitions, an independent read via `db-query --table jobs --job-id <id>`, and `probe-media` on any downloaded `.mp4`.
- CLI proof includes the exact command, stdout, stderr, exit code, and verified output file or DB side effect.
- Record the feature ID and entry point used with every artifact.
- Report an unreachable path (for example, missing `GEMINI_API_KEY` or `GROQ_API_KEY` quota) with the attempted command and unmet precondition. Never weaken assertions to make a skipped path pass.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior. It then uses exactly four H2 sections in this order:

1. `Sub-features` lists short IDs with one line for each behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with control-kindus` starts with `Preconditions:` and uses labeled bullets pairing each user action with an exact command and observable result.
4. `Gotchas` lists traps that can waste or invalidate a verification run.

Keep implementation details out of the map. Name only user paths, stable handles, required state, commands, and observable proof.

## Features

- [Lesson Generation & Video API](./lesson-api.md) covers `POST /lessons`, background storyboard/render/stitch polling, Postgres job persistence, MP4 delivery, and validation errors.
- [Autonomous Agent Lesson API & CLI](./autonomous-agent.md) covers `POST /agent/lessons`, `control-kindus poll-agent`, run trace and MP4 endpoints, Postgres `agent_runs` and `agent_episodes` persistence, `agent_cli.py`, and beat-level sync metrics.
- [Curriculum Ingestion & Hybrid RAG](./rag-pipeline.md) covers `ingest.py` incremental hashing, stale-row pruning, BGE token-bounded chunking, `build_curriculum_query`, subject alias normalization, base-section `(Part N)` deduplication, progressive `filter_tier` fallback, `<curriculum_facts>` compaction, and hybrid RRF retrieval.
- [Single-Scene Self-Healing Render CLI](./single-scene-render.md) covers `renderer.py` single-scene generation, `manim_layout.py` and sanitized TinyTeX `make_math`, `scene_compiler.py` `AxesPlotSpec` compilation, 6 `VisualArchetype` skeletons, AST raw-LaTeX bans plus live Manim API introspection, layout/zone/blank-frame checks, and `ffprobe` validation.
- [Voiceover TTS & Audio-Video Stitching](./tts-and-stitching.md) covers Kokoro ONNX speech normalization/synthesis and FFmpeg `tpad`/`apad` zero-drift muxing and concatenation.
- [OpenStax Conversion & Benchmark Suites](./openstax-and-benchmarks.md) covers `fetch_openstax.py` CNXML conversion, offline RAG retrieval benchmarking, and STEM evaluation harnesses.
