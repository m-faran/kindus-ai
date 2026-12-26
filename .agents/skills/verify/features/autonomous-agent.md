# Autonomous Agent Lesson API & CLI

The Autonomous Agent Lesson API and CLI run the tool-calling Lead Orchestrator and bounded-concurrency Scene Workers to ground curriculum facts, recall prior Reflexion episodes, render beat-synced Manim scenes, stitch an MP4 video, and persist run telemetry and episodes in PostgreSQL.

## Sub-features

- `agent-api-submit` accepts `POST /agent/lessons` (`202 Accepted`) with `run_id`, `status: "queued"`, `provider`, `model`, `subject`, and nullable `grade`, and returns `422` for invalid payloads or `400` for unconfigured providers.
- `agent-api-poll` tracks `GET /agent/lessons/{run_id}` until a terminal status (`completed`, `failed`, or `budget_exceeded`) and returns per-scene summaries, `telemetry`, and `video_url`.
- `agent-api-trace` serves the structured execution trace at `GET /agent/lessons/{run_id}/trace` and returns `400` for malformed IDs or `404` for unknown runs.
- `agent-api-video` streams the stitched H.264/AAC video at `GET /agent/videos/{run_id}.mp4` with path confinement inside `output/agent_videos`.
- `agent-db-inspect` queries `agent_runs` and `agent_episodes` in the disposable PostgreSQL database while omitting raw 768-dim `embedding` vectors and bulky `trace` blobs from summary listings.
- `agent-beat-sync` records `BeatClock` timing and mux drift fields (`audio_duration_s`, `raw_video_duration_s`, `tpad_freeze_s`) inside per-scene `beat_sync_metrics`.
- `agent-cli-run` executes the Lead Orchestrator directly from the command line through `agent_cli.py` into isolated sandbox and video directories.

## How to get to it (user POV)

- Submit `POST /agent/lessons` with JSON `{"topic": ..., "subject": ..., "grade": null | "9".."12", "provider": "gemini" | "groq", "model": ..., "enable_tts": ..., "enable_vqa": ..., "voice": ..., "max_concurrency": 1 | 2}`.
- List runs at `GET /agent/lessons` or poll a single run at `GET /agent/lessons/{run_id}`.
- Inspect the execution trace at `GET /agent/lessons/{run_id}/trace` and download the stitched video at `GET /agent/videos/{run_id}.mp4`.
- Run `agent_cli.py --topic "..." --runs-dir <tmp_runs> --videos-dir <tmp_videos>` directly from a shell with `DATABASE_URL` pointed at the disposable verification database (or pass `--no-db`).

## Driving it with control-kindus

Preconditions:

- An isolated instance is running via `".agents/skills/verify/scripts/control-kindus" launch` (`--seed fixture` or `--seed clone`).
- `".agents/skills/verify/scripts/control-kindus" doctor` returns `"ok": true`, `"agent_routes_present": true`, and `agent_runs` and `agent_episodes` counts in `checks.postgres.counts`.
- `gemini_api_key_present` or `groq_api_key_present` is `true` for live end-to-end agent runs (`agent-api-submit`, `agent-api-poll`, `agent-cli-run`).

- **Check empty agent listing and error handling.** Query `/agent/lessons`, send an invalid payload, and request a malformed or missing run ID. Run `".agents/skills/verify/scripts/control-kindus" api GET /agent/lessons --expect-status 200 --save-evidence agent-list-initial`, `".agents/skills/verify/scripts/control-kindus" api POST /agent/lessons --json '{"topic":"ab"}' --expect-status 422 --save-evidence agent-invalid-topic`, `".agents/skills/verify/scripts/control-kindus" api GET /agent/lessons/bad.id --expect-status 400 --save-evidence agent-invalid-id`, and `".agents/skills/verify/scripts/control-kindus" api GET /agent/lessons/nonexistent/trace --expect-status 404 --save-evidence agent-missing-trace`. FastAPI returns HTTP `200` `[]`, `422`, `400`, and `404`.
- **Submit an autonomous agent lesson.** Post a STEM topic to `POST /agent/lessons`. Run `".agents/skills/verify/scripts/control-kindus" api POST /agent/lessons --json '{"topic":"Explain Newton Second Law F = ma","subject":"physics","enable_tts":true,"max_concurrency":2}' --expect-status 202 --save-evidence agent-create-lesson`. Response status is `202` with a 12-char `run_id`, `status: "queued"`, and resolved `provider` and `model`.
- **Poll until terminal state.** Wait for `completed`, `failed`, or `budget_exceeded` and capture API plus DB state. Run `".agents/skills/verify/scripts/control-kindus" poll-agent <agent_run_id> --timeout 900 --interval 3 --save-evidence agent-poll`. The command exits `0` only on `status: "completed"` and prints `transitions`, `final_api_response`, compact `db_row` (with `telemetry` and `scenes_count`), `episodes_count`, and `timed_out: false`.
- **Inspect persisted runs and episodes.** Read `agent_runs` and `agent_episodes` directly from the isolated database. Run `".agents/skills/verify/scripts/control-kindus" db-query --table agent_runs --agent-run-id <agent_run_id> --save-evidence agent-db-run` and `".agents/skills/verify/scripts/control-kindus" db-query --table agent_episodes --agent-run-id <agent_run_id> --save-evidence agent-db-episodes`. `agent_runs` returns the matching row with `scenes`, `scenes_count`, `telemetry`, and `video_url`, while `agent_episodes` returns `episode_id`, `archetype`, `outcome`, `prism_counts`, `vqa_issues`, and `reflexion_notes` with no `embedding` vector field.
- **Inspect trace, beat sync metrics, and MP4 output.** Fetch the trace, download the video, and probe media streams. Run `".agents/skills/verify/scripts/control-kindus" api GET /agent/lessons/<agent_run_id>/trace --expect-status 200 --save-evidence agent-trace`, `".agents/skills/verify/scripts/control-kindus" api GET /agent/videos/<agent_run_id>.mp4 --out /tmp/kindus-verify-evidence/<run_id>/agent_lesson.mp4 --expect-status 200 --save-evidence agent-download-video`, and `".agents/skills/verify/scripts/control-kindus" probe-media /tmp/kindus-verify-evidence/<run_id>/agent_lesson.mp4 --save-evidence agent-probe-video`. The trace contains per-scene `beat_sync_metrics` (including `audio_duration_s`, `raw_video_duration_s`, and `tpad_freeze_s` when TTS and `BeatClock` run), and `ffprobe` confirms H.264 `yuv420p` video at `854x480` plus an `aac` audio stream when TTS is enabled.
- **Run the standalone agent CLI.** Execute `agent_cli.py` against temporary directories so the repository `output/` tree stays clean. Run `DATABASE_URL="$(python3 -c 'import json; print(json.load(open(\"/tmp/kindus-verify-<run_id>/state.json\"))[\"db_url\"])')" .venv/bin/python agent_cli.py --topic "Explain Newton Second Law F = ma" --subject physics --runs-dir /tmp/kindus-verify-<run_id>/work/cli_runs --videos-dir /tmp/kindus-verify-<run_id>/work/cli_videos --json`. Exit code is `0` on `completed`, and stdout JSON prints `run`, `video_path`, and `trace`.

## Gotchas

- Never point `agent_cli.py` or `db-query` at the development `kindus` database. Always use the disposable `kindus_verify_<run_id>` URL from `/tmp/kindus-verify-<run_id>/state.json` or pass `--no-db` to `agent_cli.py`.
- Keep `--run-id` and `--agent-run-id` separate in `control-kindus db-query`. `--run-id` selects the verification session in `/tmp/kindus-verify-<run_id>`, while `--agent-run-id` filters rows in `agent_runs` and `agent_episodes`.
- `control-kindus cleanup` deletes `/tmp/kindus-verify-<run_id>/work` (including `output/agent_runs` and `output/agent_videos`) while keeping `/tmp/kindus-verify-evidence/<run_id>/`. Download any MP4 you need to inspect into the evidence directory before cleanup.
- `main.py` serializes background `/agent/lessons` execution through `AGENT_RENDER_SEMAPHORE = asyncio.Semaphore(1)` while each orchestrator run fans out up to `max_concurrency` (1 or 2) Scene Workers. Concurrent `POST /agent/lessons` requests queue behind the active run.
- `AgentLLMClient` uses a `45.0s` default request timeout and a `90.0s` frontier timeout for `helium`, `hydrogen`, and `pro` models, with a `60.0s` per-`(role_label, model)` cooldown after `429` responses or repeated `5xx`/timeout failures. Lead Orchestrator calls fall back across `planner_model`, `planner_fallback_model`, `planner_tertiary_model`, and `model`, while Scene Worker repair steps fall back across `repair_escalation_model`, `repair_escalation_fallback_model`, and `model`. Use `--timeout 900` when polling live runs.
- `BeatClock` pads each beat inside Manim so `raw_video_duration_s` matches the pre-synthesized beat audio and keeps FFmpeg `tpad_freeze_s` near `0.0`. A large `tpad_freeze_s` indicates the scene under-ran its spoken narration or fell back to un-timed muxing.
- Live runs require a valid `GEMINI_API_KEY` or `GROQ_API_KEY` and network access. If a key or quota is missing, record the failure output and do not mock endpoints to force a pass.
