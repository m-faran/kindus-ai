# Lesson Generation & Video API

The Lesson Generation & Video API lets a user submit a STEM topic over HTTP, monitor multi-scene planning, rendering, and stitching progress, list past jobs, and stream or download the resulting MP4 video.

## Sub-features

- `api-health` confirms the FastAPI service and Swagger OpenAPI specification are live.
- `api-submit` accepts a lesson request (`202 Accepted`) with job ID, provider, and queued status.
- `api-poll` tracks status transitions (`queued` → `planning` → `rendering_scene_X_of_Y` → `stitching` → `completed`) and scene metadata.
- `api-list-and-persist` lists jobs via `GET /lessons` and confirms matching persisted state in PostgreSQL `jobs`.
- `api-video-serve` streams a browser-compatible H.264/AAC MP4 at `GET /videos/{job_id}.mp4`.
- `api-error-handling` returns `422` for invalid payloads, `400` for unconfigured providers, and `404` for unknown job or video IDs.

## How to get to it (user POV)

- Call `GET /health` or open `GET /docs` in a browser.
- Submit `POST /lessons` with JSON `{"topic": ..., "subject": ..., "grade": ...}`.
- Poll `GET /lessons/{job_id}` or list all lessons via `GET /lessons`.
- Fetch the rendered lesson video at `GET /videos/{job_id}.mp4`.

## Driving it with control-kindus

Preconditions:

- An isolated instance is running via `".agents/skills/verify/scripts/control-kindus" launch` (`--seed fixture` or `--seed clone`).
- `".agents/skills/verify/scripts/control-kindus" doctor` passes; `gemini_api_key_present` or `groq_api_key_present` is `true` for full live rendering (`api-submit`, `api-poll`, `api-video-serve`).

- **Check health and empty job list.** Query `/health` and `/lessons`. Run `".agents/skills/verify/scripts/control-kindus" api GET /health --expect-status 200 --save-evidence api-health` and `".agents/skills/verify/scripts/control-kindus" api GET /lessons --expect-status 200 --save-evidence api-lessons-initial`. Status `200` returns `{"status": "ok"}` and `[]`.
- **Verify validation and 404 paths.** Send a 1-char topic and query missing IDs. Run `".agents/skills/verify/scripts/control-kindus" api POST /lessons --json '{"topic":"a"}' --expect-status 422 --save-evidence api-invalid-topic`, `".agents/skills/verify/scripts/control-kindus" api GET /lessons/nonexistent --expect-status 404 --save-evidence api-missing-job`, and `".agents/skills/verify/scripts/control-kindus" api GET /videos/nonexistent.mp4 --expect-status 404 --save-evidence api-missing-video`. FastAPI returns HTTP `422` and `404` JSON detail payloads.
- **Submit a lesson request.** Post a real topic to `POST /lessons`. Run `".agents/skills/verify/scripts/control-kindus" api POST /lessons --json '{"topic":"Explain Newton Second Law F = ma","subject":"physics","grade":"9","enable_tts":true}' --expect-status 202 --save-evidence api-create-lesson`. Response status is `202` with a 12-char `job_id`, `status: "queued"`, and resolved `provider`/`model`.
- **Poll until terminal state.** Monitor progress and check Postgres persistence. Run `".agents/skills/verify/scripts/control-kindus" poll-lesson <job_id> --timeout 360 --interval 3 --save-evidence api-poll-lesson`. Transitions progress through `planning`, `rendering_scene_1_of_N`, `stitching`, and `completed`, with `video_url: "/videos/<job_id>.mp4"` and matching `db_row` in Postgres.
- **Confirm listing and download MP4.** List lessons, download the MP4, and inspect streams. Run `".agents/skills/verify/scripts/control-kindus" api GET /lessons --expect-status 200 --save-evidence api-lessons-after`, `".agents/skills/verify/scripts/control-kindus" api GET /videos/<job_id>.mp4 --out /tmp/kindus-verify-evidence/lesson.mp4 --expect-status 200 --save-evidence api-download-video`, and `".agents/skills/verify/scripts/control-kindus" probe-media /tmp/kindus-verify-evidence/lesson.mp4 --save-evidence api-probe-video`. `ffprobe` confirms `h264`, `yuv420p`, `854x480`, `aac` audio stream (when TTS enabled), and positive duration.

## Gotchas

- `POST /lessons` returns `202` immediately while `run_lesson_job` executes in a `BackgroundTasks` worker protected by `RENDER_SEMAPHORE = asyncio.Semaphore(2)`. Always poll `GET /lessons/{job_id}` instead of assuming immediate completion.
- Live lesson generation requires a valid `GEMINI_API_KEY` or `GROQ_API_KEY` and network access to the LLM provider; if absent or rate-limited, record the exact failure in `api-poll-lesson` and do not mock the API endpoint to force a pass.
- `main.py` deletes `output/jobs/{job_id}` in its `finally` block after stitching, so intermediate per-scene clips are removed once `completed` is reached.
- `POST /lessons` resolves relative `output/videos` from Uvicorn's working directory; never launch Uvicorn from the repo root during verification.
