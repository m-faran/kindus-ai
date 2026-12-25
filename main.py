"""Phase 4: FastAPI backend with Postgres persistence and Hybrid Syllabus + Template RAG."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent import (
    LLMConfig,
    ManimAgent,
    format_curriculum_context,
    resolve_llm_config,
)
from db import (
    build_curriculum_query,
    get_job,
    init_db,
    list_jobs,
    save_job,
    search_curriculum,
)
from embeddings import embed_text
from lesson_runner import execute_lesson_scenes
from kindus_agent.llm_client import AgentLLMClient
from kindus_agent.memory.episodic import EpisodicMemory
from kindus_agent.orchestrator import LessonOrchestrator
from kindus_agent.runs_db import AgentRunsDB
from kindus_agent.types import AgentRunResponse, SceneArtifactSummary
from schemas import LessonRequest, LessonStatusResponse, SceneProgress
from tts import is_tts_available

load_dotenv()

logger = logging.getLogger(__name__)

VIDEOS_DIR = Path("output/videos")
JOBS_WORK_DIR = Path("output/jobs")
RENDER_SEMAPHORE = asyncio.Semaphore(2)
AGENT_VIDEOS_DIR = Path("output/agent_videos")
AGENT_RUNS_DIR = Path("output/agent_runs")
AGENT_RENDER_SEMAPHORE = asyncio.Semaphore(1)
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
agent_runs_db = AgentRunsDB()


class AgentLessonRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=300)
    subject: str = Field(default="physics", max_length=60)
    grade: str | None = Field(default=None, max_length=30)
    provider: Literal["groq", "gemini"] | None = None
    model: str | None = None
    enable_tts: bool | None = None
    enable_vqa: bool = False
    voice: str | None = None
    max_concurrency: int = Field(default=2, ge=1, le=2)


def _validate_job_id(job_id: str) -> str:
    if not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=400, detail=f"Invalid job_id '{job_id}'.")
    return job_id


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    AgentRunsDB().init_schema()
    EpisodicMemory().init_schema()
    yield


app = FastAPI(
    title="Kindus API",
    version="0.4.0",
    description="Multi-scene text-to-video math & science Manim AI agent with Hybrid RAG",
    lifespan=lifespan,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _update_job(job: LessonStatusResponse, **fields: object) -> None:
    for key, value in fields.items():
        setattr(job, key, value)
    job.updated_at = _now_iso()
    save_job(job)


def retrieve_curriculum_context(
    topic: str,
    subject: str,
    grade: str | None,
    top_k: int = 3,
) -> tuple[str, list[str], str | None]:
    """Retrieve hybrid RRF curriculum chunks and return context, source labels, and any error."""
    try:
        query_text = build_curriculum_query(topic)
        query_vec = embed_text(query_text, mode="query")
        chunks = search_curriculum(
            query=query_text,
            query_embedding=query_vec,
            subject=subject,
            grade=grade,
            top_k=top_k,
        )
        matched_tier = chunks[0].filter_tier if chunks else "abstained"
        logger.info(
            "Curriculum RAG retrieval query=%r subject=%s grade=%s tier=%s hits=%d",
            query_text,
            subject,
            grade,
            matched_tier,
            len(chunks),
        )
        labels = [f"{c.source_title} — {c.section_heading} (grade {c.grade})" for c in chunks]
        return format_curriculum_context(chunks), labels, None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Curriculum RAG retrieval failed: %s", exc)
        return "", [], str(exc)


async def run_lesson_job(job_id: str, request: LessonRequest, config: LLMConfig) -> None:
    """Execute Hybrid RAG retrieval, Stage A planning, Stage B rendering, and Stage C stitching."""
    job = get_job(job_id)
    if job is None:
        return

    jobs_root = JOBS_WORK_DIR.resolve()
    videos_root = VIDEOS_DIR.resolve()
    job_work_dir = (JOBS_WORK_DIR / job_id).resolve()
    final_mp4_path = (VIDEOS_DIR / f"{job_id}.mp4").resolve()
    if not job_work_dir.is_relative_to(jobs_root) or not final_mp4_path.is_relative_to(videos_root):
        await asyncio.to_thread(_update_job, job, status="failed", error="Invalid job_id path.")
        return

    try:
        async with RENDER_SEMAPHORE:
            agent = ManimAgent(config)

            await asyncio.to_thread(_update_job, job, status="planning")
            curriculum_ctx, retrieved_sources, rag_error = await asyncio.to_thread(
                retrieve_curriculum_context,
                request.topic,
                request.subject,
                request.grade,
            )
            if retrieved_sources or rag_error:
                await asyncio.to_thread(
                    _update_job,
                    job,
                    retrieved_sources=retrieved_sources,
                    rag_error=rag_error,
                )

            plan = await asyncio.to_thread(
                agent.plan_lesson,
                request.topic,
                request.subject,
                request.grade,
                curriculum_ctx or None,
            )
            await asyncio.to_thread(
                _update_job,
                job,
                style_guide=plan.style_guide,
                scenes=[
                    SceneProgress(
                        scene_number=s.scene_number,
                        scene_title=s.scene_title,
                        caption_summary=s.caption_summary,
                        narration_script=s.narration_script or s.caption_summary,
                    )
                    for s in plan.scenes
                ],
            )

            tts_requested = (
                request.enable_tts
                if request.enable_tts is not None
                else os.getenv("ENABLE_TTS", "true").strip().lower() == "true"
            )
            tts_enabled = tts_requested and is_tts_available()
            total_scenes = len(plan.scenes)
            used_archetypes: list[str] = list(job.used_archetypes)

            def _on_start(idx: int, _scene: object) -> None:
                job.scenes[idx].status = "rendering"
                _update_job(job, status=f"rendering_scene_{idx + 1}_of_{total_scenes}")

            def _on_finish(idx: int, scene: object, result: object) -> None:
                arch = getattr(scene, "visual_archetype", "")
                if arch and arch not in used_archetypes:
                    used_archetypes.append(arch)
                job.scenes[idx].attempts = result.attempts
                job.scenes[idx].duration_seconds = result.duration_seconds
                job.scenes[idx].visual_qa_passed = result.visual_qa_passed
                job.scenes[idx].layout_issues = list(result.layout_issues)
                job.scenes[idx].used_fallback = result.used_fallback
                if not result.success or not result.mp4_path:
                    err_msg = result.errors[-1] if result.errors else "Scene render failed."
                    job.scenes[idx].status = "failed"
                    job.scenes[idx].error = err_msg
                else:
                    job.scenes[idx].status = "completed"
                _update_job(job, used_archetypes=used_archetypes)

            def _on_stitch_start() -> None:
                _update_job(job, status="stitching")

            await asyncio.to_thread(_update_job, job, status=f"rendering_scene_1_of_{total_scenes}")
            exec_res = await asyncio.to_thread(
                execute_lesson_scenes,
                plan=plan,
                work_dir=job_work_dir,
                final_mp4_path=final_mp4_path,
                coder=agent,
                max_attempts=3,
                timeout_seconds=90,
                enable_tts=tts_enabled,
                voice=request.voice,
                strict=True,
                fail_on_tts_error=True,
                on_scene_start=_on_start,
                on_scene_finish=_on_finish,
                on_stitch_start=_on_stitch_start,
            )
            await asyncio.to_thread(
                _update_job,
                job,
                status="completed",
                used_archetypes=exec_res.used_archetypes or used_archetypes,
                video_url=f"/videos/{job_id}.mp4",
                video_path=exec_res.mp4_path,
                duration_seconds=exec_res.video_duration_seconds,
                scene_durations=exec_res.scene_durations,
            )
    except Exception as exc:  # noqa: BLE001
        await asyncio.to_thread(_update_job, job, status="failed", error=str(exc))
    finally:
        shutil.rmtree(job_work_dir, ignore_errors=True)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/lessons", status_code=202, response_model=LessonStatusResponse)
def create_lesson(
    request: LessonRequest,
    background_tasks: BackgroundTasks,
) -> LessonStatusResponse:
    try:
        config = resolve_llm_config(provider=request.provider, model=request.model)
    except SystemExit as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job_id = uuid.uuid4().hex[:12]
    now = _now_iso()
    job = LessonStatusResponse(
        job_id=job_id,
        topic=request.topic,
        subject=request.subject,
        grade=request.grade,
        provider=config.provider,
        model=config.model,
        planner_model=config.planner_model,
        status="queued",
        created_at=now,
        updated_at=now,
    )
    save_job(job)
    background_tasks.add_task(run_lesson_job, job_id, request, config)
    return job


@app.get("/lessons", response_model=list[LessonStatusResponse])
def list_all_lessons() -> list[LessonStatusResponse]:
    return list_jobs()


@app.get("/lessons/{job_id}", response_model=LessonStatusResponse)
def get_lesson(job_id: str) -> LessonStatusResponse:
    _validate_job_id(job_id)
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.get("/videos/{job_id}.mp4")
def get_video(job_id: str) -> FileResponse:
    _validate_job_id(job_id)
    job = get_job(job_id)
    videos_root = VIDEOS_DIR.resolve()
    candidate = Path(job.video_path) if job and job.video_path else VIDEOS_DIR / f"{job_id}.mp4"
    resolved = candidate.resolve()
    if not resolved.is_relative_to(videos_root):
        raise HTTPException(status_code=400, detail="Video path outside authorized directory.")
    if not resolved.exists():
        raise HTTPException(status_code=404, detail=f"Video for job '{job_id}' not found.")
    return FileResponse(resolved, media_type="video/mp4", filename=f"{job_id}.mp4")


async def run_agent_lesson_job(
    run_id: str,
    request: AgentLessonRequest,
    config: LLMConfig,
) -> None:
    """Execute Lead Orchestrator lesson generation and persist updates to agent_runs."""
    run = await asyncio.to_thread(agent_runs_db.get_run, run_id)
    if run is None:
        return

    runs_root = AGENT_RUNS_DIR.resolve()
    videos_root = AGENT_VIDEOS_DIR.resolve()
    run_dir = (AGENT_RUNS_DIR / run_id).resolve()
    final_mp4 = (AGENT_VIDEOS_DIR / f"{run_id}.mp4").resolve()
    if not run_dir.is_relative_to(runs_root) or not final_mp4.is_relative_to(videos_root):
        failed = run.model_copy(
            update={"status": "failed", "error": "Invalid run_id path.", "updated_at": _now_iso()}
        )
        await asyncio.to_thread(agent_runs_db.save_run, failed)
        return

    try:
        async with AGENT_RENDER_SEMAPHORE:
            tts_requested = (
                request.enable_tts
                if request.enable_tts is not None
                else os.getenv("ENABLE_TTS", "true").strip().lower() == "true"
            )
            tts_enabled = tts_requested and is_tts_available()

            def _on_status(
                status: str,
                scenes: list[SceneArtifactSummary],
                telemetry: dict[str, Any],
            ) -> None:
                updated = run.model_copy(
                    update={
                        "status": status,
                        "scenes": list(scenes),
                        "telemetry": dict(telemetry),
                        "updated_at": _now_iso(),
                    }
                )
                agent_runs_db.save_run(updated)

            orchestrator = LessonOrchestrator(
                llm_client=AgentLLMClient(config),
                episodic_memory=EpisodicMemory(),
                runs_base_dir=AGENT_RUNS_DIR,
                videos_dir=AGENT_VIDEOS_DIR,
                max_concurrency=request.max_concurrency,
                enable_tts=tts_enabled,
                enable_vqa=request.enable_vqa,
                voice=request.voice,
                status_callback=_on_status,
            )
            result = await asyncio.to_thread(
                orchestrator.run,
                request.topic,
                subject=request.subject,
                grade=request.grade,
                run_id=run_id,
            )
            final_response = result.response.model_copy(
                update={"created_at": run.created_at, "updated_at": _now_iso()}
            )
            await asyncio.to_thread(
                agent_runs_db.save_run,
                final_response,
                video_path=result.video_path,
                trace=result.trace,
            )
    except Exception as exc:  # noqa: BLE001
        failed = run.model_copy(
            update={"status": "failed", "error": str(exc), "updated_at": _now_iso()}
        )
        await asyncio.to_thread(agent_runs_db.save_run, failed)


@app.post("/agent/lessons", status_code=202, response_model=AgentRunResponse)
def create_agent_lesson(
    request: AgentLessonRequest,
    background_tasks: BackgroundTasks,
) -> AgentRunResponse:
    try:
        config = resolve_llm_config(provider=request.provider, model=request.model)
    except SystemExit as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    run_id = uuid.uuid4().hex[:12]
    now = _now_iso()
    run = AgentRunResponse(
        run_id=run_id,
        topic=request.topic,
        subject=request.subject,
        grade=request.grade,
        status="queued",
        provider=config.provider,
        model=config.model,
        created_at=now,
        updated_at=now,
    )
    agent_runs_db.save_run(run)
    background_tasks.add_task(run_agent_lesson_job, run_id, request, config)
    return run


@app.get("/agent/lessons", response_model=list[AgentRunResponse])
def list_agent_lessons() -> list[AgentRunResponse]:
    return agent_runs_db.list_runs()


@app.get("/agent/lessons/{run_id}", response_model=AgentRunResponse)
def get_agent_lesson(run_id: str) -> AgentRunResponse:
    _validate_job_id(run_id)
    run = agent_runs_db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Agent run '{run_id}' not found.")
    return run


@app.get("/agent/lessons/{run_id}/trace")
def get_agent_lesson_trace(run_id: str) -> dict[str, Any]:
    _validate_job_id(run_id)
    record = agent_runs_db.get_run_record(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Agent run '{run_id}' not found.")
    return record["trace"]


@app.get("/agent/videos/{run_id}.mp4")
def get_agent_video(run_id: str) -> FileResponse:
    _validate_job_id(run_id)
    record = agent_runs_db.get_run_record(run_id)
    videos_root = AGENT_VIDEOS_DIR.resolve()
    raw_video_path = record.get("video_path") if record else None
    candidate = Path(raw_video_path) if raw_video_path else AGENT_VIDEOS_DIR / f"{run_id}.mp4"
    resolved = candidate.resolve()
    if not resolved.is_relative_to(videos_root):
        raise HTTPException(status_code=400, detail="Video path outside authorized directory.")
    if not resolved.exists():
        raise HTTPException(status_code=404, detail=f"Video for agent run '{run_id}' not found.")
    return FileResponse(resolved, media_type="video/mp4", filename=f"{run_id}.mp4")
