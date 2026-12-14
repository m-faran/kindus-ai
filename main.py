"""Phase 4: FastAPI backend with Postgres persistence and Hybrid Syllabus + Template RAG."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse

from agent import (
    LLMConfig,
    ManimAgent,
    build_scene_prompt,
    format_curriculum_context,
    format_template_context,
    resolve_llm_config,
)
from db import (
    get_job,
    init_db,
    list_jobs,
    save_job,
    search_curriculum,
    search_templates,
)
from embeddings import embed_text
from renderer import render_with_self_healing
from schemas import LessonRequest, LessonStatusResponse, SceneProgress
from tts import is_tts_available, synthesize_scene_audio
from video_stitcher import mux_scene_audio, stitch_videos

load_dotenv()

logger = logging.getLogger(__name__)

VIDEOS_DIR = Path("output/videos")
JOBS_WORK_DIR = Path("output/jobs")
RENDER_SEMAPHORE = asyncio.Semaphore(2)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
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
    grade: str,
    top_k: int = 3,
) -> tuple[str, list[str]]:
    """Retrieve hybrid RRF curriculum chunks and return formatted context + source labels."""
    try:
        query_vec = embed_text(f"{subject} grade {grade}: {topic}")
        chunks = search_curriculum(
            query=topic,
            query_embedding=query_vec,
            subject=subject,
            grade=grade,
            top_k=top_k,
        )
        labels = [f"{c.source_title} — {c.section_heading} (grade {c.grade})" for c in chunks]
        return format_curriculum_context(chunks), labels
    except Exception as exc:  # noqa: BLE001
        logger.warning("Curriculum RAG retrieval skipped: %s", exc)
        return "", []


def retrieve_template_context(scene_query: str, top_k: int = 2) -> tuple[str, list[str]]:
    """Retrieve hybrid RRF Manim templates and return formatted context + template names."""
    try:
        query_vec = embed_text(scene_query)
        templates = search_templates(
            query=scene_query,
            query_embedding=query_vec,
            top_k=top_k,
        )
        names = [t.name for t in templates]
        return format_template_context(templates), names
    except Exception as exc:  # noqa: BLE001
        logger.warning("Template RAG retrieval skipped: %s", exc)
        return "", []


async def run_lesson_job(job_id: str, request: LessonRequest, config: LLMConfig) -> None:
    """Execute Hybrid RAG retrieval, Stage A planning, Stage B rendering, and Stage C stitching."""
    job = get_job(job_id)
    if job is None:
        return

    job_work_dir = JOBS_WORK_DIR / job_id
    final_mp4_path = VIDEOS_DIR / f"{job_id}.mp4"

    try:
        async with RENDER_SEMAPHORE:
            agent = ManimAgent(config)

            await asyncio.to_thread(_update_job, job, status="planning")
            curriculum_ctx, retrieved_sources = await asyncio.to_thread(
                retrieve_curriculum_context,
                request.topic,
                request.subject,
                request.grade,
            )
            if retrieved_sources:
                await asyncio.to_thread(_update_job, job, retrieved_sources=retrieved_sources)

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

            scene_mp4s: list[Path] = []
            prev_summary: str | None = None
            total_scenes = len(plan.scenes)
            used_templates: list[str] = list(job.used_templates)

            for idx, scene in enumerate(plan.scenes):
                job.scenes[idx].status = "rendering"
                await asyncio.to_thread(
                    _update_job, job, status=f"rendering_scene_{idx + 1}_of_{total_scenes}"
                )

                wav_path: Path | None = None
                audio_dur: float | None = None
                if tts_enabled:
                    wav_path = job_work_dir / f"scene_{scene.scene_number:02d}.wav"
                    spoken_text = scene.narration_script or scene.caption_summary
                    audio_dur = await asyncio.to_thread(
                        synthesize_scene_audio,
                        spoken_text,
                        wav_path,
                        request.voice,
                    )

                template_query = (
                    f"{request.topic}. {scene.scene_title}: {scene.visual_instructions}"
                )
                template_ctx, tpl_names = await asyncio.to_thread(
                    retrieve_template_context,
                    template_query,
                )
                for name in tpl_names:
                    if name not in used_templates:
                        used_templates.append(name)
                if tpl_names:
                    await asyncio.to_thread(_update_job, job, used_templates=used_templates)

                scene_prompt = build_scene_prompt(
                    lesson_topic=request.topic,
                    scene=scene,
                    total_scenes=total_scenes,
                    previous_summary=prev_summary,
                    style_guide=plan.style_guide,
                    target_duration_seconds=(audio_dur + 0.4) if audio_dur else None,
                )
                result = await asyncio.to_thread(
                    render_with_self_healing,
                    topic=scene_prompt,
                    agent=agent,
                    output_dir=job_work_dir,
                    output_name=f"scene_{scene.scene_number:02d}",
                    max_attempts=3,
                    extra_context=template_ctx or None,
                    style_guide=plan.style_guide,
                    scene_badge=f"{idx + 1} / {total_scenes}",
                )
                job.scenes[idx].attempts = result.attempts
                job.scenes[idx].duration_seconds = result.duration_seconds
                job.scenes[idx].visual_qa_passed = result.visual_qa_passed
                job.scenes[idx].layout_issues = list(result.layout_issues)
                job.scenes[idx].used_fallback = result.used_fallback

                if not result.success or not result.mp4_path:
                    err_msg = result.errors[-1] if result.errors else "Scene render failed."
                    job.scenes[idx].status = "failed"
                    job.scenes[idx].error = err_msg
                    raise RuntimeError(
                        f"Scene {scene.scene_number} ({scene.scene_title}) failed: {err_msg}"
                    )

                clip_path = Path(result.mp4_path)
                if wav_path is not None and wav_path.exists():
                    muxed_mp4 = job_work_dir / f"scene_{scene.scene_number:02d}_av.mp4"
                    await asyncio.to_thread(mux_scene_audio, clip_path, wav_path, muxed_mp4)
                    clip_path = muxed_mp4

                job.scenes[idx].status = "completed"
                scene_mp4s.append(clip_path)
                prev_summary = f"{scene.scene_title}: {scene.caption_summary}"
                await asyncio.to_thread(_update_job, job)

            await asyncio.to_thread(_update_job, job, status="stitching")
            info = await asyncio.to_thread(
                stitch_videos, scene_mp4s, final_mp4_path, has_audio=tts_enabled
            )
            await asyncio.to_thread(
                _update_job,
                job,
                status="completed",
                video_url=f"/videos/{job_id}.mp4",
                video_path=str(final_mp4_path.resolve()),
                duration_seconds=round(float(info["duration"]), 2),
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
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.get("/videos/{job_id}.mp4")
def get_video(job_id: str) -> FileResponse:
    job = get_job(job_id)
    candidate = Path(job.video_path) if job and job.video_path else VIDEOS_DIR / f"{job_id}.mp4"
    if not candidate.exists():
        raise HTTPException(status_code=404, detail=f"Video for job '{job_id}' not found.")
    return FileResponse(candidate, media_type="video/mp4", filename=f"{job_id}.mp4")
