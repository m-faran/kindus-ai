"""Pydantic schemas for Phase 3 multi-scene storyboards and FastAPI lesson jobs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SceneSpec(BaseModel):
    scene_number: int = Field(ge=1, le=4)
    scene_title: str = Field(min_length=2, max_length=100)
    visual_instructions: str = Field(min_length=15)
    caption_summary: str = Field(min_length=5, max_length=160)
    recommended_primitives: list[str] = Field(default_factory=list)


class LessonPlan(BaseModel):
    topic: str = Field(min_length=2)
    target_grade: str = "high school"
    scenes: list[SceneSpec] = Field(min_length=3, max_length=4)


class LessonRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=300)
    subject: str = Field(default="physics", max_length=60)
    grade: str = Field(default="9", max_length=30)
    provider: Literal["groq", "gemini"] | None = None
    model: str | None = None


class SceneProgress(BaseModel):
    scene_number: int
    scene_title: str
    caption_summary: str
    status: Literal["pending", "rendering", "completed", "failed"] = "pending"
    attempts: int = 0
    duration_seconds: float | None = None
    error: str | None = None


class LessonStatusResponse(BaseModel):
    job_id: str
    topic: str
    subject: str
    grade: str
    provider: str
    model: str
    status: str
    created_at: str
    updated_at: str
    scenes: list[SceneProgress] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    used_templates: list[str] = Field(default_factory=list)
    video_url: str | None = None
    video_path: str | None = None
    duration_seconds: float | None = None
    error: str | None = None
