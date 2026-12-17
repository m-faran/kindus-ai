"""Pydantic schemas for Kindus storyboards, layout archetypes, and FastAPI lesson jobs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

VisualArchetype = Literal[
    "axes_plot",
    "two_panel_comparison",
    "process_flow",
    "energy_stack",
    "particle_motion",
    "geometric_diagram",
]


class SceneSpec(BaseModel):
    scene_number: int = Field(ge=1, le=4)
    scene_title: str = Field(min_length=2, max_length=100)
    visual_archetype: VisualArchetype = Field(default="process_flow")
    visual_instructions: str = Field(min_length=15)
    caption_summary: str = Field(min_length=5, max_length=160)
    narration_script: str = Field(default="", max_length=450)
    transition_note: str = Field(default="", max_length=250)
    recommended_primitives: list[str] = Field(default_factory=list)


class StyleGuide(BaseModel):
    primary_color: str = "BLUE"
    secondary_color: str = "YELLOW"
    accent_color: str = "ORANGE"
    muted_color: str = "GRAY_B"
    background_color: str = "#0F172A"
    font_family: str = "DejaVu Sans"
    title_font_size: int = 28
    caption_font_size: int = 22
    entity_colors: dict[str, str] = Field(default_factory=dict)
    notation_conventions: list[str] = Field(default_factory=list)


class SharedContinuity(BaseModel):
    canonical_equations: list[str] = Field(default_factory=list)
    key_values: dict[str, str] = Field(default_factory=dict)
    axes_range: str = ""
    entity_roles: dict[str, str] = Field(default_factory=dict)


class LessonPlan(BaseModel):
    topic: str = Field(min_length=2)
    target_grade: str = "high school"
    style_guide: StyleGuide = Field(default_factory=StyleGuide)
    shared_continuity: SharedContinuity = Field(default_factory=SharedContinuity)
    scenes: list[SceneSpec] = Field(min_length=3, max_length=4)


class LessonRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=300)
    subject: str = Field(default="physics", max_length=60)
    grade: str | None = Field(default=None, max_length=30)
    provider: Literal["groq", "gemini"] | None = None
    model: str | None = None
    enable_tts: bool | None = None
    voice: str | None = None


class SceneProgress(BaseModel):
    scene_number: int
    scene_title: str
    caption_summary: str
    narration_script: str | None = None
    status: Literal["pending", "rendering", "completed", "failed"] = "pending"
    attempts: int = 0
    duration_seconds: float | None = None
    error: str | None = None
    visual_qa_passed: bool | None = None
    layout_issues: list[str] = Field(default_factory=list)
    used_fallback: bool = False


class LessonStatusResponse(BaseModel):
    job_id: str
    topic: str
    subject: str
    grade: str | None = None
    provider: str
    model: str
    planner_model: str | None = None
    status: str
    created_at: str
    updated_at: str
    style_guide: StyleGuide | None = None
    scenes: list[SceneProgress] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    used_archetypes: list[str] = Field(default_factory=list)
    rag_error: str | None = None
    video_url: str | None = None
    video_path: str | None = None
    duration_seconds: float | None = None
    error: str | None = None
