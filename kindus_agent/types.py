"""Standalone Pydantic v2 domain types for the Kindus autonomous agent."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from schemas import LessonPlan, SceneBeat, SceneSpec, SharedContinuity, StyleGuide, VisualArchetype

AgentPhase = Literal[
    "INIT",
    "ACTING",
    "OBSERVING",
    "REFLECTING",
    "COMPACTING",
    "COMPLETED",
    "FAILED",
    "BUDGET_EXCEEDED",
]

ArtifactKind = Literal[
    "manim_source",
    "traceback",
    "layout_report",
    "video_mp4",
    "audio_wav",
    "contact_sheet_png",
    "json_trace",
    "other",
]

COMPACTION_PINNED_FIELDS: tuple[str, ...] = (
    "goal_and_constraints",
    "shared_continuity",
    "verified_artifacts",
    "open_work",
    "active_reflexions",
    "curriculum_facts",
)


class AgentBudget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_steps: int = Field(default=16, gt=0)
    max_tokens: int = Field(default=120_000, gt=0)
    max_wall_seconds: float = Field(default=300.0, gt=0.0)
    max_compactions: int = Field(default=4, gt=0)
    working_context_tokens: int = Field(default=16_000, gt=0)


class AgentGoal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    topic: str
    subject: str = "physics"
    grade: str | None = None
    scene_number: int | None = None
    scene_title: str | None = None
    visual_archetype: VisualArchetype | None = None
    visual_instructions: str = ""
    caption_summary: str = ""
    narration_script: str = ""
    style_guide: StyleGuide | None = None
    shared_continuity: SharedContinuity | None = None
    curriculum_facts: str = ""
    beats: list[SceneBeat] = Field(default_factory=list)
    target_duration_seconds: float | None = Field(default=None, gt=0.0)
    transition_note: str = ""
    recommended_primitives: list[str] = Field(default_factory=list)
    prior_scenes: list[str] = Field(default_factory=list)
    total_scenes: int | None = None


class ArtifactRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    artifact_id: str
    kind: ArtifactKind
    path: str
    sha256: str
    summary: str
    byte_size: int = Field(ge=0)


class ToolCallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    name: str
    arguments_json: str
    extra_content: dict[str, Any] | None = None


class ToolObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    tool_name: str
    ok: bool
    summary: str
    payload: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    truncated: bool = False

    def to_tool_message_content(self) -> str:
        return self.model_dump_json(exclude_none=True)


class ReflexionNote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    failure_kind: str
    root_cause: str
    do_not_repeat: str
    next_action: str
    step_index: int = Field(ge=0)


class CompactionCheckpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal_and_constraints: dict[str, Any]
    shared_continuity: dict[str, Any]
    verified_artifacts: list[ArtifactRef]
    open_work: list[str]
    active_reflexions: list[ReflexionNote]
    curriculum_facts: list[str]
    epoch: int = Field(ge=1)
    compacted_turn_count: int = Field(ge=0)


class UsageTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens_supported: bool = False
    model: str = ""
    latency_ms: float = 0.0
    slot0_sha256: str = ""


class SceneArtifactSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_number: int
    scene_title: str
    visual_archetype: VisualArchetype
    status: Literal["completed", "failed", "budget_exceeded"]
    video_artifact: ArtifactRef | None = None
    audio_artifact: ArtifactRef | None = None
    contact_sheet_artifact: ArtifactRef | None = None
    duration_seconds: float | None = None
    prism_counts: dict[str, int] = Field(default_factory=dict)
    vqa_passed: bool | None = None
    vqa_issues: list[str] = Field(default_factory=list)
    reflexions: list[ReflexionNote] = Field(default_factory=list)
    steps_used: int = 0
    compactions_used: int = 0
    error: str | None = None
    beat_sync_metrics: dict[str, Any] = Field(default_factory=dict)


class AgentRunState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    phase: AgentPhase = "INIT"
    goal: AgentGoal
    budget: AgentBudget
    step_count: int = 0
    compaction_count: int = 0
    total_prompt_tokens: int = 0
    total_cached_tokens: int = 0
    total_completion_tokens: int = 0
    elapsed_seconds: float = 0.0
    rag_queries_count: int = 0
    rag_filter_tiers: list[str] = Field(default_factory=list)
    episode_recalls: int = 0
    tool_calls_total: int = 0
    verified_artifacts: list[ArtifactRef] = Field(default_factory=list)
    active_reflexions: list[ReflexionNote] = Field(default_factory=list)
    curriculum_facts: list[str] = Field(default_factory=list)
    open_work: list[str] = Field(default_factory=list)
    usage_log: list[UsageTelemetry] = Field(default_factory=list)
    final_summary: str = ""
    error: str | None = None


class AgentRunResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    topic: str
    subject: str
    grade: str | None = None
    status: str
    provider: str
    model: str
    created_at: str
    updated_at: str
    video_url: str | None = None
    error: str | None = None
    scenes: list[SceneArtifactSummary] = Field(default_factory=list)
    telemetry: dict[str, Any] = Field(default_factory=dict)


__all__ = [
    "AgentBudget",
    "AgentGoal",
    "AgentPhase",
    "AgentRunResponse",
    "AgentRunState",
    "ArtifactKind",
    "ArtifactRef",
    "COMPACTION_PINNED_FIELDS",
    "CompactionCheckpoint",
    "LessonPlan",
    "ReflexionNote",
    "SceneArtifactSummary",
    "SceneBeat",
    "SceneSpec",
    "SharedContinuity",
    "StyleGuide",
    "ToolCallRequest",
    "ToolObservation",
    "UsageTelemetry",
    "VisualArchetype",
]
