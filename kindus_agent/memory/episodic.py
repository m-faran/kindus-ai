"""Additive PostgreSQL + pgvector Episodic Memory store for Kindus Reflexion."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any, Iterator, Literal

import psycopg
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import db
import embeddings
from kindus_agent.context_engine import estimate_tokens
from kindus_agent.types import ReflexionNote, ToolObservation, VisualArchetype

_MAX_EPISODE_FIELD_CHARS = 500

_RAW_MANIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("from manim import", re.compile(r"\bfrom\s+manim\s+import\b")),
    ("class GeneratedScene", re.compile(r"\bclass\s+GeneratedScene\b")),
    ("def construct(", re.compile(r"\bdef\s+construct\s*\(")),
    ("self.play(", re.compile(r"\bself\.play\s*\(")),
    ("self.add(", re.compile(r"\bself\.add\s*\(")),
    ("```python", re.compile(r"```\s*python\b", re.IGNORECASE)),
)

_EPISODES_DDL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS agent_episodes (
    episode_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    topic TEXT NOT NULL,
    subject TEXT NOT NULL,
    grade TEXT,
    archetype TEXT NOT NULL,
    outcome TEXT NOT NULL,
    prism_counts JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    vqa_issues JSONB NOT NULL DEFAULT '[]'::jsonb,
    reflexion_notes JSONB NOT NULL DEFAULT '[]'::jsonb,
    embedding vector({embeddings.EMBEDDING_DIM}) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_episodes_embedding_hnsw
    ON agent_episodes USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_agent_episodes_subject_archetype
    ON agent_episodes (subject, archetype);
"""

_UPSERT_EPISODE_SQL = """
INSERT INTO agent_episodes (
    episode_id,
    run_id,
    topic,
    subject,
    grade,
    archetype,
    outcome,
    prism_counts,
    vqa_issues,
    reflexion_notes,
    embedding
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::vector)
ON CONFLICT (episode_id) DO UPDATE SET
    run_id = EXCLUDED.run_id,
    topic = EXCLUDED.topic,
    subject = EXCLUDED.subject,
    grade = EXCLUDED.grade,
    archetype = EXCLUDED.archetype,
    outcome = EXCLUDED.outcome,
    prism_counts = EXCLUDED.prism_counts,
    vqa_issues = EXCLUDED.vqa_issues,
    reflexion_notes = EXCLUDED.reflexion_notes,
    embedding = EXCLUDED.embedding;
"""

ConnFactory = Callable[[], Any]
EmbedFn = Callable[..., list[float]]


def validate_no_raw_manim_code(text: str, field_name: str) -> None:
    """Reject raw Manim source patterns so episodic memory stays compact and declarative."""
    for label, pattern in _RAW_MANIM_PATTERNS:
        if pattern.search(text):
            raise ValueError(
                f"Field {field_name!r} must not contain raw Manim source code ({label!r})."
            )


def _validate_embedding_vector(vector: list[float]) -> list[float]:
    if len(vector) != embeddings.EMBEDDING_DIM:
        raise ValueError(
            f"Expected {embeddings.EMBEDDING_DIM}-dim embedding vector, got {len(vector)}."
        )
    return [float(x) for x in vector]


def _parse_json_field(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        return json.loads(raw) if raw.strip() else default
    return default


class EpisodeRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str = Field(min_length=1, max_length=128)
    run_id: str = Field(min_length=1, max_length=128)
    topic: str = Field(min_length=1, max_length=_MAX_EPISODE_FIELD_CHARS)
    subject: str = Field(min_length=1, max_length=100)
    grade: str | None = None
    archetype: VisualArchetype
    outcome: Literal["completed", "failed", "budget_exceeded"]
    prism_counts: dict[str, int] = Field(default_factory=dict)
    vqa_issues: list[str] = Field(default_factory=list)
    reflexion_notes: list[ReflexionNote] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_episode_payload(self) -> "EpisodeRecord":
        validate_no_raw_manim_code(self.topic, "topic")

        for metric, count in self.prism_counts.items():
            if count < 0:
                raise ValueError(f"prism_counts[{metric!r}] must be >= 0, got {count}.")

        for idx, issue in enumerate(self.vqa_issues):
            field_name = f"vqa_issues[{idx}]"
            if len(issue) > _MAX_EPISODE_FIELD_CHARS:
                raise ValueError(
                    f"{field_name} exceeds {_MAX_EPISODE_FIELD_CHARS} characters ({len(issue)})."
                )
            validate_no_raw_manim_code(issue, field_name)

        for idx, note in enumerate(self.reflexion_notes):
            for attr in ("failure_kind", "root_cause", "do_not_repeat", "next_action"):
                val = getattr(note, attr)
                field_name = f"reflexion_notes[{idx}].{attr}"
                if len(val) > _MAX_EPISODE_FIELD_CHARS:
                    raise ValueError(
                        f"{field_name} exceeds {_MAX_EPISODE_FIELD_CHARS} characters ({len(val)})."
                    )
                validate_no_raw_manim_code(val, field_name)

        return self


class RecallEpisodesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, max_length=300)
    subject: str | None = None
    archetype: VisualArchetype | None = None
    top_k: int = Field(default=4, ge=1, le=10)
    max_tokens: int = Field(default=1_200, ge=100, le=2_000)

    @field_validator("query")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        if len(value.strip()) < 2:
            raise ValueError("query must contain at least 2 non-whitespace characters.")
        return value


class RecalledEpisode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    topic: str
    subject: str
    grade: str | None
    archetype: VisualArchetype
    outcome: str
    similarity: float
    prism_counts: dict[str, int]
    vqa_issues: list[str]
    reflexion_notes: list[ReflexionNote]


class RecallEpisodesResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episodes: list[RecalledEpisode]
    estimated_tokens: int
    truncated_count: int = 0


def _pack_episodes_to_budget(
    candidates: list[RecalledEpisode],
    max_tokens: int,
) -> RecallEpisodesResult:
    packed: list[RecalledEpisode] = []
    truncated_count = 0
    total_candidates = len(candidates)

    for episode in candidates:
        trial_episodes = [*packed, episode]
        trial_result = RecallEpisodesResult(
            episodes=trial_episodes,
            estimated_tokens=max_tokens,
            truncated_count=total_candidates,
        )
        if estimate_tokens(trial_result) <= max_tokens:
            packed.append(episode)
        else:
            truncated_count += 1

    final_tokens = estimate_tokens(packed) if packed else 0
    return RecallEpisodesResult(
        episodes=packed,
        estimated_tokens=final_tokens,
        truncated_count=truncated_count,
    )


class EpisodicMemory:
    """PostgreSQL + pgvector HNSW store for compact cross-run Reflexion episodes."""

    def __init__(
        self,
        conn_factory: ConnFactory | None = None,
        embed_fn: EmbedFn | None = None,
    ) -> None:
        self._conn_factory: ConnFactory = conn_factory or db.get_connection
        self._embed_fn: EmbedFn = embed_fn or embeddings.embed_text
        self._local = threading.local()

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._local.conn = None
            self._local.dsn = None

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        if self._conn_factory is not db.get_connection:
            with self._conn_factory() as conn:
                yield conn
            return

        dsn = db.get_database_url()
        conn = getattr(self._local, "conn", None)
        cached_dsn = getattr(self._local, "dsn", None)
        if conn is None or getattr(conn, "closed", True) or cached_dsn != dsn:
            self.close()
            conn = self._conn_factory()
            self._local.conn = conn
            self._local.dsn = dsn

        try:
            yield conn
        except psycopg.OperationalError:
            self.close()
            raise

    def init_schema(self) -> None:
        if self._conn_factory is db.get_connection:
            self.close()
            with psycopg.connect(db.get_database_url()) as conn:
                with conn.cursor() as cur:
                    cur.execute(_EPISODES_DDL)
                conn.commit()
            return

        with self._conn_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(_EPISODES_DDL)
            conn.commit()

    @staticmethod
    def build_embedding_text(episode: EpisodeRecord) -> str:
        prism_items = [
            f"{k}={v}" for k, v in sorted(episode.prism_counts.items()) if v > 0
        ]
        prism_summary = ", ".join(prism_items) if prism_items else "none"
        parts = [
            f"Topic: {episode.topic}",
            f"Subject: {episode.subject}",
            f"Archetype: {episode.archetype}",
            f"Outcome: {episode.outcome}",
            f"PRISM: {prism_summary}",
        ]
        if episode.vqa_issues:
            parts.append("VQA issues: " + "; ".join(episode.vqa_issues))
        rules = [
            note.do_not_repeat.strip()
            for note in episode.reflexion_notes
            if note.do_not_repeat.strip()
        ]
        if rules:
            parts.append("Do not repeat: " + "; ".join(rules))
        return " | ".join(parts)

    def record_episode(
        self,
        episode: EpisodeRecord,
        *,
        embedding: list[float] | None = None,
    ) -> str:
        validated = EpisodeRecord.model_validate(episode)
        normalized_subject = (
            db.normalize_subject(validated.subject) or validated.subject.strip().lower()
        )
        raw_vector = (
            embedding
            if embedding is not None
            else self._embed_fn(self.build_embedding_text(validated), mode="passage")
        )
        vector = _validate_embedding_vector(raw_vector)

        params = (
            validated.episode_id,
            validated.run_id,
            validated.topic,
            normalized_subject,
            validated.grade,
            validated.archetype,
            validated.outcome,
            json.dumps(validated.prism_counts),
            json.dumps(validated.vqa_issues),
            json.dumps([note.model_dump(mode="json") for note in validated.reflexion_notes]),
            vector,
        )
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(_UPSERT_EPISODE_SQL, params)
            conn.commit()
        return validated.episode_id

    def recall_episodes(
        self,
        query: str,
        *,
        subject: str | None = None,
        archetype: VisualArchetype | None = None,
        top_k: int = 4,
        max_tokens: int = 1_200,
        query_embedding: list[float] | None = None,
    ) -> RecallEpisodesResult:
        args = RecallEpisodesArgs(
            query=query,
            subject=subject,
            archetype=archetype,
            top_k=top_k,
            max_tokens=max_tokens,
        )
        normalized_subject = db.normalize_subject(args.subject)
        raw_vector = (
            query_embedding
            if query_embedding is not None
            else self._embed_fn(args.query.strip(), mode="query")
        )
        vector = _validate_embedding_vector(raw_vector)

        where_clauses: list[str] = []
        where_params: list[Any] = []
        if normalized_subject is not None:
            where_clauses.append("subject = %s")
            where_params.append(normalized_subject)
        if args.archetype is not None:
            where_clauses.append("archetype = %s")
            where_params.append(args.archetype)
        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        sql = f"""
        SELECT
            episode_id,
            topic,
            subject,
            grade,
            archetype,
            outcome,
            prism_counts,
            vqa_issues,
            reflexion_notes,
            (1.0 - (embedding <=> %s::vector)) AS similarity
        FROM agent_episodes
        {where_sql}
        ORDER BY embedding <=> %s::vector ASC
        LIMIT %s;
        """
        params: tuple[Any, ...] = (vector, *where_params, vector, args.top_k)

        with self._connection() as conn:
            with conn.cursor() as cur:
                if where_clauses:
                    try:
                        cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order;")
                    except psycopg.Error:
                        conn.rollback()
                cur.execute(sql, params)
                rows = cur.fetchall()
            conn.commit()

        candidates: list[RecalledEpisode] = []
        for row in rows:
            prism_raw = _parse_json_field(row[6], {})
            vqa_raw = _parse_json_field(row[7], [])
            notes_raw = _parse_json_field(row[8], [])
            candidates.append(
                RecalledEpisode(
                    episode_id=str(row[0]),
                    topic=str(row[1]),
                    subject=str(row[2]),
                    grade=str(row[3]) if row[3] is not None else None,
                    archetype=row[4],
                    outcome=str(row[5]),
                    prism_counts={str(k): int(v) for k, v in prism_raw.items()},
                    vqa_issues=[str(item) for item in vqa_raw],
                    reflexion_notes=[
                        ReflexionNote.model_validate(item) for item in notes_raw
                    ],
                    similarity=float(row[9]),
                )
            )
        return _pack_episodes_to_budget(candidates, max_tokens=args.max_tokens)

    def to_tool_observation(
        self,
        call_id: str,
        result: RecallEpisodesResult,
    ) -> ToolObservation:
        if not result.episodes:
            summary = (
                "No matching prior episodes recalled."
                if result.truncated_count == 0
                else (
                    f"No episodes fit within token budget "
                    f"({result.truncated_count} truncated)."
                )
            )
        else:
            suffix = (
                f" ({result.truncated_count} truncated to token budget)"
                if result.truncated_count > 0
                else ""
            )
            summary = (
                f"Recalled {len(result.episodes)} prior episode(s) "
                f"(~{result.estimated_tokens} tokens){suffix}."
            )
        payload: dict[str, Any] = {
            "episodes": [ep.model_dump(mode="json") for ep in result.episodes],
            "estimated_tokens": result.estimated_tokens,
            "truncated_count": result.truncated_count,
        }
        return ToolObservation(
            call_id=call_id,
            tool_name="recall_episodes",
            ok=True,
            summary=summary,
            payload=payload,
            truncated=result.truncated_count > 0,
        )


__all__ = [
    "EpisodeRecord",
    "EpisodicMemory",
    "RecallEpisodesArgs",
    "RecallEpisodesResult",
    "RecalledEpisode",
    "validate_no_raw_manim_code",
]
