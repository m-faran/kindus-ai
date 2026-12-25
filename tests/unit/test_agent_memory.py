"""Offline unit tests for SemanticMemory and EpisodicMemory."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

import agent
import db
from embeddings import EMBEDDING_DIM
from kindus_agent.context_engine import estimate_tokens
from kindus_agent.memory import (
    CurriculumSourceSummary,
    EpisodeRecord,
    EpisodicMemory,
    RecallEpisodesArgs,
    RecallEpisodesResult,
    RecalledEpisode,
    SearchCurriculumArgs,
    SemanticMemory,
    SemanticSearchResult,
    validate_no_raw_manim_code,
)
from kindus_agent.types import ReflexionNote, ToolObservation

pytestmark = pytest.mark.unit


class _FakeCursor:
    def __init__(self, rows: list[tuple[Any, ...]] | None = None) -> None:
        self.executed: list[tuple[str, Any]] = []
        self._rows = list(rows or [])

    def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((sql, params))

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


class _FakeConnection:
    def __init__(self, rows: list[tuple[Any, ...]] | None = None) -> None:
        self.cursor_obj = _FakeCursor(rows=rows)
        self.committed = False
        self.rolled_back = False

    def cursor(self) -> _FakeCursor:
        return self.cursor_obj

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def _unit_vec(seed: float = 0.01) -> list[float]:
    return [seed] * EMBEDDING_DIM


def _sample_chunk(
    *,
    chunk_id: int = 1,
    source_title: str = "College Physics 2e",
    section_heading: str = "20.2 Ohm's Law",
    content: str = "Key equation: V = IR. **Ohm's law** relates voltage, current, and resistance at 12 V.",
    subject: str = "physics",
    grade: str = "11",
    cosine_sim: float = 0.87,
    filter_tier: db.FilterTier = "subject_grade",
) -> db.CurriculumChunk:
    return db.CurriculumChunk(
        id=chunk_id,
        source_title=source_title,
        section_heading=section_heading,
        content=content,
        subject=subject,
        grade=grade,
        score=0.032,
        cosine_sim=cosine_sim,
        filter_tier=filter_tier,
    )


def _sample_note(
    *,
    failure_kind: str = "prism_overlap",
    root_cause: str = "Axis tick labels collided with curve equation box.",
    do_not_repeat: str = "Keep equation box in upper-left quadrant clear of plotted curve.",
    next_action: str = "Reduce equation box font size and shift curve label right.",
    step_index: int = 2,
) -> ReflexionNote:
    return ReflexionNote(
        failure_kind=failure_kind,
        root_cause=root_cause,
        do_not_repeat=do_not_repeat,
        next_action=next_action,
        step_index=step_index,
    )


def test_search_curriculum_args_validation() -> None:
    args = SearchCurriculumArgs(query="Ohm's law", subject="mechanics", grade="11", top_k=4)
    assert args.top_k == 4

    with pytest.raises(ValidationError):
        SearchCurriculumArgs(query="a")

    with pytest.raises(ValidationError):
        SearchCurriculumArgs(query="   ")

    with pytest.raises(ValidationError):
        SearchCurriculumArgs(query="Ohm's law", top_k=9)

    with pytest.raises(ValidationError):
        SearchCurriculumArgs(query="Ohm's law", extra_field="nope")  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("tier", "chunks"),
    [
        ("subject_grade", [_sample_chunk(filter_tier="subject_grade")]),
        ("subject_only", [_sample_chunk(filter_tier="subject_only", cosine_sim=0.79)]),
        ("abstained", []),
    ],
)
def test_semantic_memory_search_delegation_and_matched_tiers(
    tier: str,
    chunks: list[db.CurriculumChunk],
) -> None:
    embed_calls: list[tuple[str, str]] = []
    search_calls: list[dict[str, Any]] = []

    def fake_embed(text: str, *, mode: str = "query") -> list[float]:
        embed_calls.append((text, mode))
        return _unit_vec(0.05)

    def fake_search(
        *,
        query: str,
        query_embedding: list[float],
        subject: str | None = None,
        grade: str | None = None,
        top_k: int = 3,
    ) -> list[db.CurriculumChunk]:
        search_calls.append(
            {
                "query": query,
                "embedding_len": len(query_embedding),
                "subject": subject,
                "grade": grade,
                "top_k": top_k,
            }
        )
        return chunks

    memory = SemanticMemory(
        embed_fn=fake_embed,
        search_fn=fake_search,
        format_fn=agent.format_curriculum_context,
    )
    result = memory.search(
        "  Ohm's   law   voltage   current  ",
        subject="mechanics",
        grade="11",
        top_k=3,
    )

    assert result.query_used == "Ohm's law voltage current"
    assert result.normalized_subject == "physics"
    assert result.matched_tier == tier
    assert result.chunk_count == len(chunks)
    assert embed_calls == [("Ohm's law voltage current", "query")]
    assert search_calls == [
        {
            "query": "Ohm's law voltage current",
            "embedding_len": EMBEDDING_DIM,
            "subject": "mechanics",
            "grade": "11",
            "top_k": 3,
        }
    ]

    if chunks:
        assert "<curriculum_facts>" in result.curriculum_facts
        assert "</curriculum_facts>" in result.curriculum_facts
        assert "V = IR" in result.curriculum_facts
        assert len(result.sources) == 1
        assert result.sources[0] == CurriculumSourceSummary(
            source_title="College Physics 2e",
            section="20.2 Ohm's Law",
            subject="physics",
            grade="11",
            filter_tier=tier,
            similarity=chunks[0].cosine_sim,
        )
    else:
        assert result.curriculum_facts == ""
        assert result.sources == []


def test_semantic_memory_to_tool_observation() -> None:
    result = SemanticSearchResult(
        query_used="Hooke's law spring force",
        normalized_subject="physics",
        matched_tier="subject_grade",
        chunk_count=1,
        curriculum_facts="<curriculum_facts>\n[1] Physics — Hooke's Law\n- Canonical equations: F = -kx\n</curriculum_facts>",
        sources=[
            CurriculumSourceSummary(
                source_title="Physics",
                section="Hooke's Law",
                subject="physics",
                grade="11",
                filter_tier="subject_grade",
                similarity=0.91,
            )
        ],
    )
    obs = SemanticMemory().to_tool_observation("call_rag_01", result)

    assert isinstance(obs, ToolObservation)
    assert obs.call_id == "call_rag_01"
    assert obs.tool_name == "search_curriculum"
    assert obs.ok is True
    assert obs.payload["matched_tier"] == "subject_grade"
    assert obs.payload["query_used"] == "Hooke's law spring force"
    assert obs.payload["chunk_count"] == 1
    assert "<curriculum_facts>" in obs.payload["curriculum_facts"]

    parsed = json.loads(obs.to_tool_message_content())
    assert parsed["tool_name"] == "search_curriculum"
    assert parsed["payload"]["sources"][0]["section"] == "Hooke's Law"


@pytest.mark.parametrize(
    "bad_snippet",
    [
        "from manim import *",
        "class GeneratedScene(Scene):",
        "def construct(self):",
        "self.play(Create(axes))",
        "self.add(dot)",
        "```python\nx = 1\n```",
    ],
)
def test_episode_record_rejects_raw_manim_code_across_fields(bad_snippet: str) -> None:
    with pytest.raises(ValueError):
        validate_no_raw_manim_code(bad_snippet, "test_field")

    with pytest.raises(ValidationError):
        EpisodeRecord(
            episode_id="ep_bad_topic",
            run_id="run_1",
            topic=f"Explain {bad_snippet}",
            subject="physics",
            archetype="axes_plot",
            outcome="failed",
        )

    with pytest.raises(ValidationError):
        EpisodeRecord(
            episode_id="ep_bad_vqa",
            run_id="run_1",
            topic="Quadratic vertex",
            subject="math",
            archetype="axes_plot",
            outcome="failed",
            vqa_issues=[f"Broken snippet: {bad_snippet}"],
        )

    for note_field in ("root_cause", "do_not_repeat", "next_action"):
        kwargs = {
            "failure_kind": "syntax_error",
            "root_cause": "Layout collision.",
            "do_not_repeat": "Do not place labels over curves.",
            "next_action": "Move label above axis.",
            "step_index": 1,
        }
        kwargs[note_field] = f"Try {bad_snippet}"
        with pytest.raises(ValidationError):
            EpisodeRecord(
                episode_id="ep_bad_note",
                run_id="run_1",
                topic="Quadratic vertex",
                subject="math",
                archetype="axes_plot",
                outcome="failed",
                reflexion_notes=[ReflexionNote(**kwargs)],  # type: ignore[arg-type]
            )


def test_episode_record_rejects_oversized_fields_and_extra_keys() -> None:
    too_long = "x" * 501

    with pytest.raises(ValidationError):
        EpisodeRecord(
            episode_id="ep_long_vqa",
            run_id="run_1",
            topic="Boyle's Law",
            subject="chemistry",
            archetype="axes_plot",
            outcome="failed",
            vqa_issues=[too_long],
        )

    with pytest.raises(ValidationError):
        EpisodeRecord(
            episode_id="ep_long_note",
            run_id="run_1",
            topic="Boyle's Law",
            subject="chemistry",
            archetype="axes_plot",
            outcome="failed",
            reflexion_notes=[_sample_note(do_not_repeat=too_long)],
        )

    with pytest.raises(ValidationError):
        EpisodeRecord(
            episode_id="ep_extra",
            run_id="run_1",
            topic="Boyle's Law",
            subject="chemistry",
            archetype="axes_plot",
            outcome="completed",
            raw_source="nope",  # type: ignore[call-arg]
        )


def test_episodic_memory_init_schema_is_additive() -> None:
    fake_conn = _FakeConnection()
    memory = EpisodicMemory(conn_factory=lambda: fake_conn)
    memory.init_schema()

    assert fake_conn.committed is True
    assert len(fake_conn.cursor_obj.executed) == 1
    ddl_sql = fake_conn.cursor_obj.executed[0][0]
    assert "CREATE TABLE IF NOT EXISTS agent_episodes" in ddl_sql
    assert "idx_agent_episodes_embedding_hnsw" in ddl_sql
    assert "USING hnsw (embedding vector_cosine_ops)" in ddl_sql
    assert "idx_agent_episodes_subject_archetype" in ddl_sql
    assert "curriculum_chunks" not in ddl_sql
    assert "rag_metadata" not in ddl_sql
    assert "jobs" not in ddl_sql


def test_episodic_memory_record_episode_embeds_and_normalizes_subject() -> None:
    fake_conn = _FakeConnection()
    embed_calls: list[tuple[str, str]] = []

    def fake_embed(text: str, *, mode: str = "passage") -> list[float]:
        embed_calls.append((text, mode))
        return _unit_vec(0.02)

    memory = EpisodicMemory(conn_factory=lambda: fake_conn, embed_fn=fake_embed)
    record = EpisodeRecord(
        episode_id="ep_001",
        run_id="run_42",
        topic="Hooke's law spring oscillation",
        subject="mechanics",
        grade="11",
        archetype="particle_motion",
        outcome="completed",
        prism_counts={"text_overlap": 1, "oob": 0},
        vqa_issues=["Spring label clipped on right edge"],
        reflexion_notes=[_sample_note()],
    )

    returned_id = memory.record_episode(record)
    assert returned_id == "ep_001"
    assert fake_conn.committed is True
    assert len(embed_calls) == 1
    embedded_text, embed_mode = embed_calls[0]
    assert embed_mode == "passage"
    assert "Hooke's law spring oscillation" in embedded_text
    assert "text_overlap=1" in embedded_text
    assert "Keep equation box in upper-left quadrant" in embedded_text

    sql, params = fake_conn.cursor_obj.executed[0]
    assert "ON CONFLICT (episode_id) DO UPDATE" in sql
    assert params[0] == "ep_001"
    assert params[3] == "physics"

    with pytest.raises(ValueError, match="768"):
        memory.record_episode(record, embedding=[0.1, 0.2])


def test_episodic_memory_recall_normalizes_subject_and_enforces_token_cap() -> None:
    note_payload = [
        _sample_note(
            root_cause="Equation box collided with right-hand y-axis tick markers on dense plots.",
            do_not_repeat="Never place equation overlays inside the plotted curve bounding box.",
            next_action="Anchor equation box at upper left margin with clearance from ticks.",
        ).model_dump(mode="json")
    ]
    rows = [
        (
            f"ep_{idx:02d}",
            f"Circuit analysis loop rule and voltage drop example {idx}",
            "physics",
            "11",
            "axes_plot",
            "completed",
            {"text_overlap": 0, "oob": 0},
            [f"Minor spacing check on resistor label {idx} near lower axis tick"],
            note_payload,
            0.95 - (idx * 0.03),
        )
        for idx in range(6)
    ]
    fake_conn = _FakeConnection(rows=rows)
    memory = EpisodicMemory(
        conn_factory=lambda: fake_conn,
        embed_fn=lambda text, *, mode="query": _unit_vec(0.03),
    )

    result = memory.recall_episodes(
        "Kirchhoff voltage loop rule",
        subject="mechanics",
        archetype="axes_plot",
        top_k=6,
        max_tokens=260,
    )

    select_stmt = [
        (sql, params)
        for sql, params in fake_conn.cursor_obj.executed
        if "SELECT" in sql
    ]
    assert len(select_stmt) == 1
    sql, params = select_stmt[0]
    assert "ORDER BY embedding <=> %s::vector ASC" in sql
    assert "subject = %s" in sql
    assert "archetype = %s" in sql
    assert params[1] == "physics"
    assert params[2] == "axes_plot"
    assert params[4] == 6

    assert result.truncated_count > 0
    assert len(result.episodes) + result.truncated_count == len(rows)
    assert result.estimated_tokens <= 260
    assert estimate_tokens(result) <= 260
    assert len(result.episodes) >= 1
    assert isinstance(result.episodes[0], RecalledEpisode)

    obs = memory.to_tool_observation("call_mem_01", result)
    assert isinstance(obs, ToolObservation)
    assert obs.tool_name == "recall_episodes"
    assert obs.ok is True
    assert obs.truncated is True
    assert obs.payload["truncated_count"] == result.truncated_count
    assert len(obs.payload["episodes"]) == len(result.episodes)
    assert json.loads(obs.to_tool_message_content())["call_id"] == "call_mem_01"


def test_recall_episodes_args_validation() -> None:
    args = RecallEpisodesArgs(query="Pendulum motion", max_tokens=1_200)
    assert args.top_k == 4

    with pytest.raises(ValidationError):
        RecallEpisodesArgs(query="x")

    with pytest.raises(ValidationError):
        RecallEpisodesArgs(query="Pendulum", max_tokens=50)

    with pytest.raises(ValidationError):
        RecallEpisodesArgs(query="Pendulum", max_tokens=5_000)

    empty_obs = EpisodicMemory().to_tool_observation(
        "call_empty",
        RecallEpisodesResult(episodes=[], estimated_tokens=0, truncated_count=0),
    )
    assert empty_obs.truncated is False
    assert empty_obs.payload["episodes"] == []
