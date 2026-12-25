"""Disposable PostgreSQL + pgvector integration tests for PR-03 agent memory."""

from __future__ import annotations

import math
import os
import uuid
from typing import Iterator
from urllib.parse import urlparse

import pytest

import db
from embeddings import EMBEDDING_DIM
from kindus_agent.context_engine import estimate_tokens
from kindus_agent.memory import EpisodeRecord, EpisodicMemory, SemanticMemory
from kindus_agent.types import ReflexionNote, ToolObservation

pytestmark = pytest.mark.db


def _basis_vector(index: int, secondary_index: int | None = None, weight: float = 0.15) -> list[float]:
    vec = [0.0] * EMBEDDING_DIM
    vec[index % EMBEDDING_DIM] = 1.0
    if secondary_index is not None:
        vec[secondary_index % EMBEDDING_DIM] += weight
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def _assert_not_dev_kindus_db() -> str:
    with db.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database();")
            row = cur.fetchone()
    db_name = str(row[0]) if row else ""
    assert db_name != "kindus", "Refusing to run integration tests against dev 'kindus' DB!"
    return db_name


@pytest.fixture(scope="module")
def isolated_database_url() -> Iterator[str]:
    raw_url = os.getenv("DATABASE_URL", "").strip()
    if not raw_url:
        pytest.skip("DATABASE_URL is unset; skipping disposable DB integration tests.")
    parsed_db = urlparse(raw_url).path.lstrip("/")
    if not parsed_db or parsed_db == "kindus":
        pytest.skip(
            "DATABASE_URL points to dev 'kindus' DB; skipping disposable DB integration tests."
        )
    assert parsed_db != "kindus"
    _assert_not_dev_kindus_db()
    yield raw_url


@pytest.fixture
def episode_prefix(isolated_database_url: str) -> Iterator[str]:
    _ = isolated_database_url
    prefix = f"it_{uuid.uuid4().hex[:8]}_"
    memory = EpisodicMemory()
    memory.init_schema()
    yield prefix
    _assert_not_dev_kindus_db()
    with db.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM agent_episodes WHERE episode_id LIKE %s;",
                (f"{prefix}%",),
            )
        conn.commit()


def test_init_schema_is_additive_and_preserves_curriculum_chunks(
    isolated_database_url: str,
) -> None:
    _ = isolated_database_url
    _assert_not_dev_kindus_db()

    with db.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM curriculum_chunks;")
            chunks_before = int(cur.fetchone()[0])

    memory = EpisodicMemory()
    memory.init_schema()
    memory.init_schema()

    with db.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.agent_episodes');")
            table_ref = cur.fetchone()[0]
            cur.execute(
                "SELECT indexname, indexdef FROM pg_indexes "
                "WHERE schemaname = 'public' AND tablename = 'agent_episodes';"
            )
            indexes = {str(name): str(defn) for name, defn in cur.fetchall()}
            cur.execute("SELECT COUNT(*) FROM curriculum_chunks;")
            chunks_after = int(cur.fetchone()[0])

    assert table_ref == "agent_episodes"
    assert "idx_agent_episodes_embedding_hnsw" in indexes
    assert "USING hnsw" in indexes["idx_agent_episodes_embedding_hnsw"]
    assert "idx_agent_episodes_subject_archetype" in indexes
    assert chunks_after == chunks_before


def test_record_and_recall_episodes_roundtrip_filters_and_token_cap(
    episode_prefix: str,
) -> None:
    memory = EpisodicMemory()
    episodes = [
        (
            EpisodeRecord(
                episode_id=f"{episode_prefix}phys_axes_1",
                run_id=f"{episode_prefix}run_1",
                topic="Ohm's law linear V-I graph",
                subject="mechanics",
                grade="11",
                archetype="axes_plot",
                outcome="completed",
                prism_counts={"text_overlap": 0},
                vqa_issues=["Check slope annotation spacing near origin"],
                reflexion_notes=[
                    ReflexionNote(
                        failure_kind="prism_overlap",
                        root_cause="Slope label touched the plotted V-I line.",
                        do_not_repeat="Place slope callout strictly above the plotted curve.",
                        next_action="Shift callout upward by 0.6 units.",
                        step_index=1,
                    )
                ],
            ),
            _basis_vector(0),
        ),
        (
            EpisodeRecord(
                episode_id=f"{episode_prefix}phys_axes_2",
                run_id=f"{episode_prefix}run_2",
                topic="Kirchhoff loop potential profile",
                subject="physics",
                grade="11",
                archetype="axes_plot",
                outcome="failed",
                prism_counts={"oob": 1},
                vqa_issues=["Right resistor label clipped beyond safe frame edge"],
                reflexion_notes=[
                    ReflexionNote(
                        failure_kind="prism_oob",
                        root_cause="Loop diagram exceeded x=6.2 frame boundary.",
                        do_not_repeat="Keep loop width within 9.5 units centered on stage.",
                        next_action="Scale diagram down to fit center zone.",
                        step_index=2,
                    )
                ],
            ),
            _basis_vector(0, secondary_index=1, weight=0.4),
        ),
        (
            EpisodeRecord(
                episode_id=f"{episode_prefix}phys_energy",
                run_id=f"{episode_prefix}run_3",
                topic="Spring potential and kinetic energy bars",
                subject="physics",
                grade="11",
                archetype="energy_stack",
                outcome="completed",
                prism_counts={},
                vqa_issues=[],
                reflexion_notes=[],
            ),
            _basis_vector(0, secondary_index=2, weight=0.05),
        ),
        (
            EpisodeRecord(
                episode_id=f"{episode_prefix}chem_axes",
                run_id=f"{episode_prefix}run_4",
                topic="Boyle's law pressure-volume curve",
                subject="chemistry",
                grade="10",
                archetype="axes_plot",
                outcome="completed",
                prism_counts={},
                vqa_issues=[],
                reflexion_notes=[],
            ),
            _basis_vector(0, secondary_index=3, weight=0.05),
        ),
    ]

    for record, vec in episodes:
        stored_id = memory.record_episode(record, embedding=vec)
        assert stored_id == record.episode_id

    updated = episodes[0][0].model_copy(update={"prism_counts": {"text_overlap": 1}})
    memory.record_episode(updated, embedding=episodes[0][1])

    filtered = memory.recall_episodes(
        "Ohm's law V-I graph",
        subject="mechanics",
        archetype="axes_plot",
        top_k=5,
        max_tokens=1_200,
        query_embedding=_basis_vector(0),
    )
    recalled_ids = [ep.episode_id for ep in filtered.episodes]
    assert f"{episode_prefix}phys_axes_1" in recalled_ids
    assert f"{episode_prefix}phys_axes_2" in recalled_ids
    assert f"{episode_prefix}phys_energy" not in recalled_ids
    assert f"{episode_prefix}chem_axes" not in recalled_ids
    assert filtered.episodes[0].episode_id == f"{episode_prefix}phys_axes_1"
    assert filtered.episodes[0].prism_counts == {"text_overlap": 1}
    assert filtered.episodes[0].similarity > 0.99

    capped = memory.recall_episodes(
        "Ohm's law V-I graph",
        subject="physics",
        archetype="axes_plot",
        top_k=5,
        max_tokens=180,
        query_embedding=_basis_vector(0),
    )
    assert capped.truncated_count >= 1
    assert capped.estimated_tokens <= 180
    assert estimate_tokens(capped) <= 180


def test_recall_episodes_explain_uses_hnsw_index(episode_prefix: str) -> None:
    memory = EpisodicMemory()
    for idx in range(25):
        record = EpisodeRecord(
            episode_id=f"{episode_prefix}hnsw_{idx:02d}",
            run_id=f"{episode_prefix}hnsw_run",
            topic=f"Oscillation phase diagram {idx}",
            subject="physics",
            grade="11",
            archetype="axes_plot",
            outcome="completed",
            prism_counts={"text_overlap": 0},
        )
        memory.record_episode(record, embedding=_basis_vector(idx + 10))

    query_vec = _basis_vector(12)
    vec_literal = "[" + ",".join(f"{x:.6f}" for x in query_vec) + "]"
    with db.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL enable_seqscan = off;")
            cur.execute(
                f"""
                EXPLAIN (FORMAT TEXT)
                SELECT episode_id, (1.0 - (embedding <=> '{vec_literal}'::vector)) AS similarity
                FROM agent_episodes
                ORDER BY embedding <=> '{vec_literal}'::vector ASC
                LIMIT 4;
                """
            )
            plan_lines = [str(row[0]) for row in cur.fetchall()]
        conn.rollback()

    plan_text = "\n".join(plan_lines)
    assert "idx_agent_episodes_embedding_hnsw" in plan_text

    recalled = memory.recall_episodes(
        "Oscillation phase diagram",
        top_k=4,
        max_tokens=1_200,
        query_embedding=query_vec,
    )
    assert recalled.episodes
    assert recalled.episodes[0].episode_id == f"{episode_prefix}hnsw_02"
    assert recalled.episodes[0].similarity > 0.99


def test_semantic_memory_multi_query_compound_physics_topic(
    isolated_database_url: str,
) -> None:
    _ = isolated_database_url
    _assert_not_dev_kindus_db()

    memory = SemanticMemory()
    queries = [
        "Ohm's law voltage current resistance",
        "Kirchhoff's voltage loop rule circuits",
    ]
    for idx, query in enumerate(queries, start=1):
        result = memory.search(query, subject="physics", top_k=3)
        assert result.chunk_count >= 1
        assert result.matched_tier != "abstained"
        assert "<curriculum_facts>" in result.curriculum_facts
        assert "</curriculum_facts>" in result.curriculum_facts

        base_keys = [
            (
                src.source_title,
                db._SECTION_PART_RE.sub("", src.section).strip().lower(),
            )
            for src in result.sources
        ]
        assert len(base_keys) == len(set(base_keys))

        obs = memory.to_tool_observation(f"call_compound_{idx}", result)
        assert isinstance(obs, ToolObservation)
        assert obs.ok is True
        assert obs.payload["chunk_count"] == result.chunk_count
