"""PostgreSQL + pgvector persistence and hybrid RRF search for Kindus."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Literal

import psycopg
from pgvector.psycopg import register_vector
from pydantic import BaseModel

from embeddings import EMBEDDING_DIM, get_embedding_signature, resolve_embedding_config
from schemas import LessonStatusResponse, SceneProgress, StyleGuide

logger = logging.getLogger(__name__)

FilterTier = Literal["subject_grade", "subject_only", "grade_only", "unfiltered"]
_SECTION_PART_RE = re.compile(r"\s*\(Part\s+\d+\)\s*$", re.IGNORECASE)

DEFAULT_DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/kindus"
DEFAULT_MIN_COSINE_SIM = 0.70
PROVIDER_DEFAULT_MIN_COSINE_SIM: dict[str, float] = {
    "local": 0.70,
    "gemini": 0.55,
}

_TSQUERY_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "that",
        "this",
        "what",
        "how",
        "why",
        "explain",
        "show",
        "visualize",
        "about",
        "between",
        "using",
        "of",
        "by",
        "in",
        "on",
        "to",
        "is",
        "are",
        "an",
        "as",
        "at",
        "be",
        "or",
        "vs",
    }
)


def _extract_query_tokens(query: str, max_terms: int = 12) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", query.lower())
    seen: list[str] = []
    for tok in tokens:
        if len(tok) < 2 or tok in _TSQUERY_STOPWORDS:
            continue
        if tok not in seen:
            seen.append(tok)
        if len(seen) >= max_terms:
            break
    return seen


def _build_or_tsquery(query: str, max_terms: int = 12) -> str:
    """Build a Postgres OR-joined tsquery string from meaningful alphanumeric tokens."""
    return " | ".join(_extract_query_tokens(query, max_terms=max_terms))


def _build_and_tsquery(query: str, max_terms: int = 8) -> str:
    """Build a Postgres AND-joined tsquery string from meaningful alphanumeric tokens."""
    return " & ".join(_extract_query_tokens(query, max_terms=max_terms))


def build_curriculum_query(topic: str) -> str:
    return " ".join(topic.split())


class CurriculumChunk(BaseModel):
    id: int
    source_title: str
    section_heading: str
    content: str
    subject: str
    grade: str
    score: float = 0.0
    cosine_sim: float = 0.0
    filter_tier: FilterTier = "unfiltered"


def _dedupe_by_base_section(
    chunks: list[CurriculumChunk],
    top_k: int,
) -> list[CurriculumChunk]:
    if top_k <= 0:
        return []
    seen: set[tuple[str, str]] = set()
    deduped: list[CurriculumChunk] = []
    for chunk in chunks:
        base_heading = _SECTION_PART_RE.sub("", chunk.section_heading).strip()
        key = (chunk.source_title, base_heading.lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(chunk)
        if len(deduped) >= top_k:
            break
    return deduped


def _filter_tier_label(subject: str | None, grade: str | None) -> FilterTier:
    if subject is not None and grade is not None:
        return "subject_grade"
    if subject is not None:
        return "subject_only"
    if grade is not None:
        return "grade_only"
    return "unfiltered"


def get_database_url() -> str:
    return os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL).strip() or DEFAULT_DATABASE_URL


def get_connection() -> psycopg.Connection[Any]:
    conn = psycopg.connect(get_database_url())
    register_vector(conn)
    return conn


def init_db() -> None:
    """Create pgvector extension, RAG tables, indexes, and persistent jobs table."""
    ddl = f"""
    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE IF NOT EXISTS curriculum_chunks (
        id SERIAL PRIMARY KEY,
        source_title TEXT NOT NULL,
        section_heading TEXT NOT NULL,
        content TEXT NOT NULL,
        subject TEXT NOT NULL,
        grade TEXT NOT NULL,
        content_hash TEXT,
        tsv tsvector GENERATED ALWAYS AS (
            to_tsvector('english', coalesce(section_heading, '') || ' ' || coalesce(content, ''))
        ) STORED,
        embedding vector({EMBEDDING_DIM}) NOT NULL,
        UNIQUE (source_title, section_heading, grade)
    );

    ALTER TABLE curriculum_chunks ADD COLUMN IF NOT EXISTS content_hash TEXT;

    CREATE INDEX IF NOT EXISTS idx_curriculum_tsv
        ON curriculum_chunks USING GIN (tsv);
    CREATE INDEX IF NOT EXISTS idx_curriculum_embedding_hnsw
        ON curriculum_chunks USING hnsw (embedding vector_cosine_ops);
    CREATE INDEX IF NOT EXISTS idx_curriculum_subject_grade
        ON curriculum_chunks (subject, grade);

    CREATE TABLE IF NOT EXISTS jobs (
        job_id TEXT PRIMARY KEY,
        topic TEXT NOT NULL,
        subject TEXT NOT NULL,
        grade TEXT,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        planner_model TEXT,
        status TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL,
        style_guide JSONB,
        scenes JSONB NOT NULL DEFAULT '[]'::jsonb,
        retrieved_sources JSONB NOT NULL DEFAULT '[]'::jsonb,
        used_archetypes JSONB NOT NULL DEFAULT '[]'::jsonb,
        rag_error TEXT,
        video_url TEXT,
        video_path TEXT,
        duration_seconds DOUBLE PRECISION,
        scene_durations JSONB NOT NULL DEFAULT '[]'::jsonb,
        error TEXT
    );

    ALTER TABLE jobs ADD COLUMN IF NOT EXISTS planner_model TEXT;
    ALTER TABLE jobs ADD COLUMN IF NOT EXISTS style_guide JSONB;
    ALTER TABLE jobs ADD COLUMN IF NOT EXISTS used_archetypes JSONB NOT NULL DEFAULT '[]'::jsonb;
    ALTER TABLE jobs ADD COLUMN IF NOT EXISTS rag_error TEXT;
    ALTER TABLE jobs ADD COLUMN IF NOT EXISTS scene_durations JSONB NOT NULL DEFAULT '[]'::jsonb;
    ALTER TABLE jobs ALTER COLUMN grade DROP NOT NULL;

    CREATE TABLE IF NOT EXISTS rag_metadata (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """
    with psycopg.connect(get_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()


def get_existing_curriculum_hashes() -> dict[tuple[str, str, str], str]:
    """Return {(source_title, section_heading, grade): content_hash} for incremental ingest."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT source_title, section_heading, grade, COALESCE(content_hash, '') "
                "FROM curriculum_chunks;"
            )
            rows = cur.fetchall()
    return {(str(r[0]), str(r[1]), str(r[2])): str(r[3]) for r in rows}


def upsert_curriculum_chunks(
    chunks: list[dict[str, Any]],
    conn: psycopg.Connection[Any] | None = None,
) -> int:
    """Upsert embedded curriculum chunks into PostgreSQL in a single batched round-trip."""
    if not chunks:
        return 0
    sql = """
    INSERT INTO curriculum_chunks (source_title, section_heading, content, subject, grade, content_hash, embedding)
    VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
    ON CONFLICT (source_title, section_heading, grade) DO UPDATE SET
        content = EXCLUDED.content,
        subject = EXCLUDED.subject,
        content_hash = EXCLUDED.content_hash,
        embedding = EXCLUDED.embedding;
    """
    rows = [
        (
            item["source_title"],
            item["section_heading"],
            item["content"],
            item["subject"],
            item["grade"],
            item.get("content_hash"),
            item["embedding"],
        )
        for item in chunks
    ]
    if conn is not None:
        with conn.cursor() as cur:
            cur.executemany(sql, rows)
        conn.commit()
        return len(chunks)

    with get_connection() as own_conn:
        with own_conn.cursor() as cur:
            cur.executemany(sql, rows)
        own_conn.commit()
    return len(chunks)


def prune_stale_curriculum_chunks(
    valid_keys: set[tuple[str, str, str]],
    conn: psycopg.Connection[Any] | None = None,
) -> int:
    """Delete orphaned rows whose (source_title, section_heading, grade) keys no longer exist on disk."""
    def _prune(active_conn: psycopg.Connection[Any]) -> int:
        with active_conn.cursor() as cur:
            cur.execute("SELECT id, source_title, section_heading, grade FROM curriculum_chunks;")
            existing = cur.fetchall()
            stale_ids = [
                int(row[0])
                for row in existing
                if (str(row[1]), str(row[2]), str(row[3])) not in valid_keys
            ]
            if stale_ids:
                cur.execute("DELETE FROM curriculum_chunks WHERE id = ANY(%s);", (stale_ids,))
        active_conn.commit()
        return len(stale_ids)

    if conn is not None:
        return _prune(conn)
    with get_connection() as own_conn:
        return _prune(own_conn)


def set_rag_metadata(key: str, value: str, conn: psycopg.Connection[Any] | None = None) -> None:
    """Persist metadata such as the active embedding space signature."""
    sql = """
    INSERT INTO rag_metadata (key, value, updated_at)
    VALUES (%s, %s, NOW())
    ON CONFLICT (key) DO UPDATE SET
        value = EXCLUDED.value,
        updated_at = NOW();
    """
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute(sql, (key, value))
        return
    with get_connection() as own_conn:
        with own_conn.cursor() as cur:
            cur.execute(sql, (key, value))
        own_conn.commit()


def get_rag_metadata(key: str, conn: psycopg.Connection[Any] | None = None) -> str | None:
    """Read a metadata value from rag_metadata, returning None if absent."""
    sql = "SELECT value FROM rag_metadata WHERE key = %s;"
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute(sql, (key,))
            row = cur.fetchone()
        return str(row[0]) if row else None
    with get_connection() as own_conn:
        with own_conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.rag_metadata');")
            exists_row = cur.fetchone()
            if not exists_row or exists_row[0] is None:
                return None
            cur.execute(sql, (key,))
            row = cur.fetchone()
    return str(row[0]) if row else None


def resolve_default_min_cosine_sim() -> float:
    env_val = os.getenv("RAG_MIN_COSINE_SIM", "").strip()
    if env_val:
        return float(env_val)
    try:
        provider = resolve_embedding_config().provider
        return PROVIDER_DEFAULT_MIN_COSINE_SIM.get(provider, DEFAULT_MIN_COSINE_SIM)
    except Exception:  # noqa: BLE001
        return DEFAULT_MIN_COSINE_SIM


def _build_curriculum_where(
    subject: str | None,
    grade: str | None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if subject is not None:
        clauses.append("subject = %s")
        params.append(subject)
    if grade is not None:
        clauses.append("grade = %s")
        params.append(grade)
    if not clauses:
        return "", []
    return "WHERE " + " AND ".join(clauses), params


def _build_curriculum_search_sql(
    query: str,
    query_embedding: list[float],
    subject: str | None,
    grade: str | None,
    top_k: int = 3,
    rrf_k: int = 60,
    min_cosine_sim: float = DEFAULT_MIN_COSINE_SIM,
    fetch_limit: int | None = None,
) -> tuple[str, tuple[Any, ...]]:
    candidate_limit = max(top_k * 10, 40)
    final_limit = fetch_limit if fetch_limit is not None else top_k
    where_sql, where_params = _build_curriculum_where(subject, grade)
    and_tsquery = _build_and_tsquery(query)
    or_tsquery = _build_or_tsquery(query)
    lex_join_prefix = f"{where_sql} AND" if where_sql else "WHERE"
    rescue_floor = max(0.0, min_cosine_sim - 0.06) if min_cosine_sim > 0.0 else 0.0

    params: list[Any] = [query_embedding, *where_params, query_embedding, candidate_limit]
    if and_tsquery:
        lex_and_sql = f"""
    lex_and AS (
        SELECT id, ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(tsv, to_tsquery('english', %s)) DESC
        ) AS rank
        FROM curriculum_chunks
        {lex_join_prefix} tsv @@ to_tsquery('english', %s)
        ORDER BY ts_rank_cd(tsv, to_tsquery('english', %s)) DESC
        LIMIT %s
    ),"""
        params.extend([and_tsquery, *where_params, and_tsquery, and_tsquery, candidate_limit])
    else:
        lex_and_sql = """
    lex_and AS (
        SELECT id, 1::bigint AS rank
        FROM curriculum_chunks
        WHERE FALSE
    ),"""

    if or_tsquery:
        lex_or_sql = f"""
    lex_or AS (
        SELECT id, ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(tsv, to_tsquery('english', %s)) DESC
        ) AS rank
        FROM curriculum_chunks
        {lex_join_prefix} NOT EXISTS (SELECT 1 FROM lex_and)
          AND tsv @@ to_tsquery('english', %s)
        ORDER BY ts_rank_cd(tsv, to_tsquery('english', %s)) DESC
        LIMIT %s
    ),"""
        params.extend([or_tsquery, *where_params, or_tsquery, or_tsquery, candidate_limit])
    else:
        lex_or_sql = """
    lex_or AS (
        SELECT id, 1::bigint AS rank
        FROM curriculum_chunks
        WHERE FALSE
    ),"""

    sql = f"""
    WITH vec_ranked AS (
        SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector ASC) AS rank
        FROM curriculum_chunks
        {where_sql}
        ORDER BY embedding <=> %s::vector ASC
        LIMIT %s
    ),{lex_and_sql}{lex_or_sql}
    lex_ranked AS (
        SELECT id, rank, TRUE AS from_and FROM lex_and
        UNION ALL
        SELECT id, rank, FALSE AS from_and FROM lex_or
    ),
    rrf AS (
        SELECT
            COALESCE(v.id, l.id) AS id,
            COALESCE(1.0 / (%s + v.rank), 0.0) + COALESCE(1.0 / (%s + l.rank), 0.0) AS score,
            l.rank AS lex_rank,
            COALESCE(l.from_and, FALSE) AS from_and
        FROM vec_ranked v
        FULL OUTER JOIN lex_ranked l ON v.id = l.id
    ),
    scored AS (
        SELECT
            c.id,
            c.source_title,
            c.section_heading,
            c.content,
            c.subject,
            c.grade,
            r.score,
            r.lex_rank,
            r.from_and,
            (1.0 - (c.embedding <=> %s::vector)) AS cosine_sim
        FROM rrf r
        JOIN curriculum_chunks c ON c.id = r.id
    )
    SELECT id, source_title, section_heading, content, subject, grade, score, cosine_sim
    FROM scored
    WHERE (%s <= 0.0)
       OR (cosine_sim >= %s)
       OR (lex_rank IS NOT NULL AND from_and AND cosine_sim >= %s)
    ORDER BY score DESC
    LIMIT %s;
    """
    params.extend(
        [
            rrf_k,
            rrf_k,
            query_embedding,
            min_cosine_sim,
            min_cosine_sim,
            rescue_floor,
            final_limit,
        ]
    )
    return sql, tuple(params)


def _query_curriculum_once(
    conn: psycopg.Connection[Any],
    query: str,
    query_embedding: list[float],
    subject: str | None,
    grade: str | None,
    top_k: int,
    rrf_k: int,
    min_cosine_sim: float = DEFAULT_MIN_COSINE_SIM,
    fetch_limit: int | None = None,
) -> list[CurriculumChunk]:
    sql, params = _build_curriculum_search_sql(
        query=query,
        query_embedding=query_embedding,
        subject=subject,
        grade=grade,
        top_k=top_k,
        rrf_k=rrf_k,
        min_cosine_sim=min_cosine_sim,
        fetch_limit=fetch_limit,
    )
    with conn.cursor() as cur:
        try:
            cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order;")
        except psycopg.Error:
            conn.rollback()
        cur.execute(sql, params)
        rows = cur.fetchall()
    return [
        CurriculumChunk(
            id=row[0],
            source_title=row[1],
            section_heading=row[2],
            content=row[3],
            subject=row[4],
            grade=row[5],
            score=float(row[6]),
            cosine_sim=float(row[7]),
        )
        for row in rows
    ]


SUBJECT_ALIASES: dict[str, str] = {
    "math": "math",
    "mathematics": "math",
    "algebra": "math",
    "algebra 1": "math",
    "algebra 2": "math",
    "algebra2": "math",
    "geometry": "math",
    "trigonometry": "math",
    "trig": "math",
    "precalculus": "math",
    "precalc": "math",
    "calculus": "math",
    "statistics": "math",
    "linear algebra": "math",
    "physics": "physics",
    "mechanics": "physics",
    "electricity": "physics",
    "electromagnetism": "physics",
    "thermodynamics": "physics",
    "waves": "physics",
    "relativity": "physics",
    "quantum": "physics",
    "optics": "physics",
    "chemistry": "chemistry",
    "chem": "chemistry",
    "organic chemistry": "chemistry",
    "atoms": "chemistry",
    "bonding": "chemistry",
    "biology": "biology",
    "bio": "biology",
    "genetics": "biology",
    "cells": "biology",
    "cell biology": "biology",
    "life science": "biology",
}


def normalize_subject(subject: str | None) -> str | None:
    """Map sub-topics and aliases (e.g., algebra, mechanics) to canonical curriculum subjects."""
    if subject is None:
        return None
    cleaned = subject.strip().lower().replace("_", " ").replace("-", " ")
    if not cleaned:
        return None
    return SUBJECT_ALIASES.get(cleaned, cleaned)


def search_curriculum(
    query: str,
    query_embedding: list[float],
    subject: str | None = None,
    grade: str | None = None,
    top_k: int = 3,
    rrf_k: int = 60,
    min_cosine_sim: float | None = None,
) -> list[CurriculumChunk]:
    """Hybrid pgvector + tsvector RRF search over curriculum_chunks with threshold & fallback."""
    threshold = (
        float(min_cosine_sim)
        if min_cosine_sim is not None
        else resolve_default_min_cosine_sim()
    )
    normalized_subject = normalize_subject(subject)
    raw_filters: list[tuple[str | None, str | None]] = [(normalized_subject, grade)]
    if grade is not None and normalized_subject is not None:
        raw_filters.append((normalized_subject, None))
    if normalized_subject is not None or grade is not None:
        raw_filters.append((None, None))
    filter_chain: list[tuple[FilterTier, str | None, str | None]] = [
        (_filter_tier_label(subj, grd), subj, grd) for subj, grd in raw_filters
    ]
    fetch_limit = max(top_k * 4, 12)

    with get_connection() as conn:
        stored_sig = get_rag_metadata("embedding_signature", conn=conn)
        if stored_sig:
            active_sig = get_embedding_signature()
            if stored_sig != active_sig:
                raise RuntimeError(
                    f"Curriculum index embedding signature '{stored_sig}' does not match active "
                    f"'{active_sig}'. Re-run ingest.py --force or switch EMBEDDING_PROVIDER."
                )
        for tier, subj, grd in filter_chain:
            results = _query_curriculum_once(
                conn,
                query,
                query_embedding,
                subj,
                grd,
                top_k,
                rrf_k,
                min_cosine_sim=threshold,
                fetch_limit=fetch_limit,
            )
            if results:
                deduped = _dedupe_by_base_section(results, top_k=top_k)
                tagged = [chunk.model_copy(update={"filter_tier": tier}) for chunk in deduped]
                if tier == "unfiltered" and (normalized_subject is not None or grade is not None):
                    logger.warning(
                        "Curriculum search relaxed to tier=%s for requested=(%s, %s); returned %d chunks",
                        tier,
                        normalized_subject,
                        grade,
                        len(tagged),
                    )
                else:
                    logger.info(
                        "Curriculum search matched tier=%s for requested=(%s, %s); returned %d chunks",
                        tier,
                        normalized_subject,
                        grade,
                        len(tagged),
                    )
                return tagged
    logger.info("Curriculum search abstained for requested=(%s, %s)", normalized_subject, grade)
    return []


def save_job(job: LessonStatusResponse) -> None:
    """Persist or update a lesson job in PostgreSQL."""
    sql = """
    INSERT INTO jobs (
        job_id, topic, subject, grade, provider, model, planner_model, status,
        created_at, updated_at, style_guide, scenes, retrieved_sources, used_archetypes,
        rag_error, video_url, video_path, duration_seconds, scene_durations, error
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s::jsonb, %s)
    ON CONFLICT (job_id) DO UPDATE SET
        planner_model = EXCLUDED.planner_model,
        status = EXCLUDED.status,
        updated_at = EXCLUDED.updated_at,
        style_guide = EXCLUDED.style_guide,
        scenes = EXCLUDED.scenes,
        retrieved_sources = EXCLUDED.retrieved_sources,
        used_archetypes = EXCLUDED.used_archetypes,
        rag_error = EXCLUDED.rag_error,
        video_url = EXCLUDED.video_url,
        video_path = EXCLUDED.video_path,
        duration_seconds = EXCLUDED.duration_seconds,
        scene_durations = EXCLUDED.scene_durations,
        error = EXCLUDED.error;
    """
    style_json = (
        json.dumps(job.style_guide.model_dump()) if job.style_guide is not None else None
    )
    params = (
        job.job_id,
        job.topic,
        job.subject,
        job.grade,
        job.provider,
        job.model,
        job.planner_model,
        job.status,
        job.created_at,
        job.updated_at,
        style_json,
        json.dumps([s.model_dump() for s in job.scenes]),
        json.dumps(job.retrieved_sources),
        json.dumps(job.used_archetypes),
        job.rag_error,
        job.video_url,
        job.video_path,
        job.duration_seconds,
        json.dumps(job.scene_durations),
        job.error,
    )
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
        conn.commit()


def _row_to_job(row: tuple[Any, ...]) -> LessonStatusResponse:
    style_raw = row[10]
    if isinstance(style_raw, dict):
        style_guide = StyleGuide.model_validate(style_raw)
    elif isinstance(style_raw, str) and style_raw.strip():
        style_guide = StyleGuide.model_validate_json(style_raw)
    else:
        style_guide = None

    scenes_data = row[11] if isinstance(row[11], list) else json.loads(row[11] or "[]")
    sources_data = row[12] if isinstance(row[12], list) else json.loads(row[12] or "[]")
    archetypes_data = row[13] if isinstance(row[13], list) else json.loads(row[13] or "[]")
    scene_durs_raw = row[19] if len(row) > 19 else []
    scene_durs_data = (
        scene_durs_raw
        if isinstance(scene_durs_raw, list)
        else json.loads(scene_durs_raw or "[]")
    )
    return LessonStatusResponse(
        job_id=row[0],
        topic=row[1],
        subject=row[2],
        grade=row[3],
        provider=row[4],
        model=row[5],
        planner_model=row[6],
        status=row[7],
        created_at=row[8].isoformat() if hasattr(row[8], "isoformat") else str(row[8]),
        updated_at=row[9].isoformat() if hasattr(row[9], "isoformat") else str(row[9]),
        style_guide=style_guide,
        scenes=[SceneProgress.model_validate(s) for s in scenes_data],
        retrieved_sources=list(sources_data),
        used_archetypes=list(archetypes_data),
        rag_error=row[14],
        video_url=row[15],
        video_path=row[16],
        duration_seconds=row[17],
        scene_durations=[float(x) for x in scene_durs_data],
        error=row[18],
    )


def get_job(job_id: str) -> LessonStatusResponse | None:
    sql = """
    SELECT job_id, topic, subject, grade, provider, model, planner_model, status,
           created_at, updated_at, style_guide, scenes, retrieved_sources, used_archetypes,
           rag_error, video_url, video_path, duration_seconds, error, scene_durations
    FROM jobs
    WHERE job_id = %s;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (job_id,))
            row = cur.fetchone()
    return _row_to_job(row) if row else None


def list_jobs(limit: int = 50) -> list[LessonStatusResponse]:
    sql = """
    SELECT job_id, topic, subject, grade, provider, model, planner_model, status,
           created_at, updated_at, style_guide, scenes, retrieved_sources, used_archetypes,
           rag_error, video_url, video_path, duration_seconds, error, scene_durations
    FROM jobs
    ORDER BY created_at DESC
    LIMIT %s;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (limit,))
            rows = cur.fetchall()
    return [_row_to_job(row) for row in rows]
