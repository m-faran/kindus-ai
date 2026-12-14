"""PostgreSQL + pgvector persistence and hybrid RRF search for Kindus."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from pydantic import BaseModel

from embeddings import EMBEDDING_DIM
from schemas import LessonStatusResponse, SceneProgress, StyleGuide

DEFAULT_DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/kindus"
DEFAULT_MIN_COSINE_SIM = 0.70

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
        "method",
        "removal",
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


def _build_or_tsquery(query: str, max_terms: int = 12) -> str:
    """Build a Postgres OR-joined tsquery string from meaningful alphanumeric tokens."""
    tokens = re.findall(r"[a-z0-9]+", query.lower())
    seen: list[str] = []
    for tok in tokens:
        if len(tok) < 2 or tok in _TSQUERY_STOPWORDS:
            continue
        if tok not in seen:
            seen.append(tok)
        if len(seen) >= max_terms:
            break
    return " | ".join(seen)


class CurriculumChunk(BaseModel):
    id: int
    source_title: str
    section_heading: str
    content: str
    subject: str
    grade: str
    score: float = 0.0
    cosine_sim: float = 0.0


class ManimTemplate(BaseModel):
    id: int
    name: str
    category: str
    description: str
    code: str
    score: float = 0.0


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

    CREATE TABLE IF NOT EXISTS manim_templates (
        id SERIAL PRIMARY KEY,
        name TEXT UNIQUE NOT NULL,
        category TEXT NOT NULL,
        description TEXT NOT NULL,
        code TEXT NOT NULL,
        tsv tsvector GENERATED ALWAYS AS (
            to_tsvector(
                'english',
                coalesce(name, '') || ' ' || coalesce(category, '') || ' ' || coalesce(description, '')
            )
        ) STORED,
        embedding vector({EMBEDDING_DIM}) NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_templates_tsv
        ON manim_templates USING GIN (tsv);
    CREATE INDEX IF NOT EXISTS idx_templates_embedding_hnsw
        ON manim_templates USING hnsw (embedding vector_cosine_ops);

    CREATE TABLE IF NOT EXISTS jobs (
        job_id TEXT PRIMARY KEY,
        topic TEXT NOT NULL,
        subject TEXT NOT NULL,
        grade TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        planner_model TEXT,
        status TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL,
        style_guide JSONB,
        scenes JSONB NOT NULL DEFAULT '[]'::jsonb,
        retrieved_sources JSONB NOT NULL DEFAULT '[]'::jsonb,
        used_templates JSONB NOT NULL DEFAULT '[]'::jsonb,
        video_url TEXT,
        video_path TEXT,
        duration_seconds DOUBLE PRECISION,
        error TEXT
    );

    ALTER TABLE jobs ADD COLUMN IF NOT EXISTS planner_model TEXT;
    ALTER TABLE jobs ADD COLUMN IF NOT EXISTS style_guide JSONB;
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


def upsert_curriculum_chunks(chunks: list[dict[str, Any]]) -> int:
    """Upsert embedded curriculum chunks into PostgreSQL."""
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
    with get_connection() as conn:
        with conn.cursor() as cur:
            for item in chunks:
                cur.execute(
                    sql,
                    (
                        item["source_title"],
                        item["section_heading"],
                        item["content"],
                        item["subject"],
                        item["grade"],
                        item.get("content_hash"),
                        item["embedding"],
                    ),
                )
        conn.commit()
    return len(chunks)


def upsert_manim_templates(templates: list[dict[str, Any]]) -> int:
    """Upsert embedded verified Manim templates into PostgreSQL."""
    if not templates:
        return 0
    sql = """
    INSERT INTO manim_templates (name, category, description, code, embedding)
    VALUES (%s, %s, %s, %s, %s::vector)
    ON CONFLICT (name) DO UPDATE SET
        category = EXCLUDED.category,
        description = EXCLUDED.description,
        code = EXCLUDED.code,
        embedding = EXCLUDED.embedding;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            for item in templates:
                cur.execute(
                    sql,
                    (
                        item["name"],
                        item["category"],
                        item["description"],
                        item["code"],
                        item["embedding"],
                    ),
                )
        conn.commit()
    return len(templates)


def _query_curriculum_once(
    conn: psycopg.Connection[Any],
    query: str,
    query_embedding: list[float],
    subject: str | None,
    grade: str | None,
    top_k: int,
    rrf_k: int,
    min_cosine_sim: float = DEFAULT_MIN_COSINE_SIM,
) -> list[CurriculumChunk]:
    candidate_limit = max(top_k * 10, 40)
    or_tsquery = _build_or_tsquery(query)
    if or_tsquery:
        lex_cte = """
    lex_ranked AS (
        SELECT id, ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(tsv, to_tsquery('english', %s)) DESC
        ) AS rank
        FROM filtered
        WHERE tsv @@ to_tsquery('english', %s)
        LIMIT %s
    ),"""
        lex_params: tuple[Any, ...] = (or_tsquery, or_tsquery, candidate_limit)
    else:
        lex_cte = """
    lex_ranked AS (
        SELECT id, 1::bigint AS rank
        FROM filtered
        WHERE FALSE
    ),"""
        lex_params = ()

    sql = f"""
    WITH filtered AS (
        SELECT id, source_title, section_heading, content, subject, grade, tsv, embedding,
               1.0 - (embedding <=> %s::vector) AS cosine_sim
        FROM curriculum_chunks
        WHERE (%s::text IS NULL OR LOWER(subject) = LOWER(%s))
          AND (%s::text IS NULL OR grade = %s)
          AND (%s <= 0.0 OR (1.0 - (embedding <=> %s::vector)) >= %s)
    ),
    vec_ranked AS (
        SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector ASC) AS rank
        FROM filtered
        LIMIT %s
    ),{lex_cte}
    rrf AS (
        SELECT
            COALESCE(v.id, l.id) AS id,
            COALESCE(1.0 / (%s + v.rank), 0.0) + COALESCE(1.0 / (%s + l.rank), 0.0) AS score
        FROM vec_ranked v
        FULL OUTER JOIN lex_ranked l ON v.id = l.id
    )
    SELECT f.id, f.source_title, f.section_heading, f.content, f.subject, f.grade, r.score, f.cosine_sim
    FROM rrf r
    JOIN filtered f ON f.id = r.id
    ORDER BY r.score DESC
    LIMIT %s;
    """
    params = (
        query_embedding,
        subject,
        subject,
        grade,
        grade,
        min_cosine_sim,
        query_embedding,
        min_cosine_sim,
        query_embedding,
        candidate_limit,
        *lex_params,
        rrf_k,
        rrf_k,
        top_k,
    )
    with conn.cursor() as cur:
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
        else float(os.getenv("RAG_MIN_COSINE_SIM", str(DEFAULT_MIN_COSINE_SIM)))
    )
    normalized_subject = normalize_subject(subject)
    filter_chain: list[tuple[str | None, str | None]] = [(normalized_subject, grade)]
    if grade is not None:
        filter_chain.append((normalized_subject, None))
    if normalized_subject is not None or grade is not None:
        filter_chain.append((None, None))

    with get_connection() as conn:
        for subj, grd in filter_chain:
            results = _query_curriculum_once(
                conn,
                query,
                query_embedding,
                subj,
                grd,
                top_k,
                rrf_k,
                min_cosine_sim=threshold,
            )
            if results:
                return results
    return []


def search_templates(
    query: str,
    query_embedding: list[float],
    top_k: int = 2,
    rrf_k: int = 60,
) -> list[ManimTemplate]:
    """Hybrid pgvector + tsvector RRF search over verified Manim templates."""
    candidate_limit = max(top_k * 4, 10)
    or_tsquery = _build_or_tsquery(query)
    if or_tsquery:
        lex_cte = """
    lex_ranked AS (
        SELECT id, ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(tsv, to_tsquery('english', %s)) DESC
        ) AS rank
        FROM manim_templates
        WHERE tsv @@ to_tsquery('english', %s)
        LIMIT %s
    ),"""
        lex_params: tuple[Any, ...] = (or_tsquery, or_tsquery, candidate_limit)
    else:
        lex_cte = """
    lex_ranked AS (
        SELECT id, 1::bigint AS rank
        FROM manim_templates
        WHERE FALSE
    ),"""
        lex_params = ()

    sql = f"""
    WITH vec_ranked AS (
        SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector ASC) AS rank
        FROM manim_templates
        LIMIT %s
    ),{lex_cte}
    rrf AS (
        SELECT
            COALESCE(v.id, l.id) AS id,
            COALESCE(1.0 / (%s + v.rank), 0.0) + COALESCE(1.0 / (%s + l.rank), 0.0) AS score
        FROM vec_ranked v
        FULL OUTER JOIN lex_ranked l ON v.id = l.id
    )
    SELECT t.id, t.name, t.category, t.description, t.code, r.score
    FROM rrf r
    JOIN manim_templates t ON t.id = r.id
    ORDER BY r.score DESC
    LIMIT %s;
    """
    params = (
        query_embedding,
        candidate_limit,
        *lex_params,
        rrf_k,
        rrf_k,
        top_k,
    )
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
    return [
        ManimTemplate(
            id=row[0],
            name=row[1],
            category=row[2],
            description=row[3],
            code=row[4],
            score=float(row[5]),
        )
        for row in rows
    ]


def save_job(job: LessonStatusResponse) -> None:
    """Persist or update a lesson job in PostgreSQL."""
    sql = """
    INSERT INTO jobs (
        job_id, topic, subject, grade, provider, model, planner_model, status,
        created_at, updated_at, style_guide, scenes, retrieved_sources, used_templates,
        video_url, video_path, duration_seconds, error
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s, %s)
    ON CONFLICT (job_id) DO UPDATE SET
        planner_model = EXCLUDED.planner_model,
        status = EXCLUDED.status,
        updated_at = EXCLUDED.updated_at,
        style_guide = EXCLUDED.style_guide,
        scenes = EXCLUDED.scenes,
        retrieved_sources = EXCLUDED.retrieved_sources,
        used_templates = EXCLUDED.used_templates,
        video_url = EXCLUDED.video_url,
        video_path = EXCLUDED.video_path,
        duration_seconds = EXCLUDED.duration_seconds,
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
        json.dumps(job.used_templates),
        job.video_url,
        job.video_path,
        job.duration_seconds,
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
    templates_data = row[13] if isinstance(row[13], list) else json.loads(row[13] or "[]")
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
        used_templates=list(templates_data),
        video_url=row[14],
        video_path=row[15],
        duration_seconds=row[16],
        error=row[17],
    )


def get_job(job_id: str) -> LessonStatusResponse | None:
    sql = """
    SELECT job_id, topic, subject, grade, provider, model, planner_model, status,
           created_at, updated_at, style_guide, scenes, retrieved_sources, used_templates,
           video_url, video_path, duration_seconds, error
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
           created_at, updated_at, style_guide, scenes, retrieved_sources, used_templates,
           video_url, video_path, duration_seconds, error
    FROM jobs
    ORDER BY created_at DESC
    LIMIT %s;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (limit,))
            rows = cur.fetchall()
    return [_row_to_job(row) for row in rows]
