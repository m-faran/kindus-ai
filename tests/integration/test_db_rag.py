"""Disposable PostgreSQL + pgvector integration tests (never reads or mutates dev kindus)."""

from __future__ import annotations

import pytest

import db
from embeddings import embed_text
from schemas import LessonStatusResponse, SceneProgress, StyleGuide

pytestmark = pytest.mark.db


def test_curriculum_retrieval_aliases_and_abstention(disposable_db: str) -> None:
    _ = disposable_db
    trig_vec = embed_text("double angle sine identity", mode="query")
    hits = db.search_curriculum(
        query="double angle sine identity",
        query_embedding=trig_vec,
        subject="trig",
        grade="11",
        top_k=3,
    )
    assert hits
    assert hits[0].subject == "math"

    newton_vec = embed_text("Newton second law net force equals mass times acceleration", mode="query")
    phys_hits = db.search_curriculum(
        query="Newton second law net force equals mass times acceleration",
        query_embedding=newton_vec,
        subject="mechanics",
        grade=None,
        top_k=3,
    )
    assert phys_hits
    assert phys_hits[0].subject == "physics"

    off_vec = embed_text("sourdough fermentation artisan oven spring crumb structure", mode="query")
    abstained = db.search_curriculum(
        query="sourdough fermentation artisan oven spring crumb structure",
        query_embedding=off_vec,
        subject="chemistry",
        grade="10",
        top_k=3,
    )
    assert abstained == []


def test_embedding_signature_mismatch_raises(disposable_db: str) -> None:
    _ = disposable_db
    prev_sig = db.get_rag_metadata("embedding_signature")
    db.set_rag_metadata("embedding_signature", "gemini:gemini-embedding-001:768")
    try:
        vec = embed_text("Newton law", mode="query")
        with pytest.raises(RuntimeError, match="embedding signature"):
            db.search_curriculum("Newton law", vec, subject="physics")
    finally:
        if prev_sig is not None:
            db.set_rag_metadata("embedding_signature", prev_sig)
        else:
            with db.get_connection() as conn:
                conn.execute("DELETE FROM rag_metadata WHERE key = 'embedding_signature';")
                conn.commit()


def test_jobs_persistence_roundtrip_with_nullable_grade_and_rag_error(disposable_db: str) -> None:
    _ = disposable_db
    job = LessonStatusResponse(
        job_id="disposable_job_01",
        topic="Alternating Current",
        subject="physics",
        grade=None,
        provider="gemini",
        model="coder-m",
        planner_model="planner-m",
        status="completed",
        created_at="2026-12-15T00:00:00+00:00",
        updated_at="2026-12-15T00:00:00+00:00",
        style_guide=StyleGuide(font_family="DejaVu Sans"),
        scenes=[
            SceneProgress(
                scene_number=1,
                scene_title="AC Waveform",
                caption_summary="Current reverses direction.",
                status="completed",
                attempts=1,
                duration_seconds=8.0,
                visual_qa_passed=True,
                layout_issues=[],
                used_fallback=False,
            )
        ],
        retrieved_sources=["Physics — AC"],
        used_archetypes=["axes_plot"],
        rag_error="transient lookup note",
        video_url="/videos/disposable_job_01.mp4",
        duration_seconds=8.0,
    )
    db.save_job(job)
    fetched = db.get_job("disposable_job_01")
    assert fetched is not None
    assert fetched.grade is None
    assert fetched.used_archetypes == ["axes_plot"]
    assert fetched.rag_error == "transient lookup note"
    assert any(item.job_id == "disposable_job_01" for item in db.list_jobs(limit=10))


def test_embedding_signature_saved_and_stale_chunks_pruned(disposable_db: str) -> None:
    _ = disposable_db
    sig = db.get_rag_metadata("embedding_signature")
    assert sig is not None and sig.startswith("local:")

    with db.get_connection() as conn:
        hashes = db.get_existing_curriculum_hashes()
        valid_keys = set(hashes.keys())
        fake_key = ("Stale Book", "Orphan Section", "10")
        db.upsert_curriculum_chunks(
            [
                {
                    "source_title": fake_key[0],
                    "section_heading": fake_key[1],
                    "content": "Orphan content",
                    "subject": "physics",
                    "grade": "10",
                    "content_hash": "deadbeef",
                    "embedding": [0.01] * 768,
                }
            ],
            conn=conn,
        )
        pruned = db.prune_stale_curriculum_chunks(valid_keys, conn=conn)
        assert pruned >= 1
        after = db.get_existing_curriculum_hashes()
        assert fake_key not in after
