"""Behavioral FastAPI endpoint and path-confinement tests."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import db
import main
from agent import LLMConfig
from lesson_runner import LessonExecutionResult
from schemas import LessonPlan, LessonRequest, LessonStatusResponse, SceneSpec

pytestmark = pytest.mark.unit


def _cfg() -> LLMConfig:
    return LLMConfig(provider="gemini", base_url="https://example.invalid", api_key="k", model="coder-m")


def test_post_lessons_accepts_default_null_grade_and_rejects_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    saved: list[LessonStatusResponse] = []

    with (
        patch("main.init_db"),
        patch("main.save_job", side_effect=lambda j: saved.append(j)),
        patch("main.run_lesson_job"),
    ):
        client = TestClient(main.app)
        resp = client.post("/lessons", json={"topic": "Double-angle trig", "subject": "math", "provider": "gemini"})
        assert resp.status_code == 202
        body = resp.json()
        assert body["grade"] is None
        assert body["status"] == "queued"
        assert len(saved) == 1

        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        bad = client.post("/lessons", json={"topic": "Double-angle trig", "subject": "math", "provider": "gemini"})
        assert bad.status_code == 400


def test_get_video_enforces_path_confinement_and_404(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    outside_file = tmp_path / "secret.mp4"
    outside_file.write_bytes(b"secret")
    valid_file = videos_dir / "abc123.mp4"
    valid_file.write_bytes(b"ftypmp42")
    monkeypatch.setattr(main, "VIDEOS_DIR", videos_dir)

    client = TestClient(main.app)
    with patch("main.get_job", return_value=None):
        assert client.get("/videos/bad$id.mp4").status_code == 400
        assert client.get("/videos/missing123.mp4").status_code == 404
        ok = client.get("/videos/abc123.mp4")
        assert ok.status_code == 200
        assert ok.content == b"ftypmp42"

    poisoned_job = LessonStatusResponse(
        job_id="abc123",
        topic="Test",
        subject="physics",
        grade=None,
        provider="gemini",
        model="m",
        status="completed",
        created_at="2026-12-15T00:00:00Z",
        updated_at="2026-12-15T00:00:00Z",
        video_path=str(outside_file),
    )
    with patch("main.get_job", return_value=poisoned_job):
        assert client.get("/videos/abc123.mp4").status_code == 400


def test_run_lesson_job_surfaces_rag_error_and_cleans_workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    videos_dir = tmp_path / "videos"
    jobs_dir = tmp_path / "jobs"
    videos_dir.mkdir()
    jobs_dir.mkdir()
    monkeypatch.setattr(main, "VIDEOS_DIR", videos_dir)
    monkeypatch.setattr(main, "JOBS_WORK_DIR", jobs_dir)

    job = LessonStatusResponse(
        job_id="job01",
        topic="Newton Laws",
        subject="physics",
        grade=None,
        provider="gemini",
        model="m",
        status="queued",
        created_at="2026-12-15T00:00:00Z",
        updated_at="2026-12-15T00:00:00Z",
    )
    fake_plan = LessonPlan(
        topic="Newton Laws",
        scenes=[
            SceneSpec(
                scene_number=i,
                scene_title=f"Scene {i}",
                visual_archetype="process_flow",
                visual_instructions="Draw card sequence cleanly inside stage bounds.",
                caption_summary=f"Summary {i}",
            )
            for i in range(1, 4)
        ],
    )

    def _fake_execute(**kwargs):
        kwargs["work_dir"].mkdir(parents=True, exist_ok=True)
        out_mp4 = kwargs["final_mp4_path"]
        out_mp4.write_bytes(b"mp4-bytes")
        (kwargs["work_dir"] / "temp_scene.py").write_text("x", encoding="utf-8")
        return LessonExecutionResult(
            success=True,
            mp4_path=str(out_mp4.resolve()),
            video_duration_seconds=24.0,
            scene_durations=[7.5, 8.0, 8.5],
            scenes_total=3,
            scenes_passed=3,
            used_archetypes=["process_flow"],
        )

    with (
        patch("main.get_job", return_value=job),
        patch("main.save_job"),
        patch("main.search_curriculum", side_effect=RuntimeError("db down")),
        patch("main.embed_text", return_value=[0.0] * 768),
        patch("main.is_tts_available", return_value=False),
        patch.object(main.ManimAgent, "plan_lesson", return_value=fake_plan),
        patch("main.execute_lesson_scenes", side_effect=_fake_execute),
    ):
        asyncio.run(main.run_lesson_job("job01", LessonRequest(topic="Newton Laws"), _cfg()))

    assert job.error is None
    assert job.status == "completed"
    assert job.rag_error == "db down"
    assert job.used_archetypes == ["process_flow"]
    assert job.scene_durations == [7.5, 8.0, 8.5]
    assert not (jobs_dir / "job01").exists()


def test_retrieve_curriculum_context_normalizes_query_and_logs_matched_tier(
    caplog: pytest.LogCaptureFixture,
) -> None:
    chunk = db.CurriculumChunk(
        id=3,
        source_title="OpenStax High School Physics",
        section_heading="Newton's Second Law of Motion",
        content="Key equation: F = m * a",
        subject="physics",
        grade="10",
        score=0.032,
        cosine_sim=0.90,
        filter_tier="subject_grade",
    )
    caplog.set_level(logging.INFO, logger="main")
    with (
        patch("main.embed_text", return_value=[0.1] * 8) as mock_embed,
        patch("main.search_curriculum", return_value=[chunk]) as mock_search,
    ):
        ctx, labels, err = main.retrieve_curriculum_context(
            "  Newton's\n\tSecond   Law  ",
            subject="physics",
            grade="10",
            top_k=3,
        )

    assert err is None
    mock_embed.assert_called_once_with("Newton's Second Law", mode="query")
    mock_search.assert_called_once_with(
        query="Newton's Second Law",
        query_embedding=[0.1] * 8,
        subject="physics",
        grade="10",
        top_k=3,
    )
    assert "<curriculum_facts>" in ctx
    assert labels == ["OpenStax High School Physics — Newton's Second Law of Motion (grade 10)"]
    assert any("tier=subject_grade" in rec.message for rec in caplog.records)
