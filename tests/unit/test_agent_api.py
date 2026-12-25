"""Unit tests for additive FastAPI /agent/* endpoints and legacy /lessons parity."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from agent import LLMConfig
from kindus_agent.orchestrator import OrchestratorResult
from kindus_agent.types import AgentRunResponse

pytestmark = pytest.mark.unit


def _cfg() -> LLMConfig:
    return LLMConfig(
        provider="gemini",
        base_url="https://example.invalid/v1",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
    )


class _InMemoryRunsDB:
    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any]] = {}
        self.saved_statuses: list[str] = []

    def init_schema(self) -> None:
        return None

    def save_run(
        self,
        run: AgentRunResponse,
        *,
        video_path: str | None = None,
        trace: dict[str, Any] | None = None,
    ) -> None:
        prev = self.records.get(run.run_id)
        self.records[run.run_id] = {
            "run": run,
            "video_path": video_path if video_path is not None else (prev["video_path"] if prev else None),
            "trace": trace if trace is not None else (prev["trace"] if prev else {}),
        }
        self.saved_statuses.append(run.status)

    def get_run(self, run_id: str) -> AgentRunResponse | None:
        rec = self.records.get(run_id)
        return rec["run"] if rec else None

    def get_run_record(self, run_id: str) -> dict[str, Any] | None:
        return self.records.get(run_id)

    def list_runs(self, limit: int = 50) -> list[AgentRunResponse]:
        return [rec["run"] for rec in list(self.records.values())[:limit]]


def test_post_agent_lessons_returns_202_and_validates_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake_db = _InMemoryRunsDB()
    monkeypatch.setattr(main, "agent_runs_db", fake_db)

    with patch("main.run_agent_lesson_job"):
        client = TestClient(main.app)
        ok = client.post(
            "/agent/lessons",
            json={
                "topic": "Explain Boyle's Law P1V1 = P2V2",
                "subject": "chemistry",
                "grade": "10",
                "provider": "gemini",
                "enable_tts": True,
            },
        )
        assert ok.status_code == 202
        body = ok.json()
        assert body["status"] == "queued"
        assert body["subject"] == "chemistry"
        assert body["grade"] == "10"
        assert body["run_id"] in fake_db.records

        short_topic = client.post("/agent/lessons", json={"topic": "ab"})
        assert short_topic.status_code == 422

        bad_provider = client.post(
            "/agent/lessons",
            json={"topic": "Valid Physics Topic", "provider": "openai"},
        )
        assert bad_provider.status_code == 422

        bad_conc = client.post(
            "/agent/lessons",
            json={"topic": "Valid Physics Topic", "max_concurrency": 5},
        )
        assert bad_conc.status_code == 422

        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        no_key = client.post(
            "/agent/lessons",
            json={"topic": "Valid Physics Topic", "provider": "gemini"},
        )
        assert no_key.status_code == 400


def test_agent_endpoints_validate_run_id_and_return_404_when_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_db = _InMemoryRunsDB()
    videos_dir = tmp_path / "agent_videos"
    videos_dir.mkdir()
    monkeypatch.setattr(main, "agent_runs_db", fake_db)
    monkeypatch.setattr(main, "AGENT_VIDEOS_DIR", videos_dir)

    client = TestClient(main.app)

    for bad_id in ("..etc", "bad$id"):
        assert client.get(f"/agent/lessons/{bad_id}").status_code == 400
        assert client.get(f"/agent/lessons/{bad_id}/trace").status_code == 400
        assert client.get(f"/agent/videos/{bad_id}.mp4").status_code == 400

    for handler in (main.get_agent_lesson, main.get_agent_lesson_trace, main.get_agent_video):
        with pytest.raises(HTTPException) as exc_info:
            handler("../etc")
        assert exc_info.value.status_code == 400

    assert client.get("/agent/lessons/missing123").status_code == 404
    assert client.get("/agent/lessons/missing123/trace").status_code == 404
    assert client.get("/agent/videos/missing123.mp4").status_code == 404


def test_completed_agent_run_serves_status_trace_video_and_confinement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_db = _InMemoryRunsDB()
    videos_dir = tmp_path / "agent_videos"
    videos_dir.mkdir()
    outside_file = tmp_path / "escape.mp4"
    outside_file.write_bytes(b"secret")
    valid_mp4 = videos_dir / "run_ok01.mp4"
    valid_mp4.write_bytes(b"ftypmp42-agent")

    monkeypatch.setattr(main, "agent_runs_db", fake_db)
    monkeypatch.setattr(main, "AGENT_VIDEOS_DIR", videos_dir)

    completed_run = AgentRunResponse(
        run_id="run_ok01",
        topic="Boyle's Law",
        subject="chemistry",
        grade="10",
        status="completed",
        provider="gemini",
        model="gemini-3.5-flash-lite",
        created_at="2026-12-25T10:00:00+00:00",
        updated_at="2026-12-25T10:01:00+00:00",
        video_url="/agent/videos/run_ok01.mp4",
        telemetry={"rag_queries_count": 2, "prism_total": 0},
    )
    fake_db.save_run(
        completed_run,
        video_path=str(valid_mp4),
        trace={
            "run_id": "run_ok01",
            "rag_queries_count": 2,
            "retrieved_sources": [{"source_title": "OpenStax Chemistry 2e"}],
        },
    )

    client = TestClient(main.app)

    listed = client.get("/agent/lessons")
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["run_id"] == "run_ok01"

    status_resp = client.get("/agent/lessons/run_ok01")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "completed"
    assert status_resp.json()["video_url"] == "/agent/videos/run_ok01.mp4"

    trace_resp = client.get("/agent/lessons/run_ok01/trace")
    assert trace_resp.status_code == 200
    assert trace_resp.json()["rag_queries_count"] == 2
    assert trace_resp.json()["retrieved_sources"][0]["source_title"] == "OpenStax Chemistry 2e"

    video_resp = client.get("/agent/videos/run_ok01.mp4")
    assert video_resp.status_code == 200
    assert video_resp.content == b"ftypmp42-agent"

    poisoned = completed_run.model_copy(update={"run_id": "run_bad01"})
    fake_db.save_run(poisoned, video_path=str(outside_file), trace={})
    assert client.get("/agent/videos/run_bad01.mp4").status_code == 400


def test_run_agent_lesson_job_persists_status_and_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_db = _InMemoryRunsDB()
    runs_dir = tmp_path / "agent_runs"
    videos_dir = tmp_path / "agent_videos"
    runs_dir.mkdir()
    videos_dir.mkdir()
    monkeypatch.setattr(main, "agent_runs_db", fake_db)
    monkeypatch.setattr(main, "AGENT_RUNS_DIR", runs_dir)
    monkeypatch.setattr(main, "AGENT_VIDEOS_DIR", videos_dir)

    queued = AgentRunResponse(
        run_id="job_agent01",
        topic="Boyle's Law",
        subject="chemistry",
        grade="10",
        status="queued",
        provider="gemini",
        model="gemini-3.5-flash-lite",
        created_at="2026-12-25T10:00:00+00:00",
        updated_at="2026-12-25T10:00:00+00:00",
    )
    fake_db.save_run(queued)

    def _fake_orchestrator_run(self: Any, topic: str, *, subject: str, grade: str | None, run_id: str) -> OrchestratorResult:
        if self.status_callback is not None:
            self.status_callback("grounding", [], {"rag_queries_count": 0})
            self.status_callback("delegating", [], {"rag_queries_count": 1})
        out_mp4 = videos_dir / f"{run_id}.mp4"
        out_mp4.write_bytes(b"mp4-done")
        resp = queued.model_copy(
            update={
                "status": "completed",
                "video_url": f"/agent/videos/{run_id}.mp4",
                "telemetry": {"rag_queries_count": 1, "prism_total": 0},
            }
        )
        return OrchestratorResult(
            response=resp,
            video_path=str(out_mp4),
            trace={"run_id": run_id, "rag_queries_count": 1, "status": "completed"},
            orchestrator_messages=[],
        )

    with (
        patch("main.is_tts_available", return_value=False),
        patch.object(main.LessonOrchestrator, "run", _fake_orchestrator_run),
    ):
        asyncio.run(
            main.run_agent_lesson_job(
                "job_agent01",
                main.AgentLessonRequest(topic="Boyle's Law", subject="chemistry", grade="10"),
                _cfg(),
            )
        )

    rec = fake_db.get_run_record("job_agent01")
    assert rec is not None
    assert rec["run"].status == "completed"
    assert rec["trace"]["rag_queries_count"] == 1
    assert "grounding" in fake_db.saved_statuses
    assert "delegating" in fake_db.saved_statuses
    assert fake_db.saved_statuses[-1] == "completed"


def test_legacy_get_lessons_still_returns_200() -> None:
    with patch("main.list_jobs", return_value=[]):
        client = TestClient(main.app)
        resp = client.get("/lessons")
        assert resp.status_code == 200
        assert resp.json() == []
