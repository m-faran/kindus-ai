"""Unit tests for the verification harness CLI (`control_kindus.py`)."""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pytestmark = pytest.mark.unit

CONTROL_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / ".agents"
    / "skills"
    / "verify"
    / "scripts"
    / "control_kindus.py"
)


def _load_control_kindus() -> ModuleType:
    spec = importlib.util.spec_from_file_location("control_kindus_under_test", CONTROL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


control_kindus = _load_control_kindus()


class _FakeCursor:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.executed: list[tuple[str, Any]] = []
        self._current: dict[str, Any] = {}

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    def execute(self, query: str, params: Any = None) -> None:
        self.executed.append((query, params))
        if not self._responses:
            raise AssertionError(f"Unexpected SQL execution: {query!r} params={params!r}")
        self._current = self._responses.pop(0)

    def fetchone(self) -> Any:
        return self._current.get("one")

    def fetchall(self) -> list[Any]:
        return list(self._current.get("all", []))


class _FakeConn:
    def __init__(self, cursor: _FakeCursor) -> None:
        self._cursor = cursor

    def __enter__(self) -> "_FakeConn":
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return self._cursor


def _make_state(tmp_path: Path) -> dict[str, Any]:
    return {
        "run_id": "verify01",
        "pid": 12345,
        "port": 18080,
        "base_url": "http://127.0.0.1:18080",
        "db_name": "kindus_verify_verify01",
        "db_url": "postgresql://postgres:postgres@localhost:5432/kindus_verify_verify01",
        "evidence_dir": str(tmp_path / "evidence"),
        "git_sha": "abc1234",
    }


def test_parser_accepts_poll_agent_and_agent_db_query_flags() -> None:
    parser = control_kindus.build_parser()

    poll_args = parser.parse_args(
        [
            "poll-agent",
            "agent1234567",
            "--run-id",
            "verify01",
            "--timeout",
            "120",
            "--interval",
            "1.5",
            "--save-evidence",
            "agent-poll",
        ]
    )
    assert poll_args.command == "poll-agent"
    assert poll_args.agent_run_id == "agent1234567"
    assert poll_args.run_id == "verify01"
    assert poll_args.timeout == 120
    assert poll_args.interval == 1.5
    assert poll_args.save_evidence == "agent-poll"
    assert poll_args.func is control_kindus.cmd_poll_agent

    poll_defaults = parser.parse_args(["poll-agent", "agent1234567"])
    assert poll_defaults.timeout == 900
    assert poll_defaults.interval == 3.0
    assert poll_defaults.run_id is None
    assert poll_defaults.save_evidence is None

    for table in ("agent_runs", "agent_episodes"):
        db_args = parser.parse_args(
            [
                "db-query",
                "--table",
                table,
                "--agent-run-id",
                "agent1234567",
                "--run-id",
                "verify01",
                "--limit",
                "5",
            ]
        )
        assert db_args.command == "db-query"
        assert db_args.table == table
        assert db_args.agent_run_id == "agent1234567"
        assert db_args.run_id == "verify01"
        assert db_args.limit == 5
        assert db_args.func is control_kindus.cmd_db_query


def test_cmd_poll_agent_completed_transitions_and_evidence(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    state = _make_state(tmp_path)
    monkeypatch.setattr(control_kindus, "_load_state", lambda _rid: state)
    monkeypatch.setattr(control_kindus.time, "sleep", lambda _s: None)

    responses = [
        {"run_id": "run_ok", "status": "queued", "scenes": [], "telemetry": {}},
        {"run_id": "run_ok", "status": "running", "scenes": [], "telemetry": {}},
        {"run_id": "run_ok", "status": "running", "scenes": [], "telemetry": {}},
        {
            "run_id": "run_ok",
            "status": "completed",
            "video_url": "/agent/videos/run_ok.mp4",
            "scenes": [{"scene_number": 1, "status": "completed"}],
            "telemetry": {"wall_seconds": 12.4},
        },
    ]
    seen_urls: list[str] = []

    def _fake_http(method: str, url: str, **_kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        assert method == "GET"
        seen_urls.append(url)
        body = json.dumps(responses.pop(0)).encode("utf-8")
        return 200, {"content-type": "application/json"}, body

    monkeypatch.setattr(control_kindus, "_http_request", _fake_http)
    monkeypatch.setattr(
        control_kindus,
        "_query_agent_run_summary",
        lambda _db_url, _run_id: (
            {
                "run_id": "run_ok",
                "status": "completed",
                "telemetry": {"wall_seconds": 12.4},
                "scenes_count": 1,
            },
            2,
        ),
    )

    args = control_kindus.build_parser().parse_args(
        ["poll-agent", "run_ok", "--interval", "0.01", "--save-evidence", "poll-ok"]
    )
    rc = control_kindus.cmd_poll_agent(args)

    assert rc == 0
    assert seen_urls == ["http://127.0.0.1:18080/agent/lessons/run_ok"] * 4
    output = json.loads(capsys.readouterr().out)
    assert output["agent_run_id"] == "run_ok"
    assert [t["status"] for t in output["transitions"]] == ["queued", "running", "completed"]
    assert output["final_api_response"]["video_url"] == "/agent/videos/run_ok.mp4"
    assert output["db_row"]["scenes_count"] == 1
    assert "trace" not in output["db_row"]
    assert output["episodes_count"] == 2
    assert output["timed_out"] is False
    ev_path = Path(output["evidence_path"])
    assert ev_path.exists()
    assert json.loads(ev_path.read_text(encoding="utf-8"))["episodes_count"] == 2


@pytest.mark.parametrize("terminal_status", ["failed", "budget_exceeded"])
def test_cmd_poll_agent_non_completed_terminal_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    terminal_status: str,
) -> None:
    state = _make_state(tmp_path)
    monkeypatch.setattr(control_kindus, "_load_state", lambda _rid: state)
    monkeypatch.setattr(control_kindus.time, "sleep", lambda _s: None)

    responses = [
        {"run_id": "run_stop", "status": "queued"},
        {"run_id": "run_stop", "status": terminal_status, "error": "stopped early"},
    ]

    def _fake_http(_method: str, _url: str, **_kwargs: Any) -> tuple[int, dict[str, str], bytes]:
        return 200, {"content-type": "application/json"}, json.dumps(responses.pop(0)).encode("utf-8")

    monkeypatch.setattr(control_kindus, "_http_request", _fake_http)
    monkeypatch.setattr(
        control_kindus,
        "_query_agent_run_summary",
        lambda _db_url, _run_id: ({"run_id": "run_stop", "status": terminal_status, "scenes_count": 0}, 1),
    )

    args = control_kindus.build_parser().parse_args(["poll-agent", "run_stop", "--interval", "0.01"])
    rc = control_kindus.cmd_poll_agent(args)

    assert rc == 1
    output = json.loads(capsys.readouterr().out)
    assert [t["status"] for t in output["transitions"]] == ["queued", terminal_status]
    assert output["timed_out"] is False
    assert output["episodes_count"] == 1


def test_cmd_db_query_summary_includes_agent_tables(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    state = _make_state(tmp_path)
    monkeypatch.setattr(control_kindus, "_load_state", lambda _rid: state)

    outer_cursor = _FakeCursor([{"all": [("physics", "10", 6)]}])
    counts_cursor = _FakeCursor(
        [
            {"one": (6,)},
            {"one": (1,)},
            {"one": ("agent_runs",)},
            {"one": (3,)},
            {"one": ("agent_episodes",)},
            {"one": (7,)},
            {"one": ("rag_metadata",)},
            {"one": ("fastembed:BAAI/bge-base-en-v1.5",)},
        ]
    )
    conns = [_FakeConn(outer_cursor), _FakeConn(counts_cursor)]
    monkeypatch.setattr(control_kindus.psycopg, "connect", lambda _url: conns.pop(0))

    args = control_kindus.build_parser().parse_args(["db-query", "--table", "summary"])
    rc = control_kindus.cmd_db_query(args)

    assert rc == 0
    output = json.loads(capsys.readouterr().out)
    assert output["counts"] == {
        "curriculum_chunks": 6,
        "jobs": 1,
        "agent_runs": 3,
        "agent_episodes": 7,
        "embedding_signature": "fastembed:BAAI/bge-base-en-v1.5",
    }
    assert output["curriculum_breakdown"] == [{"subject": "physics", "grade": "10", "chunks": 6}]


def test_query_db_counts_returns_zero_when_agent_tables_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cursor = _FakeCursor(
        [
            {"one": (6,)},
            {"one": (0,)},
            {"one": (None,)},
            {"one": (None,)},
            {"one": (None,)},
        ]
    )
    monkeypatch.setattr(control_kindus.psycopg, "connect", lambda _url: _FakeConn(cursor))

    counts = control_kindus._query_db_counts("postgresql://example/kindus_verify_x")
    assert counts == {
        "curriculum_chunks": 6,
        "jobs": 0,
        "agent_runs": 0,
        "agent_episodes": 0,
        "embedding_signature": None,
    }


def test_cmd_db_query_agent_runs_list_and_filtered(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    state = _make_state(tmp_path)
    monkeypatch.setattr(control_kindus, "_load_state", lambda _rid: state)

    ts = datetime(2026, 12, 26, 17, 0, tzinfo=timezone.utc)
    scenes_val = [{"scene_number": 1, "scene_title": "Forces", "status": "completed"}]
    telemetry_val = {"rag_queries_count": 2, "prism_total": 0}
    sample_row = (
        "agent01",
        "Newton Second Law",
        "physics",
        "10",
        "completed",
        "gemini",
        "gemini-3.5-flash-lite",
        "/agent/videos/agent01.mp4",
        "/tmp/agent01.mp4",
        None,
        scenes_val,
        telemetry_val,
        ts,
        ts,
    )

    list_cursor = _FakeCursor([{"one": ("agent_runs",)}, {"all": [sample_row]}])
    monkeypatch.setattr(control_kindus.psycopg, "connect", lambda _url: _FakeConn(list_cursor))
    list_args = control_kindus.build_parser().parse_args(["db-query", "--table", "agent_runs", "--limit", "5"])
    assert control_kindus.cmd_db_query(list_args) == 0
    list_out = json.loads(capsys.readouterr().out)
    assert len(list_out["rows"]) == 1
    row0 = list_out["rows"][0]
    assert row0["run_id"] == "agent01"
    assert row0["scenes_count"] == 1
    assert row0["telemetry"] == telemetry_val
    assert "scenes" not in row0
    assert "trace" not in row0

    filtered_cursor = _FakeCursor([{"one": ("agent_runs",)}, {"all": [sample_row]}])
    monkeypatch.setattr(control_kindus.psycopg, "connect", lambda _url: _FakeConn(filtered_cursor))
    filtered_args = control_kindus.build_parser().parse_args(
        ["db-query", "--table", "agent_runs", "--agent-run-id", "agent01"]
    )
    assert control_kindus.cmd_db_query(filtered_args) == 0
    filtered_out = json.loads(capsys.readouterr().out)
    assert filtered_out["rows"][0]["scenes"] == scenes_val
    assert filtered_out["rows"][0]["scenes_count"] == 1
    assert filtered_cursor.executed[1][1] == ("agent01", 20)


def test_cmd_db_query_agent_episodes_omits_embedding_vector(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    state = _make_state(tmp_path)
    monkeypatch.setattr(control_kindus, "_load_state", lambda _rid: state)

    ts = datetime(2026, 12, 26, 17, 5, tzinfo=timezone.utc)
    episode_row = (
        "ep_001",
        "agent01",
        "Newton Second Law",
        "physics",
        "10",
        "axes_plot",
        "completed",
        {"overlap": 0, "total": 0},
        [],
        [{"failure_kind": "layout", "root_cause": "crowded", "do_not_repeat": "overlap", "next_action": "pad", "step_index": 1}],
        ts,
    )
    cursor = _FakeCursor([{"one": ("agent_episodes",)}, {"all": [episode_row]}])
    monkeypatch.setattr(control_kindus.psycopg, "connect", lambda _url: _FakeConn(cursor))

    args = control_kindus.build_parser().parse_args(
        ["db-query", "--table", "agent_episodes", "--agent-run-id", "agent01"]
    )
    rc = control_kindus.cmd_db_query(args)

    assert rc == 0
    select_sql = cursor.executed[1][0]
    assert "embedding" not in select_sql.lower()
    output = json.loads(capsys.readouterr().out)
    assert len(output["rows"]) == 1
    ep = output["rows"][0]
    assert ep["episode_id"] == "ep_001"
    assert ep["run_id"] == "agent01"
    assert ep["archetype"] == "axes_plot"
    assert ep["prism_counts"] == {"overlap": 0, "total": 0}
    assert ep["vqa_issues"] == []
    assert len(ep["reflexion_notes"]) == 1
    assert "embedding" not in ep


def test_cmd_poll_agent_timeout_sets_timed_out_and_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    state = _make_state(tmp_path)
    monkeypatch.setattr(control_kindus, "_load_state", lambda _rid: state)
    monkeypatch.setattr(control_kindus.time, "sleep", lambda _s: None)

    clock = iter([0.0, 10.0])
    monkeypatch.setattr(control_kindus.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(
        control_kindus,
        "_http_request",
        lambda _m, _u, **_kw: (
            200,
            {"content-type": "application/json"},
            json.dumps({"run_id": "run_slow", "status": "running"}).encode("utf-8"),
        ),
    )
    monkeypatch.setattr(
        control_kindus,
        "_query_agent_run_summary",
        lambda _db_url, _run_id: (None, 0),
    )

    args = control_kindus.build_parser().parse_args(
        ["poll-agent", "run_slow", "--timeout", "5", "--interval", "0.01"]
    )
    rc = control_kindus.cmd_poll_agent(args)

    assert rc == 1
    output = json.loads(capsys.readouterr().out)
    assert output["timed_out"] is True
    assert output["db_row"] is None
    assert output["episodes_count"] == 0


def test_cmd_doctor_checks_agent_openapi_routes_and_counts(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    state = _make_state(tmp_path)
    monkeypatch.setattr(control_kindus, "_load_state", lambda _rid: state)
    monkeypatch.setattr(control_kindus, "_is_pid_alive", lambda _pid: True)
    monkeypatch.setattr(
        control_kindus,
        "_read_proc_cmdline",
        lambda _pid: "python -m uvicorn main:app --host 127.0.0.1 --port 18080",
    )
    monkeypatch.setattr(control_kindus, "_git_sha", lambda: "abc1234")
    monkeypatch.setattr(control_kindus, "_apply_env", lambda _url: None)
    monkeypatch.setattr(
        control_kindus,
        "_query_db_counts",
        lambda _url: {
            "curriculum_chunks": 6,
            "jobs": 0,
            "agent_runs": 2,
            "agent_episodes": 4,
            "embedding_signature": "fastembed:BAAI/bge-base-en-v1.5",
        },
    )
    monkeypatch.setattr(
        control_kindus.psycopg,
        "connect",
        lambda _url: _FakeConn(_FakeCursor([{"one": ("0.8.0",)}])),
    )
    monkeypatch.setattr(control_kindus.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        control_kindus,
        "_inspect_texmf_hardening",
        lambda: {"path": None, "shell_escape": None, "openout_any": None, "hardened": False},
    )

    class _FakeProc:
        returncode = 0
        stdout = "Manim Community v0.19.0\n"

    monkeypatch.setattr(control_kindus.subprocess, "run", lambda *_a, **_kw: _FakeProc())

    def _run_doctor_with_paths(paths: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        def _fake_http(_method: str, url: str, **_kw: Any) -> tuple[int, dict[str, str], bytes]:
            if url.endswith("/health"):
                return 200, {}, json.dumps({"status": "ok"}).encode("utf-8")
            return (
                200,
                {},
                json.dumps({"info": {"title": "Kindus API", "version": "0.4.0"}, "paths": paths}).encode("utf-8"),
            )

        monkeypatch.setattr(control_kindus, "_http_request", _fake_http)
        args = control_kindus.build_parser().parse_args(["doctor"])
        rc = control_kindus.cmd_doctor(args)
        return rc, json.loads(capsys.readouterr().out)

    full_paths = {
        "/health": {},
        "/lessons": {},
        "/lessons/{job_id}": {},
        "/videos/{job_id}.mp4": {},
        "/agent/lessons": {},
        "/agent/lessons/{run_id}": {},
    }
    rc_ok, out_ok = _run_doctor_with_paths(full_paths)
    assert rc_ok == 0
    assert out_ok["ok"] is True
    assert out_ok["checks"]["openapi"]["agent_routes_present"] is True
    assert out_ok["checks"]["postgres"]["counts"]["agent_runs"] == 2
    assert out_ok["checks"]["postgres"]["counts"]["agent_episodes"] == 4

    legacy_only_paths = {
        "/health": {},
        "/lessons": {},
        "/lessons/{job_id}": {},
        "/videos/{job_id}.mp4": {},
    }
    rc_missing, out_missing = _run_doctor_with_paths(legacy_only_paths)
    assert rc_missing == 1
    assert out_missing["checks"]["openapi"]["agent_routes_present"] is False
    assert out_missing["checks"]["openapi"]["ok"] is False


def test_agent_episodes_filter_matches_scene_suffixed_orchestrator_run_ids(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    executed: list[tuple[str, Any]] = []

    class _FakeCursor:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = list(responses)

        def __enter__(self) -> "_FakeCursor":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            executed.append((sql, params))

        def fetchone(self) -> Any:
            return self._responses.pop(0)

        def fetchall(self) -> Any:
            return self._responses.pop(0)

    class _FakeConn:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = responses

        def __enter__(self) -> "_FakeConn":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def cursor(self) -> _FakeCursor:
            return _FakeCursor(self._responses)

    ep_row = (
        "ep_1",
        "run_abc_s01",
        "Boyle's Law",
        "chemistry",
        "10",
        "axes_plot",
        "passed",
        {"overlap": 0},
        [],
        [],
        "2026-12-26T12:00:00Z",
    )

    monkeypatch.setattr(
        control_kindus.psycopg,
        "connect",
        lambda _url: _FakeConn([("agent_runs",), None, ("agent_episodes",), (3,)]),
    )
    _, count = control_kindus._query_agent_run_summary("postgresql://test", "run_abc")
    assert count == 3
    ep_sql, ep_params = executed[-1]
    assert "LIKE %s ESCAPE" in ep_sql
    assert ep_params == ("run_abc", "run\\_abc_s%")

    executed.clear()
    monkeypatch.setattr(
        control_kindus,
        "_load_state",
        lambda _run_id=None: {
            "db_name": "kindus_verify_test",
            "db_url": "postgresql://test",
            "evidence_dir": str(tmp_path),
        },
    )
    monkeypatch.setattr(control_kindus, "_apply_env", lambda _url: None)
    monkeypatch.setattr(
        control_kindus.psycopg,
        "connect",
        lambda _url: _FakeConn([("agent_episodes",), [ep_row]]),
    )
    args = control_kindus.build_parser().parse_args(
        ["db-query", "--table", "agent_episodes", "--agent-run-id", "run_abc"]
    )
    rc = control_kindus.cmd_db_query(args)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["rows"]) == 1
    assert payload["rows"][0]["run_id"] == "run_abc_s01"
    q_sql, q_params = executed[-1]
    assert "LIKE %s ESCAPE" in q_sql
    assert q_params == ("run_abc", "run\\_abc_s%", 20)


