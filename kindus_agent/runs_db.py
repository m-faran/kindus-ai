"""Additive PostgreSQL persistence for autonomous Kindus agent runs."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import psycopg

import db
from kindus_agent.types import AgentRunResponse, SceneArtifactSummary

ConnFactory = Callable[[], Any]

_AGENT_RUNS_DDL = """
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    subject TEXT NOT NULL,
    grade TEXT,
    status TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    video_url TEXT,
    video_path TEXT,
    error TEXT,
    scenes JSONB NOT NULL DEFAULT '[]'::jsonb,
    telemetry JSONB NOT NULL DEFAULT '{}'::jsonb,
    trace JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_runs_created_at
    ON agent_runs (created_at DESC);
"""

_UPSERT_RUN_SQL = """
INSERT INTO agent_runs (
    run_id,
    topic,
    subject,
    grade,
    status,
    provider,
    model,
    video_url,
    video_path,
    error,
    scenes,
    telemetry,
    trace,
    created_at,
    updated_at
)
VALUES (
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
    %s::jsonb, %s::jsonb, %s::jsonb, %s, %s
)
ON CONFLICT (run_id) DO UPDATE SET
    topic = EXCLUDED.topic,
    subject = EXCLUDED.subject,
    grade = EXCLUDED.grade,
    status = EXCLUDED.status,
    provider = EXCLUDED.provider,
    model = EXCLUDED.model,
    video_url = COALESCE(EXCLUDED.video_url, agent_runs.video_url),
    video_path = COALESCE(EXCLUDED.video_path, agent_runs.video_path),
    error = EXCLUDED.error,
    scenes = EXCLUDED.scenes,
    telemetry = EXCLUDED.telemetry,
    trace = CASE WHEN %s THEN EXCLUDED.trace ELSE agent_runs.trace END,
    updated_at = EXCLUDED.updated_at;
"""

_SELECT_RUN_COLUMNS = """
    run_id,
    topic,
    subject,
    grade,
    status,
    provider,
    model,
    video_url,
    video_path,
    error,
    scenes,
    telemetry,
    trace,
    created_at,
    updated_at
"""


def _parse_json_field(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        return json.loads(raw) if raw.strip() else default
    return default


def _format_timestamp(value: Any) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _row_to_record(row: tuple[Any, ...]) -> dict[str, Any]:
    scenes_raw = _parse_json_field(row[10], [])
    telemetry_raw = _parse_json_field(row[11], {})
    trace_raw = _parse_json_field(row[12], {})
    run = AgentRunResponse(
        run_id=str(row[0]),
        topic=str(row[1]),
        subject=str(row[2]),
        grade=str(row[3]) if row[3] is not None else None,
        status=str(row[4]),
        provider=str(row[5]),
        model=str(row[6]),
        video_url=str(row[7]) if row[7] is not None else None,
        error=str(row[9]) if row[9] is not None else None,
        scenes=[SceneArtifactSummary.model_validate(item) for item in scenes_raw],
        telemetry=dict(telemetry_raw) if isinstance(telemetry_raw, dict) else {},
        created_at=_format_timestamp(row[13]),
        updated_at=_format_timestamp(row[14]),
    )
    return {
        "run": run,
        "video_path": str(row[8]) if row[8] is not None else None,
        "trace": dict(trace_raw) if isinstance(trace_raw, dict) else {},
    }


class AgentRunsDB:
    """PostgreSQL persistence layer for the additive `agent_runs` table."""

    def __init__(self, conn_factory: ConnFactory | None = None) -> None:
        self._conn_factory: ConnFactory = conn_factory or db.get_connection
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
                    cur.execute(_AGENT_RUNS_DDL)
                conn.commit()
            return

        with self._conn_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(_AGENT_RUNS_DDL)
            conn.commit()

    def save_run(
        self,
        run: AgentRunResponse,
        *,
        video_path: str | None = None,
        trace: dict[str, Any] | None = None,
    ) -> None:
        validated = AgentRunResponse.model_validate(run)
        has_trace = trace is not None
        params = (
            validated.run_id,
            validated.topic,
            validated.subject,
            validated.grade,
            validated.status,
            validated.provider,
            validated.model,
            validated.video_url,
            video_path,
            validated.error,
            json.dumps([scene.model_dump(mode="json") for scene in validated.scenes]),
            json.dumps(validated.telemetry, default=str),
            json.dumps(trace if trace is not None else {}, default=str),
            validated.created_at,
            validated.updated_at,
            has_trace,
        )
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(_UPSERT_RUN_SQL, params)
            conn.commit()

    def get_run_record(self, run_id: str) -> dict[str, Any] | None:
        sql = f"SELECT {_SELECT_RUN_COLUMNS} FROM agent_runs WHERE run_id = %s;"
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (run_id,))
                row = cur.fetchone()
        return _row_to_record(row) if row else None

    def get_run(self, run_id: str) -> AgentRunResponse | None:
        record = self.get_run_record(run_id)
        return record["run"] if record is not None else None

    def list_runs(self, limit: int = 50) -> list[AgentRunResponse]:
        sql = (
            f"SELECT {_SELECT_RUN_COLUMNS} FROM agent_runs "
            "ORDER BY created_at DESC LIMIT %s;"
        )
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (limit,))
                rows = cur.fetchall()
        return [_row_to_record(row)["run"] for row in rows]


__all__ = ["AgentRunsDB"]
