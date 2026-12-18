"""Shared pytest fixtures: clean env isolation, disposable Postgres DB, synthetic media, and Manim guard runner."""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse, urlunparse

import psycopg
import pytest

from dotenv import dotenv_values
from layout_guard import build_instrumented_runner, load_layout_report

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FIXTURE_CURRICULUM_DIR = _REPO_ROOT / ".agents" / "skills" / "verify" / "fixtures" / "curriculum"

_ISOLATED_ENV_VARS = (
    "DATABASE_URL",
    "LLM_PROVIDER",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "GROQ_API_KEY",
    "CODER_MODEL",
    "PLANNER_MODEL",
    "PLANNER_FALLBACK_MODEL",
    "REPAIR_MODEL",
    "PLANNER_PRIMARY_TIMEOUT",
    "PLANNER_FALLBACK_TIMEOUT",
    "CODER_TIMEOUT",
    "LLM_MODEL",
    "JUDGE_MODEL",
    "JUDGE_BASE_URL",
    "JUDGE_API_KEY",
    "VISION_QA_MODEL",
    "VISION_BASE_URL",
    "RAG_MIN_COSINE_SIM",
    "EMBEDDING_PROVIDER",
    "LOCAL_EMBEDDING_MODEL",
    "EMBEDDING_MODEL",
    "ENABLE_VISUAL_QA",
    "ENABLE_TTS",
    "KOKORO_MODEL_PATH",
    "KOKORO_VOICES_PATH",
)


@pytest.fixture(autouse=True)
def _isolate_env(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep host .env values out of unit tests so tests never depend on local secrets."""
    from agent import reset_model_cooldowns

    reset_model_cooldowns()
    if request.node.get_closest_marker("db") or request.node.get_closest_marker("tts"):
        return
    for key in _ISOLATED_ENV_VARS:
        monkeypatch.delenv(key, raising=False)


def _base_postgres_url() -> str:
    env_url = os.getenv("KINDUS_TEST_ADMIN_URL", "").strip()
    if env_url:
        return env_url
    dotenv_map = dotenv_values(_REPO_ROOT / ".env")
    raw = str(dotenv_map.get("DATABASE_URL") or os.getenv("DATABASE_URL") or "postgresql://postgres:postgres@localhost:5432/kindus")
    return raw


def _with_db_name(url: str, db_name: str) -> str:
    parsed = urlparse(url)
    return urlunparse(parsed._replace(path=f"/{db_name}"))


@pytest.fixture(scope="module")
def disposable_db() -> Iterator[str]:
    """Create, seed, and tear down an isolated Postgres database without touching dev `kindus`."""
    base_url = _base_postgres_url()
    admin_url = _with_db_name(base_url, "postgres")
    test_db_name = f"kindus_test_{uuid.uuid4().hex[:10]}"
    test_url = _with_db_name(base_url, test_db_name)

    with psycopg.connect(admin_url, autocommit=True) as admin_conn:
        admin_conn.execute(f'CREATE DATABASE "{test_db_name}";')

    prev_db_url = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = test_url
    try:
        import db
        import ingest

        db.init_db()
        if _FIXTURE_CURRICULUM_DIR.exists():
            ingest.run_ingest(_FIXTURE_CURRICULUM_DIR, force=True, batch_size=64)
        yield test_url
    finally:
        if prev_db_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = prev_db_url
        with psycopg.connect(admin_url, autocommit=True) as admin_conn:
            admin_conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = %s AND pid <> pg_backend_pid();",
                (test_db_name,),
            )
            admin_conn.execute(f'DROP DATABASE IF EXISTS "{test_db_name}";')


@pytest.fixture
def synthetic_mp4(tmp_path: Path) -> Path:
    """Create a real 1-second 640x360 H.264 MP4 clip via ffmpeg inside tmp_path."""
    out = tmp_path / "synthetic_clip.mp4"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#0F172A:s=640x360:d=1.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"ffmpeg synthetic_mp4 failed: {proc.stderr}"
    return out


def run_guarded_scene(
    code: str,
    work_dir: Path,
    *,
    background_color: str = "#0F172A",
    font_family: str = "DejaVu Sans",
    scene_badge: str | None = None,
) -> dict:
    """Render a Manim script via layout_guard.build_instrumented_runner and return parsed report."""
    work_dir.mkdir(parents=True, exist_ok=True)
    scene_py = work_dir / "scene.py"
    report_json = work_dir / "layout_report.json"
    runner_py = work_dir / "_runner.py"
    media_dir = work_dir / "media"
    scene_py.write_text(code, encoding="utf-8")
    runner_py.write_text(
        build_instrumented_runner(
            scene_py,
            report_json,
            background_color=background_color,
            font_family=font_family,
            scene_badge=scene_badge,
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "manim",
            "-ql",
            "--fps",
            "15",
            "-r",
            "854,480",
            "--media_dir",
            str(media_dir),
            str(runner_py),
            "GuardedGeneratedScene",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Manim failed: {proc.stderr[-500:]}"
    return load_layout_report(report_json)
