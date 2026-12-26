"""Verification control harness for Kindus (isolated FastAPI, Postgres, RAG, TTS, and Manim CLI)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import psycopg
from dotenv import dotenv_values
from psycopg import sql

SKILL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
CURRENT_RUN_FILE = Path("/tmp/kindus-verify-current")
DEFAULT_DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/kindus"
DB_NAME_RE = re.compile(r"^kindus_verify_[a-z0-9_]+$")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_repo_env() -> dict[str, str]:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return {}
    raw = dotenv_values(env_path)
    return {k: v for k, v in raw.items() if k and v is not None}


def _replace_db_name(database_url: str, db_name: str) -> str:
    parsed = urlparse(database_url)
    return urlunparse(parsed._replace(path=f"/{db_name}"))


def _safe_run_id(raw: str | None) -> str:
    if not raw:
        return uuid.uuid4().hex[:8]
    cleaned = re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_")
    if not cleaned:
        raise ValueError(f"Invalid run-id '{raw}'.")
    return cleaned[:32]


def _run_dir(run_id: str) -> Path:
    return Path(f"/tmp/kindus-verify-{run_id}")


def _state_path(run_id: str) -> Path:
    return _run_dir(run_id) / "state.json"


def _resolve_run_id(explicit: str | None) -> str:
    if explicit:
        return _safe_run_id(explicit)
    env_id = os.getenv("KINDUS_VERIFY_RUN_ID", "").strip()
    if env_id:
        return _safe_run_id(env_id)
    if CURRENT_RUN_FILE.exists():
        val = CURRENT_RUN_FILE.read_text(encoding="utf-8").strip()
        if val:
            return val
    raise SystemExit(
        "No active verification run found. Run 'control-kindus launch' first or pass --run-id."
    )


def _load_state(run_id: str | None = None) -> dict[str, Any]:
    rid = _resolve_run_id(run_id)
    spath = _state_path(rid)
    if not spath.exists():
        raise SystemExit(f"Verification state not found for run '{rid}' at {spath}.")
    return json.loads(spath.read_text(encoding="utf-8"))


def _build_child_env(state_or_db_url: dict[str, Any] | str) -> dict[str, str]:
    db_url = state_or_db_url if isinstance(state_or_db_url, str) else state_or_db_url["db_url"]
    env = os.environ.copy()
    env.update(_load_repo_env())
    env["DATABASE_URL"] = db_url
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing_pp}" if existing_pp else str(REPO_ROOT)
    return env


def _apply_env(db_url: str) -> None:
    """Apply repo .env + isolated DATABASE_URL to current process before importing project modules."""
    for k, v in _load_repo_env().items():
        os.environ.setdefault(k, v)
    os.environ["DATABASE_URL"] = db_url
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def _allocate_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _git_sha() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _read_proc_cmdline(pid: int) -> str | None:
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    if not cmdline_path.exists():
        return None
    try:
        raw = cmdline_path.read_bytes()
        return raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
    except OSError:
        return None


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _save_evidence(state: dict[str, Any], name: str, payload: dict[str, Any]) -> Path:
    ev_dir = Path(state["evidence_dir"])
    ev_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_") or "evidence"
    if not safe_name.endswith(".json"):
        safe_name = f"{safe_name}.json"
    out_path = ev_dir / safe_name
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return out_path


def _http_request(
    method: str,
    url: str,
    json_body: str | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], bytes]:
    headers: dict[str, str] = {}
    data: bytes | None = None
    if json_body is not None:
        parsed_body = json.loads(json_body)
        data = json.dumps(parsed_body).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), dict(exc.headers.items()), exc.read()


def _create_disposable_db(admin_url: str, db_name: str) -> None:
    if not DB_NAME_RE.match(db_name):
        raise ValueError(f"Refusing unsafe disposable DB name '{db_name}'.")
    with psycopg.connect(admin_url, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))


def _drop_disposable_db(admin_url: str, db_name: str) -> None:
    if not DB_NAME_RE.match(db_name):
        raise ValueError(f"Refusing to drop non-verification DB '{db_name}'.")
    with psycopg.connect(admin_url, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = %s AND pid <> pg_backend_pid();",
                (db_name,),
            )
            cur.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(db_name)))


def _seed_disposable_db(
    seed_mode: str,
    dev_db_url: str,
    disposable_db_url: str,
    child_env: dict[str, str],
) -> dict[str, int]:
    if seed_mode == "fixture":
        fixture_dir = SKILL_DIR / "fixtures" / "curriculum"
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "ingest.py"),
                "--curriculum-dir",
                str(fixture_dir),
            ],
            cwd=REPO_ROOT,
            env=child_env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Fixture ingest failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
    elif seed_mode in ("clone", "empty"):
        proc = subprocess.run(
            [sys.executable, "-c", "import db; db.init_db()"],
            cwd=REPO_ROOT,
            env=child_env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"init_db failed: {proc.stderr}")
        if seed_mode == "clone":
            dump_proc = subprocess.run(
                [
                    "pg_dump",
                    "--data-only",
                    "-t",
                    "curriculum_chunks",
                    "-t",
                    "rag_metadata",
                    dev_db_url,
                ],
                capture_output=True,
                timeout=60,
                check=False,
            )
            if dump_proc.returncode != 0:
                raise RuntimeError(f"pg_dump failed: {dump_proc.stderr.decode('utf-8', 'replace')}")
            restore_proc = subprocess.run(
                ["psql", "-v", "ON_ERROR_STOP=1", disposable_db_url],
                input=dump_proc.stdout,
                capture_output=True,
                timeout=60,
                check=False,
            )
            if restore_proc.returncode != 0:
                raise RuntimeError(
                    f"psql restore failed: {restore_proc.stderr.decode('utf-8', 'replace')}"
                )
    else:
        raise ValueError(f"Unknown seed mode '{seed_mode}'.")

    return _query_db_counts(disposable_db_url)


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


def _format_agent_run_row(
    row: tuple[Any, ...],
    *,
    include_scenes: bool = False,
) -> dict[str, Any]:
    scenes = _parse_json_field(row[10], [])
    if not isinstance(scenes, list):
        scenes = []
    telemetry = _parse_json_field(row[11], {})
    if not isinstance(telemetry, dict):
        telemetry = {}
    item: dict[str, Any] = {
        "run_id": row[0],
        "topic": row[1],
        "subject": row[2],
        "grade": row[3],
        "status": row[4],
        "provider": row[5],
        "model": row[6],
        "video_url": row[7],
        "video_path": row[8],
        "error": row[9],
        "telemetry": telemetry,
        "scenes_count": len(scenes),
        "created_at": _format_timestamp(row[12]),
        "updated_at": _format_timestamp(row[13]),
    }
    if include_scenes:
        item["scenes"] = scenes
    return item


def _format_agent_episode_row(row: tuple[Any, ...]) -> dict[str, Any]:
    prism_counts = _parse_json_field(row[7], {})
    vqa_issues = _parse_json_field(row[8], [])
    reflexion_notes = _parse_json_field(row[9], [])
    return {
        "episode_id": row[0],
        "run_id": row[1],
        "topic": row[2],
        "subject": row[3],
        "grade": row[4],
        "archetype": row[5],
        "outcome": row[6],
        "prism_counts": prism_counts if isinstance(prism_counts, dict) else {},
        "vqa_issues": vqa_issues if isinstance(vqa_issues, list) else [],
        "reflexion_notes": reflexion_notes if isinstance(reflexion_notes, list) else [],
        "created_at": _format_timestamp(row[10]),
    }


_AGENT_RUN_SUMMARY_COLS = (
    "run_id, topic, subject, grade, status, provider, model, "
    "video_url, video_path, error, scenes, telemetry, created_at, updated_at"
)
_AGENT_EPISODE_COLS = (
    "episode_id, run_id, topic, subject, grade, archetype, outcome, "
    "prism_counts, vqa_issues, reflexion_notes, created_at"
)


def _escape_like_prefix(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _query_agent_run_summary(
    db_url: str,
    agent_run_id: str,
) -> tuple[dict[str, Any] | None, int]:
    db_row: dict[str, Any] | None = None
    episodes_count = 0
    scene_prefix = f"{_escape_like_prefix(agent_run_id)}_s%"
    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.agent_runs');")
            if cur.fetchone()[0] is not None:
                cur.execute(
                    f"SELECT {_AGENT_RUN_SUMMARY_COLS} FROM agent_runs WHERE run_id = %s;",
                    (agent_run_id,),
                )
                row = cur.fetchone()
                if row is not None:
                    db_row = _format_agent_run_row(row, include_scenes=False)
            cur.execute("SELECT to_regclass('public.agent_episodes');")
            if cur.fetchone()[0] is not None:
                cur.execute(
                    "SELECT count(*) FROM agent_episodes "
                    "WHERE run_id = %s OR run_id LIKE %s ESCAPE '\\';",
                    (agent_run_id, scene_prefix),
                )
                episodes_count = int(cur.fetchone()[0])
    return db_row, episodes_count


def _query_db_counts(db_url: str) -> dict[str, Any]:
    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM curriculum_chunks;")
            chunks = int(cur.fetchone()[0])
            cur.execute("SELECT count(*) FROM jobs;")
            jobs = int(cur.fetchone()[0])
            agent_runs = 0
            cur.execute("SELECT to_regclass('public.agent_runs');")
            if cur.fetchone()[0] is not None:
                cur.execute("SELECT count(*) FROM agent_runs;")
                agent_runs = int(cur.fetchone()[0])
            agent_episodes = 0
            cur.execute("SELECT to_regclass('public.agent_episodes');")
            if cur.fetchone()[0] is not None:
                cur.execute("SELECT count(*) FROM agent_episodes;")
                agent_episodes = int(cur.fetchone()[0])
            cur.execute("SELECT to_regclass('public.rag_metadata');")
            sig = None
            if cur.fetchone()[0] is not None:
                cur.execute("SELECT value FROM rag_metadata WHERE key = 'embedding_signature';")
                sig_row = cur.fetchone()
                sig = str(sig_row[0]) if sig_row else None
    return {
        "curriculum_chunks": chunks,
        "jobs": jobs,
        "agent_runs": agent_runs,
        "agent_episodes": agent_episodes,
        "embedding_signature": sig,
    }


def _kill_process_group(pid: int, expected_port: int) -> dict[str, Any]:
    cmdline = _read_proc_cmdline(pid)
    if cmdline is None:
        return {"pid": pid, "status": "already_dead"}
    if "uvicorn" not in cmdline or str(expected_port) not in cmdline:
        raise RuntimeError(
            f"Refusing to kill PID {pid}: cmdline '{cmdline}' does not match uvicorn on port {expected_port}."
        )
    os.killpg(pid, signal.SIGTERM)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not _is_pid_alive(pid):
            return {"pid": pid, "status": "stopped_sigterm"}
        time.sleep(0.1)
    os.killpg(pid, signal.SIGKILL)
    return {"pid": pid, "status": "stopped_sigkill"}


def cmd_launch(args: argparse.Namespace) -> int:
    run_id = _safe_run_id(args.run_id)
    rdir = _run_dir(run_id)
    if rdir.exists():
        raise SystemExit(f"Run directory {rdir} already exists. Use a different --run-id or run cleanup.")

    repo_env = _load_repo_env()
    dev_db_url = (
        repo_env.get("DATABASE_URL") or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    ).strip()
    admin_db_url = _replace_db_name(dev_db_url, "postgres")
    db_name = f"kindus_verify_{run_id}"
    disposable_db_url = _replace_db_name(dev_db_url, db_name)

    port = args.port or _allocate_port()
    work_dir = rdir / "work"
    (work_dir / "output" / "videos").mkdir(parents=True, exist_ok=True)
    (work_dir / "output" / "jobs").mkdir(parents=True, exist_ok=True)
    evidence_dir = Path(args.evidence_dir) if args.evidence_dir else Path(f"/tmp/kindus-verify-evidence/{run_id}")
    evidence_dir.mkdir(parents=True, exist_ok=True)

    state = {
        "run_id": run_id,
        "pid": None,
        "port": port,
        "base_url": f"http://127.0.0.1:{port}",
        "db_name": db_name,
        "db_url": disposable_db_url,
        "admin_db_url": admin_db_url,
        "seed_mode": args.seed,
        "run_dir": str(rdir),
        "work_dir": str(work_dir),
        "evidence_dir": str(evidence_dir),
        "uvicorn_log": str(rdir / "uvicorn.log"),
        "git_sha": _git_sha(),
        "launched_at": _now_iso(),
    }

    child_env = _build_child_env(disposable_db_url)
    proc: subprocess.Popen[Any] | None = None
    db_created = False

    try:
        _create_disposable_db(admin_db_url, db_name)
        db_created = True
        counts = _seed_disposable_db(args.seed, dev_db_url, disposable_db_url, child_env)

        log_fh = (rdir / "uvicorn.log").open("w", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ],
                cwd=work_dir,
                env=child_env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_fh.close()

        state["pid"] = proc.pid
        base_url = state["base_url"]
        deadline = time.monotonic() + 30.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Uvicorn exited early with code {proc.returncode}.")
            try:
                status, _, body = _http_request("GET", f"{base_url}/health", timeout=2.0)
                if status == 200 and json.loads(body.decode("utf-8")).get("status") == "ok":
                    ready = True
                    break
            except Exception:  # noqa: BLE001
                time.sleep(0.25)

        if not ready:
            raise RuntimeError(f"Timed out waiting for {base_url}/health to become ready.")

        post_counts = _query_db_counts(disposable_db_url)
        state["initial_counts"] = post_counts
        _state_path(run_id).write_text(json.dumps(state, indent=2), encoding="utf-8")
        CURRENT_RUN_FILE.write_text(run_id, encoding="utf-8")

        print(
            json.dumps(
                {
                    "ok": True,
                    "run_id": run_id,
                    "base_url": base_url,
                    "pid": proc.pid,
                    "db_name": db_name,
                    "seed_mode": args.seed,
                    "counts": post_counts,
                    "seeded_counts": counts,
                    "work_dir": str(work_dir),
                    "evidence_dir": str(evidence_dir),
                    "git_sha": state["git_sha"],
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        log_tail = ""
        log_path = rdir / "uvicorn.log"
        if log_path.exists():
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            log_tail = "\n".join(lines[-25:])
        if proc is not None and _is_pid_alive(proc.pid):
            try:
                _kill_process_group(proc.pid, port)
            except Exception:  # noqa: BLE001
                pass
        if db_created:
            try:
                _drop_disposable_db(admin_db_url, db_name)
            except Exception:  # noqa: BLE001
                pass
        shutil.rmtree(rdir, ignore_errors=True)
        print(f"Launch failed: {exc}", file=sys.stderr)
        if log_tail:
            print(f"--- uvicorn.log tail ---\n{log_tail}", file=sys.stderr)
        return 1


def _inspect_texmf_hardening() -> dict[str, Any]:
    candidates: list[Path] = []
    tinytex_cnf = Path.home() / ".TinyTeX" / "texmf.cnf"
    if tinytex_cnf.exists():
        candidates.append(tinytex_cnf)
    kpsewhich = shutil.which("kpsewhich")
    if kpsewhich:
        proc = subprocess.run(
            [kpsewhich, "-a", "texmf.cnf"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                p = Path(line.strip())
                if p.exists() and p not in candidates:
                    candidates.append(p)
    if not candidates:
        return {"path": None, "shell_escape": None, "openout_any": None, "hardened": False}
    target = candidates[0]
    shell_escape = None
    openout_any = None
    for raw_line in target.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.split("%", 1)[0].strip()
        if not line:
            continue
        match = re.match(r"^(shell_escape|openout_any)\s*=\s*(\S+)$", line)
        if match:
            if match.group(1) == "shell_escape":
                shell_escape = match.group(2)
            elif match.group(1) == "openout_any":
                openout_any = match.group(2)
    return {
        "path": str(target),
        "shell_escape": shell_escape,
        "openout_any": openout_any,
        "hardened": shell_escape == "f" and openout_any == "p",
    }


def cmd_doctor(args: argparse.Namespace) -> int:
    state = _load_state(args.run_id)
    pid = int(state["pid"])
    port = int(state["port"])
    base_url = state["base_url"]

    checks: dict[str, Any] = {}
    ok = True

    alive = _is_pid_alive(pid)
    cmdline = _read_proc_cmdline(pid) if alive else None
    owns_port = bool(
        alive and cmdline and "uvicorn" in cmdline and "main:app" in cmdline and str(port) in cmdline
    )
    checks["process"] = {"pid": pid, "alive": alive, "owns_port": owns_port, "cmdline": cmdline}
    if not owns_port:
        ok = False

    try:
        h_status, _, h_body = _http_request("GET", f"{base_url}/health", timeout=5.0)
        health_json = json.loads(h_body.decode("utf-8"))
        health_ok = h_status == 200 and health_json.get("status") == "ok"
        checks["health"] = {"status": h_status, "body": health_json, "ok": health_ok}
        if not health_ok:
            ok = False
    except Exception as exc:  # noqa: BLE001
        checks["health"] = {"ok": False, "error": str(exc)}
        ok = False

    try:
        o_status, _, o_body = _http_request("GET", f"{base_url}/openapi.json", timeout=5.0)
        spec = json.loads(o_body.decode("utf-8"))
        agent_expected_paths = {"/agent/lessons", "/agent/lessons/{run_id}"}
        expected_paths = {
            "/health",
            "/lessons",
            "/lessons/{job_id}",
            "/videos/{job_id}.mp4",
            *agent_expected_paths,
        }
        actual_paths = set(spec.get("paths", {}).keys())
        agent_routes_present = agent_expected_paths.issubset(actual_paths)
        openapi_ok = (
            o_status == 200
            and spec.get("info", {}).get("title") == "Kindus API"
            and expected_paths.issubset(actual_paths)
        )
        checks["openapi"] = {
            "status": o_status,
            "title": spec.get("info", {}).get("title"),
            "version": spec.get("info", {}).get("version"),
            "paths": sorted(actual_paths),
            "agent_routes_present": agent_routes_present,
            "ok": openapi_ok,
        }
        if not openapi_ok:
            ok = False
    except Exception as exc:  # noqa: BLE001
        checks["openapi"] = {"ok": False, "error": str(exc)}
        ok = False

    try:
        with psycopg.connect(state["db_url"]) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
                ext_row = cur.fetchone()
        counts = _query_db_counts(state["db_url"])
        db_ok = ext_row is not None
        checks["postgres"] = {
            "db_name": state["db_name"],
            "pgvector_version": ext_row[0] if ext_row else None,
            "counts": counts,
            "ok": db_ok,
        }
        if not db_ok:
            ok = False
    except Exception as exc:  # noqa: BLE001
        checks["postgres"] = {"db_name": state["db_name"], "ok": False, "error": str(exc)}
        ok = False

    current_sha = _git_sha()
    checks["git"] = {
        "launched_sha": state.get("git_sha"),
        "current_sha": current_sha,
        "matches": state.get("git_sha") == current_sha,
    }

    _apply_env(state["db_url"])
    import embeddings  # noqa: E402
    import tts  # noqa: E402

    manim_proc = subprocess.run(
        [sys.executable, "-m", "manim", "--version"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    emb_cfg = embeddings.resolve_embedding_config()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    latex_bin = shutil.which("latex")
    dvisvgm_bin = shutil.which("dvisvgm")
    checks["tooling"] = {
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "manim_version": manim_proc.stdout.strip() if manim_proc.returncode == 0 else None,
        "latex": latex_bin,
        "dvisvgm": dvisvgm_bin,
        "latex_available": bool(latex_bin and dvisvgm_bin),
        "texmf_cnf_hardening": _inspect_texmf_hardening(),
        "tts_available": tts.is_tts_available(),
        "embedding_provider": emb_cfg.provider,
        "embedding_model": emb_cfg.model,
        "gemini_api_key_present": bool(gemini_key and not gemini_key.startswith("your_")),
        "groq_api_key_present": bool(groq_key and not groq_key.startswith("your_")),
    }
    if not checks["tooling"]["ffmpeg"] or not checks["tooling"]["ffprobe"] or not checks["tooling"]["manim_version"]:
        ok = False

    output = {
        "ok": ok,
        "run_id": state["run_id"],
        "base_url": base_url,
        "evidence_dir": state["evidence_dir"],
        "checks": checks,
    }
    print(json.dumps(output, indent=2))
    return 0 if ok else 1


def cmd_api(args: argparse.Namespace) -> int:
    state = _load_state(args.run_id)
    path = args.path if args.path.startswith("/") else f"/{args.path}"
    url = f"{state['base_url']}{path}"
    status, headers, raw_body = _http_request(args.method, url, json_body=args.json, timeout=30.0)

    if args.out:
        out_file = Path(args.out)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(raw_body)

    content_type = headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            body_repr: Any = json.loads(raw_body.decode("utf-8"))
        except Exception:  # noqa: BLE001
            body_repr = raw_body.decode("utf-8", errors="replace")
    elif content_type.startswith("text/") or len(raw_body) <= 2048 and b"\x00" not in raw_body:
        body_repr = raw_body.decode("utf-8", errors="replace")
    else:
        body_repr = {"binary_bytes": len(raw_body), "content_type": content_type, "saved_to": args.out}

    result = {
        "action": {
            "method": args.method.upper(),
            "url": url,
            "request_json": json.loads(args.json) if args.json else None,
        },
        "status": status,
        "headers": headers,
        "body": body_repr,
    }
    if args.save_evidence:
        ev_path = _save_evidence(state, args.save_evidence, result)
        result["evidence_path"] = str(ev_path)

    print(json.dumps(result, indent=2, default=str))
    if args.expect_status is not None and status != args.expect_status:
        return 1
    return 0


def cmd_poll_lesson(args: argparse.Namespace) -> int:
    state = _load_state(args.run_id)
    url = f"{state['base_url']}/lessons/{args.job_id}"
    deadline = time.monotonic() + args.timeout
    transitions: list[dict[str, Any]] = []
    last_status: str | None = None
    last_payload: dict[str, Any] | None = None

    while True:
        status, _, raw_body = _http_request("GET", url, timeout=15.0)
        if status != 200:
            raise SystemExit(f"GET {url} returned HTTP {status}: {raw_body.decode('utf-8', 'replace')}")
        payload = json.loads(raw_body.decode("utf-8"))
        last_payload = payload
        job_status = payload.get("status")
        if job_status != last_status:
            transitions.append({"at": _now_iso(), "status": job_status})
            last_status = job_status
        if job_status in ("completed", "failed"):
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(args.interval)

    _apply_env(state["db_url"])
    import db  # noqa: E402

    db_job = db.get_job(args.job_id)
    result = {
        "job_id": args.job_id,
        "transitions": transitions,
        "final_api_response": last_payload,
        "db_row": db_job.model_dump() if db_job else None,
        "timed_out": last_status not in ("completed", "failed"),
    }
    if args.save_evidence:
        ev_path = _save_evidence(state, args.save_evidence, result)
        result["evidence_path"] = str(ev_path)

    print(json.dumps(result, indent=2, default=str))
    return 0 if last_status == "completed" else 1


_AGENT_TERMINAL_STATUSES = ("completed", "failed", "budget_exceeded")


def cmd_poll_agent(args: argparse.Namespace) -> int:
    state = _load_state(args.run_id)
    url = f"{state['base_url']}/agent/lessons/{args.agent_run_id}"
    deadline = time.monotonic() + args.timeout
    transitions: list[dict[str, Any]] = []
    last_status: str | None = None
    last_payload: dict[str, Any] | None = None

    while True:
        status, _, raw_body = _http_request("GET", url, timeout=15.0)
        if status != 200:
            raise SystemExit(f"GET {url} returned HTTP {status}: {raw_body.decode('utf-8', 'replace')}")
        payload = json.loads(raw_body.decode("utf-8"))
        last_payload = payload
        run_status = payload.get("status")
        if run_status != last_status:
            transitions.append({"at": _now_iso(), "status": run_status})
            last_status = run_status
        if run_status in _AGENT_TERMINAL_STATUSES:
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(args.interval)

    db_row, episodes_count = _query_agent_run_summary(state["db_url"], args.agent_run_id)
    result = {
        "agent_run_id": args.agent_run_id,
        "transitions": transitions,
        "final_api_response": last_payload,
        "db_row": db_row,
        "episodes_count": episodes_count,
        "timed_out": last_status not in _AGENT_TERMINAL_STATUSES,
    }
    if args.save_evidence:
        ev_path = _save_evidence(state, args.save_evidence, result)
        result["evidence_path"] = str(ev_path)

    print(json.dumps(result, indent=2, default=str))
    return 0 if last_status == "completed" else 1


def cmd_db_query(args: argparse.Namespace) -> int:
    state = _load_state(args.run_id)
    payload: dict[str, Any] = {"db_name": state["db_name"], "table": args.table}

    with psycopg.connect(state["db_url"]) as conn:
        with conn.cursor() as cur:
            if args.table == "summary":
                counts = _query_db_counts(state["db_url"])
                cur.execute(
                    "SELECT subject, grade, count(*) FROM curriculum_chunks "
                    "GROUP BY subject, grade ORDER BY subject, grade;"
                )
                breakdown = [
                    {"subject": r[0], "grade": r[1], "chunks": int(r[2])}
                    for r in cur.fetchall()
                ]
                payload["counts"] = counts
                payload["curriculum_breakdown"] = breakdown
            elif args.table == "jobs":
                if args.job_id:
                    _apply_env(state["db_url"])
                    import db  # noqa: E402

                    job = db.get_job(args.job_id)
                    payload["job"] = job.model_dump() if job else None
                else:
                    cur.execute(
                        "SELECT job_id, topic, subject, grade, provider, model, planner_model, status, "
                        "used_archetypes, rag_error, video_url, duration_seconds, scene_durations, error "
                        "FROM jobs ORDER BY created_at DESC LIMIT %s;",
                        (args.limit,),
                    )
                    payload["rows"] = [
                        {
                            "job_id": r[0],
                            "topic": r[1],
                            "subject": r[2],
                            "grade": r[3],
                            "provider": r[4],
                            "model": r[5],
                            "planner_model": r[6],
                            "status": r[7],
                            "used_archetypes": r[8],
                            "rag_error": r[9],
                            "video_url": r[10],
                            "duration_seconds": r[11],
                            "scene_durations": r[12],
                            "error": r[13],
                        }
                        for r in cur.fetchall()
                    ]
            elif args.table == "curriculum_chunks":
                cur.execute(
                    "SELECT id, source_title, section_heading, subject, grade "
                    "FROM curriculum_chunks ORDER BY id LIMIT %s;",
                    (args.limit,),
                )
                payload["rows"] = [
                    {
                        "id": r[0],
                        "source_title": r[1],
                        "section_heading": r[2],
                        "subject": r[3],
                        "grade": r[4],
                    }
                    for r in cur.fetchall()
                ]
            elif args.table == "agent_runs":
                cur.execute("SELECT to_regclass('public.agent_runs');")
                if cur.fetchone()[0] is None:
                    payload["rows"] = []
                else:
                    include_scenes = bool(args.agent_run_id)
                    if args.agent_run_id:
                        cur.execute(
                            f"SELECT {_AGENT_RUN_SUMMARY_COLS} FROM agent_runs "
                            "WHERE run_id = %s ORDER BY created_at DESC LIMIT %s;",
                            (args.agent_run_id, args.limit),
                        )
                    else:
                        cur.execute(
                            f"SELECT {_AGENT_RUN_SUMMARY_COLS} FROM agent_runs "
                            "ORDER BY created_at DESC LIMIT %s;",
                            (args.limit,),
                        )
                    payload["rows"] = [
                        _format_agent_run_row(r, include_scenes=include_scenes)
                        for r in cur.fetchall()
                    ]
            elif args.table == "agent_episodes":
                cur.execute("SELECT to_regclass('public.agent_episodes');")
                if cur.fetchone()[0] is None:
                    payload["rows"] = []
                else:
                    if args.agent_run_id:
                        scene_prefix = f"{_escape_like_prefix(args.agent_run_id)}_s%"
                        cur.execute(
                            f"SELECT {_AGENT_EPISODE_COLS} FROM agent_episodes "
                            "WHERE run_id = %s OR run_id LIKE %s ESCAPE '\\' "
                            "ORDER BY created_at DESC LIMIT %s;",
                            (args.agent_run_id, scene_prefix, args.limit),
                        )
                    else:
                        cur.execute(
                            f"SELECT {_AGENT_EPISODE_COLS} FROM agent_episodes "
                            "ORDER BY created_at DESC LIMIT %s;",
                            (args.limit,),
                        )
                    payload["rows"] = [
                        _format_agent_episode_row(r) for r in cur.fetchall()
                    ]

    if args.save_evidence:
        ev_path = _save_evidence(state, args.save_evidence, payload)
        payload["evidence_path"] = str(ev_path)

    print(json.dumps(payload, indent=2, default=str))
    return 0


def cmd_rag_search(args: argparse.Namespace) -> int:
    state = _load_state(args.run_id)
    _apply_env(state["db_url"])
    import db  # noqa: E402
    from embeddings import embed_text  # noqa: E402

    normalized_query = db.build_curriculum_query(args.query)
    vec = embed_text(normalized_query, mode="query")
    hits = db.search_curriculum(
        query=normalized_query,
        query_embedding=vec,
        subject=args.subject,
        grade=args.grade,
        top_k=args.top_k,
    )
    results = [
        {
            "id": h.id,
            "source_title": h.source_title,
            "section_heading": h.section_heading,
            "subject": h.subject,
            "grade": h.grade,
            "filter_tier": h.filter_tier,
            "score": round(h.score, 6),
            "cosine_sim": round(h.cosine_sim, 6),
            "preview": h.content[:180],
        }
        for h in hits
    ]

    payload = {
        "db_name": state["db_name"],
        "kind": "curriculum",
        "query": args.query,
        "normalized_query": normalized_query,
        "subject": args.subject,
        "normalized_subject": db.normalize_subject(args.subject),
        "grade": args.grade,
        "top_k": args.top_k,
        "matched_tier": hits[0].filter_tier if hits else "abstained",
        "count": len(results),
        "results": results,
    }
    if args.save_evidence:
        ev_path = _save_evidence(state, args.save_evidence, payload)
        payload["evidence_path"] = str(ev_path)

    print(json.dumps(payload, indent=2))
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    state = _load_state(args.run_id)
    child_env = _build_child_env(state)
    cmd = [sys.executable, str(REPO_ROOT / "ingest.py")]
    if args.curriculum_dir:
        cmd.extend(["--curriculum-dir", args.curriculum_dir])
    if args.force:
        cmd.append("--force")
    cmd.extend(["--batch-size", str(args.batch_size)])

    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    counts = _query_db_counts(state["db_url"])
    payload = {
        "command": cmd,
        "db_name": state["db_name"],
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "post_counts": counts,
    }
    if args.save_evidence:
        ev_path = _save_evidence(state, args.save_evidence, payload)
        payload["evidence_path"] = str(ev_path)

    print(json.dumps(payload, indent=2))
    return proc.returncode


def cmd_probe_media(args: argparse.Namespace) -> int:
    media_path = Path(args.file_path)
    if not media_path.exists():
        raise SystemExit(f"Media file does not exist: {media_path}")
    cmd = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(media_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"ffprobe failed (exit {proc.returncode}): {proc.stderr}")

    data = json.loads(proc.stdout or "{}")
    payload = {
        "file": str(media_path.resolve()),
        "size_bytes": media_path.stat().st_size,
        "format": data.get("format", {}),
        "streams": data.get("streams", []),
    }
    if args.run_id or os.getenv("KINDUS_VERIFY_RUN_ID") or CURRENT_RUN_FILE.exists():
        if args.save_evidence:
            state = _load_state(args.run_id)
            ev_path = _save_evidence(state, args.save_evidence, payload)
            payload["evidence_path"] = str(ev_path)

    print(json.dumps(payload, indent=2))
    return 0


def cmd_tts_stitch(args: argparse.Namespace) -> int:
    state = _load_state(args.run_id)
    _apply_env(state["db_url"])
    import tts  # noqa: E402
    from video_stitcher import mux_scene_audio, probe_media_streams, stitch_videos  # noqa: E402

    if not tts.is_tts_available():
        raise SystemExit("Kokoro TTS is unavailable (missing model files or kokoro_onnx package).")

    scratch = Path(state["work_dir"]) / "tts_stitch_tmp"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True, exist_ok=True)

    cleaned_speech = tts.clean_narration_for_speech(args.text)
    wav_path = scratch / "scene_01.wav"
    audio_dur = tts.synthesize_scene_audio(args.text, wav_path, voice=args.voice)

    clip1 = scratch / "clip1.mp4"
    clip2 = scratch / "clip2.mp4"
    for clip, color in ((clip1, "#0F172A"), (clip2, "#1E293B")):
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=854x480:r=15:d=1.5",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(clip),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            raise SystemExit(f"Synthetic clip ffmpeg failed: {proc.stderr}")

    muxed_clip1 = scratch / "clip1_av.mp4"
    mux_meta = mux_scene_audio(clip1, wav_path, muxed_clip1)

    wav2_path = scratch / "scene_02.wav"
    tts.synthesize_scene_audio("Next, observe the resulting vector motion.", wav2_path, voice=args.voice)
    muxed_clip2 = scratch / "clip2_av.mp4"
    mux_scene_audio(clip2, wav2_path, muxed_clip2)

    stitched = scratch / "stitched_av.mp4"
    stitch_info = stitch_videos([muxed_clip1, muxed_clip2], stitched, has_audio=True)
    stitched_streams = probe_media_streams(stitched)

    payload: dict[str, Any] = {
        "input_text": args.text,
        "cleaned_speech": cleaned_speech,
        "audio_duration_seconds": audio_dur,
        "muxed_clip1_streams": mux_meta,
        "stitch_info": stitch_info,
        "stitched_streams": stitched_streams,
        "stitched_path": str(stitched),
    }

    if args.save_evidence:
        ev_subdir = Path(state["evidence_dir"]) / args.save_evidence
        ev_subdir.mkdir(parents=True, exist_ok=True)
        copied_mp4 = ev_subdir / "stitched_av.mp4"
        shutil.copy2(stitched, copied_mp4)
        payload["evidence_mp4"] = str(copied_mp4)
        report_path = ev_subdir / "report.json"
        report_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        payload["evidence_path"] = str(report_path)

    print(json.dumps(payload, indent=2, default=str))
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    current = CURRENT_RUN_FILE.read_text(encoding="utf-8").strip() if CURRENT_RUN_FILE.exists() else None
    runs = []
    for spath in sorted(Path("/tmp").glob("kindus-verify-*/state.json")):
        try:
            st = json.loads(spath.read_text(encoding="utf-8"))
            pid = int(st["pid"])
            runs.append(
                {
                    "run_id": st["run_id"],
                    "current": st["run_id"] == current,
                    "pid": pid,
                    "alive": _is_pid_alive(pid),
                    "port": st["port"],
                    "base_url": st["base_url"],
                    "db_name": st["db_name"],
                    "evidence_dir": st["evidence_dir"],
                }
            )
        except Exception as exc:  # noqa: BLE001
            runs.append({"state_file": str(spath), "error": str(exc)})
    print(json.dumps({"current_run_id": current, "runs": runs}, indent=2))
    return 0


def cmd_cleanup(args: argparse.Namespace) -> int:
    state = _load_state(args.run_id)
    run_id = state["run_id"]
    pid = int(state["pid"])
    port = int(state["port"])
    db_name = state["db_name"]
    admin_db_url = state["admin_db_url"]
    rdir = Path(state["run_dir"])
    ev_dir = Path(state["evidence_dir"])

    proc_result = _kill_process_group(pid, port)
    _drop_disposable_db(admin_db_url, db_name)
    shutil.rmtree(rdir, ignore_errors=True)

    if CURRENT_RUN_FILE.exists() and CURRENT_RUN_FILE.read_text(encoding="utf-8").strip() == run_id:
        CURRENT_RUN_FILE.unlink(missing_ok=True)

    evidence_files = sorted(str(p) for p in ev_dir.rglob("*") if p.is_file()) if ev_dir.exists() else []
    print(
        json.dumps(
            {
                "ok": True,
                "run_id": run_id,
                "process": proc_result,
                "dropped_db": db_name,
                "removed_run_dir": str(rdir),
                "evidence_preserved": ev_dir.exists(),
                "evidence_dir": str(ev_dir),
                "evidence_file_count": len(evidence_files),
                "evidence_files": evidence_files,
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kindus isolated verification control CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_launch = sub.add_parser("launch", help="Create isolated DB, seed it, and launch uvicorn.")
    p_launch.add_argument("--run-id", default=None)
    p_launch.add_argument("--port", type=int, default=None)
    p_launch.add_argument("--seed", choices=["fixture", "clone", "empty"], default="fixture")
    p_launch.add_argument("--evidence-dir", default=None)
    p_launch.set_defaults(func=cmd_launch)

    p_doc = sub.add_parser("doctor", help="Read-only health, ownership, DB, and tooling check.")
    p_doc.add_argument("--run-id", default=None)
    p_doc.set_defaults(func=cmd_doctor)

    p_api = sub.add_parser("api", help="Call a Kindus FastAPI endpoint.")
    p_api.add_argument("method", help="HTTP method (GET, POST, etc.)")
    p_api.add_argument("path", help="Endpoint path (e.g. /health, /lessons)")
    p_api.add_argument("--json", default=None, help="JSON request body string")
    p_api.add_argument("--out", default=None, help="Write response bytes to file")
    p_api.add_argument("--expect-status", type=int, default=None)
    p_api.add_argument("--save-evidence", default=None)
    p_api.add_argument("--run-id", default=None)
    p_api.set_defaults(func=cmd_api)

    p_poll = sub.add_parser("poll-lesson", help="Poll GET /lessons/{job_id} until terminal state.")
    p_poll.add_argument("job_id")
    p_poll.add_argument("--timeout", type=int, default=900)
    p_poll.add_argument("--interval", type=float, default=3.0)
    p_poll.add_argument("--save-evidence", default=None)
    p_poll.add_argument("--run-id", default=None)
    p_poll.set_defaults(func=cmd_poll_lesson)

    p_poll_agent = sub.add_parser(
        "poll-agent",
        help="Poll GET /agent/lessons/{agent_run_id} until terminal state.",
    )
    p_poll_agent.add_argument("agent_run_id")
    p_poll_agent.add_argument("--timeout", type=int, default=900)
    p_poll_agent.add_argument("--interval", type=float, default=3.0)
    p_poll_agent.add_argument("--save-evidence", default=None)
    p_poll_agent.add_argument("--run-id", default=None)
    p_poll_agent.set_defaults(func=cmd_poll_agent)

    p_db = sub.add_parser("db-query", help="Read-only inspection of the isolated Postgres DB.")
    p_db.add_argument(
        "--table",
        choices=["summary", "jobs", "curriculum_chunks", "agent_runs", "agent_episodes"],
        default="summary",
    )
    p_db.add_argument("--job-id", default=None)
    p_db.add_argument("--agent-run-id", default=None)
    p_db.add_argument("--limit", type=int, default=20)
    p_db.add_argument("--save-evidence", default=None)
    p_db.add_argument("--run-id", default=None)
    p_db.set_defaults(func=cmd_db_query)

    p_rag = sub.add_parser("rag-search", help="Run real Hybrid RRF search on isolated DB.")
    p_rag.add_argument("--kind", choices=["curriculum"], default="curriculum")
    p_rag.add_argument("--query", required=True)
    p_rag.add_argument("--subject", default=None)
    p_rag.add_argument("--grade", default=None)
    p_rag.add_argument("--top-k", type=int, default=3)
    p_rag.add_argument("--save-evidence", default=None)
    p_rag.add_argument("--run-id", default=None)
    p_rag.set_defaults(func=cmd_rag_search)

    p_ing = sub.add_parser("ingest", help="Run ingest.py against the isolated DB.")
    p_ing.add_argument("--curriculum-dir", default=None)
    p_ing.add_argument("--force", action="store_true")
    p_ing.add_argument("--batch-size", type=int, default=128)
    p_ing.add_argument("--save-evidence", default=None)
    p_ing.add_argument("--run-id", default=None)
    p_ing.set_defaults(func=cmd_ingest)

    p_probe = sub.add_parser("probe-media", help="Inspect MP4/WAV streams via ffprobe.")
    p_probe.add_argument("file_path")
    p_probe.add_argument("--save-evidence", default=None)
    p_probe.add_argument("--run-id", default=None)
    p_probe.set_defaults(func=cmd_probe_media)

    p_tts = sub.add_parser("tts-stitch", help="Synthesize Kokoro TTS and stitch two synthetic clips.")
    p_tts.add_argument("--text", required=True)
    p_tts.add_argument("--voice", default=None)
    p_tts.add_argument("--save-evidence", default=None)
    p_tts.add_argument("--run-id", default=None)
    p_tts.set_defaults(func=cmd_tts_stitch)

    p_status = sub.add_parser("status", help="List active isolated verification runs.")
    p_status.set_defaults(func=cmd_status)

    p_cleanup = sub.add_parser("cleanup", help="Stop uvicorn, drop disposable DB, keep evidence.")
    p_cleanup.add_argument("--run-id", default=None)
    p_cleanup.set_defaults(func=cmd_cleanup)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
