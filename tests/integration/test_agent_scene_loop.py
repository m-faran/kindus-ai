"""Live integration tests driving AgentLoop end-to-end on real STEM scenes."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

import pytest
from dotenv import load_dotenv

import agent as legacy_agent
import db
import video_stitcher
from kindus_agent.llm_client import AgentLLMClient
from kindus_agent.loop import AgentLoop, AgentLoopResult
from kindus_agent.memory.episodic import EpisodicMemory
from kindus_agent.memory.semantic import SemanticMemory
from kindus_agent.tools import RunSandbox, build_default_tool_registry
from kindus_agent.types import AgentBudget, AgentGoal, SharedContinuity, StyleGuide

pytestmark = [pytest.mark.db, pytest.mark.manim, pytest.mark.ffmpeg]


def _assert_not_dev_kindus_db() -> str:
    with db.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database();")
            row = cur.fetchone()
    db_name = str(row[0]) if row else ""
    assert db_name != "kindus", "Refusing to run live integration tests against dev 'kindus' DB!"
    return db_name


def _record_evidence(
    scene_key: str,
    result: AgentLoopResult,
    sandbox: RunSandbox,
    mp4_path: Path,
) -> None:
    evidence_dir_raw = os.getenv("KINDUS_PR04_EVIDENCE_DIR", "").strip()
    if not evidence_dir_raw:
        return
    evidence_dir = Path(evidence_dir_raw)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    copied_mp4 = evidence_dir / f"{scene_key}.mp4"
    shutil.copy2(mp4_path, copied_mp4)

    copied_trace = evidence_dir / f"{scene_key}_trace.json"
    copied_trace.write_text(
        json.dumps(result.trace, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    summary_path = evidence_dir / "pr04_live_summary.json"
    existing: dict[str, Any] = {}
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}

    existing[scene_key] = {
        "run_id": result.state.run_id,
        "archetype": result.scene_summary.visual_archetype,
        "phase": result.state.phase,
        "steps_used": result.scene_summary.steps_used,
        "compactions_used": result.scene_summary.compactions_used,
        "rag_queries_count": result.state.rag_queries_count,
        "rag_filter_tiers": list(result.state.rag_filter_tiers),
        "episode_recalls": result.state.episode_recalls,
        "tool_calls_total": result.state.tool_calls_total,
        "kv_cache_hit_ratio": result.trace["kv_cache_hit_ratio"],
        "slot0_sha256_drift_count": result.trace["slot0_sha256_drift_count"],
        "prism_counts": result.scene_summary.prism_counts,
        "reflexions_count": len(result.state.active_reflexions),
        "wall_seconds": result.trace["wall_seconds"],
        "episode_id": result.trace["episode_id"],
        "mp4_path": str(copied_mp4),
        "trace_path": str(copied_trace),
        "sandbox_root": str(sandbox.root),
    }
    summary_path.write_text(
        json.dumps(existing, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


@pytest.fixture(scope="module")
def live_agent_env() -> Iterator[tuple[AgentLLMClient, SemanticMemory, EpisodicMemory]]:
    load_dotenv()

    raw_url = os.getenv("DATABASE_URL", "").strip()
    if not raw_url:
        pytest.skip("DATABASE_URL is unset; skipping live AgentLoop scene integration tests.")
    parsed_db = urlparse(raw_url).path.lstrip("/")
    if not parsed_db or parsed_db == "kindus":
        pytest.skip(
            "DATABASE_URL points to dev 'kindus' DB; skipping live AgentLoop scene integration tests."
        )

    has_key = bool(
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GROQ_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )
    if not has_key:
        pytest.skip("Neither GEMINI_API_KEY nor GROQ_API_KEY is configured.")

    _assert_not_dev_kindus_db()

    episodic = EpisodicMemory()
    episodic.init_schema()
    semantic = SemanticMemory()
    llm_config = legacy_agent.resolve_llm_config()
    llm_client = AgentLLMClient(llm_config)
    yield llm_client, semantic, episodic
    episodic.close()


def _assert_live_scene_result(
    result: AgentLoopResult,
    sandbox: RunSandbox,
    scene_key: str,
) -> None:
    assert result.state.phase == "COMPLETED", (
        f"{scene_key} did not complete: phase={result.state.phase}, error={result.state.error}"
    )
    assert result.state.rag_queries_count >= 1
    assert result.scene_summary.prism_counts.get("total", -1) == 0
    assert result.state.compaction_count <= 1
    assert result.trace["slot0_sha256_drift_count"] == 0
    assert result.scene_summary.video_artifact is not None

    mp4_path = sandbox.resolve_path(result.scene_summary.video_artifact.path)
    assert mp4_path.exists() and mp4_path.stat().st_size > 10_000

    streams = video_stitcher.probe_media_streams(mp4_path)
    assert streams["video"] is not None
    assert streams["video"]["codec_name"] == "h264"
    assert streams["video"]["pix_fmt"] == "yuv420p"
    assert int(streams["video"]["width"]) == 854
    assert int(streams["video"]["height"]) == 480

    episode_id = result.trace.get("episode_id")
    assert isinstance(episode_id, str) and episode_id
    _assert_not_dev_kindus_db()
    with db.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT episode_id, outcome, archetype FROM agent_episodes WHERE episode_id = %s;",
                (episode_id,),
            )
            row = cur.fetchone()
    assert row is not None, f"Episode row {episode_id!r} not found in agent_episodes."
    assert str(row[0]) == episode_id
    assert str(row[1]) == "completed"

    assert not (Path("output") / "agent_runs" / result.state.run_id).exists()
    _record_evidence(scene_key, result, sandbox, mp4_path)


def test_live_agent_scene_loop_axes_plot_quadratic_vertex(
    tmp_path: Path,
    live_agent_env: tuple[AgentLLMClient, SemanticMemory, EpisodicMemory],
) -> None:
    llm_client, semantic, episodic = live_agent_env
    run_id = f"pr04_live_quad_{uuid.uuid4().hex[:8]}"
    sandbox = RunSandbox(run_id, base_dir=tmp_path)
    registry = build_default_tool_registry(sandbox)
    loop = AgentLoop(
        llm_client=llm_client,
        registry=registry,
        semantic_memory=semantic,
        episodic_memory=episodic,
        enable_tts=False,
        enable_vqa=False,
    )

    goal = AgentGoal(
        run_id=run_id,
        topic="Quadratic vertex form y = (x - 2)^2 - 1",
        subject="math",
        grade="10",
        scene_number=1,
        scene_title="Quadratic Vertex y = (x - 2)^2 - 1",
        visual_archetype="axes_plot",
        visual_instructions=(
            "Plot the parabola y = (x - 2)**2 - 1 on x_range [-1, 5, 1] and "
            "y_range [-2, 8, 2]. Mark the minimum vertex point on the curve at "
            "x = 2.0 labeled 'Vertex (2, -1)', show the equation box 'y = (x - 2)^2 - 1', "
            "and add one concise caption explaining the vertex minimum."
        ),
        caption_summary="The vertex (2, -1) is the minimum of y = (x - 2)^2 - 1.",
        style_guide=StyleGuide(
            primary_color="BLUE",
            secondary_color="YELLOW",
            accent_color="ORANGE",
        ),
        shared_continuity=SharedContinuity(
            canonical_equations=["y = (x - 2)^2 - 1"],
            key_values={"vertex": "(2, -1)", "axis_of_symmetry": "x = 2"},
            axes_range="x in [-1, 5], y in [-2, 8]",
        ),
    )

    result = loop.run(
        goal,
        budget=AgentBudget(max_steps=12, max_wall_seconds=240.0),
    )
    _assert_live_scene_result(result, sandbox, "axes_plot_quadratic_vertex")


def test_live_agent_scene_loop_non_axes_hookes_law(
    tmp_path: Path,
    live_agent_env: tuple[AgentLLMClient, SemanticMemory, EpisodicMemory],
) -> None:
    llm_client, semantic, episodic = live_agent_env
    run_id = f"pr04_live_hooke_{uuid.uuid4().hex[:8]}"
    sandbox = RunSandbox(run_id, base_dir=tmp_path)
    registry = build_default_tool_registry(sandbox)
    loop = AgentLoop(
        llm_client=llm_client,
        registry=registry,
        semantic_memory=semantic,
        episodic_memory=episodic,
        enable_tts=False,
        enable_vqa=False,
    )

    goal = AgentGoal(
        run_id=run_id,
        topic="Hooke's Law spring-mass restoring force F = -kx",
        subject="physics",
        grade="12",
        scene_number=1,
        scene_title="Hooke's Law: Spring-Mass Restoring Force",
        visual_archetype="geometric_diagram",
        visual_instructions=(
            "Draw a clean horizontal spring-mass diagram in the center zone: a vertical "
            "fixed wall on the left, a zig-zag spring connecting to a blue mass block "
            "displaced to the right of equilibrium x = 0, a yellow arrow showing displacement x "
            "to the right, an orange arrow showing restoring force F = -kx to the left, and "
            "a compact make_equation_box(r'F = -kx') positioned cleanly with no overlaps."
        ),
        caption_summary="Restoring force F = -kx always opposes spring displacement x.",
        style_guide=StyleGuide(
            primary_color="BLUE",
            secondary_color="YELLOW",
            accent_color="ORANGE",
        ),
        shared_continuity=SharedContinuity(
            canonical_equations=["F = -kx"],
            key_values={"equilibrium": "x = 0", "force_direction": "opposite displacement"},
            entity_roles={"mass": "BLUE", "displacement": "YELLOW", "restoring_force": "ORANGE"},
        ),
    )

    result = loop.run(
        goal,
        budget=AgentBudget(max_steps=14, max_wall_seconds=240.0),
    )
    _assert_live_scene_result(result, sandbox, "non_axes_hookes_law")
