"""Unit tests for benchmark metrics, vision judges, markdown reports, and ablation parity."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import MagicMock, patch

import pytest

import db
from benchmark import (
    PAIRED_EVAL_TOPICS,
    _evaluate_ablation_arm,
    _render_agent_lesson_video,
    _render_lesson_video,
    _resolve_benchmark_agents,
    _retrieve_curriculum_safe,
    build_parser,
    fetch_teb_theorems,
    main as benchmark_main,
    run_paired_eval,
    run_rag_ablation,
    run_rag_retrieval_benchmark,
    run_teb,
    write_benchmark_markdown,
)
from kindus_agent.orchestrator import OrchestratorResult
from kindus_agent.types import AgentRunResponse, ReflexionNote, SceneArtifactSummary
from judge import (
    compute_manibench_coverage,
    detect_version_conflicts,
    evaluate_curriculum_alignment,
    evaluate_manibench_alignment,
    evaluate_teb_video,
    resolve_judge_config,
)
from renderer import RenderResult
from schemas import LessonPlan, SceneSpec

pytestmark = pytest.mark.unit


def test_detect_version_conflicts_and_coverage() -> None:
    bad_code = (
        "from manimlib import *\n"
        "class GeneratedScene(GraphScene):\n"
        "    CONFIG = {'x_min': 0}\n"
        "    def construct(self):\n"
        "        self.play(ShowCreation(TextMobject('Hi')))\n"
    )
    assert len(detect_version_conflicts(bad_code)) >= 4

    good_code = "from manim import *\naxes = Axes()\nlbl = Text('x', color=YELLOW)\narr = Arrow(LEFT, RIGHT)\nVGroup(lbl, arr).arrange(DOWN)\nself.wait(1.0)\n"
    assert detect_version_conflicts(good_code) == []
    assert compute_manibench_coverage(good_code)["coverage_score"] == 1.0
    assert compute_manibench_coverage("c = Circle()")["coverage_score"] == 0.0


def test_vision_judges_and_retry_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    mp4 = tmp_path / "dummy.mp4"
    mp4.write_bytes(b"fake-mp4")

    def _fake_sheet(_mp4: Path, out_png: Path) -> Path:
        out_png.write_bytes(b"\x89PNG\r\n\x1a\n")
        return out_png

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"alignment_score": 4.5, "matched_events": ["sine"], "missing_events": [], "rationale": "ok"}'))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"accuracy": 5, "depth": 4, "logical_flow": 5, "visual_relevance": 4, "element_layout": 5, "eduvis_clarity": 5, "eduvis_scaffolding": 4, "strengths": ["Clear"], "weaknesses": ["Fast"]}'))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"curriculum_alignment": 5, "grade_appropriateness": 4, "visual_pedagogy": 5, "grounded_concepts": ["Vertex"], "gaps": []}'))]),
    ]
    with patch("judge.extract_contact_sheet", side_effect=_fake_sheet):
        mani = evaluate_manibench_alignment(mp4, title="Sine", full_prompt="Sine wave", client=mock_client)
        teb = evaluate_teb_video(mp4, theorem="Pythagorean", subject="math", description="a^2+b^2=c^2", client=mock_client)
        curr = evaluate_curriculum_alignment(
            mp4,
            topic="Parabola",
            grade="9",
            subject="math",
            expected_concepts=["Vertex"],
            reference_excerpt="Vertex x=-b/(2a)",
            client=mock_client,
        )

    assert mani.alignment_score == 4.5
    assert teb.teb_overall == 4.6
    assert curr.overall == 4.67


def test_write_benchmark_markdown_includes_all_five_prism_keys(tmp_path: Path) -> None:
    out_md = tmp_path / "REPORT.md"
    mani = {
        "count": 1,
        "provider": "gemini",
        "coder_model": "coder-m",
        "pass_at_1_rate": 1.0,
        "exec_success_rate": 1.0,
        "version_conflict_rate": 0.0,
        "avg_coverage_score": 1.0,
        "avg_alignment_score": 4.5,
        "prism_totals": {"overlap": 1, "out_of_bounds": 2, "leakage": 3, "occlusion": 4, "shape_overlap": 5},
        "results": [
            {
                "id": "p1",
                "title": "Demo",
                "difficulty": "basic",
                "pass_at_1": True,
                "success": True,
                "attempts": 1,
                "version_conflicts": [],
                "coverage": {"coverage_score": 1.0},
                "alignment": {"alignment_score": 4.5},
                "prism_counts": {"overlap": 1, "out_of_bounds": 2, "leakage": 3, "occlusion": 4, "shape_overlap": 5},
                "layout_issues_remaining": 0,
            }
        ],
    }
    teb = {
        "count": 2,
        "judged_count": 1,
        "render_errors": 0,
        "judge_errors": 1,
        "provider": "gemini",
        "planner_model": "planner-m",
        "coder_model": "coder-m",
        "judge_model": "gemini-2.5-pro",
        "cross_family_judge": False,
        "lesson_success_rate": 1.0,
        "avg_teb_overall": 4.2,
        "avg_eduvis_overall": 4.3,
        "avg_axes": {"accuracy": 4.0, "depth": 4.0, "logical_flow": 4.0, "visual_relevance": 4.5, "element_layout": 4.5, "eduvis_clarity": 4.5, "eduvis_scaffolding": 4.0},
        "prism_totals": {"overlap": 0, "out_of_bounds": 0, "leakage": 0, "occlusion": 1, "shape_overlap": 2},
        "results": [],
    }
    text = write_benchmark_markdown(mani, teb, report_path=out_md).read_text(encoding="utf-8")
    assert "Occlusion=`4`" in text
    assert "Shape-Overlap=`5`" in text
    assert "1/2/3/4/5" in text
    assert "Judged: 1/2" in text


def test_normalize_subject_and_resolve_judge_config() -> None:
    assert db.normalize_subject("algebra") == "math"
    assert db.normalize_subject("mechanics") == "physics"
    assert db.normalize_subject("chem") == "chemistry"
    assert db.normalize_subject("  ") is None

    jcfg = resolve_judge_config()
    assert jcfg["model"] == "gemini-2.5-pro"
    assert jcfg["cross_family"] is False
    assert resolve_judge_config(model="gpt-4o")["cross_family"] is True


def test_resolve_benchmark_agents_preserves_distinct_coder_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    planner_cfg, coder_cfg, _, _ = _resolve_benchmark_agents(
        provider="gemini",
        planner_model="planner-strong",
        coder_model="coder-fast",
    )
    assert planner_cfg.planner_model == "planner-strong"
    assert planner_cfg.model == "coder-fast"
    assert coder_cfg.model == "coder-fast"


def test_partial_scene_not_success_and_ablation_rag_off_isolation(tmp_path: Path) -> None:
    plan = LessonPlan(
        topic="Gamma Decay",
        target_grade="10",
        scenes=[
            SceneSpec(
                scene_number=i,
                scene_title=f"Scene {i}",
                visual_archetype="energy_stack",
                visual_instructions="Draw energy levels and emission arrow cleanly.",
                caption_summary=f"Step {i} summary",
            )
            for i in range(1, 4)
        ],
    )

    class _FakePlanner:
        def plan_lesson(self, **kwargs):
            return plan

    class _FakeCoder:
        pass

    mp4 = tmp_path / "ok.mp4"
    mp4.write_bytes(b"mp4")
    side_effects = [
        RenderResult(success=True, topic="s1", provider="gemini", model="m", mp4_path=str(mp4), attempts=1, duration_seconds=1.0),
        RenderResult(success=False, topic="s2", provider="gemini", model="m", mp4_path=None, attempts=3, duration_seconds=2.0),
        RenderResult(success=True, topic="s3", provider="gemini", model="m", mp4_path=str(mp4), attempts=1, duration_seconds=1.0),
    ]
    with (
        patch("lesson_runner.render_with_self_healing", side_effect=side_effects),
        patch("db.search_curriculum") as mock_search,
    ):
        arm = _evaluate_ablation_arm(
            uid="ablation_test",
            topic_cfg={"topic": "Gamma Decay", "subject": "physics", "grade": "10", "description": "Photon emission", "expected_concepts": ["Photon"]},
            use_rag=False,
            reference_excerpt="Gamma photons.",
            planner=_FakePlanner(),
            coder=_FakeCoder(),
            out_dir=tmp_path,
            max_attempts=1,
            enable_tts=False,
        )
    assert mock_search.call_count == 0
    assert arm["success"] is False
    assert arm["partial_success"] is True
    assert arm["scenes_passed"] == 2


def test_fetch_teb_theorems_uses_comp_sci_subject(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {"uid": "m1", "subject": "math", "theorem": "Pythagorean"},
        {"uid": "p1", "subject": "physics", "theorem": "Snell's Law"},
        {"uid": "c1", "subject": "chemistry", "theorem": "Ideal Gas"},
        {"uid": "cs1", "subject": "comp_sci", "theorem": "Master Theorem"},
        {"uid": "m2", "subject": "math", "theorem": "Extra Math"},
    ]
    monkeypatch.setattr("benchmark.CACHE_DIR", tmp_path)
    (tmp_path / "teb_sample.json").write_text(json.dumps(rows), encoding="utf-8")

    selected = fetch_teb_theorems(limit=4)
    assert [r["subject"] for r in selected] == ["math", "physics", "chemistry", "comp_sci"]


def test_run_rag_ablation_aggregates_and_prints_eduvis_and_all_teb_axes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("benchmark.OUTPUT_DIR", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def _arm(use_rag: bool) -> dict:
        if use_rag:
            curr = {"curriculum_alignment": 4.5, "grade_appropriateness": 4.0, "visual_pedagogy": 3.5, "overall": 4.0}
            teb = {
                "accuracy": 4.5,
                "depth": 4.0,
                "logical_flow": 4.2,
                "visual_relevance": 3.8,
                "element_layout": 3.0,
                "eduvis_clarity": 4.0,
                "eduvis_scaffolding": 3.6,
                "teb_overall": 3.9,
                "eduvis_overall": 3.8,
            }
        else:
            curr = {"curriculum_alignment": 4.0, "grade_appropriateness": 4.0, "visual_pedagogy": 3.5, "overall": 3.83}
            teb = {
                "accuracy": 4.0,
                "depth": 3.5,
                "logical_flow": 4.0,
                "visual_relevance": 4.0,
                "element_layout": 3.5,
                "eduvis_clarity": 3.5,
                "eduvis_scaffolding": 3.2,
                "teb_overall": 3.8,
                "eduvis_overall": 3.35,
            }
        return {
            "use_rag": use_rag,
            "retrieved_chunks": [{"id": 10}] if use_rag else [],
            "success": True,
            "curr_judge_failed": False,
            "teb_judge_failed": False,
            "curriculum_scores": curr,
            "teb_scores": teb,
        }

    topics = [
        {"uid": "t1", "topic": "Area Between Curves", "subject": "calculus", "grade": "12", "description": "desc", "expected_concepts": ["integral"]},
    ]
    with patch("benchmark._evaluate_ablation_arm", side_effect=[_arm(True), _arm(False)]):
        summary = run_rag_ablation(
            topics=topics,
            provider="gemini",
            planner_model="gemini-4-hydrogen",
            coder_model="gemini-3.5-flash-lite",
            limit=1,
            enable_tts=False,
        )

    assert summary["planner_model"] == "gemini-4-hydrogen"
    assert summary["coder_model"] == "gemini-3.5-flash-lite"
    for key in (
        "eduvis_overall",
        "eduvis_clarity",
        "eduvis_scaffolding",
        "accuracy",
        "depth",
        "logical_flow",
        "visual_relevance",
        "element_layout",
    ):
        assert key in summary["rag_on_avg"]
        assert key in summary["rag_off_avg"]
        assert key in summary["avg_delta"]
        assert key in summary["results"][0]["delta"]

    assert summary["avg_delta"]["eduvis_overall"] == 0.45
    assert summary["avg_delta"]["eduvis_clarity"] == 0.5
    assert summary["avg_delta"]["eduvis_scaffolding"] == 0.4
    assert summary["avg_delta"]["element_layout"] == -0.5

    out_md = tmp_path / "ABLATION.md"
    md = write_benchmark_markdown(None, None, report_path=out_md, rag_ablation_summary=summary).read_text(encoding="utf-8")
    assert "EduVis Overall (1-5):" in md
    assert "EduVis Clarity / Scaffolding:" in md
    assert "TEB Axes (RAG-ON vs. RAG-OFF, Δ):" in md
    for label in ("Accuracy", "Depth", "Logical Flow", "Visual Relevance", "Element Layout", "Δ EduVis", "Δ Layout"):
        assert label in md


def test_retrieve_curriculum_safe_normalizes_query_propagates_tier_and_logs_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    chunk = db.CurriculumChunk(
        id=7,
        source_title="OpenStax High School Physics",
        section_heading="Ohm's Law",
        content="Key equation: V = I * R",
        subject="physics",
        grade="10",
        score=0.032,
        cosine_sim=0.88,
        filter_tier="subject_only",
    )
    with (
        patch("benchmark.embed_text", return_value=[0.1] * 8) as mock_embed,
        patch("db.search_curriculum", return_value=[chunk]) as mock_search,
    ):
        ctx, meta = _retrieve_curriculum_safe("  Ohm's\n\tLaw  ", subject="physics", grade="10", use_rag=True)

    mock_embed.assert_called_once_with("Ohm's Law", mode="query")
    mock_search.assert_called_once_with("Ohm's Law", [0.1] * 8, subject="physics", grade="10", top_k=3)
    assert ctx is not None and "<curriculum_facts>" in ctx
    assert meta[0]["filter_tier"] == "subject_only"

    caplog.set_level(logging.WARNING, logger="benchmark")
    with (
        patch("benchmark.embed_text", side_effect=RuntimeError("embed failed")),
    ):
        err_ctx, err_meta = _retrieve_curriculum_safe("Ohm's Law", subject="physics", use_rag=True)
    assert err_ctx is None
    assert err_meta == []
    assert any("embed failed" in rec.message for rec in caplog.records)


def test_benchmark_query_parity_passes_topic_and_theorem_without_description(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("benchmark.OUTPUT_DIR", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    render_stub = {
        "success": False,
        "partial_success": False,
        "mp4_path": None,
        "video_duration_seconds": 0.0,
        "scene_durations": [],
        "scenes_total": 0,
        "scenes_passed": 0,
        "used_fallback_scenes": 0,
        "duration_seconds": 0.1,
        "prism_counts": {"overlap": 0, "out_of_bounds": 0, "leakage": 0, "occlusion": 0, "shape_overlap": 0},
        "error": "stub",
    }

    with (
        patch("benchmark.embed_text", return_value=[0.1] * 8) as mock_embed,
        patch("db.search_curriculum", return_value=[]) as mock_search,
        patch("benchmark._render_lesson_video", return_value=render_stub) as mock_render,
    ):
        _evaluate_ablation_arm(
            uid="ablation_parity",
            topic_cfg={
                "topic": "  Parabola   Vertex  ",
                "subject": "algebra",
                "grade": "9",
                "description": "Long description text that must not enter retrieval query.",
                "expected_concepts": ["Vertex"],
            },
            use_rag=True,
            reference_excerpt="Ref",
            planner=MagicMock(),
            coder=MagicMock(),
            out_dir=tmp_path,
            max_attempts=1,
            enable_tts=False,
        )

    mock_embed.assert_called_once_with("Parabola Vertex", mode="query")
    mock_search.assert_called_once_with("Parabola Vertex", [0.1] * 8, subject="algebra", grade="9", top_k=3)
    assert "Long description text" in mock_render.call_args.kwargs["topic_prompt"]

    with (
        patch("benchmark.embed_text", return_value=[0.1] * 8) as mock_teb_embed,
        patch("db.search_curriculum", return_value=[]) as mock_teb_search,
        patch("benchmark._render_lesson_video", return_value=render_stub) as mock_teb_render,
    ):
        run_teb(
            theorems=[
                {
                    "uid": "t1",
                    "subject": "physics",
                    "theorem": "  Faraday's\nLaw  ",
                    "description": "Verbose theorem description excluded from retrieval.",
                }
            ],
            provider="gemini",
            use_rag=True,
            max_attempts=1,
            enable_tts=False,
        )

    mock_teb_embed.assert_called_once_with("Faraday's Law", mode="query")
    mock_teb_search.assert_called_once_with("Faraday's Law", [0.1] * 8, subject="physics", grade=None, top_k=3)
    assert "Verbose theorem description" in mock_teb_render.call_args.kwargs["topic_prompt"]


def test_run_rag_retrieval_benchmark_records_filter_tier_and_matched_tier() -> None:
    hit_chunk = db.CurriculumChunk(
        id=42,
        source_title="OpenStax Calculus Vol 1",
        section_heading="The Fundamental Theorem of Calculus",
        content="F'(x) = f(x)",
        subject="math",
        grade="12",
        score=0.033,
        cosine_sim=0.91,
        filter_tier="subject_grade",
    )
    queries = [
        {
            "query": "  Fundamental   Theorem of Calculus  ",
            "subject": "calculus",
            "grade": "12",
            "expected_section": "The Fundamental Theorem of Calculus",
        },
        {
            "query": "Sourdough bread fermentation",
            "subject": "chemistry",
            "grade": "10",
            "expected_section": "",
            "expect_abstain": True,
        },
    ]
    with (
        patch("benchmark.embed_text", return_value=[0.2] * 8),
        patch("db.search_curriculum", side_effect=[[hit_chunk], []]),
    ):
        report = run_rag_retrieval_benchmark(queries=queries, top_k=3)

    assert report["results"][0]["matched_tier"] == "subject_grade"
    assert report["results"][0]["retrieved_chunks"][0]["filter_tier"] == "subject_grade"
    assert report["abstention_results"][0]["matched_tier"] == "abstained"
    assert report["abstention_results"][0]["abstained"] is True


def _make_fake_orchestrator_result(
    mp4_path: Path,
    *,
    run_id: str = "bench_02_quadratic_vertex",
    topic: str = "Quadratic Vertex",
    subject: str = "math",
    grade: str = "10",
    status: str = "completed",
    kv_ratio: float = 0.625,
    orch_compactions: int = 1,
    scene_compactions: tuple[int, ...] = (1, 0),
    rag_queries: int = 2,
    rag_tiers: list[str] | None = None,
    episode_recalls: int = 1,
    orch_tool_calls: int = 5,
    worker_tool_calls: tuple[int, ...] = (4, 3),
    tpad_freezes: tuple[float, ...] = (0.15, 0.28),
) -> OrchestratorResult:
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    mp4_path.write_bytes(b"fake-agent-mp4")
    tiers = rag_tiers if rag_tiers is not None else ["subject_grade", "subject_only"]

    scenes = [
        SceneArtifactSummary(
            scene_number=1,
            scene_title="Scene 1",
            visual_archetype="axes_plot",
            status="completed",
            duration_seconds=12.5,
            prism_counts={
                "overlap": 1,
                "out_of_bounds": 0,
                "leakage": 0,
                "occlusion": 0,
                "shape_overlap": 2,
            },
            reflexions=[
                ReflexionNote(
                    failure_kind="prism_layout",
                    root_cause="Label overlapped axis",
                    do_not_repeat="Do not place label on axis",
                    next_action="Shift label right",
                    step_index=2,
                )
            ],
            steps_used=3,
            compactions_used=scene_compactions[0],
            beat_sync_metrics={"tpad_freeze_s": tpad_freezes[0]},
        ),
        SceneArtifactSummary(
            scene_number=2,
            scene_title="Scene 2",
            visual_archetype="geometric_diagram",
            status="completed",
            duration_seconds=14.0,
            prism_counts={
                "overlap": 0,
                "out_of_bounds": 1,
                "leakage": 1,
                "occlusion": 2,
                "shape_overlap": 0,
            },
            reflexions=[],
            steps_used=2,
            compactions_used=scene_compactions[1],
            beat_sync_metrics={"tpad_freeze_s": tpad_freezes[1]},
        ),
    ]

    response = AgentRunResponse(
        run_id=run_id,
        topic=topic,
        subject=subject,
        grade=grade,
        status=status,
        provider="gemini",
        model="gemini-helium",
        created_at="2026-12-26T00:00:00+00:00",
        updated_at="2026-12-26T00:01:00+00:00",
        video_url=f"/agent/videos/{run_id}.mp4",
        scenes=scenes,
        telemetry={
            "kv_cache_hit_ratio": kv_ratio,
            "orchestrator_compactions": orch_compactions,
            "rag_queries_count": rag_queries,
            "rag_filter_tiers": tiers,
            "episode_recalls": episode_recalls,
            "tool_calls_total": orch_tool_calls,
            "models_used": ["gemini-helium"],
            "prism_total": 7,
        },
    )
    trace = {
        "run_id": run_id,
        "kv_cache_hit_ratio": kv_ratio,
        "orchestrator_compactions": orch_compactions,
        "rag_queries_count": rag_queries,
        "rag_filter_tiers": tiers,
        "episode_recalls": episode_recalls,
        "tool_calls_total": orch_tool_calls,
        "models_used": ["gemini-helium"],
        "worker_traces": [
            {
                "scene_number": 1,
                "tool_calls_total": worker_tool_calls[0],
                "models_used": ["gemini-3.5-flash-lite", "gemini-4-hydrogen"],
            },
            {
                "scene_number": 2,
                "tool_calls_total": worker_tool_calls[1],
                "models_used": ["gemini-3.5-flash-lite"],
            },
        ],
    }
    return OrchestratorResult(response=response, video_path=str(mp4_path), trace=trace)


def test_cli_parser_defaults_preserve_workflow_engine_and_paired_eval_options() -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.engine == "workflow"
    assert defaults.suite == "all"
    assert defaults.topics is None
    assert defaults.output_dir is None
    assert defaults.write_markdown is None

    paired = parser.parse_args(
        [
            "--suite",
            "paired_eval",
            "--engine",
            "agent",
            "--topics",
            "02_quadratic_vertex,07_boyles_law",
            "--output-dir",
            "/tmp/paired_out",
            "--write-markdown",
        ]
    )
    assert paired.suite == "paired_eval"
    assert paired.engine == "agent"
    assert paired.topics == "02_quadratic_vertex,07_boyles_law"
    assert paired.output_dir == "/tmp/paired_out"
    assert paired.write_markdown is True
    assert [t["slug"] for t in PAIRED_EVAL_TOPICS] == [
        "02_quadratic_vertex",
        "06_hookes_law",
        "07_boyles_law",
        "10_enzyme_activation",
    ]


def test_run_teb_agent_engine_serializes_required_telemetry_and_prism_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("benchmark.OUTPUT_DIR", tmp_path)

    class _FakeOrchestrator:
        def __init__(self, videos_dir: Path) -> None:
            self.videos_dir = videos_dir
            self.calls: list[dict[str, object]] = []

        def run(self, topic: str, *, subject: str, grade: str | None = None, run_id: str | None = None) -> OrchestratorResult:
            self.calls.append({"topic": topic, "subject": subject, "grade": grade, "run_id": run_id})
            return _make_fake_orchestrator_result(
                self.videos_dir / f"{run_id}.mp4",
                run_id=run_id or "bench_teb",
                topic=topic,
                subject=subject,
                grade=grade or "11",
            )

    created: list[_FakeOrchestrator] = []

    def _factory(**kwargs: object) -> _FakeOrchestrator:
        orch = _FakeOrchestrator(Path(str(kwargs["videos_dir"])))
        created.append(orch)
        return orch

    fake_teb_score = SimpleNamespace(
        model_dump=lambda: {
            "accuracy": 4.5,
            "depth": 4.0,
            "logical_flow": 4.5,
            "visual_relevance": 4.0,
            "element_layout": 4.5,
            "eduvis_clarity": 4.5,
            "eduvis_scaffolding": 4.0,
            "teb_overall": 4.3,
            "eduvis_overall": 4.25,
            "strengths": ["Clear"],
            "weaknesses": [],
        }
    )

    with patch("benchmark.evaluate_teb_video", return_value=fake_teb_score):
        summary = run_teb(
            theorems=[
                {
                    "uid": "pythagorean_thm",
                    "subject": "math",
                    "theorem": "Pythagorean Theorem",
                    "description": "a^2 + b^2 = c^2",
                    "difficulty": "basic",
                }
            ],
            engine="agent",
            enable_tts=False,
            orchestrator_factory=_factory,
        )

    assert len(created) == 1
    assert summary["engine"] == "agent"
    assert summary["lesson_success_rate"] == 1.0
    assert summary["prism_totals"] == {
        "overlap": 1,
        "out_of_bounds": 1,
        "leakage": 1,
        "occlusion": 2,
        "shape_overlap": 2,
    }

    item = summary["results"][0]
    assert item["engine"] == "agent"
    assert item["prism_counts"] == summary["prism_totals"]
    telemetry = item["agent_telemetry"]
    assert telemetry["kv_cache_hit_ratio"] == 0.625
    assert telemetry["compaction_count"] == 2
    assert telemetry["rag_queries_count"] == 2
    assert telemetry["rag_filter_tiers"] == ["subject_grade", "subject_only"]
    assert telemetry["episode_recalls"] == 1
    assert telemetry["reflexion_count"] == 1
    assert telemetry["tool_calls_total"] == 12
    assert telemetry["models_used"] == [
        "gemini-helium",
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
    ]
    assert telemetry["beat_sync_max_freeze_s"] == 0.28

    agg = summary["agent_telemetry"]
    assert agg["mean_kv_cache_hit_ratio"] == 0.625
    assert agg["total_compactions"] == 2
    assert agg["total_rag_queries"] == 2
    assert agg["total_episode_recalls"] == 1
    assert agg["total_reflexions"] == 1
    assert agg["total_tool_calls"] == 12
    assert agg["max_beat_sync_freeze_s"] == 0.28


def test_run_paired_eval_filters_topics_rejects_unknown_and_writes_report(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError):
        run_paired_eval(
            engine="agent",
            topics=["02_quadratic_vertex", "99_nonexistent_topic"],
            output_dir=tmp_path,
        )

    with pytest.raises(ValueError):
        run_paired_eval(engine="agent", topics=[], output_dir=tmp_path)

    seen_runs: list[tuple[str, str, str | None]] = []

    class _FakeOrchestrator:
        def __init__(self, videos_dir: Path) -> None:
            self.videos_dir = videos_dir

        def run(self, topic: str, *, subject: str, grade: str | None = None, run_id: str | None = None) -> OrchestratorResult:
            seen_runs.append((run_id or "", subject, grade))
            return _make_fake_orchestrator_result(
                self.videos_dir / f"{run_id}.mp4",
                run_id=run_id or "bench",
                topic=topic,
                subject=subject,
                grade=grade or "10",
                kv_ratio=0.5 if subject == "math" else 0.7,
                tpad_freezes=(0.12, 0.20) if subject == "math" else (0.10, 0.35),
            )

    fake_probe = {
        "video": {
            "codec_name": "h264",
            "width": 854,
            "height": 480,
            "pix_fmt": "yuv420p",
            "duration": "26.5",
        },
        "audio": {
            "codec_name": "aac",
            "sample_rate": "24000",
            "channels": 1,
            "duration": "26.5",
        },
    }

    with patch("video_stitcher.probe_media_streams", return_value=fake_probe):
        report = run_paired_eval(
            engine="agent",
            topics=["02_quadratic_vertex", "10_enzyme_activation"],
            output_dir=tmp_path,
            enable_tts=True,
            orchestrator_factory=lambda **kw: _FakeOrchestrator(Path(str(kw["videos_dir"]))),
        )

    assert seen_runs == [
        ("bench_02_quadratic_vertex", "math", "10"),
        ("bench_10_enzyme_activation", "biology", "11"),
    ]
    assert report["engine"] == "agent"
    assert report["topics_requested"] == ["02_quadratic_vertex", "10_enzyme_activation"]
    assert report["topics_total"] == 2
    assert report["topics_completed"] == 2
    assert report["prism_total"] == 14
    assert report["prism_counts"] == {
        "overlap": 2,
        "out_of_bounds": 2,
        "leakage": 2,
        "occlusion": 4,
        "shape_overlap": 4,
    }
    assert (tmp_path / "02_quadratic_vertex.mp4").exists()
    assert (tmp_path / "10_enzyme_activation.mp4").exists()
    assert not (tmp_path / "06_hookes_law.mp4").exists()
    assert report["results"][0]["media_probe"]["has_video"] is True
    assert report["results"][0]["media_probe"]["has_audio"] is True

    agg = report["agent_telemetry_summary"]
    assert agg["mean_kv_cache_hit_ratio"] == 0.6
    assert agg["total_compactions"] == 4
    assert agg["total_rag_queries"] == 4
    assert agg["rag_filter_tiers"] == ["subject_grade", "subject_only"]
    assert agg["total_episode_recalls"] == 2
    assert agg["total_reflexions"] == 2
    assert agg["total_tool_calls"] == 24
    assert agg["max_beat_sync_freeze_s"] == 0.35

    report_json = tmp_path / "paired_eval_agent_report.json"
    assert report_json.exists()
    persisted = json.loads(report_json.read_text(encoding="utf-8"))
    assert persisted["topics_requested"] == ["02_quadratic_vertex", "10_enzyme_activation"]
    for item in persisted["results"]:
        for key in (
            "kv_cache_hit_ratio",
            "compaction_count",
            "rag_queries_count",
            "rag_filter_tiers",
            "episode_recalls",
            "reflexion_count",
            "tool_calls_total",
        ):
            assert key in item["agent_telemetry"]


def test_main_agent_mode_preserves_workflow_reports_and_curated_markdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("benchmark.OUTPUT_DIR", tmp_path)
    md_path = tmp_path / "BENCHMARK_REPORT.md"
    md_path.write_text("# Curated Report\n", encoding="utf-8")
    monkeypatch.setattr("benchmark.REPORT_MD_PATH", md_path)

    existing_workflow_teb = tmp_path / "teb_report.json"
    existing_workflow_teb.write_text('{"engine": "workflow"}', encoding="utf-8")

    with (
        patch("benchmark.fetch_teb_theorems", return_value=[{"uid": "t1", "theorem": "T1", "subject": "math"}]),
        patch("benchmark.run_teb", return_value={"engine": "agent", "count": 1}) as mock_teb,
    ):
        benchmark_main(["--suite", "teb", "--engine", "agent", "--no-write-markdown"])

    assert mock_teb.call_args.kwargs["engine"] == "agent"
    assert json.loads(existing_workflow_teb.read_text(encoding="utf-8")) == {"engine": "workflow"}
    assert json.loads((tmp_path / "teb_agent_report.json").read_text(encoding="utf-8"))["engine"] == "agent"
    assert md_path.read_text(encoding="utf-8") == "# Curated Report\n"

    with patch(
        "benchmark.run_paired_eval",
        return_value={"engine": "agent", "topics_completed": 1, "topics_total": 1, "prism_total": 0},
    ) as mock_paired:
        benchmark_main(["--suite", "paired_eval", "--engine", "agent", "--topics", "02_quadratic_vertex"])

    assert mock_paired.call_args.kwargs["topics"] == ["02_quadratic_vertex"]
    assert md_path.read_text(encoding="utf-8") == "# Curated Report\n"


def test_write_benchmark_markdown_handles_harness2_manibench_without_provider_key(
    tmp_path: Path,
) -> None:
    out_md = tmp_path / "HARNESS2_REPORT.md"
    harness2_mani = {
        "evaluated_source": "output/videos (10 Harness 2.0 videos: 2 anchors + 8 edge cases)",
        "count": 1,
        "scenes_total": 4,
        "scenes_passed": 4,
        "scene_pass_at_1_rate": 0.5,
        "video_exec_success_rate": 1.0,
        "avg_alignment_score": 2.88,
        "prism_totals": {
            "overlap": 3,
            "out_of_bounds": 4,
            "leakage": 11,
            "occlusion": 0,
            "shape_overlap": 88,
        },
        "results": [
            {
                "id": "04dbae839953",
                "kind": "anchor",
                "title": "Solve a system of two linear equations",
                "success": True,
                "scenes_total": 4,
                "scenes_pass_at_1": 2,
                "prism_counts": {
                    "overlap": 0,
                    "out_of_bounds": 0,
                    "leakage": 0,
                    "occlusion": 0,
                    "shape_overlap": 7,
                },
                "layout_issues_count": 7,
                "alignment": {"alignment_score": 2.4},
            }
        ],
    }

    text = write_benchmark_markdown(harness2_mani, None, report_path=out_md).read_text(encoding="utf-8")
    assert "Evaluated Source:" in text
    assert "Harness 2.0 videos" in text
    assert "04dbae839953" in text
    assert "2/4" in text
    assert "0/0/0/0/7" in text
    assert "Shape-Overlap=`88`" in text


def test_agent_llm_config_preserves_role_routing_with_coder_model_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent import resolve_llm_config
    from benchmark import _resolve_agent_llm_config

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("CODER_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.delenv("PLANNER_MODEL", raising=False)

    expected = resolve_llm_config(provider="gemini")
    cfg = _resolve_agent_llm_config(
        provider="gemini",
        planner_model=None,
        coder_model=None,
    )
    assert cfg.planner_model == expected.planner_model
    assert cfg.planner_fallback_model == expected.planner_fallback_model
    assert cfg.planner_fallback_model is not None
    assert cfg.repair_escalation_model == expected.repair_escalation_model
    assert cfg.repair_escalation_model is not None

    cfg_cli = _resolve_agent_llm_config(
        provider="gemini",
        planner_model="gemini-4-hydrogen",
        coder_model="gemini-3.5-flash-lite",
    )
    assert cfg_cli.planner_model == "gemini-4-hydrogen"
    assert cfg_cli.model == "gemini-3.5-flash-lite"
    assert cfg_cli.planner_fallback_model == expected.planner_fallback_model
    assert cfg_cli.repair_escalation_model == expected.repair_escalation_model


def test_max_concurrency_defaults_to_1_and_forwards_to_orchestrator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.max_concurrency == 1
    assert defaults.save_videos_dir is None
    assert defaults.video_suffix == ""

    parsed = parser.parse_args(
        [
            "--suite",
            "paired_eval",
            "--engine",
            "agent",
            "--max-concurrency",
            "2",
            "--save-videos-dir",
            str(tmp_path / "saved"),
            "--video-suffix",
            "_pr06",
        ]
    )
    assert parsed.max_concurrency == 2
    assert parsed.save_videos_dir == str(tmp_path / "saved")
    assert parsed.video_suffix == "_pr06"

    seen_factory_kwargs: list[dict[str, object]] = []

    class _FakeOrchestrator:
        def __init__(self, videos_dir: Path) -> None:
            self.videos_dir = videos_dir

        def run(
            self,
            topic: str,
            *,
            subject: str,
            grade: str | None = None,
            run_id: str | None = None,
        ) -> OrchestratorResult:
            return _make_fake_orchestrator_result(
                self.videos_dir / f"{run_id}.mp4",
                run_id=run_id or "bench",
                topic=topic,
                subject=subject,
                grade=grade or "10",
            )

    def _factory(**kwargs: object) -> _FakeOrchestrator:
        seen_factory_kwargs.append(dict(kwargs))
        return _FakeOrchestrator(Path(str(kwargs["videos_dir"])))

    res = _render_agent_lesson_video(
        uid="seq_default",
        topic_prompt="Boyle's Law",
        subject="chemistry",
        grade="10",
        out_dir=tmp_path / "factory_run",
        enable_tts=False,
        orchestrator_factory=_factory,
    )
    assert res["success"] is True
    assert seen_factory_kwargs[0]["max_concurrency"] == 1

    _render_agent_lesson_video(
        uid="seq_override",
        topic_prompt="Boyle's Law",
        subject="chemistry",
        grade="10",
        out_dir=tmp_path / "factory_run_2",
        enable_tts=False,
        max_concurrency=2,
        orchestrator_factory=_factory,
    )
    assert seen_factory_kwargs[1]["max_concurrency"] == 2

    captured_orch_kwargs: list[dict[str, object]] = []

    class _StubLessonOrchestrator:
        def __init__(self, **kwargs: object) -> None:
            captured_orch_kwargs.append(dict(kwargs))
            self.videos_dir = Path(str(kwargs["videos_dir"]))

        def run(
            self,
            topic: str,
            *,
            subject: str,
            grade: str | None = None,
            run_id: str | None = None,
        ) -> OrchestratorResult:
            return _make_fake_orchestrator_result(
                self.videos_dir / f"{run_id}.mp4",
                run_id=run_id or "bench",
                topic=topic,
                subject=subject,
                grade=grade or "10",
            )

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with (
        patch("kindus_agent.llm_client.AgentLLMClient", return_value=MagicMock()),
        patch("kindus_agent.orchestrator.LessonOrchestrator", _StubLessonOrchestrator),
    ):
        direct_res = _render_agent_lesson_video(
            uid="direct_seq",
            topic_prompt="Hooke's Law",
            subject="physics",
            grade="12",
            out_dir=tmp_path / "direct_run",
            use_rag=False,
            enable_tts=False,
        )
    assert direct_res["success"] is True
    assert captured_orch_kwargs[0]["max_concurrency"] == 1

    with patch(
        "benchmark.run_paired_eval",
        return_value={"engine": "agent", "topics_completed": 1, "topics_total": 1, "prism_total": 0},
    ) as mock_paired:
        benchmark_main(
            [
                "--suite",
                "paired_eval",
                "--engine",
                "agent",
                "--topics",
                "07_boyles_law",
                "--save-videos-dir",
                str(tmp_path / "cli_saved"),
                "--video-suffix",
                "_pr06",
            ]
        )
    assert mock_paired.call_args.kwargs["max_concurrency"] == 1
    assert mock_paired.call_args.kwargs["save_videos_dir"] == tmp_path / "cli_saved"
    assert mock_paired.call_args.kwargs["video_filename_suffix"] == "_pr06"


def test_run_paired_eval_persists_mp4_and_atomic_report_incrementally(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "paired_out"
    saved_dir = tmp_path / "saved_videos"
    report_path = out_dir / "paired_eval_agent_report.json"

    fake_probe = {
        "video": {
            "codec_name": "h264",
            "width": 854,
            "height": 480,
            "pix_fmt": "yuv420p",
            "duration": "26.5",
        },
        "audio": {
            "codec_name": "aac",
            "sample_rate": "24000",
            "channels": 1,
            "duration": "26.5",
        },
    }

    call_count = 0
    mid_run_snapshot: dict[str, object] = {}

    def _render_then_crash(**kwargs: object) -> dict[str, object]:
        nonlocal call_count
        call_count += 1
        uid = str(kwargs["uid"])
        target_dir = Path(str(kwargs["out_dir"]))
        if call_count == 1:
            mp4 = target_dir / f"{uid}_final.mp4"
            mp4.write_bytes(b"topic-1-mp4")
            return {
                "success": True,
                "partial_success": False,
                "mp4_path": str(mp4),
                "video_duration_seconds": 26.5,
                "scene_durations": [9.0, 9.0, 8.5],
                "scenes_total": 3,
                "scenes_passed": 3,
                "used_fallback_scenes": 0,
                "duration_seconds": 12.0,
                "prism_counts": {
                    "overlap": 0,
                    "out_of_bounds": 0,
                    "leakage": 0,
                    "occlusion": 0,
                    "shape_overlap": 0,
                },
                "engine": "agent",
                "agent_telemetry": {
                    "kv_cache_hit_ratio": 0.5,
                    "compaction_count": 0,
                    "rag_queries_count": 1,
                    "rag_filter_tiers": ["subject_grade"],
                    "episode_recalls": 1,
                    "reflexion_count": 0,
                    "tool_calls_total": 6,
                    "models_used": ["gemini-helium"],
                    "beat_sync_max_freeze_s": 0.1,
                },
            }

        mid_run_snapshot["saved_mp4_exists"] = (saved_dir / "02_quadratic_vertex_pr06.mp4").exists()
        mid_run_snapshot["report_exists"] = report_path.exists()
        mid_run_snapshot["report_payload"] = json.loads(report_path.read_text(encoding="utf-8"))
        raise RuntimeError("Simulated quota crash on topic 2")

    with (
        patch("benchmark._render_lesson_video", side_effect=_render_then_crash),
        patch("video_stitcher.probe_media_streams", return_value=fake_probe),
        pytest.raises(RuntimeError, match="Simulated quota crash"),
    ):
        run_paired_eval(
            engine="agent",
            topics=["02_quadratic_vertex", "07_boyles_law"],
            output_dir=out_dir,
            save_videos_dir=saved_dir,
            video_filename_suffix="_pr06",
            orchestrator_factory=lambda **_kw: MagicMock(),
        )

    assert mid_run_snapshot["saved_mp4_exists"] is True
    assert mid_run_snapshot["report_exists"] is True
    persisted_partial = mid_run_snapshot["report_payload"]
    assert isinstance(persisted_partial, dict)
    assert persisted_partial["in_progress"] is True
    assert persisted_partial["topics_total"] == 1
    assert persisted_partial["topics_completed"] == 1
    assert persisted_partial["results"][0]["slug"] == "02_quadratic_vertex"
    assert persisted_partial["results"][0]["saved_mp4_path"] == str(
        saved_dir / "02_quadratic_vertex_pr06.mp4"
    )
    assert (saved_dir / "02_quadratic_vertex_pr06.mp4").read_bytes() == b"topic-1-mp4"
    assert not list(out_dir.glob("*.tmp"))

    out_dir_ok = tmp_path / "paired_ok"
    saved_dir_ok = tmp_path / "saved_ok"

    class _FakeOrchestrator:
        def __init__(self, videos_dir: Path) -> None:
            self.videos_dir = videos_dir

        def run(
            self,
            topic: str,
            *,
            subject: str,
            grade: str | None = None,
            run_id: str | None = None,
        ) -> OrchestratorResult:
            return _make_fake_orchestrator_result(
                self.videos_dir / f"{run_id}.mp4",
                run_id=run_id or "bench",
                topic=topic,
                subject=subject,
                grade=grade or "10",
            )

    with patch("video_stitcher.probe_media_streams", return_value=fake_probe):
        done = run_paired_eval(
            engine="agent",
            topics=["02_quadratic_vertex", "07_boyles_law"],
            output_dir=out_dir_ok,
            save_videos_dir=saved_dir_ok,
            video_filename_suffix="_pr06",
            orchestrator_factory=lambda **kw: _FakeOrchestrator(Path(str(kw["videos_dir"]))),
        )

    assert done["in_progress"] is False
    assert (saved_dir_ok / "02_quadratic_vertex_pr06.mp4").exists()
    assert (saved_dir_ok / "07_boyles_law_pr06.mp4").exists()
    assert done["results"][0]["saved_mp4_path"] == str(saved_dir_ok / "02_quadratic_vertex_pr06.mp4")
    assert done["results"][1]["saved_mp4_path"] == str(saved_dir_ok / "07_boyles_law_pr06.mp4")
    final_on_disk = json.loads((out_dir_ok / "paired_eval_agent_report.json").read_text(encoding="utf-8"))
    assert final_on_disk["in_progress"] is False
    assert final_on_disk["topics_completed"] == 2


def test_visual_qa_late_hold_windows_and_expected_scenes(tmp_path: Path) -> None:
    from visual_qa import _build_time_windows, extract_contact_sheet

    windows_3_explicit = _build_time_windows(30.0, scene_durations=[10.0, 10.0, 10.0])
    expected_3 = [(7.8, 9.5), (17.8, 19.5), (25.5, 27.2), (28.2, 29.6)]
    for got, exp in zip(windows_3_explicit, expected_3):
        assert got == pytest.approx(exp, abs=1e-6)

    windows_3_inferred = _build_time_windows(30.0, expected_scenes=3)
    for got, exp in zip(windows_3_inferred, expected_3):
        assert got == pytest.approx(exp, abs=1e-6)

    windows_2 = _build_time_windows(20.0, expected_scenes=2)
    assert windows_2[1] == pytest.approx((7.8, 9.5), abs=1e-6)
    assert windows_2[3] == pytest.approx((17.8, 19.5), abs=1e-6)

    windows_4 = _build_time_windows(40.0, expected_scenes=4)
    for idx, (lo, hi) in enumerate(windows_4):
        assert (lo, hi) == pytest.approx((idx * 10.0 + 7.8, idx * 10.0 + 9.5), abs=1e-6)

    windows_default = _build_time_windows(30.0)
    expected_default = [(4.5, 9.0), (12.0, 16.5), (19.5, 24.0), (25.5, 28.8)]
    for got, exp in zip(windows_default, expected_default):
        assert got == pytest.approx(exp, abs=1e-6)

    mp4 = tmp_path / "boyles_law.mp4"
    mp4.write_bytes(b"fake-mp4")
    out_png = tmp_path / "sheet.png"
    sampled_timestamps: list[float] = []

    def _fake_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        if "-ss" in cmd:
            ss_idx = cmd.index("-ss")
            sampled_timestamps.append(float(cmd[ss_idx + 1]))
            Path(cmd[-1]).write_bytes(b"frame")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if "-filter_complex" in cmd:
            Path(cmd[-1]).write_bytes(b"sheet")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="skip scan")

    with (
        patch("visual_qa._get_video_duration", return_value=30.0),
        patch("visual_qa.subprocess.run", side_effect=_fake_run),
    ):
        result_png = extract_contact_sheet(mp4, out_png, expected_scenes=3)

    assert result_png == out_png
    assert out_png.exists()
    assert len(sampled_timestamps) == 4
    for ts, (lo, hi) in zip(sampled_timestamps, expected_3):
        assert lo <= ts <= hi


def test_benchmark_vqa_defaults_true_with_no_vqa_flag_and_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = build_parser()
    assert parser.parse_args([]).vqa is True
    assert parser.parse_args(["--no-vqa"]).vqa is False
    assert parser.parse_args(["--vqa"]).vqa is True

    seen_factory_kwargs: list[dict[str, object]] = []

    class _FakeOrchestrator:
        def __init__(self, videos_dir: Path) -> None:
            self.videos_dir = videos_dir

        def run(
            self,
            topic: str,
            *,
            subject: str,
            grade: str | None = None,
            run_id: str | None = None,
        ) -> OrchestratorResult:
            return _make_fake_orchestrator_result(
                self.videos_dir / f"{run_id}.mp4",
                run_id=run_id or "bench",
                topic=topic,
                subject=subject,
                grade=grade or "10",
            )

    def _factory(**kwargs: object) -> _FakeOrchestrator:
        seen_factory_kwargs.append(dict(kwargs))
        return _FakeOrchestrator(Path(str(kwargs["videos_dir"])))

    _render_agent_lesson_video(
        uid="vqa_default",
        topic_prompt="Boyle's Law",
        subject="chemistry",
        grade="10",
        out_dir=tmp_path / "vqa_default",
        enable_tts=False,
        orchestrator_factory=_factory,
    )
    assert seen_factory_kwargs[0]["enable_vqa"] is True

    _render_agent_lesson_video(
        uid="vqa_off",
        topic_prompt="Boyle's Law",
        subject="chemistry",
        grade="10",
        out_dir=tmp_path / "vqa_off",
        enable_tts=False,
        enable_vqa=False,
        orchestrator_factory=_factory,
    )
    assert seen_factory_kwargs[1]["enable_vqa"] is False

    captured_orch_kwargs: list[dict[str, object]] = []

    class _StubLessonOrchestrator:
        def __init__(self, **kwargs: object) -> None:
            captured_orch_kwargs.append(dict(kwargs))
            self.videos_dir = Path(str(kwargs["videos_dir"]))

        def run(
            self,
            topic: str,
            *,
            subject: str,
            grade: str | None = None,
            run_id: str | None = None,
        ) -> OrchestratorResult:
            return _make_fake_orchestrator_result(
                self.videos_dir / f"{run_id}.mp4",
                run_id=run_id or "bench",
                topic=topic,
                subject=subject,
                grade=grade or "10",
            )

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with (
        patch("kindus_agent.llm_client.AgentLLMClient", return_value=MagicMock()),
        patch("kindus_agent.orchestrator.LessonOrchestrator", _StubLessonOrchestrator),
    ):
        _render_agent_lesson_video(
            uid="direct_vqa_on",
            topic_prompt="Hooke's Law",
            subject="physics",
            grade="12",
            out_dir=tmp_path / "direct_vqa_on",
            use_rag=False,
            enable_tts=False,
        )
        _render_agent_lesson_video(
            uid="direct_vqa_off",
            topic_prompt="Hooke's Law",
            subject="physics",
            grade="12",
            out_dir=tmp_path / "direct_vqa_off",
            use_rag=False,
            enable_tts=False,
            enable_vqa=False,
        )
    assert captured_orch_kwargs[0]["enable_vqa"] is True
    assert captured_orch_kwargs[1]["enable_vqa"] is False

    with patch(
        "benchmark.run_paired_eval",
        return_value={"engine": "agent", "topics_completed": 1, "topics_total": 1, "prism_total": 0},
    ) as mock_paired:
        benchmark_main(
            [
                "--suite",
                "paired_eval",
                "--engine",
                "agent",
                "--topics",
                "07_boyles_law",
                "--no-vqa",
            ]
        )
    assert mock_paired.call_args.kwargs["enable_vqa"] is False


def test_summarize_agent_result_excludes_non_completed_scene_durations_and_sums_tool_calls(
    tmp_path: Path,
) -> None:
    from benchmark import _summarize_agent_result

    mp4 = tmp_path / "01_linear_slope.mp4"
    mp4.write_bytes(b"stitched-2-scenes")
    scenes = [
        SceneArtifactSummary(
            scene_number=1,
            scene_title="Slope Concept",
            visual_archetype="axes_plot",
            status="completed",
            duration_seconds=19.2,
            prism_counts={"overlap": 0, "out_of_bounds": 0, "leakage": 0, "occlusion": 0, "shape_overlap": 0},
        ),
        SceneArtifactSummary(
            scene_number=2,
            scene_title="Rise Over Run",
            visual_archetype="axes_plot",
            status="completed",
            duration_seconds=19.8,
            prism_counts={"overlap": 0, "out_of_bounds": 0, "leakage": 0, "occlusion": 0, "shape_overlap": 0},
        ),
        SceneArtifactSummary(
            scene_number=3,
            scene_title="Worked Example",
            visual_archetype="geometric_diagram",
            status="budget_exceeded",
            duration_seconds=11.2,
            prism_counts={"overlap": 0, "out_of_bounds": 0, "leakage": 0, "occlusion": 0, "shape_overlap": 0},
            error="max_steps (16) reached",
        ),
        SceneArtifactSummary(
            scene_number=4,
            scene_title="Summary",
            visual_archetype="process_flow",
            status="failed",
            duration_seconds=5.5,
            prism_counts={"overlap": 0, "out_of_bounds": 0, "leakage": 0, "occlusion": 0, "shape_overlap": 0},
            error="render failed",
        ),
    ]
    response = AgentRunResponse(
        run_id="bench_01_linear_slope",
        topic="Linear Slope",
        subject="math",
        grade="9",
        status="partial_success",
        provider="gemini",
        model="gemini-helium",
        created_at="2026-12-29T00:00:00+00:00",
        updated_at="2026-12-29T00:05:00+00:00",
        video_url="/agent/videos/bench_01_linear_slope.mp4",
        error="Incomplete lesson: 2/4 planned scene(s) completed; incomplete/missing scene(s): 3, 4.",
        scenes=scenes,
        telemetry={"tool_calls_total": 5},
    )
    orch_result = OrchestratorResult(
        response=response,
        video_path=str(mp4),
        trace={
            "tool_calls_total": 5,
            "worker_traces": [
                {"scene_number": 1, "tool_calls_total": 4},
                {"scene_number": 2, "tool_calls_total": 6},
                {"scene_number": 3, "tool_calls_total": 9},
            ],
        },
    )

    summary = _summarize_agent_result(orch_result, mp4, wall_seconds=120.5)
    assert summary["success"] is False
    assert summary["partial_success"] is True
    assert summary["scenes_total"] == 4
    assert summary["scenes_passed"] == 2
    assert summary["scene_durations"] == [19.2, 19.8]
    assert summary["video_duration_seconds"] == 39.0
    assert summary["agent_telemetry"]["tool_calls_total"] == 24


def test_benchmark_batches_share_exhausted_models_across_topics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("benchmark.OUTPUT_DIR", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    shared_set: set[str] = {"gemini-4-hydrogen"}
    captured_client_kwargs: list[dict[str, object]] = []

    def _spy_llm_client(*args: object, **kwargs: object) -> MagicMock:
        captured_client_kwargs.append(dict(kwargs))
        return MagicMock()

    class _StubOrch:
        def __init__(self, **kwargs: object) -> None:
            self.videos_dir = Path(str(kwargs["videos_dir"]))

        def run(
            self,
            topic: str,
            *,
            subject: str,
            grade: str | None = None,
            run_id: str | None = None,
        ) -> OrchestratorResult:
            return _make_fake_orchestrator_result(
                self.videos_dir / f"{run_id}.mp4",
                run_id=run_id or "bench",
                topic=topic,
                subject=subject,
                grade=grade or "10",
            )

    with (
        patch("kindus_agent.llm_client.AgentLLMClient", side_effect=_spy_llm_client),
        patch("kindus_agent.orchestrator.LessonOrchestrator", _StubOrch),
    ):
        _render_agent_lesson_video(
            uid="rpd_share_direct",
            topic_prompt="Hooke's Law",
            subject="physics",
            grade="12",
            out_dir=tmp_path / "direct_rpd",
            use_rag=False,
            enable_tts=False,
            exhausted_models=shared_set,
        )
    assert len(captured_client_kwargs) == 1
    assert captured_client_kwargs[0].get("exhausted_models") is shared_set

    def _make_tracking_factory() -> tuple[list[set[str] | None], Callable[..., Any]]:
        seen: list[set[str] | None] = []

        def _factory(**kwargs: object) -> _StubOrch:
            ex = kwargs.get("exhausted_models")
            seen.append(ex if isinstance(ex, set) else None)
            if isinstance(ex, set) and len(seen) == 1:
                ex.add("gemini-4-hydrogen")
            return _StubOrch(videos_dir=kwargs["videos_dir"])

        return seen, _factory

    fake_probe = {
        "video": {"codec_name": "h264", "width": 854, "height": 480, "pix_fmt": "yuv420p", "duration": "26.5"},
        "audio": {"codec_name": "aac", "sample_rate": "24000", "channels": 1, "duration": "26.5"},
    }
    paired_seen, paired_factory = _make_tracking_factory()
    with patch("video_stitcher.probe_media_streams", return_value=fake_probe):
        run_paired_eval(
            engine="agent",
            topics=["02_quadratic_vertex", "07_boyles_law"],
            output_dir=tmp_path / "paired_rpd",
            enable_tts=False,
            orchestrator_factory=paired_factory,
        )
    assert len(paired_seen) == 2
    assert paired_seen[0] is not None
    assert paired_seen[0] is paired_seen[1]
    assert "gemini-4-hydrogen" in paired_seen[1]

    fake_teb_score = SimpleNamespace(
        model_dump=lambda: {
            "accuracy": 4.0,
            "depth": 4.0,
            "logical_flow": 4.0,
            "visual_relevance": 4.0,
            "element_layout": 4.0,
            "eduvis_clarity": 4.0,
            "eduvis_scaffolding": 4.0,
            "teb_overall": 4.0,
            "eduvis_overall": 4.0,
            "strengths": [],
            "weaknesses": [],
        }
    )
    teb_seen, teb_factory = _make_tracking_factory()
    with patch("benchmark.evaluate_teb_video", return_value=fake_teb_score):
        run_teb(
            theorems=[
                {"uid": "t1", "subject": "math", "theorem": "T1", "description": "D1"},
                {"uid": "t2", "subject": "physics", "theorem": "T2", "description": "D2"},
            ],
            engine="agent",
            enable_tts=False,
            orchestrator_factory=teb_factory,
        )
    assert len(teb_seen) == 2
    assert teb_seen[0] is not None
    assert teb_seen[0] is teb_seen[1]
    assert "gemini-4-hydrogen" in teb_seen[1]

    fake_curr_score = SimpleNamespace(
        model_dump=lambda: {
            "curriculum_alignment": 4.0,
            "grade_appropriateness": 4.0,
            "visual_pedagogy": 4.0,
            "overall": 4.0,
            "grounded_concepts": [],
            "gaps": [],
        }
    )
    ablation_seen, ablation_factory = _make_tracking_factory()
    with (
        patch("benchmark.evaluate_curriculum_alignment", return_value=fake_curr_score),
        patch("benchmark.evaluate_teb_video", return_value=fake_teb_score),
    ):
        run_rag_ablation(
            topics=[
                {
                    "uid": "a1",
                    "topic": "Topic A",
                    "subject": "math",
                    "grade": "10",
                    "description": "Desc A",
                    "expected_concepts": ["Concept A"],
                }
            ],
            engine="agent",
            enable_tts=False,
            orchestrator_factory=ablation_factory,
        )
    assert len(ablation_seen) == 2
    assert ablation_seen[0] is not None
    assert ablation_seen[0] is ablation_seen[1]
    assert "gemini-4-hydrogen" in ablation_seen[1]


def test_worker_kv_cache_hit_ratio_telemetry_extraction_and_aggregation(
    tmp_path: Path,
) -> None:
    from benchmark import (
        _aggregate_agent_telemetry,
        _empty_agent_telemetry,
        _extract_agent_telemetry,
    )

    empty = _empty_agent_telemetry()
    assert empty["kv_cache_hit_ratio"] == 0.0
    assert empty["worker_kv_cache_hit_ratio"] == 0.0

    direct_result = _make_fake_orchestrator_result(
        tmp_path / "direct.mp4",
        run_id="fix06_direct",
        kv_ratio=0.72,
    )
    direct_result.response.telemetry["worker_kv_cache_hit_ratio"] = 0.6125
    direct_result.trace["worker_kv_cache_hit_ratio"] = 0.6125

    direct_extracted = _extract_agent_telemetry(direct_result)
    assert direct_extracted["kv_cache_hit_ratio"] == 0.72
    assert direct_extracted["worker_kv_cache_hit_ratio"] == 0.6125

    fallback_result = _make_fake_orchestrator_result(
        tmp_path / "fallback.mp4",
        run_id="fix06_fallback",
        kv_ratio=0.48,
    )
    fallback_result.response.telemetry.pop("worker_kv_cache_hit_ratio", None)
    fallback_result.trace.pop("worker_kv_cache_hit_ratio", None)
    fallback_result.trace["worker_traces"] = [
        {
            "scene_number": 1,
            "tool_calls_total": 4,
            "kv_cache_hit_ratio": 0.5,
            "subsequent_prompt_tokens": 10_000,
            "subsequent_cached_tokens": 5_000,
            "models_used": ["gemini-3.5-flash-lite"],
        },
        {
            "scene_number": 2,
            "tool_calls_total": 3,
            "kv_cache_hit_ratio": 0.0,
            "subsequent_prompt_tokens": 1_000,
            "subsequent_cached_tokens": 0,
            "models_used": ["gemini-3.5-flash-lite"],
        },
    ]

    fallback_extracted = _extract_agent_telemetry(fallback_result)
    assert fallback_extracted["kv_cache_hit_ratio"] == 0.48
    assert fallback_extracted["worker_kv_cache_hit_ratio"] == 0.4545

    empty_agg = _aggregate_agent_telemetry([])
    assert empty_agg["mean_kv_cache_hit_ratio"] == 0.0
    assert empty_agg["mean_worker_kv_cache_hit_ratio"] == 0.0

    agg = _aggregate_agent_telemetry([direct_extracted, fallback_extracted])
    assert agg["mean_kv_cache_hit_ratio"] == round((0.72 + 0.48) / 2, 4)
    assert agg["mean_worker_kv_cache_hit_ratio"] == round((0.6125 + 0.4545) / 2, 4)

    legacy_zero_result = _make_fake_orchestrator_result(
        tmp_path / "legacy_zero.mp4",
        run_id="fix06_legacy_zero",
        kv_ratio=0.5,
    )
    legacy_zero_result.response.telemetry.pop("worker_kv_cache_hit_ratio", None)
    legacy_zero_result.trace.pop("worker_kv_cache_hit_ratio", None)
    legacy_zero_result.trace["worker_traces"] = [
        {"scene_number": 1, "status": "completed", "steps": 5, "kv_cache_hit_ratio": 0.80},
        {"scene_number": 2, "status": "completed", "steps": 5, "kv_cache_hit_ratio": 0.0},
        {"scene_number": 3, "status": "completed", "steps": 5, "kv_cache_hit_ratio": 0.0},
        {"scene_number": 4, "status": "failed", "steps": 0, "kv_cache_hit_ratio": 0.0},
    ]
    legacy_extracted = _extract_agent_telemetry(legacy_zero_result)
    assert legacy_extracted["worker_kv_cache_hit_ratio"] == 0.2667






