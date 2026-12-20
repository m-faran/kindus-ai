"""Unit tests for benchmark metrics, vision judges, markdown reports, and ablation parity."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import db
from benchmark import (
    _evaluate_ablation_arm,
    _render_lesson_video,
    _resolve_benchmark_agents,
    fetch_teb_theorems,
    run_rag_ablation,
    write_benchmark_markdown,
)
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
