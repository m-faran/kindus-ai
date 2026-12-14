"""Unit tests for PRISM layout leakage guard, benchmark judges, and report writer."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from openai import BadRequestError

import db
from agent import (
    REPAIR_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    LLMConfig,
    build_scene_prompt,
    parse_first_json_object,
)
from benchmark import write_benchmark_markdown
from judge import (
    ManiBenchAlignmentScore,
    _call_vision_json,
    compute_manibench_coverage,
    detect_version_conflicts,
    evaluate_curriculum_alignment,
    evaluate_manibench_alignment,
    evaluate_teb_video,
)
from layout_guard import build_instrumented_runner, load_layout_report
from renderer import RenderResult, probe_mp4, render_with_self_healing
from schemas import SceneSpec
from visual_qa import VisualQAResult

LEAKING_SCENE = """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        box = Rectangle(width=1.4, height=0.8, color=BLUE).move_to(ORIGIN)
        lbl = Text("Super Wide Overflowing Box Label", font_size=32).move_to(ORIGIN)
        self.add(box, lbl)
        self.wait(0.2)
"""

CONTAINED_SCENE = """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        box = RoundedRectangle(width=6.0, height=1.6, corner_radius=0.2, color=BLUE).move_to(ORIGIN)
        lbl = Text("Fits Inside", font_size=24).move_to(ORIGIN)
        self.add(box, lbl)
        self.wait(0.2)
"""


def _run_guarded_scene(tmp_path: Path, scene_code: str) -> dict:
    scene_path = tmp_path / "scene.py"
    runner_path = tmp_path / "runner.py"
    report_path = tmp_path / "layout_report.json"
    scene_path.write_text(scene_code, encoding="utf-8")
    runner_path.write_text(build_instrumented_runner(scene_path, report_path), encoding="utf-8")
    cmd = [
        sys.executable,
        "-m",
        "manim",
        "-ql",
        "--fps",
        "15",
        "-r",
        "854,480",
        "--media_dir",
        str(tmp_path / "media"),
        str(runner_path),
        "GuardedGeneratedScene",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"Manim failed: {proc.stderr}")
    return load_layout_report(report_path)


class BenchmarkSuiteTests(unittest.TestCase):
    def test_prism_leakage_detected_on_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = _run_guarded_scene(Path(tmp), LEAKING_SCENE)
            self.assertGreaterEqual(report["prism_counts"]["leakage"], 1)
            self.assertTrue(any("Layout leakage" in v for v in report["violations"]))

    def test_prism_clean_container_passes_without_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = _run_guarded_scene(Path(tmp), CONTAINED_SCENE)
            self.assertEqual(report["prism_counts"]["leakage"], 0)
            self.assertEqual(report["violations"], [])

    def test_detect_version_conflicts_catches_manimgl(self) -> None:
        bad_code = (
            "from manimlib import *\n"
            "class GeneratedScene(GraphScene):\n"
            "    CONFIG = {'x_min': 0}\n"
            "    def construct(self):\n"
            "        self.play(ShowCreation(TextMobject('Hi')))\n"
        )
        conflicts = detect_version_conflicts(bad_code)
        self.assertGreaterEqual(len(conflicts), 4)

        good_code = (
            "from manim import *\n"
            "class GeneratedScene(Scene):\n"
            "    def construct(self):\n"
            "        self.play(Create(Text('Hi')))\n"
        )
        self.assertEqual(detect_version_conflicts(good_code), [])

    def test_compute_manibench_coverage(self) -> None:
        rich_code = (
            "from manim import *\n"
            "axes = Axes()\n"
            "lbl = Text('x', color=YELLOW)\n"
            "arr = Arrow(LEFT, RIGHT)\n"
            "grp = VGroup(lbl, arr).arrange(DOWN)\n"
            "self.wait(1.0)\n"
        )
        cov = compute_manibench_coverage(rich_code)
        self.assertEqual(cov["coverage_score"], 1.0)
        self.assertTrue(cov["has_annotations"])
        self.assertTrue(cov["has_color_or_arrow"])
        self.assertTrue(cov["has_numeric_evidence"])
        self.assertTrue(cov["has_pacing_grouping"])

        sparse = compute_manibench_coverage("c = Circle()")
        self.assertEqual(sparse["coverage_score"], 0.0)

    def test_vision_judges_parse_mocked_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mp4 = tmp_path / "dummy.mp4"
            mp4.write_bytes(b"fake-mp4")

            def _fake_sheet(_mp4: Path, out_png: Path) -> Path:
                out_png.write_bytes(b"\x89PNG\r\n\x1a\n")
                return out_png

            mock_client = MagicMock()
            mock_client.chat.completions.create.side_effect = [
                MagicMock(
                    choices=[
                        MagicMock(
                            message=MagicMock(
                                content=json.dumps(
                                    {
                                        "alignment_score": 4.5,
                                        "matched_events": ["sine wave drawn"],
                                        "missing_events": [],
                                        "rationale": "Clean match.",
                                    }
                                )
                            )
                        )
                    ]
                ),
                MagicMock(
                    choices=[
                        MagicMock(
                            message=MagicMock(
                                content=json.dumps(
                                    {
                                        "accuracy": 5,
                                        "depth": 4,
                                        "logical_flow": 5,
                                        "visual_relevance": 4,
                                        "element_layout": 5,
                                        "eduvis_clarity": 5,
                                        "eduvis_scaffolding": 4,
                                        "strengths": ["Clear progression"],
                                        "weaknesses": ["Fast finale"],
                                    }
                                )
                            )
                        )
                    ]
                ),
            ]

            with patch("judge.extract_contact_sheet", side_effect=_fake_sheet):
                mani = evaluate_manibench_alignment(
                    mp4, title="Sine Wave", full_prompt="Animate sine wave", client=mock_client
                )
                teb = evaluate_teb_video(
                    mp4, theorem="Pythagorean Theorem", subject="math", description="a^2+b^2=c^2", client=mock_client
                )

            self.assertEqual(mani.alignment_score, 4.5)
            self.assertEqual(teb.teb_overall, 4.6)
            self.assertEqual(teb.eduvis_overall, 4.67)

    def test_write_benchmark_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_md = Path(tmp) / "REPORT.md"
            mani = {
                "count": 1,
                "provider": "gemini",
                "coder_model": "gemini-3.5-flash-lite",
                "pass_at_1_rate": 1.0,
                "exec_success_rate": 1.0,
                "version_conflict_rate": 0.0,
                "avg_coverage_score": 0.75,
                "avg_alignment_score": 4.0,
                "prism_totals": {"overlap": 0, "out_of_bounds": 0, "leakage": 0},
                "results": [
                    {
                        "id": "p1",
                        "title": "Demo",
                        "difficulty": "basic",
                        "pass_at_1": True,
                        "success": True,
                        "attempts": 1,
                        "version_conflicts": [],
                        "coverage": {"coverage_score": 0.75},
                        "alignment": {"alignment_score": 4.0},
                        "prism_counts": {"overlap": 0, "out_of_bounds": 0, "leakage": 0},
                        "layout_issues_remaining": 0,
                    }
                ],
            }
            path = write_benchmark_markdown(mani, None, report_path=out_md)
            text = path.read_text(encoding="utf-8")
            self.assertIn("ManiBench", text)
            self.assertIn("p1", text)

    def test_normalize_subject_aliases(self) -> None:
        self.assertEqual(db.normalize_subject("algebra"), "math")
        self.assertEqual(db.normalize_subject("Geometry"), "math")
        self.assertEqual(db.normalize_subject("trigonometry"), "math")
        self.assertEqual(db.normalize_subject("Calculus"), "math")
        self.assertEqual(db.normalize_subject("mechanics"), "physics")
        self.assertEqual(db.normalize_subject("electricity"), "physics")
        self.assertEqual(db.normalize_subject("biology"), "biology")
        self.assertEqual(db.normalize_subject("chem"), "chemistry")
        self.assertIsNone(db.normalize_subject(None))
        self.assertIsNone(db.normalize_subject("   "))

    def test_prompt_contracts_and_no_ending_fadeout(self) -> None:
        self.assertIn("scale_to_fit_width", SYSTEM_PROMPT)
        self.assertIn("[-6.2, 6.2]", SYSTEM_PROMPT)
        self.assertIn("PRESERVE ALL VISUALS", REPAIR_SYSTEM_PROMPT)

        scene = SceneSpec(
            scene_number=1,
            scene_title="Parabola Setup",
            visual_instructions="Draw parabola axes and mark vertex point clearly.",
            caption_summary="Vertex lies on axis of symmetry.",
        )
        prompt = build_scene_prompt("Quadratics", scene, 3, target_duration_seconds=8.0)
        self.assertNotIn("fading out", prompt.lower())
        self.assertIn("NEVER call FadeOut(*self.mobjects)", prompt)

    def test_renderer_keeps_best_rendered_fallback(self) -> None:
        class _FakeAgent:
            def __init__(self) -> None:
                self.config = LLMConfig(
                    provider="gemini",
                    base_url="https://example.invalid/v1",
                    api_key="test",
                    model="gemini-3.5-flash-lite",
                )

            def generate_scene_code(self, topic: str, extra_context: str | None = None) -> str:
                return CONTAINED_SCENE

            def repair_scene_code(self, topic: str, broken_code: str, error_feedback: str) -> str:
                return "def broken(:"

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            with patch(
                "renderer.inspect_video_keyframes",
                return_value=VisualQAResult(passed=False, issues=["Minor margin note"], suggested_fix="Shift left"),
            ):
                res = render_with_self_healing(
                    topic="Fallback test",
                    agent=_FakeAgent(),
                    output_dir=out_dir,
                    output_name="fallback_clip",
                    max_attempts=2,
                    enable_layout_guard=True,
                    enable_visual_qa=True,
                )

            self.assertTrue(res.success)
            self.assertTrue(res.used_fallback)
            self.assertIsNotNone(res.mp4_path)
            mp4 = Path(res.mp4_path)
            self.assertTrue(mp4.exists())
            meta = probe_mp4(mp4)
            self.assertGreater(float(meta["duration"]), 0.0)

    def test_curriculum_judge_and_four_section_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mp4 = tmp_path / "dummy.mp4"
            mp4.write_bytes(b"fake-mp4")

            def _fake_sheet(_mp4: Path, out_png: Path) -> Path:
                out_png.write_bytes(b"\x89PNG\r\n\x1a\n")
                return out_png

            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = MagicMock(
                choices=[
                    MagicMock(
                        message=MagicMock(
                            content=json.dumps(
                                {
                                    "curriculum_alignment": 5,
                                    "grade_appropriateness": 4,
                                    "visual_pedagogy": 5,
                                    "grounded_concepts": ["Vertex formula"],
                                    "gaps": [],
                                }
                            )
                        )
                    )
                ]
            )
            with patch("judge.extract_contact_sheet", side_effect=_fake_sheet):
                score = evaluate_curriculum_alignment(
                    mp4,
                    topic="Parabola Vertex",
                    grade="9",
                    subject="math",
                    expected_concepts=["Vertex formula"],
                    reference_excerpt="Vertex at x = -b/(2a).",
                    client=mock_client,
                )
            self.assertEqual(score.overall, 4.67)

            out_md = tmp_path / "ALL_SECTIONS.md"
            mani = {
                "count": 1,
                "provider": "gemini",
                "coder_model": "gemini-3.5-flash-lite",
                "pass_at_1_rate": 1.0,
                "exec_success_rate": 1.0,
                "version_conflict_rate": 0.0,
                "avg_coverage_score": 1.0,
                "avg_alignment_score": 4.5,
                "prism_totals": {"overlap": 0, "out_of_bounds": 0, "leakage": 0},
                "results": [],
            }
            teb = {
                "count": 1,
                "provider": "gemini",
                "planner_model": "gemini-4-hydrogen",
                "coder_model": "gemini-3.5-flash-lite",
                "lesson_success_rate": 1.0,
                "avg_teb_overall": 4.4,
                "avg_eduvis_overall": 4.3,
                "avg_axes": {
                    "accuracy": 5.0,
                    "depth": 4.0,
                    "logical_flow": 4.0,
                    "visual_relevance": 5.0,
                    "element_layout": 4.0,
                    "eduvis_clarity": 4.0,
                    "eduvis_scaffolding": 5.0,
                },
                "prism_totals": {"overlap": 0, "out_of_bounds": 0, "leakage": 0},
                "results": [],
            }
            rag_ret = {
                "top_k": 3,
                "count": 2,
                "hit_at_1": 1.0,
                "recall_at_3": 1.0,
                "mrr": 1.0,
                "by_grade": {"9": {"count": 2, "hit_at_1": 1.0, "recall_at_3": 1.0, "mrr": 1.0}},
                "results": [],
            }
            rag_abl = {
                "count": 1,
                "planner_model": "gemini-4-hydrogen",
                "coder_model": "gemini-3.5-flash-lite",
                "rag_on_avg": {
                    "curriculum_overall": 4.67,
                    "curriculum_alignment": 5.0,
                    "grade_appropriateness": 4.5,
                    "visual_pedagogy": 4.5,
                    "teb_overall": 4.6,
                },
                "rag_off_avg": {
                    "curriculum_overall": 4.0,
                    "curriculum_alignment": 4.0,
                    "grade_appropriateness": 4.0,
                    "visual_pedagogy": 4.0,
                    "teb_overall": 4.0,
                },
                "avg_delta": {
                    "curriculum_overall": 0.67,
                    "curriculum_alignment": 1.0,
                    "grade_appropriateness": 0.5,
                    "visual_pedagogy": 0.5,
                    "teb_overall": 0.6,
                },
                "results": [],
            }
            write_benchmark_markdown(
                mani,
                teb,
                report_path=out_md,
                rag_retrieval_summary=rag_ret,
                rag_ablation_summary=rag_abl,
            )
            txt = out_md.read_text(encoding="utf-8")
            self.assertIn("ManiBench & PRISM", txt)
            self.assertIn("TheoremExplainBench (TEB)", txt)
            self.assertIn("Grade 9–12 Curriculum RAG Retrieval Benchmark", txt)
            self.assertIn("Grade 9–12 Curriculum RAG-ON vs. RAG-OFF Video Ablation", txt)

    def test_parse_first_json_object_ignores_trailing_extra_data(self) -> None:
        raw = '```json\n{"accuracy": 5, "nested": {"ok": true}}\n```\n}\nExtra commentary trailing'
        parsed = parse_first_json_object(raw)
        self.assertEqual(parsed, {"accuracy": 5, "nested": {"ok": True}})

        direct = '{"a": 1} extra trailing text'
        self.assertEqual(parse_first_json_object(direct), {"a": 1})

    def test_call_vision_json_fallback_and_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mp4 = tmp_path / "dummy.mp4"
            mp4.write_bytes(b"fake-mp4")

            def _fake_sheet(_mp4: Path, out_png: Path) -> Path:
                out_png.write_bytes(b"\x89PNG\r\n\x1a\n")
                return out_png

            fake_resp = MagicMock()
            fake_resp.status_code = 400
            fake_resp.headers = {}
            bad_req = BadRequestError(
                "json_schema unsupported",
                response=fake_resp,
                body=None,
            )
            mock_client = MagicMock()
            mock_client.chat.completions.create.side_effect = [
                bad_req,
                MagicMock(choices=[MagicMock(message=MagicMock(content="not json at all"))]),
                MagicMock(
                    choices=[
                        MagicMock(
                            message=MagicMock(
                                content='{"alignment_score": 4.5, "matched_events": [], "missing_events": [], "rationale": "ok"} trailing'
                            )
                        )
                    ]
                ),
            ]
            with patch("judge.extract_contact_sheet", side_effect=_fake_sheet):
                data = _call_vision_json(
                    mp4,
                    "Grade prompt",
                    client=mock_client,
                    schema_model=ManiBenchAlignmentScore,
                    max_retries=3,
                )

            self.assertEqual(data["alignment_score"], 4.5)
            self.assertEqual(mock_client.chat.completions.create.call_count, 3)
            first_fmt = mock_client.chat.completions.create.call_args_list[0].kwargs["response_format"]
            second_fmt = mock_client.chat.completions.create.call_args_list[1].kwargs["response_format"]
            self.assertEqual(first_fmt["type"], "json_schema")
            self.assertEqual(second_fmt["type"], "json_object")

    def test_markdown_shows_judged_count_and_judge_error_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_md = Path(tmp) / "TEB_JUDGE_ERR.md"
            teb = {
                "count": 2,
                "judged_count": 1,
                "provider": "gemini",
                "planner_model": "gemini-3.5-flash-lite",
                "coder_model": "gemini-3.5-flash-lite",
                "lesson_success_rate": 1.0,
                "avg_teb_overall": 5.0,
                "avg_eduvis_overall": 5.0,
                "avg_axes": {
                    "accuracy": 5.0,
                    "depth": 5.0,
                    "logical_flow": 5.0,
                    "visual_relevance": 5.0,
                    "element_layout": 5.0,
                    "eduvis_clarity": 5.0,
                    "eduvis_scaffolding": 5.0,
                },
                "prism_totals": {"overlap": 0, "out_of_bounds": 0, "leakage": 0},
                "results": [
                    {
                        "uid": "t1",
                        "subject": "math",
                        "theorem": "Clean",
                        "scenes_passed": 4,
                        "scenes_total": 4,
                        "video_duration_seconds": 30.0,
                        "judge_failed": False,
                        "retrieved_chunks": [],
                        "mp4_path": "t1.mp4",
                        "scores": {
                            "accuracy": 5.0,
                            "depth": 5.0,
                            "logical_flow": 5.0,
                            "visual_relevance": 5.0,
                            "element_layout": 5.0,
                            "eduvis_clarity": 5.0,
                            "eduvis_scaffolding": 5.0,
                            "teb_overall": 5.0,
                            "eduvis_overall": 5.0,
                        },
                    },
                    {
                        "uid": "t2",
                        "subject": "math",
                        "theorem": "Broken Judge",
                        "scenes_passed": 4,
                        "scenes_total": 4,
                        "video_duration_seconds": 30.0,
                        "judge_failed": True,
                        "retrieved_chunks": [],
                        "mp4_path": "t2.mp4",
                        "scores": {
                            "accuracy": 0.0,
                            "depth": 0.0,
                            "logical_flow": 0.0,
                            "visual_relevance": 0.0,
                            "element_layout": 0.0,
                            "eduvis_clarity": 0.0,
                            "eduvis_scaffolding": 0.0,
                            "teb_overall": 0.0,
                            "eduvis_overall": 0.0,
                            "weaknesses": ["Judge error: bad json"],
                        },
                    },
                ],
            }
            write_benchmark_markdown(None, teb, report_path=out_md)
            txt = out_md.read_text(encoding="utf-8")
            self.assertIn("Judged: 1/2", txt)
            self.assertIn("Judge Error", txt)

    def test_resolve_judge_config_and_partial_scene_not_success(self) -> None:
        from benchmark import _render_lesson_video
        from judge import resolve_judge_config
        from schemas import LessonPlan

        jcfg = resolve_judge_config()
        self.assertEqual(jcfg["model"], "gemini-2.5-pro")
        self.assertFalse(jcfg["cross_family"])

        cross = resolve_judge_config(model="gpt-4o")
        self.assertTrue(cross["cross_family"])

        plan = LessonPlan(
            topic="Gamma Decay",
            target_grade="10",
            scenes=[
                SceneSpec(
                    scene_number=i,
                    scene_title=f"Scene {i}",
                    visual_instructions="Draw nucleus and energy transition cleanly.",
                    caption_summary=f"Step {i} summary",
                )
                for i in range(1, 4)
            ],
        )

        class FakePlanner:
            def plan_lesson(self, **kwargs: object) -> LessonPlan:
                return plan

        class FakeCoder:
            pass

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mp4 = tmp_path / "ok.mp4"
            mp4.write_bytes(b"mp4")
            side_effects = [
                RenderResult(
                    success=True,
                    topic="s1",
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    mp4_path=str(mp4),
                    attempts=1,
                    duration_seconds=1.0,
                ),
                RenderResult(
                    success=False,
                    topic="s2",
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    mp4_path=None,
                    attempts=3,
                    duration_seconds=2.0,
                ),
                RenderResult(
                    success=True,
                    topic="s3",
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    mp4_path=str(mp4),
                    attempts=1,
                    duration_seconds=1.0,
                ),
            ]
            with patch("benchmark.render_with_self_healing", side_effect=side_effects):
                info = _render_lesson_video(
                    uid="partial_test",
                    topic_prompt="Gamma Decay",
                    subject="physics",
                    grade="10",
                    planner=FakePlanner(),
                    coder=FakeCoder(),
                    out_dir=tmp_path,
                    curriculum_ctx=None,
                    template_ctx=None,
                    use_rag=False,
                    enable_tts=False,
                )
            self.assertFalse(info["success"])
            self.assertTrue(info["partial_success"])
            self.assertEqual(info["scenes_passed"], 2)
            self.assertEqual(info["scenes_total"], 3)


if __name__ == "__main__":
    unittest.main()
