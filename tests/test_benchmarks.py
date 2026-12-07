"""Unit tests for PRISM layout leakage guard, benchmark judges, and report writer."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from benchmark import write_benchmark_markdown
from judge import (
    compute_manibench_coverage,
    detect_version_conflicts,
    evaluate_manibench_alignment,
    evaluate_teb_video,
)
from layout_guard import build_instrumented_runner, load_layout_report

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


if __name__ == "__main__":
    unittest.main()
