"""Phase 4.5 tests: repair context, layout guard, Visual QA, tiered planner, Grade 9-12 RAG."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from dotenv import load_dotenv
from openai import RateLimitError

import db
from agent import LLMConfig, ManimAgent
from embeddings import embed_text
from layout_guard import build_instrumented_runner, load_layout_violations
from repair_context import (
    build_repair_context,
    extract_error_line_numbers,
    extract_manim_signatures,
    format_numbered_code,
)
from visual_qa import extract_contact_sheet, inspect_video_keyframes

load_dotenv()

OVERLAPPING_SCENE = """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        t1 = Text("First Caption Overlapping", font_size=28).move_to(ORIGIN)
        t2 = Text("Second Caption Overlapping", font_size=28).move_to(ORIGIN)
        self.add(t1, t2)
        self.wait(0.2)
"""

CLEAN_SCENE = """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        t1 = Text("Top Title Clean", font_size=28).to_edge(UP, buff=0.4)
        t2 = Text("Bottom Caption Clean", font_size=24).to_edge(DOWN, buff=0.4)
        self.add(t1, t2)
        self.wait(0.2)
"""


def _make_fake_completion(text: str) -> object:
    msg = type("Msg", (), {"content": text})()
    choice = type("Choice", (), {"message": msg})()
    return type("Resp", (), {"choices": [choice]})()


class TestRepairContext(unittest.TestCase):
    def test_line_extraction_numbering_and_signatures(self) -> None:
        code = "\n".join(f"line_{i}()" for i in range(1, 35))
        code = "from manim import *\naxes = Axes()\n" + code
        tb = 'File "/tmp/scene.py", line 32, in construct\n    axes.plot(x)\nNotImplementedError'
        lines = extract_error_line_numbers(tb)
        self.assertIn(32, lines)

        numbered = format_numbered_code(code, highlight_lines=lines)
        self.assertIn(">> 32:", numbered)
        self.assertIn("   01: from manim import *", numbered)

        sigs = extract_manim_signatures(code, tb)
        self.assertIn("Axes.plot", sigs)
        self.assertIn("Axes(", sigs)

        ctx = build_repair_context(code, tb)
        self.assertIn("Live Manim Community API Signatures", ctx)
        self.assertIn(">> 32:", ctx)

    def test_updater_hint_and_symbol_highlighting(self) -> None:
        broken = (
            "from manim import *\n"
            "class GeneratedScene(Scene):\n"
            "    def construct(self):\n"
            "        def update_trail(mob, dt):\n"
            "            pass\n"
            "        self.add_updater(update_trail)\n"
        )
        tb = (
            "site-packages/manim/scene/scene.py:443 in update_self\n"
            "TypeError: GeneratedScene.construct.<locals>.update_trail() "
            "missing 1 required positional argument: 'dt'"
        )
        ctx = build_repair_context(broken, tb)
        self.assertIn("Manim Updater Hint", ctx)
        self.assertIn(">> 04:", ctx)
        self.assertIn(">> 06:", ctx)


class TestProgrammaticLayoutGuard(unittest.TestCase):
    def _run_guarded(self, scene_code: str) -> list[str]:
        with tempfile.TemporaryDirectory(prefix="kindus_lg_test_") as tmp:
            tmp_path = Path(tmp)
            scene_file = tmp_path / "scene.py"
            report_file = tmp_path / "layout_report.json"
            runner_file = tmp_path / "_runner_scene.py"
            media_dir = tmp_path / "media"

            scene_file.write_text(scene_code, encoding="utf-8")
            runner_file.write_text(
                build_instrumented_runner(scene_file, report_file),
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
                    str(runner_file),
                    "GuardedGeneratedScene",
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            return load_layout_violations(report_file)

    def test_detects_overlapping_text_and_passes_clean_layout(self) -> None:
        bad_violations = self._run_guarded(OVERLAPPING_SCENE)
        self.assertTrue(bad_violations, "Expected overlap violation to be detected")
        self.assertTrue(any("Overlapping Text" in v for v in bad_violations))

        clean_violations = self._run_guarded(CLEAN_SCENE)
        self.assertEqual(clean_violations, [])


class TestVisualQA(unittest.TestCase):
    def test_contact_sheet_and_mocked_vision_rejection(self) -> None:
        sample_mp4 = Path("output/videos/741362addef9.mp4")
        if not sample_mp4.exists():
            sample_mp4 = next(Path("output").glob("**/*.mp4"))

        with tempfile.TemporaryDirectory(prefix="kindus_vqa_test_") as tmp:
            sheet_png = Path(tmp) / "sheet.png"
            out = extract_contact_sheet(sample_mp4, sheet_png)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 5000)

            rejected_json = json.dumps(
                {
                    "passed": False,
                    "issues": ["Bottom caption overlaps axis label"],
                    "suggested_fix": "FadeOut old caption and shift axes UP * 0.2",
                }
            )

            class FakeCompletions:
                def create(self, **kwargs: object) -> object:
                    return _make_fake_completion(rejected_json)

            fake_client = type(
                "Client", (), {"chat": type("Chat", (), {"completions": FakeCompletions()})()}
            )()
            res = inspect_video_keyframes(
                sample_mp4, topic="Newton Second Law", client=fake_client
            )
            self.assertFalse(res.passed)
            self.assertEqual(res.issues, ["Bottom caption overlaps axis label"])
            self.assertIn("FadeOut", res.suggested_fix)


class TestTieredPlannerFallback(unittest.TestCase):
    def test_planner_falls_back_to_coder_on_rate_limit(self) -> None:
        plan_json = json.dumps(
            {
                "topic": "Newton Second Law",
                "target_grade": "10",
                "style_guide": {
                    "primary_color": "BLUE",
                    "secondary_color": "YELLOW",
                    "accent_color": "ORANGE",
                    "muted_color": "GRAY_B",
                    "font_family": "Sans",
                    "title_font_size": 32,
                    "caption_font_size": 22,
                    "notation_conventions": ["F = ma"],
                },
                "scenes": [
                    {
                        "scene_number": i,
                        "scene_title": f"Step {i}",
                        "visual_instructions": "Draw clean non-overlapping shapes inside frame bounds.",
                        "caption_summary": f"Step {i} takeaway",
                        "recommended_primitives": ["Square", "Arrow", "Text"],
                    }
                    for i in range(1, 4)
                ],
            }
        )
        seen_models: list[str] = []

        class FallbackCompletions:
            def create(self, **kwargs: object) -> object:
                model = str(kwargs["model"])
                seen_models.append(model)
                if model == "gemini-4-hydrogen":
                    resp = MagicMock()
                    resp.status_code = 429
                    resp.headers = {}
                    raise RateLimitError("rate limited", response=resp, body=None)
                return _make_fake_completion(plan_json)

        fake_client = type(
            "Client", (), {"chat": type("Chat", (), {"completions": FallbackCompletions()})()}
        )()
        cfg = LLMConfig(
            provider="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="test-key",
            model="gemini-3.5-flash-lite",
            planner_model="gemini-4-hydrogen",
        )
        agent = ManimAgent(cfg, client=fake_client)
        with patch("agent.time.sleep"):
            plan = agent.plan_lesson("Newton Second Law", subject="physics", grade="10")

        self.assertIn("gemini-4-hydrogen", seen_models)
        self.assertIn("gemini-3.5-flash-lite", seen_models)
        self.assertEqual(plan.style_guide.primary_color, "BLUE")
        self.assertEqual(len(plan.scenes), 3)


class TestExpandedGrade9To12Curriculum(unittest.TestCase):
    def test_grade_12_calculus_grade_10_chem_grade_11_physics(self) -> None:
        calc_vec = embed_text("Fundamental Theorem of Calculus derivative integral")
        calc_chunks = db.search_curriculum(
            "Fundamental Theorem of Calculus", calc_vec, subject="math", grade="12", top_k=2
        )
        self.assertTrue(calc_chunks)
        self.assertEqual(calc_chunks[0].grade, "12")
        self.assertIn("calculus", calc_chunks[0].source_title.lower())

        chem_vec = embed_text("Ionic vs covalent bonding electrons")
        chem_chunks = db.search_curriculum(
            "Ionic vs covalent bonding", chem_vec, subject="chemistry", grade="10", top_k=2
        )
        self.assertTrue(chem_chunks)
        self.assertEqual(chem_chunks[0].subject, "chemistry")

        phys_vec = embed_text("Centripetal acceleration circular motion")
        phys_chunks = db.search_curriculum(
            "Centripetal acceleration", phys_vec, subject="physics", grade="10", top_k=2
        )
        self.assertTrue(phys_chunks)
        self.assertEqual(phys_chunks[0].subject, "physics")
        self.assertIn(
            "centripetal",
            (phys_chunks[0].section_heading + " " + phys_chunks[0].content).lower(),
        )

        bio_vec = embed_text("Cellular respiration ATP mitochondria")
        bio_chunks = db.search_curriculum(
            "Cellular respiration ATP", bio_vec, subject="biology", grade="11", top_k=2
        )
        self.assertTrue(bio_chunks)
        self.assertEqual(bio_chunks[0].grade, "11")
        self.assertEqual(bio_chunks[0].subject, "biology")


if __name__ == "__main__":
    unittest.main()
