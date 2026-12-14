"""Regression tests for P0 layout guard, RAG abstention, VisualQA, and renderer fallback."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dotenv import load_dotenv

import db
from embeddings import embed_text
from layout_guard import build_instrumented_runner, load_layout_report

load_dotenv()


def _run_guarded_scene(
    tmp_path: Path,
    scene_code: str,
    scene_badge: str | None = None,
) -> dict:
    scene_path = tmp_path / "scene.py"
    runner_path = tmp_path / "runner.py"
    report_path = tmp_path / "layout_report.json"
    scene_path.write_text(scene_code, encoding="utf-8")
    runner_path.write_text(
        build_instrumented_runner(scene_path, report_path, scene_badge=scene_badge),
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
            str(tmp_path / "media"),
            str(runner_path),
            "GuardedGeneratedScene",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Manim failed: {proc.stderr}")
    return load_layout_report(report_path)


class TestLayoutGuardGeometryAndOcclusion(unittest.TestCase):
    def test_z_order_occlusion_flagged_and_foreground_text_passes(self) -> None:
        occluded = """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        lbl = Text("Nucleus (A*)", font_size=24).move_to(ORIGIN)
        cover = Circle(radius=1.2, color=YELLOW, fill_color=YELLOW, fill_opacity=0.95).move_to(ORIGIN)
        self.add(lbl, cover)
        self.wait(0.1)
"""
        clean = """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        cover = Circle(radius=1.2, color=YELLOW, fill_color=YELLOW, fill_opacity=0.95).move_to(ORIGIN)
        lbl = Text("Nucleus (A*)", font_size=24, color=BLACK).move_to(ORIGIN)
        self.add(cover, lbl)
        self.wait(0.1)
"""
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            bad = _run_guarded_scene(Path(tmp1), occluded)
            self.assertGreaterEqual(bad["prism_counts"]["occlusion"], 1)
            self.assertTrue(any("Occluded Text" in v for v in bad["violations"]))

            good = _run_guarded_scene(Path(tmp2), clean)
            self.assertEqual(good["violations"], [])

    def test_arrow_piercing_title_flagged(self) -> None:
        scene = """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Ion Exchange Mechanism", font_size=28).to_edge(UP, buff=0.35)
        arrow = Arrow([0, 3.8, 0], [0, 1.5, 0], color=BLUE)
        self.add(title, arrow)
        self.wait(0.1)
"""
        with tempfile.TemporaryDirectory() as tmp:
            rep = _run_guarded_scene(Path(tmp), scene)
            self.assertGreaterEqual(rep["prism_counts"]["shape_overlap"], 1)
            self.assertTrue(any("Geometry collision" in v for v in rep["violations"]))

    def test_circle_rim_overlap_flagged(self) -> None:
        scene = """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        nuc = Circle(radius=0.8, color=YELLOW).move_to(ORIGIN)
        lbl = Text("Nucleus (X*)", font_size=24).move_to([0, -0.8, 0])
        self.add(nuc, lbl)
        self.wait(0.1)
"""
        with tempfile.TemporaryDirectory() as tmp:
            rep = _run_guarded_scene(Path(tmp), scene)
            self.assertGreaterEqual(rep["prism_counts"]["shape_overlap"], 1)
            self.assertTrue(any("Circle border" in v for v in rep["violations"]))

    def test_badge_collision_flagged(self) -> None:
        scene = """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        lbl = Text("Top Right Overlap", font_size=24).to_corner(UR, buff=0.2)
        self.add(lbl)
        self.wait(0.1)
"""
        with tempfile.TemporaryDirectory() as tmp:
            rep = _run_guarded_scene(Path(tmp), scene, scene_badge="1 / 3")
            self.assertGreaterEqual(rep["prism_counts"]["overlap"], 1)
            self.assertTrue(any("scene badge" in v for v in rep["violations"]))

    def test_clean_diagram_passes(self) -> None:
        scene = """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Clean Diagram", font_size=28).to_edge(UP, buff=0.35)
        box = Rectangle(width=4.0, height=1.5, color=BLUE).move_to([-2.2, 0.0, 0])
        box_lbl = Text("Resin Bed", font_size=22).move_to(box.get_center())
        nuc = Circle(radius=0.7, color=YELLOW).move_to([2.2, 0.2, 0])
        nuc_lbl = Text("Nucleus", font_size=20).next_to(nuc, DOWN, buff=0.25)
        arr = Arrow([-0.1, 0.0, 0], [1.3, 0.2, 0], color=ORANGE)
        cap = Text("Clean non-overlapping spacing.", font_size=22).to_edge(DOWN, buff=0.3)
        self.add(title, box, box_lbl, nuc, nuc_lbl, arr, cap)
        self.wait(0.1)
"""
        with tempfile.TemporaryDirectory() as tmp:
            rep = _run_guarded_scene(Path(tmp), scene, scene_badge="2 / 3")
            self.assertEqual(rep["violations"], [])


class TestRAGThresholdAndLexicalQuery(unittest.TestCase):
    def test_build_or_tsquery_sanitizes_and_or_joins(self) -> None:
        self.assertEqual(
            db._build_or_tsquery("Explain sin(2θ) + cos²(θ) double angle!"),
            "sin | cos | double | angle",
        )
        self.assertEqual(db._build_or_tsquery("the and of in"), "")
        self.assertEqual(db._build_or_tsquery("?!@#$"), "")

    def test_in_domain_retrieves_and_out_of_domain_abstains(self) -> None:
        gamma_q = "Explain the emission of Gamma Rays (gamma decay from an excited atomic nucleus)"
        gamma_vec = embed_text(f"physics grade 10: {gamma_q}")
        gamma_hits = db.search_curriculum(
            query=gamma_q,
            query_embedding=gamma_vec,
            subject="physics",
            grade="10",
            top_k=3,
        )
        self.assertTrue(gamma_hits, "Expected OpenStax nuclear physics hits for Gamma Rays")
        self.assertGreaterEqual(gamma_hits[0].cosine_sim, db.DEFAULT_MIN_COSINE_SIM)

        ion_q = "Explain the removal of permanent hardness of water by the ion exchange method"
        ion_vec = embed_text(f"chemistry grade 10: {ion_q}")
        ion_hits = db.search_curriculum(
            query=ion_q,
            query_embedding=ion_vec,
            subject="chemistry",
            grade="10",
            top_k=3,
        )
        self.assertEqual(ion_hits, [], "Out-of-corpus Ion Exchange query should abstain")

        bread_q = "how to bake sourdough bread fermentation oven spring"
        bread_vec = embed_text(f"chemistry grade 10: {bread_q}")
        bread_hits = db.search_curriculum(
            query=bread_q,
            query_embedding=bread_vec,
            subject="chemistry",
            grade="10",
            top_k=3,
        )
        self.assertEqual(bread_hits, [], "Out-of-corpus sourdough query should abstain")


class TestVisualQAAndRendererHardening(unittest.TestCase):
    def test_contact_sheet_1280x720_and_fail_closed_on_error(self) -> None:
        import struct
        from agent import LLMConfig
        from renderer import render_with_self_healing
        from visual_qa import extract_contact_sheet, inspect_video_keyframes

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mp4 = tmp_path / "clip.mp4"
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=#0F172A:s=854x480:r=15:d=1.2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(mp4),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            sheet = tmp_path / "sheet.png"
            extract_contact_sheet(mp4, sheet)
            raw = sheet.read_bytes()
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
            width, height = struct.unpack(">II", raw[16:24])
            self.assertEqual((width, height), (1280, 720))

            class BrokenCompletions:
                def create(self, **kwargs: object) -> object:
                    raise RuntimeError("simulated vision outage")

            broken_client = type(
                "Client", (), {"chat": type("Chat", (), {"completions": BrokenCompletions()})()}
            )()
            res = inspect_video_keyframes(
                mp4, topic="Test", client=broken_client, contact_sheet_path=sheet
            )
            self.assertFalse(res.passed)
            self.assertTrue(any("simulated vision outage" in i for i in res.issues))

            class FakeAgent:
                def __init__(self) -> None:
                    self.config = LLMConfig(
                        provider="gemini",
                        base_url="https://example.invalid/v1",
                        api_key="test",
                        model="gemini-3.5-flash-lite",
                    )

                def generate_scene_code(self, topic: str, extra_context: str | None = None) -> str:
                    return (
                        "from manim import *\n"
                        "class GeneratedScene(Scene):\n"
                        "    def construct(self):\n"
                        "        t = Text('Clean', font_size=24).move_to(ORIGIN)\n"
                        "        self.add(t)\n"
                        "        self.wait(0.1)\n"
                    )

                def repair_scene_code(self, topic: str, broken_code: str, error_feedback: str) -> str:
                    return self.generate_scene_code(topic)

            from unittest.mock import patch
            from visual_qa import VisualQAResult

            with patch(
                "renderer.inspect_video_keyframes",
                return_value=VisualQAResult(passed=False, issues=["Forced QA fail"], suggested_fix="Adjust"),
            ):
                render_res = render_with_self_healing(
                    topic="QA fail fallback mark",
                    agent=FakeAgent(),
                    output_dir=tmp_path / "out",
                    output_name="qa_fail",
                    max_attempts=2,
                    enable_layout_guard=True,
                    enable_visual_qa=True,
                )
            self.assertTrue(render_res.success)
            self.assertFalse(render_res.visual_qa_passed)
            self.assertTrue(render_res.used_fallback)
