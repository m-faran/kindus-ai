"""Phase 4 unit and live PostgreSQL + pgvector RAG tests."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from dotenv import load_dotenv

import db
from embeddings import embed_text
from ingest import load_all_curriculum_chunks
from schemas import LessonStatusResponse, SceneProgress
from templates.seed_templates import MANIM_TEMPLATES
from validator import validate_manim_code

load_dotenv()


class TestCurriculumAndTemplates(unittest.TestCase):
    def test_all_25_templates_pass_ast_validation(self) -> None:
        self.assertEqual(len(MANIM_TEMPLATES), 25)
        for tpl in MANIM_TEMPLATES:
            res = validate_manim_code(tpl["code"])
            self.assertTrue(
                res.valid,
                msg=f"Template '{tpl['name']}' failed AST validation: {res.errors}",
            )

    def test_markdown_chunker_loads_all_chapters(self) -> None:
        chunks = load_all_curriculum_chunks()
        self.assertGreaterEqual(len(chunks), 20)
        subjects = {c["subject"] for c in chunks}
        grades = {c["grade"] for c in chunks}
        self.assertIn("math", subjects)
        self.assertIn("physics", subjects)
        self.assertTrue({"9", "10", "11"}.issubset(grades))


class TestPostgresHybridRAG(unittest.TestCase):
    def test_quadratic_vertex_grade9_retrieval(self) -> None:
        vec = embed_text("Quadratic vertex parabola minimum")
        chunks = db.search_curriculum(
            query="Quadratic vertex",
            query_embedding=vec,
            subject="math",
            grade="9",
            top_k=3,
        )
        self.assertTrue(chunks, "Expected Grade 9 curriculum chunks")
        self.assertEqual(chunks[0].grade, "9")
        self.assertIn(
            "vertex",
            (chunks[0].section_heading + " " + chunks[0].content).lower(),
        )

        templates = db.search_templates(
            query="Quadratic vertex parabola coordinate axes",
            query_embedding=vec,
            top_k=2,
        )
        self.assertTrue(templates)
        self.assertIn("coordinate_axes_parabola", [t.name for t in templates])

    def test_alternating_current_grade10_retrieval(self) -> None:
        vec = embed_text("What is Alternating Current (AC)?")
        chunks = db.search_curriculum(
            query="Alternating Current AC",
            query_embedding=vec,
            subject="physics",
            grade=None,
            top_k=3,
        )
        self.assertTrue(chunks)
        self.assertEqual(chunks[0].subject, "physics")
        self.assertIn(
            "alternating current",
            (chunks[0].section_heading + " " + chunks[0].content).lower(),
        )

        templates = db.search_templates(
            query="Alternating Current sine wave oscillating electrons",
            query_embedding=vec,
            top_k=2,
        )
        self.assertTrue(templates)
        self.assertIn("ac_circuit_sine_wave", [t.name for t in templates])

    def test_jobs_persistence_roundtrip(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        synthetic = LessonStatusResponse(
            job_id="test_phase4_job",
            topic="Synthetic Test Topic",
            subject="physics",
            grade="10",
            provider="gemini",
            model="gemini-3.5-flash-lite",
            status="completed",
            created_at=now,
            updated_at=now,
            scenes=[
                SceneProgress(
                    scene_number=1,
                    scene_title="Setup",
                    caption_summary="Test caption",
                    status="completed",
                    attempts=1,
                    duration_seconds=4.5,
                )
            ],
            retrieved_sources=["OpenStax Physics — Newton's Second Law (grade 10)"],
            used_templates=["newton_force_mass_boxes"],
            video_url="/videos/test_phase4_job.mp4",
            duration_seconds=12.3,
        )
        try:
            db.save_job(synthetic)
            loaded = db.get_job("test_phase4_job")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.topic, "Synthetic Test Topic")
            self.assertEqual(loaded.used_templates, ["newton_force_mass_boxes"])
            self.assertEqual(len(loaded.scenes), 1)
            all_jobs = db.list_jobs(limit=20)
            self.assertTrue(any(j.job_id == "test_phase4_job" for j in all_jobs))
        finally:
            with db.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM jobs WHERE job_id = %s;", ("test_phase4_job",))
                conn.commit()


if __name__ == "__main__":
    unittest.main()
