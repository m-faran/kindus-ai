"""Unit tests for OpenStax CNXML converter, noise filtering, and incremental RAG ingestion."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from embeddings import EMBEDDING_DIM, embed_text, resolve_embedding_config
from fetch_openstax import (
    OPENSTAX_BOOKS,
    OpenStaxBookSpec,
    convert_openstax_book,
    parse_cnxml_module,
    parse_collection_modules,
)
from ingest import compute_chunk_hash, load_all_curriculum_chunks, run_ingest

SAMPLE_CNXML = """<?xml version="1.0"?>
<document xmlns="http://cnx.rice.edu/cnxml" xmlns:m="http://www.w3.org/1998/Math/MathML">
  <title>Newton's Second Law of Motion</title>
  <content>
    <note class="os-teacher">
      <title>Teacher Support</title>
      <para>Ask students to push a heavy box in class.</para>
    </note>
    <para id="intro">
      Net force equals mass times acceleration:
      <m:math><m:mi>F</m:mi><m:mo>=</m:mo><m:mi>m</m:mi><m:mi>a</m:mi></m:math>,
      so acceleration is
      <m:math><m:mfrac><m:mi>F</m:mi><m:mi>m</m:mi></m:mfrac></m:math>
      and kinetic energy scales as <m:math><m:msup><m:mi>v</m:mi><m:mn>2</m:mn></m:msup></m:math>.
    </para>
    <section>
      <title>Section Key Terms</title>
      <para>Force, mass, net force.</para>
    </section>
    <section>
      <title>Mass and Acceleration</title>
      <para>Doubling the net force on a fixed mass doubles its acceleration vector.</para>
      <example>
        <para>A 2 kg cart pushed with 6 N accelerates at 3 m/s^2.</para>
      </example>
    </section>
    <section class="summary">
      <title>Section Summary</title>
      <para>Acceleration is directly proportional to net force and inversely proportional to mass.</para>
    </section>
    <section class="multiple-choice">
      <title>Test Prep Multiple Choice</title>
      <exercise class="os-exercise"><problem><para>Multiple choice quiz question 1.</para></problem></exercise>
    </section>
    <section class="section-exercises">
      <title>Practice Homework</title>
      <exercise><problem><para>Homework problem 42.</para></problem></exercise>
    </section>
    <glossary><definition><term>Force</term><meaning>Push or pull.</meaning></definition></glossary>
  </content>
</document>
"""

SAMPLE_COLLECTION = """<?xml version="1.0"?>
<col:collection xmlns="http://cnx.rice.edu/collxml" xmlns:md="http://cnx.rice.edu/mdml" xmlns:col="http://cnx.rice.edu/collxml">
  <col:content>
    <col:subcollection>
      <md:title>Preface</md:title>
      <col:content><col:module document="m00001"/></col:content>
    </col:subcollection>
    <col:subcollection>
      <md:title>Forces and Motion</md:title>
      <col:content>
        <col:module document="m54138"/>
        <col:module document="m54139"/>
      </col:content>
    </col:subcollection>
    <col:subcollection>
      <md:title>Appendix A: Periodic Table</md:title>
      <col:content><col:module document="m99999"/></col:content>
    </col:subcollection>
  </col:content>
</col:collection>
"""


class TestOpenStaxPipeline(unittest.TestCase):
    def test_catalog_has_nine_grade_9_to_12_books(self) -> None:
        self.assertEqual(len(OPENSTAX_BOOKS), 9)
        grades = {b.grade for b in OPENSTAX_BOOKS}
        subjects = {b.subject for b in OPENSTAX_BOOKS}
        self.assertEqual(grades, {"9", "10", "11", "12"})
        self.assertEqual(subjects, {"math", "physics", "chemistry", "biology"})

    def test_cnxml_parser_keeps_concepts_math_and_strips_noise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cnxml_path = Path(tmp) / "index.cnxml"
            cnxml_path.write_text(SAMPLE_CNXML, encoding="utf-8")
            parsed = parse_cnxml_module(cnxml_path)
            self.assertIsNotNone(parsed)
            title, body = parsed
            self.assertEqual(title, "Newton's Second Law of Motion")

            # Kept conceptual & MathML content
            self.assertIn("Net force equals mass times acceleration", body)
            self.assertIn("F = ma", body.replace(" ", "").replace("F=ma", "F = ma") if False else body)
            self.assertIn("(F)/(m)", body)
            self.assertIn("v^2", body)
            self.assertIn("Section Summary", body)
            self.assertIn("Example:", body)

            # Stripped noise
            self.assertNotIn("Teacher Support", body)
            self.assertNotIn("heavy box in class", body)
            self.assertNotIn("Section Key Terms", body)
            self.assertNotIn("Multiple choice quiz question", body)
            self.assertNotIn("Homework problem 42", body)
            self.assertNotIn("Push or pull", body)

    def test_collection_parser_and_book_conversion_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "repo"
            (repo_dir / "collections").mkdir(parents=True)
            (repo_dir / "collections" / "book.collection.xml").write_text(
                SAMPLE_COLLECTION, encoding="utf-8"
            )
            pairs = parse_collection_modules(repo_dir / "collections" / "book.collection.xml")
            self.assertEqual(
                pairs,
                [("Forces and Motion", "m54138"), ("Forces and Motion", "m54139")],
            )

            for mod in ("m54138", "m54139"):
                mod_dir = repo_dir / "modules" / mod
                mod_dir.mkdir(parents=True)
                (mod_dir / "index.cnxml").write_text(SAMPLE_CNXML, encoding="utf-8")

            spec = OpenStaxBookSpec(
                slug="demo-physics",
                repo="osbooks-physics",
                collection_rel="collections/book.collection.xml",
                source_title="Demo OpenStax Physics",
                subject="physics",
                grade="10",
            )
            out_dir = Path(tmp) / "curriculum" / "openstax"
            out_path, mod_count, _ = convert_openstax_book(spec, repo_dir, out_dir)
            self.assertTrue(out_path.exists())
            self.assertEqual(mod_count, 2)

            loaded = load_all_curriculum_chunks(Path(tmp) / "curriculum")
            self.assertEqual(len(loaded), 2)
            headings = [c["section_heading"] for c in loaded]
            self.assertEqual(len(set(headings)), 2)

    def test_incremental_ingest_skips_unchanged_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            curr_dir = Path(tmp) / "curr"
            sub_dir = curr_dir / "openstax"
            sub_dir.mkdir(parents=True)
            md_file = sub_dir / "sample.md"
            md_file.write_text(
                "source_title: Sample Book\nsubject: physics\ngrade: 10\n\n"
                "## Chapter 1 — Kinematics\n\nVelocity is the derivative of position.\n\n"
                "## Chapter 2 — Dynamics\n\nForce causes mass to accelerate.\n",
                encoding="utf-8",
            )
            chunks = load_all_curriculum_chunks(curr_dir)
            existing = {
                (chunks[0]["source_title"], chunks[0]["section_heading"], chunks[0]["grade"]): compute_chunk_hash(chunks[0]),
                (chunks[1]["source_title"], chunks[1]["section_heading"], chunks[1]["grade"]): "stale-hash",
            }

            with (
                patch("ingest.init_db"),
                patch("ingest.get_existing_curriculum_hashes", return_value=existing),
                patch("ingest.upsert_curriculum_chunks", side_effect=lambda rows: len(rows)) as mock_upsert,
                patch("ingest.upsert_manim_templates", return_value=25),
                patch("ingest.embed_texts", side_effect=lambda texts, **kw: [[0.1] * 768 for _ in texts]) as mock_embed,
            ):
                upserted, tpl_cnt = run_ingest(curr_dir, force=False, batch_size=50)

            self.assertEqual(upserted, 1)
            self.assertEqual(tpl_cnt, 25)
            # 1 call for the 1 changed chunk + 1 call for the 25 templates
            self.assertEqual(mock_embed.call_count, 2)
            self.assertEqual(len(mock_embed.call_args_list[0].args[0]), 1)
            self.assertEqual(mock_upsert.call_count, 1)

    def test_local_onnx_embedding_dimensions(self) -> None:
        cfg = resolve_embedding_config(provider="local")
        self.assertEqual(cfg.provider, "local")
        vec = embed_text("Newton's second law states net force equals mass times acceleration", config=cfg)
        self.assertEqual(len(vec), EMBEDDING_DIM)
        self.assertIsInstance(vec[0], float)


if __name__ == "__main__":
    unittest.main()
