"""Unit tests for OpenStax CNXML conversion, collection filtering, and markdown ingestion."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from fetch_openstax import (
    OpenStaxBookSpec,
    convert_openstax_book,
    parse_cnxml_module,
    parse_collection_modules,
)
from ingest import compute_chunk_hash, count_bge_tokens, load_all_curriculum_chunks, run_ingest

pytestmark = pytest.mark.unit

SAMPLE_CNXML = """<?xml version="1.0"?>
<document xmlns="http://cnx.rice.edu/cnxml" xmlns:m="http://www.w3.org/1998/Math/MathML">
  <title>Newton's Second Law of Motion</title>
  <content>
    <note class="os-teacher">
      <title>Teacher Support</title>
      <para>Ask students to push a heavy box in class.</para>
    </note>
    <figure id="fig-cart"><title>Cart Setup</title></figure>
    <para id="intro">
      Net force equals mass times acceleration (see <link target-id="fig-cart"/>):
      <m:math><m:mi>F</m:mi><m:mo>=</m:mo><m:mi>m</m:mi><m:mi>a</m:mi></m:math>,
      so acceleration is
      <m:math><m:mfrac><m:mi>F</m:mi><m:mi>m</m:mi></m:mfrac></m:math>
      and kinetic energy scales as <m:math><m:msup><m:mi>v</m:mi><m:mn>2</m:mn></m:msup></m:math>.
    </para>
    <para id="deriv">
      <m:math>
        <m:mtable>
          <m:mtr><m:mtd><m:mi>a</m:mi><m:mo>=</m:mo><m:mfrac><m:mi>F</m:mi><m:mi>m</m:mi></m:mfrac></m:mtd></m:mtr>
          <m:mtr><m:mtd><m:mi>F</m:mi><m:mo>=</m:mo><m:mi>m</m:mi><m:mi>a</m:mi></m:mtd></m:mtr>
        </m:mtable>
      </m:math>
    </para>
    <table id="tab-vals">
      <title>Measured Trials</title>
      <tgroup cols="2">
        <thead><row><entry>Mass</entry><entry>Acceleration</entry></row></thead>
        <tbody><row><entry>2 kg</entry><entry>3 m/s^2</entry></row></tbody>
      </tgroup>
    </table>
    <section>
      <title>Section Key Terms</title>
      <para>Force, mass, net force.</para>
    </section>
    <section>
      <title>Mass and Acceleration</title>
      <para>Doubling the net force on a fixed mass doubles its acceleration vector.</para>
      <example>
        <para>A 2 kg cart pushed with 6 N accelerates at 3 m/s^2 along the track across the full setup.</para>
        <para>Verification step: 6 = 2 * 3 holds with excess text beyond six hundred fifty characters to ensure worked examples are never chopped mid-formula: """ + ("delta v equals a delta t. " * 25) + """final_step_marker_ok.</para>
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


def test_cnxml_parser_keeps_concepts_math_and_strips_noise(tmp_path: Path) -> None:
    cnxml_path = tmp_path / "index.cnxml"
    cnxml_path.write_text(SAMPLE_CNXML, encoding="utf-8")
    parsed = parse_cnxml_module(cnxml_path)
    assert parsed is not None
    title, body = parsed
    assert title == "Newton's Second Law of Motion"
    assert "Net force equals mass times acceleration" in body
    assert "(see Figure (Cart Setup))" in body
    assert "(see )" not in body
    assert "| Mass | Acceleration |" in body
    assert "| 2 kg | 3 m/s^2 |" in body
    assert "a = (F)/(m)\nF = ma" in body or "a = (F)/(m)" in body
    assert "(F)/(m)" in body
    assert "v^2" in body
    assert "Section Summary" in body
    assert "Example:" in body
    assert "final_step_marker_ok" in body

    assert "Teacher Support" not in body
    assert "Section Key Terms" not in body
    assert "Multiple choice quiz question" not in body
    assert "Push or pull" not in body


def test_collection_parser_and_book_conversion_roundtrip(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    (repo_dir / "collections").mkdir(parents=True)
    (repo_dir / "collections" / "book.collection.xml").write_text(SAMPLE_COLLECTION, encoding="utf-8")

    pairs = parse_collection_modules(repo_dir / "collections" / "book.collection.xml")
    assert pairs == [("Forces and Motion", "m54138"), ("Forces and Motion", "m54139")]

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
    out_dir = tmp_path / "curriculum" / "openstax"
    out_path, mod_count, _ = convert_openstax_book(spec, repo_dir, out_dir)
    assert out_path.exists()
    assert mod_count == 2

    loaded = load_all_curriculum_chunks(tmp_path / "curriculum")
    assert len(loaded) >= 2
    assert len({c["section_heading"] for c in loaded}) == len(loaded)
    for chunk in loaded:
        assert count_bge_tokens(chunk["content"]) <= 440
        assert not chunk["content"].strip().endswith("### Mass and Acceleration")


def test_incremental_ingest_upserts_only_changed_chunk_payload(tmp_path: Path) -> None:
    curr_dir = tmp_path / "curr" / "openstax"
    curr_dir.mkdir(parents=True)
    (curr_dir / "sample.md").write_text(
        "source_title: Sample Book\nsubject: physics\ngrade: 10\n\n"
        "## Chapter 1 — Kinematics\n\nVelocity is the derivative of position.\n\n"
        "## Chapter 2 — Dynamics\n\nForce causes mass to accelerate.\n",
        encoding="utf-8",
    )
    chunks = load_all_curriculum_chunks(tmp_path / "curr")
    existing = {
        (chunks[0]["source_title"], chunks[0]["section_heading"], chunks[0]["grade"]): compute_chunk_hash(chunks[0]),
        (chunks[1]["source_title"], chunks[1]["section_heading"], chunks[1]["grade"]): "stale-hash",
    }
    captured_rows: list[dict] = []

    def _capture_upsert(rows: list[dict], **kwargs) -> int:
        captured_rows.extend(rows)
        return len(rows)

    captured_pruned: list[set] = []

    def _capture_prune(valid_keys: set, **kwargs) -> int:
        captured_pruned.append(set(valid_keys))
        return 1

    with (
        patch("ingest.init_db"),
        patch("ingest.get_connection"),
        patch("ingest.set_rag_metadata"),
        patch("ingest.prune_stale_curriculum_chunks", side_effect=_capture_prune),
        patch("ingest.get_existing_curriculum_hashes", return_value=existing),
        patch("ingest.upsert_curriculum_chunks", side_effect=_capture_upsert),
        patch("ingest.embed_texts", side_effect=lambda texts, **kw: [[0.1] * 768 for _ in texts]),
    ):
        upserted = run_ingest(tmp_path / "curr", force=False, batch_size=50)

    assert upserted == 1
    assert len(captured_rows) == 1
    assert captured_rows[0]["section_heading"] == "Chapter 2 — Dynamics"
    assert len(captured_pruned) == 1
    assert len(captured_pruned[0]) == 2


def test_token_chunker_avoids_orphaned_trailing_subheadings_and_caps_tokens(tmp_path: Path) -> None:
    md_dir = tmp_path / "curr" / "openstax"
    md_dir.mkdir(parents=True)
    long_para = " ".join(["Kinetic energy equals one half mass times velocity squared."] * 55)
    (md_dir / "tokens.md").write_text(
        "source_title: Token Test\nsubject: physics\ngrade: 10\n\n"
        "## Chapter 1 — Energy\n\n"
        "### Orphan Check Heading\n\n"
        f"{long_para}\n\n"
        "### Empty Tail Only\n",
        encoding="utf-8",
    )
    loaded = load_all_curriculum_chunks(tmp_path / "curr")
    assert len(loaded) >= 2
    for chunk in loaded:
        assert count_bge_tokens(chunk["content"]) <= 440
        last_line = chunk["content"].splitlines()[-1].strip()
        assert not last_line.startswith("### ")
    assert any("Empty Tail Only" not in c["content"] for c in loaded)
