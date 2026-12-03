"""Phase 4 ingestion script: chunks OpenStax Markdown chapters and seeds verified Manim templates."""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from db import init_db, upsert_curriculum_chunks, upsert_manim_templates
from embeddings import embed_texts
from templates.seed_templates import MANIM_TEMPLATES
from validator import validate_manim_code

DEFAULT_CURRICULUM_DIR = Path("data/curriculum")


def _split_long_section(text: str, max_chars: int = 1800) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    parts: list[str] = []
    current = ""
    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                parts.append(current)
            current = para
    if current:
        parts.append(current)
    return parts or [text]


def parse_markdown_file(path: Path) -> list[dict[str, str]]:
    """Parse metadata header and split a Markdown textbook chapter by `## ` headings."""
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    metadata = {
        "source_title": path.stem,
        "subject": "general",
        "grade": "10",
    }
    body_start = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            body_start = idx + 1
            break
        if ":" in stripped and not stripped.startswith("#"):
            key, val = stripped.split(":", 1)
            k = key.strip().lower()
            if k in metadata:
                metadata[k] = val.strip()
            body_start = idx + 1
        else:
            break

    body = "\n".join(lines[body_start:]).strip()
    if not body:
        return []

    chunks: list[dict[str, str]] = []
    current_heading = metadata["source_title"]
    buffer: list[str] = []

    def flush_section(heading: str, sec_lines: list[str]) -> None:
        text = "\n".join(sec_lines).strip()
        if not text:
            return
        subparts = _split_long_section(text)
        for part_idx, part in enumerate(subparts):
            sec_title = heading if len(subparts) == 1 else f"{heading} (Part {part_idx + 1})"
            chunks.append(
                {
                    "source_title": metadata["source_title"],
                    "section_heading": sec_title,
                    "content": f"{heading}\n\n{part}",
                    "subject": metadata["subject"],
                    "grade": metadata["grade"],
                }
            )

    for line in body.splitlines():
        if line.startswith("## "):
            flush_section(current_heading, buffer)
            current_heading = line[3:].strip()
            buffer = []
        else:
            buffer.append(line)
    flush_section(current_heading, buffer)
    return chunks


def load_all_curriculum_chunks(curriculum_dir: Path = DEFAULT_CURRICULUM_DIR) -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []
    for md_path in sorted(curriculum_dir.glob("*.md")):
        chunks.extend(parse_markdown_file(md_path))
    return chunks


def validate_all_templates() -> None:
    for tpl in MANIM_TEMPLATES:
        res = validate_manim_code(tpl["code"])
        if not res.valid:
            raise ValueError(
                f"Template '{tpl['name']}' failed AST validation: {res.errors}"
            )


def run_ingest(curriculum_dir: Path = DEFAULT_CURRICULUM_DIR) -> tuple[int, int]:
    """Initialize Postgres schema, validate templates, embed, and upsert all RAG data."""
    validate_all_templates()
    init_db()

    chunks = load_all_curriculum_chunks(curriculum_dir)
    if not chunks:
        raise RuntimeError(f"No Markdown chunks found in {curriculum_dir}")

    chunk_texts = [
        f"[{c['subject']} | grade {c['grade']}] {c['section_heading']}\n{c['content']}"
        for c in chunks
    ]
    chunk_vectors = embed_texts(chunk_texts)
    for chunk, vec in zip(chunks, chunk_vectors):
        chunk["embedding"] = vec
    chunk_count = upsert_curriculum_chunks(chunks)

    template_texts = [
        f"{tpl['name']} ({tpl['category']}): {tpl['description']}"
        for tpl in MANIM_TEMPLATES
    ]
    template_vectors = embed_texts(template_texts)
    template_rows = []
    for tpl, vec in zip(MANIM_TEMPLATES, template_vectors):
        template_rows.append({**tpl, "embedding": vec})
    template_count = upsert_manim_templates(template_rows)

    return chunk_count, template_count


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ingest curriculum chunks and Manim templates.")
    parser.add_argument(
        "--curriculum-dir",
        default=str(DEFAULT_CURRICULUM_DIR),
        help="Directory containing OpenStax Markdown chapters.",
    )
    args = parser.parse_args()

    chunks_n, templates_n = run_ingest(Path(args.curriculum_dir))
    print(f"Ingested {chunks_n} curriculum chunks and {templates_n} verified Manim templates.")


if __name__ == "__main__":
    main()
