"""Phase 4 ingestion script: chunks OpenStax Markdown chapters and seeds verified Manim templates."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from dotenv import load_dotenv

from db import (
    get_existing_curriculum_hashes,
    init_db,
    upsert_curriculum_chunks,
    upsert_manim_templates,
)
from embeddings import embed_texts, get_embedding_signature, resolve_embedding_config
from templates.seed_templates import MANIM_TEMPLATES
from validator import validate_manim_code

DEFAULT_CURRICULUM_DIR = Path("data/curriculum/openstax")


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


def compute_chunk_hash(
    chunk: dict[str, str],
    embed_sig: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 content + embedding-space hash for incremental ingest."""
    sig = embed_sig or get_embedding_signature()
    payload = (
        f"{sig}|{chunk['subject']}|{chunk['grade']}|{chunk['section_heading']}|{chunk['content']}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_all_curriculum_chunks(curriculum_dir: Path = DEFAULT_CURRICULUM_DIR) -> list[dict[str, str]]:
    """Load and deduplicate all Markdown curriculum chapters recursively under curriculum_dir."""
    chunks: list[dict[str, str]] = []
    seen_keys: dict[tuple[str, str, str], int] = {}
    for md_path in sorted(curriculum_dir.rglob("*.md")):
        for chunk in parse_markdown_file(md_path):
            key = (chunk["source_title"], chunk["section_heading"], chunk["grade"])
            if key in seen_keys:
                seen_keys[key] += 1
                chunk = {
                    **chunk,
                    "section_heading": f"{chunk['section_heading']} ({seen_keys[key]})",
                }
            else:
                seen_keys[key] = 1
            chunks.append(chunk)
    return chunks


def validate_all_templates() -> None:
    for tpl in MANIM_TEMPLATES:
        res = validate_manim_code(tpl["code"])
        if not res.valid:
            raise ValueError(
                f"Template '{tpl['name']}' failed AST validation: {res.errors}"
            )


def run_ingest(
    curriculum_dir: Path = DEFAULT_CURRICULUM_DIR,
    force: bool = False,
    batch_size: int = 128,
) -> tuple[int, int]:
    """Initialize Postgres schema, validate templates, and incrementally ingest RAG data."""
    validate_all_templates()
    init_db()

    cfg = resolve_embedding_config()
    embed_sig = get_embedding_signature(cfg)

    chunks = load_all_curriculum_chunks(curriculum_dir)
    if not chunks:
        raise RuntimeError(f"No Markdown chunks found in {curriculum_dir}")

    for chunk in chunks:
        chunk["content_hash"] = compute_chunk_hash(chunk, embed_sig=embed_sig)

    existing_hashes = {} if force else get_existing_curriculum_hashes()
    pending = [
        chunk
        for chunk in chunks
        if existing_hashes.get(
            (chunk["source_title"], chunk["section_heading"], chunk["grade"])
        )
        != chunk["content_hash"]
    ]
    skipped = len(chunks) - len(pending)
    print(
        f"[ingest:{cfg.provider}/{cfg.model}] Total chunks: {len(chunks)} | "
        f"Pending: {len(pending)} | Unchanged skipped: {skipped}"
    )

    delay = 0.0 if cfg.provider == "local" else 0.15
    chunk_count = 0
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        batch_texts = [
            f"[{c['subject']} | grade {c['grade']}] {c['section_heading']}\n{c['content']}"
            for c in batch
        ]
        batch_vectors = embed_texts(
            batch_texts,
            batch_size=batch_size,
            config=cfg,
            inter_batch_delay=delay,
        )
        rows = [
            {**chunk, "embedding": vec}
            for chunk, vec in zip(batch, batch_vectors)
        ]
        chunk_count += upsert_curriculum_chunks(rows)
        print(f"[ingest] {chunk_count}/{len(pending)} chunks upserted...")

    template_texts = [
        f"{tpl['name']} ({tpl['category']}): {tpl['description']}"
        for tpl in MANIM_TEMPLATES
    ]
    template_vectors = embed_texts(template_texts, config=cfg)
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
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed and upsert all curriculum chunks even if unchanged.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for embedding and checkpointed Postgres upserts.",
    )
    args = parser.parse_args()

    chunks_n, templates_n = run_ingest(
        Path(args.curriculum_dir),
        force=args.force,
        batch_size=args.batch_size,
    )
    print(f"Ingested {chunks_n} curriculum chunks and {templates_n} verified Manim templates.")


if __name__ == "__main__":
    main()
