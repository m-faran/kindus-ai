"""Token-bounded OpenStax Markdown chunker and batched PostgreSQL ingest."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from db import (
    get_connection,
    get_existing_curriculum_hashes,
    init_db,
    prune_stale_curriculum_chunks,
    set_rag_metadata,
    upsert_curriculum_chunks,
)
from embeddings import (
    DEFAULT_LOCAL_CACHE_DIR,
    DEFAULT_LOCAL_EMBEDDING_MODEL,
    embed_texts,
    get_embedding_signature,
    resolve_embedding_config,
)

DEFAULT_CURRICULUM_DIR = Path("data/curriculum/openstax")
TARGET_CHUNK_TOKENS = 350
HARD_CAP_TOKENS = 440
OVERLAP_TOKENS = 40


@lru_cache(maxsize=1)
def _get_bge_tokenizer() -> Any | None:
    cache_dir = Path(
        os.getenv("FASTEMBED_CACHE_DIR", "").strip() or DEFAULT_LOCAL_CACHE_DIR
    ).expanduser()
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None

    matches = sorted(cache_dir.rglob("tokenizer.json"))
    bge_matches = [m for m in matches if "bge" in str(m).lower()]
    tok_path = (bge_matches or matches or [None])[0]
    if tok_path is None:
        return None
    tok = Tokenizer.from_file(str(tok_path))
    tok.no_truncation()
    tok.no_padding()
    return tok


def count_bge_tokens(text: str) -> int:
    """Count exact BGE WordPiece tokens when available, falling back to a conservative bound."""
    tok = _get_bge_tokenizer()
    if tok is not None:
        return len(tok.encode(text).ids)
    # Conservative offline fallback when tokenizer cache is absent.
    return max(len(text.split()), len(re.findall(r"[A-Za-z0-9]+|[^\s\w]", text)))


def _is_subheading_block(block: str) -> bool:
    stripped = block.strip()
    if "\n" in stripped:
        return False
    return stripped.startswith("### ") or (stripped.startswith("**") and stripped.endswith(":**"))


def _merge_subheadings_with_bodies(blocks: list[str]) -> list[str]:
    merged: list[str] = []
    pending_heads: list[str] = []
    for block in blocks:
        clean = block.strip()
        if not clean:
            continue
        if _is_subheading_block(clean):
            pending_heads.append(clean)
            continue
        if pending_heads:
            combined = "\n\n".join([*pending_heads, clean])
            pending_heads = []
            merged.append(combined)
        else:
            merged.append(clean)
    return merged


def _split_oversized_block(block: str, max_tokens: int) -> list[str]:
    if count_bge_tokens(block) <= max_tokens:
        return [block]

    raw_paras = [p.strip() for p in block.split("\n\n") if p.strip()]
    head_lines: list[str] = []
    body_paras: list[str] = []
    for p in raw_paras:
        if not body_paras and _is_subheading_block(p):
            head_lines.append(p)
        else:
            body_paras.append(p)
    if not body_paras:
        return []

    head_prefix = "\n\n".join(head_lines)
    head_tokens = count_bge_tokens(f"{head_prefix}\n\n") if head_prefix else 0
    body_text = "\n\n".join(body_paras)

    def _effective_limit(piece_idx: int) -> int:
        return max(40, max_tokens - (head_tokens if piece_idx == 0 else 0))

    units = [line.strip() for line in body_text.splitlines() if line.strip()]
    if len(units) <= 1:
        units = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body_text) if s.strip()]
    if len(units) <= 1:
        units = body_text.split()
    joiner = " "

    pieces: list[str] = []
    buf: list[str] = []
    for unit in units:
        limit = _effective_limit(len(pieces))
        cand = joiner.join([*buf, unit]) if buf else unit
        if count_bge_tokens(cand) <= limit:
            buf.append(unit)
        else:
            if buf:
                pieces.append(joiner.join(buf))
                buf = []
            limit = _effective_limit(len(pieces))
            if count_bge_tokens(unit) <= limit:
                buf = [unit]
            else:
                words = unit.split()
                wbuf: list[str] = []
                for w in words:
                    limit = _effective_limit(len(pieces))
                    wcand = " ".join([*wbuf, w]) if wbuf else w
                    if count_bge_tokens(wcand) <= limit:
                        wbuf.append(w)
                    else:
                        if wbuf:
                            pieces.append(" ".join(wbuf))
                        wbuf = [w]
                if wbuf:
                    pieces.append(" ".join(wbuf))
    if buf:
        pieces.append(joiner.join(buf))

    if head_prefix and pieces:
        pieces[0] = f"{head_prefix}\n\n{pieces[0]}"
    return [p for p in pieces if p.strip()]


def _tail_overlap_text(text: str, overlap_tokens: int) -> str:
    if overlap_tokens <= 0 or not text.strip():
        return ""
    words = text.split()
    if not words:
        return ""
    picked: list[str] = []
    for w in reversed(words):
        cand = " ".join([w, *picked])
        if count_bge_tokens(cand) > overlap_tokens and picked:
            break
        picked.insert(0, w)
    return " ".join(picked)


def _split_long_section(
    heading: str,
    text: str,
    target_tokens: int = TARGET_CHUNK_TOKENS,
    hard_cap_tokens: int = HARD_CAP_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[str]:
    """Split section body into token-bounded parts (including heading) with clean overlap."""
    raw_blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    blocks = _merge_subheadings_with_bodies(raw_blocks)
    if not blocks:
        return []

    heading_tokens = count_bge_tokens(f"{heading}\n\n")
    max_body_tokens = max(80, hard_cap_tokens - heading_tokens)
    target_body_tokens = max(80, min(target_tokens - heading_tokens, max_body_tokens))

    normalized_blocks: list[str] = []
    for block in blocks:
        normalized_blocks.extend(_split_oversized_block(block, max_body_tokens))

    parts: list[str] = []
    current_blocks: list[str] = []

    for block in normalized_blocks:
        candidate = "\n\n".join([*current_blocks, block]) if current_blocks else block
        cand_tokens = count_bge_tokens(candidate)
        if not current_blocks:
            current_blocks.append(block)
            continue
        if cand_tokens <= target_body_tokens or (
            cand_tokens <= max_body_tokens and count_bge_tokens(block) < 45
        ):
            current_blocks.append(block)
        else:
            finished = "\n\n".join(current_blocks)
            parts.append(finished)
            overlap = _tail_overlap_text(finished, overlap_tokens)
            if overlap and count_bge_tokens(f"{overlap}\n\n{block}") <= max_body_tokens:
                current_blocks = [overlap, block]
            else:
                current_blocks = [block]

    if current_blocks:
        parts.append("\n\n".join(current_blocks))

    return [p for p in parts if p.strip()]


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
        subparts = _split_long_section(heading, text)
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


def run_ingest(
    curriculum_dir: Path = DEFAULT_CURRICULUM_DIR,
    force: bool = False,
    batch_size: int = 128,
    prune: bool = True,
) -> int:
    """Initialize Postgres schema, incrementally ingest token-bounded chunks, and prune stale rows."""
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

    valid_keys = {
        (chunk["source_title"], chunk["section_heading"], chunk["grade"])
        for chunk in chunks
    }
    delay = 0.0 if cfg.provider == "local" else 0.15
    chunk_count = 0

    with get_connection() as conn:
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            batch_texts = [c["content"] for c in batch]
            batch_vectors = embed_texts(
                batch_texts,
                batch_size=batch_size,
                config=cfg,
                inter_batch_delay=delay,
                mode="passage",
            )
            rows = [
                {**chunk, "embedding": vec}
                for chunk, vec in zip(batch, batch_vectors)
            ]
            chunk_count += upsert_curriculum_chunks(rows, conn=conn)
            print(f"[ingest] {chunk_count}/{len(pending)} chunks upserted...")

        if prune:
            pruned = prune_stale_curriculum_chunks(valid_keys, conn=conn)
            if pruned:
                print(f"[ingest] Pruned {pruned} stale curriculum rows.")
        set_rag_metadata("embedding_signature", embed_sig, conn=conn)
        conn.commit()

    return chunk_count


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ingest curriculum chunks into Postgres.")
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
    parser.add_argument(
        "--no-prune",
        action="store_true",
        help="Do not delete stale rows absent from the input directory.",
    )
    args = parser.parse_args()

    chunks_n = run_ingest(
        Path(args.curriculum_dir),
        force=args.force,
        batch_size=args.batch_size,
        prune=not args.no_prune,
    )
    print(f"Ingested {chunks_n} curriculum chunks.")


if __name__ == "__main__":
    main()
