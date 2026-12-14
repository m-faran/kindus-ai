# Curriculum Ingestion & Hybrid RAG

The Curriculum Ingestion & Hybrid RAG pipeline parses OpenStax-formatted Markdown textbooks, validates all 25 Manim templates against AST safety rules, embeds text locally via ONNX `fastembed`, and retrieves ranked chunks and templates using PostgreSQL `pgvector` + `tsvector` Reciprocal Rank Fusion (RRF).

## Sub-features

- `rag-ingest-initial` chunks Markdown chapters by `## ` headings, validates all 25 templates, and upserts embeddings into PostgreSQL.
- `rag-ingest-incremental` skips unchanged chunks via SHA-256 content + embedding-space hashes on repeat runs.
- `rag-ingest-force` re-embeds and upserts all chunks when `--force` is specified.
- `rag-curriculum-alias` maps sub-topic aliases (such as `trig` → `math`, `mechanics` → `physics`) before querying `curriculum_chunks`.
- `rag-grade-fallback` falls back from `(subject, grade)` to `(subject, None)` and `(None, None)` when exact metadata has no matches.
- `rag-template-search` retrieves top-k verified Manim templates using Hybrid RRF over `manim_templates`.

## How to get to it (user POV)

- Run `.venv/bin/python ingest.py --curriculum-dir <dir> [--force] [--batch-size <n>]` in a terminal.
- Trigger Stage A curriculum retrieval and Stage B template retrieval automatically when creating a lesson via `POST /lessons`, or inspect retrieval directly via `control-kindus rag-search`.

## Driving it with control-kindus

Preconditions:

- An isolated instance is running via `".agents/skills/verify/scripts/control-kindus" launch` (default `--seed fixture`).
- `".agents/skills/verify/scripts/control-kindus" doctor` reports `"ok": true` with `embedding_provider: "local"` and `curriculum_chunks: 6`, `manim_templates: 25`.

- **Inspect seeded database baseline.** Query Postgres table counts and subject/grade breakdown. Run `".agents/skills/verify/scripts/control-kindus" db-query --table summary --save-evidence rag-baseline-db`. Output shows `curriculum_chunks: 6`, `manim_templates: 25`, `jobs: 0`, and chunks across `math` grade `11` and `physics` grades `9` and `10`.
- **Verify incremental SHA-256 skip.** Re-run ingestion against the same fixture directory without `--force`. Run `".agents/skills/verify/scripts/control-kindus" ingest --curriculum-dir ".agents/skills/verify/fixtures/curriculum" --save-evidence rag-ingest-idempotent`. Exit code is `0`, stdout reports `Total chunks: 6 | Pending: 0 | Unchanged skipped: 6`, and `post_counts.curriculum_chunks` remains `6`.
- **Verify forced re-embed.** Run ingestion with `--force`. Run `".agents/skills/verify/scripts/control-kindus" ingest --curriculum-dir ".agents/skills/verify/fixtures/curriculum" --force --save-evidence rag-ingest-force`. Exit code is `0`, stdout reports `Pending: 6 | Unchanged skipped: 0`, and `6/6 chunks upserted...`.
- **Verify subject alias normalization.** Search curriculum using alias `trig` and grade `11`. Run `".agents/skills/verify/scripts/control-kindus" rag-search --kind curriculum --query "sin(2θ) double angle" --subject trig --grade 11 --top-k 3 --save-evidence rag-search-trig-alias`. `normalized_subject` is `"math"` and top result is `Double-Angle Identities` from `Kindus Verify Trigonometry (Grade 11)`.
- **Verify grade fallback.** Search `physics` grade `12` (absent from fixture seed) for Newton's Second Law. Run `".agents/skills/verify/scripts/control-kindus" rag-search --kind curriculum --query "Newton F = ma" --subject physics --grade 12 --top-k 3 --save-evidence rag-search-grade-fallback`. Fallback drops the grade filter and returns `Newton's Second Law of Motion (F = ma)` (`grade: "9"`).
- **Verify template retrieval.** Search `manim_templates` for a unit circle visualization. Run `".agents/skills/verify/scripts/control-kindus" rag-search --kind templates --query "unit circle sine cosine" --top-k 2 --save-evidence rag-search-templates`. Output returns `2` templates with positive RRF scores.

## Gotchas

- `ingest.py` does not prune deleted files from `curriculum_chunks`; it upserts by `(source_title, section_heading, grade)`. Test clean ingestion against a `--seed empty` disposable database when verifying first-time chunking.
- Passing a path outside `.agents/skills/verify/fixtures/curriculum` (such as `data/curriculum/openstax`) embeds all `6,607` chunks; use `--seed clone` if you want to query the full OpenStax corpus without re-embedding.
- `BAAI/bge-base-en-v1.5` expects the local ONNX cache at `FASTEMBED_CACHE_DIR` (`~/.cache/fastembed`). If that cache is absent on a fresh machine, `fastembed` downloads model files on first run.
