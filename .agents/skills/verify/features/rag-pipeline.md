# Curriculum Ingestion & Hybrid RAG

The Curriculum Ingestion & Hybrid RAG pipeline splits OpenStax-formatted Markdown textbooks into BGE WordPiece token-bounded chunks, embeds passages locally via ONNX `fastembed` (`mode="passage"`) with SHA-256 skip and stale-row pruning, and retrieves subject/grade-filtered curriculum chunks using PostgreSQL `pgvector` HNSW + `tsvector` GIN Reciprocal Rank Fusion (RRF) with calibrated cosine thresholding.

## Sub-features

- `rag-ingest-initial` chunks Markdown chapters by `## ` headings into BGE token-bounded segments (`350` target, `440` hard cap, `40` overlap), upserts batched embeddings into PostgreSQL, and records `embedding_signature` in `rag_metadata`.
- `rag-ingest-incremental` skips unchanged chunks via SHA-256 content + embedding-space hashes on repeat runs.
- `rag-ingest-force-and-prune` re-embeds all chunks with `--force` and prunes stale `curriculum_chunks` rows unless `--no-prune` is passed.
- `rag-curriculum-alias` maps sub-topic aliases (such as `trig` → `math`, `mechanics` → `physics`) before querying `curriculum_chunks` via indexed `subject = %s` equality.
- `rag-grade-fallback` falls back from `(subject, grade)` to `(subject, None)` and `(None, None)` when exact metadata has no matches.
- `rag-abstention-and-sig-guard` enforces `PROVIDER_DEFAULT_MIN_COSINE_SIM` (`local: 0.70`, `gemini: 0.55`, or `RAG_MIN_COSINE_SIM`) with an AND-lexical rescue floor of `min_cosine_sim - 0.06` (`0.64` local / `0.49` gemini) and raises `RuntimeError` if stored `embedding_signature` disagrees with the active embedding config. Stage A passes retrieved chunks verbatim via `format_curriculum_context` (no truncation).

## How to get to it (user POV)

- Run `.venv/bin/python ingest.py --curriculum-dir <dir> [--force] [--batch-size <n>] [--no-prune]` in a terminal.
- Trigger Stage A curriculum retrieval automatically on `POST /lessons`, or inspect retrieval directly via `control-kindus rag-search`.

## Driving it with control-kindus

Preconditions:

- An isolated instance is running via `".agents/skills/verify/scripts/control-kindus" launch` (default `--seed fixture`).
- `".agents/skills/verify/scripts/control-kindus" doctor` reports `"ok": true` with `embedding_provider: "local"`, `curriculum_chunks: 6`, and `embedding_signature: "local:BAAI/bge-base-en-v1.5:768"`.

- **Inspect seeded database baseline.** Query Postgres table counts and subject/grade breakdown. Run `".agents/skills/verify/scripts/control-kindus" db-query --table summary --save-evidence rag-baseline-db`. Output shows `curriculum_chunks: 6`, `jobs: 0`, `embedding_signature`, and chunks across `math` grade `11` and `physics` grades `9` and `10`.
- **Verify incremental SHA-256 skip.** Re-run ingestion against the same fixture directory without `--force`. Run `".agents/skills/verify/scripts/control-kindus" ingest --curriculum-dir ".agents/skills/verify/fixtures/curriculum" --save-evidence rag-ingest-idempotent`. Exit code is `0`, stdout reports `Total chunks: 6 | Pending: 0 | Unchanged skipped: 6`, and `post_counts.curriculum_chunks` remains `6`.
- **Verify forced re-embed.** Run ingestion with `--force`. Run `".agents/skills/verify/scripts/control-kindus" ingest --curriculum-dir ".agents/skills/verify/fixtures/curriculum" --force --save-evidence rag-ingest-force`. Exit code is `0`, stdout reports `Pending: 6 | Unchanged skipped: 0`, and `6/6 chunks upserted...`.
- **Verify subject alias normalization.** Search curriculum using alias `trig` and grade `11`. Run `".agents/skills/verify/scripts/control-kindus" rag-search --kind curriculum --query "sin(2θ) double angle" --subject trig --grade 11 --top-k 3 --save-evidence rag-search-trig-alias`. `normalized_subject` is `"math"` and top result is `Double-Angle Identities` from `Kindus Verify Trigonometry (Grade 11)` with `cosine_sim >= 0.70`.
- **Verify grade fallback and out-of-corpus abstention.** Search `physics` grade `12` (absent from fixture seed) for Newton's Second Law and search an unrelated topic for abstention. Run `".agents/skills/verify/scripts/control-kindus" rag-search --kind curriculum --query "Newton F = ma" --subject physics --grade 12 --top-k 3 --save-evidence rag-search-grade-fallback` and `".agents/skills/verify/scripts/control-kindus" rag-search --kind curriculum --query "sourdough bread fermentation crumb" --subject chemistry --grade 10 --top-k 3 --save-evidence rag-search-abstain`. Fallback drops the grade filter and returns `Newton's Second Law of Motion (F = ma)` (`grade: "9"`), while the off-topic query abstains (`count: 0`).

## Gotchas

- `ingest.py` prunes stale `curriculum_chunks` rows by default (`prune=True`) unless `--no-prune` is passed; `control-kindus ingest` does not expose `--no-prune`, so pointing it at a subset directory deletes non-matching rows in that isolated DB.
- `control-kindus db-query --table jobs` without `--job-id` shows a summary projection omitting `scenes`, `style_guide`, and `retrieved_sources` (pass `--job-id <id>` for the full `LessonStatusResponse` row including `scene_durations`).
- Passing a path outside `.agents/skills/verify/fixtures/curriculum` (such as `data/curriculum/openstax`) embeds the full regenerated OpenStax corpus (`9,681` token-bounded chunks); use `--seed clone` to copy the dev DB vectors in seconds when verifying full-corpus search.
- `BAAI/bge-base-en-v1.5` expects the local ONNX cache at `FASTEMBED_CACHE_DIR` (`~/.cache/fastembed`). If that cache is absent on a fresh machine, `fastembed` downloads model files on first run.
