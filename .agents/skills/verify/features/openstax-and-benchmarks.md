# OpenStax Conversion & Benchmark Suites

OpenStax Conversion & Benchmark Suites convert official OpenStax CNXML textbooks into noise-filtered Markdown chapters and evaluate Kindus retrieval accuracy, ManiBench rendering, and TheoremExplainBench (TEB) pedagogical quality.

## Sub-features

- `openstax-convert` parses CNXML modules into concept-focused Markdown with `source_title`, `subject`, and `grade` metadata while stripping exercises and solutions.
- `benchmark-rag-retrieval` measures Hit@3 and MRR across curated STEM curriculum queries against the active PostgreSQL `curriculum_chunks` table.
- `benchmark-eval-suite` runs the 5-prompt `eval.py` harness (`pythagorean_theorem`, `newtons_laws`, `special_relativity`, `alternating_current`, `direct_current`) with or without `--use-rag`.
- `benchmark-manibench-teb` runs `benchmark.py` (`manibench`, `teb`, `rag_ablation`) and writes `BENCHMARK_REPORT.md` + JSON reports.

## How to get to it (user POV)

- Run `.venv/bin/python fetch_openstax.py --books <slug|all> --raw-dir <dir> --out-dir <dir>` to fetch and convert OpenStax chapters.
- Run `.venv/bin/python benchmark.py --suite rag_retrieval` (or `manibench`, `teb`, `rag_ablation`, `all`) to generate benchmark metrics and `BENCHMARK_REPORT.md`.
- Run `.venv/bin/python eval.py --provider gemini|groq [--use-rag]` for the 5-prompt render pass-rate table.

## Driving it with control-kindus

Preconditions:

- For `benchmark-rag-retrieval`: launch an isolated instance with `--seed clone` so all `6,607` OpenStax chunks are present in the disposable database (`".agents/skills/verify/scripts/control-kindus" launch --seed clone`).
- For `benchmark-eval-suite` and `benchmark-manibench-teb`: `doctor` confirms `gemini_api_key_present` or `groq_api_key_present` is `true` and outbound network access is available.

- **Verify CNXML-to-Markdown conversion locally.** Exercise `fetch_openstax.convert_openstax_book` or run the OpenStax pipeline tests against synthetic CNXML without network cloning. Run `.venv/bin/python -m unittest tests.test_openstax_ingest -v`. All 5 OpenStax unit tests pass (`catalog`, `cnxml_parser`, `collection_parser`, `incremental_ingest`, `local_onnx_embedding_dimensions`).
- **Run offline RAG retrieval benchmark against cloned DB.** Measure Hit@3 and MRR against the active isolated DB (requires `--seed clone`, using `DATABASE_URL` of the active run). Run `DATABASE_URL="$(python3 -c 'import json; print(json.load(open("/tmp/kindus-verify-'$(cat /tmp/kindus-verify-current)'/state.json"))["db_url"])')" .venv/bin/python benchmark.py --suite rag_retrieval`. Command exits `0`, writes `output/benchmarks/rag_retrieval_report.json`, and updates `BENCHMARK_REPORT.md` with retrieval Hit@3 and MRR metrics.
- **Run 5-prompt render evaluation (live LLM).** Execute `eval.py` into an isolated `--output-dir`. Run `.venv/bin/python eval.py --provider gemini --output-dir /tmp/kindus-verify-evidence/eval --use-rag`. Prints the provider summary table (`Pass@1`, `Pass@3`, `Avg Retries`, `Total/Avg Time`) and exits `0` when all 5 prompts pass.

## Gotchas

- `benchmark.py` writes directly to `output/benchmarks/` and `BENCHMARK_REPORT.md` at the repo root (`OUTPUT_DIR` and `REPORT_MD_PATH` are module constants). Back up or `git diff` `BENCHMARK_REPORT.md` before committing if you run `benchmark.py` during verification.
- Running `benchmark.py --suite rag_retrieval` on a `--seed fixture` database (only 6 chunks) will fail or score poorly on out-of-fixture biology/chemistry queries; always use `--seed clone` for full retrieval benchmarks.
- `fetch_openstax.py --books all` clones 9 large OpenStax GitHub repositories into `data/openstax_raw/`; pass a single `--books physics` slug or test via `test_openstax_ingest` unless testing full corpus cloning intentionally.
