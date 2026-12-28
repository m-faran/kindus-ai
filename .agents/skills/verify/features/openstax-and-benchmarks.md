# OpenStax Conversion & Benchmark Suites

OpenStax Conversion & Benchmark Suites convert official OpenStax CNXML textbooks into clean Markdown chapters (`<link>` resolution, Markdown pipe `<table>`, multiline `<mtable>`, full `<example>` blocks) and evaluate Kindus retrieval accuracy, ManiBench and PRISM rendering, TheoremExplainBench and EduVisBench lessons, paired RAG ablations, and `paired_eval` runs across `--engine workflow|agent`, writing JSON reports (including `teb_agent_report.json`, `rag_ablation_agent_report.json`, and `paired_eval_{engine}_report.json`) and optional `BENCHMARK_REPORT.md`.

## Sub-features

- `openstax-convert` parses CNXML modules into concept-focused Markdown with `source_title`, `subject`, and `grade` metadata while resolving cross-references, converting tables/matrices, preserving full examples, and stripping exercises.
- `benchmark-rag-retrieval` measures `Hit@1`, `Recall@3`, `MRR`, `Abstention Accuracy`, base-section `(Part N)` deduplication, and `matched_tier`/`filter_tier` telemetry across 12 in-domain Grade 9–12 queries and 4 out-of-corpus abstention queries against `curriculum_chunks` via `db.build_curriculum_query`.
- `benchmark-eval-suite` runs the 5-prompt `eval.py` harness (`pythagorean_theorem`, `newtons_laws`, `special_relativity`, `alternating_current`, `direct_current`), optionally injecting deterministic Python layout skeletons via `--use-rag`.
- `benchmark-manibench-teb` runs `benchmark.py` (`manibench`, `teb`, `rag_ablation`, `paired_eval`) across `--engine workflow|agent` (via `lesson_runner.py` or `LessonOrchestrator`), reporting all 5 PRISM metrics (`overlap`, `out_of_bounds`, `leakage`, `occlusion`, `shape_overlap`), all 5 TEB axes, 3-term `eduvis_overall` (`(clarity + scaffolding + logical_flow) / 3`) on `teb`, `rag_ablation`, and `paired_eval`, plus `judged_count`, `render_errors`, `judge_errors`, and `cross_family_judge`. Agent runs write `teb_agent_report.json`, `rag_ablation_agent_report.json`, and `paired_eval_{engine}_report.json`.

## How to get to it (user POV)

- Run `.venv/bin/python fetch_openstax.py --books <slug|all> --raw-dir <dir> --out-dir <dir> [--cleanup-raw]` to fetch and convert OpenStax chapters.
- Run `.venv/bin/python benchmark.py --suite rag_retrieval` (or `manibench`, `teb`, `rag_ablation`, `paired_eval`, `all`) with optional `--engine workflow|agent`, `--provider`, `--planner-model`, `--coder-model`, `--topics`, `--output-dir`, `--save-videos-dir`, `--video-suffix`, `--write-markdown` or `--no-write-markdown`, `--max-concurrency` (default `1`), `--manibench-limit`, `--teb-limit`, `--ablation-limit`, `--no-use-rag`, `--no-tts`, and `--max-attempts` flags.
- Run `.venv/bin/python eval.py --provider gemini|groq|both [--model <id>] [--max-attempts <n>] [--output-dir <dir>] [--use-rag]` for the 5-prompt render pass-rate table.

## Driving it with control-kindus

Preconditions:

- For `benchmark-rag-retrieval`: launch an isolated instance with `--seed clone` so OpenStax chunks and `rag_metadata` are present in the disposable database (`".agents/skills/verify/scripts/control-kindus" launch --seed clone`).
- For `benchmark-eval-suite` and `benchmark-manibench-teb`: `doctor` confirms `gemini_api_key_present` or `groq_api_key_present` is `true` and outbound network access is available.

- **Verify CNXML-to-Markdown conversion and benchmark unit logic locally.** Run the offline pytest suites covering `<link>`/`<table>`/`<mtable>`/`<example>`, token chunking, PRISM metrics, filter-tier telemetry, and RAG-OFF ablation isolation. Run `.venv/bin/pytest tests/unit/test_openstax_ingest.py tests/unit/test_benchmarks.py -v`. All 24 unit tests pass offline (`4` in `test_openstax_ingest.py` and `20` in `test_benchmarks.py`).
- **Run offline RAG retrieval benchmark against cloned DB.** Measure `Hit@1`, `Recall@3`, `MRR`, `Abstention Accuracy`, `matched_tier`, and base-section deduplication against the active isolated DB (requires `--seed clone`, using `DATABASE_URL` of the active run). Run `DATABASE_URL="$(python3 -c 'import json; print(json.load(open("/tmp/kindus-verify-'$(cat /tmp/kindus-verify-current)'/state.json"))["db_url"])')" .venv/bin/python benchmark.py --suite rag_retrieval`. Command writes `output/benchmarks/rag_retrieval_report.json` (`hit_at_1`, `recall_at_3`, `mrr`, `abstention_accuracy`, `matched_tier`) and regenerates `BENCHMARK_REPORT.md` unless `--no-write-markdown` is passed.
- **Run 5-prompt render evaluation (live LLM).** Execute `eval.py` into an isolated `--output-dir`. Run `.venv/bin/python eval.py --provider gemini --output-dir /tmp/kindus-verify-evidence/eval --use-rag`. Prints the provider summary table (`Pass@1`, `Pass@3`, `Avg Retries`, `Total/Avg Time`) and exits `0` when all 5 prompts pass.

## Gotchas

- `benchmark.py` defaults to writing under `output/benchmarks/` and overwriting `BENCHMARK_REPORT.md` at the repo root (`REPORT_MD_PATH`), merging cached suite JSON files. Pass `--no-write-markdown` to keep `BENCHMARK_REPORT.md` untouched (`--suite paired_eval` defaults markdown off unless `--write-markdown` is passed), or restore it with `git checkout -- BENCHMARK_REPORT.md` after a run. `--output-dir` redirects `--suite paired_eval` outputs, whereas `--suite rag_retrieval` always writes `output/benchmarks/rag_retrieval_report.json`.
- Passing `--coder-model` in `benchmark.py` (for `--engine workflow` and `--suite manibench`) or `--model` in `eval.py` suppresses default Gemini planner fallback, planner tertiary, and repair escalation routing in `agent.resolve_llm_config` unless `PLANNER_FALLBACK_MODEL`, `PLANNER_TERTIARY_MODEL`, `REPAIR_MODEL`, `REPAIR_ESCALATION_MODEL`, and `REPAIR_ESCALATION_FALLBACK_MODEL` env vars are explicitly set. With `--engine agent`, `--coder-model` preserves role routing.
- `benchmark.py` records `scene_durations`, but `judge.py` does not yet pass `scene_durations` to `extract_contact_sheet`. `eval.py` also hardcodes the table header `Pass@3` even when `--max-attempts != 3`.
- Running `benchmark.py --suite rag_retrieval` on a `--seed fixture` database (only 6 chunks) will fail or score poorly on out-of-fixture biology/chemistry queries; always use `--seed clone` for full retrieval benchmarks.
- `fetch_openstax.py --books all` converts all 9 OpenStax textbooks (cloning into `data/openstax_raw/` if absent); pass `--books physics` or test via `tests/unit/test_openstax_ingest.py` when testing single-book changes.
