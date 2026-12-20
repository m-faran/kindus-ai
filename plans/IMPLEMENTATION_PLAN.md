# Kindus implementation plan

Kindus builds a local single-user STEM video pipeline using FastAPI, PostgreSQL with `pgvector`, local `fastembed`, Manim Community without LaTeX, Kokoro ONNX, and FFmpeg. This plan replaces raw Manim coordinate guessing and database template retrieval with a deterministic Python layout module. It also fixes PostgreSQL query indexing, isolates the test suite under `pytest`, and re-ingests token-bounded OpenStax chunks.

## Locked architectural decisions

Four product and engineering choices set the boundaries for every change in this plan.

- **Deployment scope.** Run Kindus in local single-user mode for demos and portfolio work. Defer public multi-user hosting, container sandboxing, external worker queues, authentication, and object storage until later.
- **Rendering architecture.** Keep Manim Community without LaTeX, and remove raw `[x, y, 0]` coordinate guessing. Build a deterministic Python module named `manim_layout.py` on top of Manim. Stage B then composes auto-sized cards, side-by-side panels, column or row flows, energy stacks, equation boxes, and clearance-checked labels.
- **Target syllabus.** Focus on US Grade 9 to 12 OpenStax textbooks across 9 CC-BY 4.0 books in math, physics, chemistry, and biology. Keep Matric, O-Level, and CBSE syllabi out of scope as a deferred reminder.
- **Audio and visual timing.** Keep scene-level Kokoro ONNX narration with FFmpeg `tpad` final-frame holds and `apad` silence padding. Keep beat-level synced narration out of scope as a deferred reminder.

## Verified baseline at commit `12b5b43`

Every figure below comes directly from the repository and the local `kindus` PostgreSQL database at commit `12b5b43`.

- Git HEAD sits at commit `12b5b43`.
- Local `kindus` Postgres stores `6,607` OpenStax chunks from `9` books and `25` template rows.
- [templates/seed_templates.py](templates/seed_templates.py) contains `25` scripts, `4` of which fail [layout_guard.py](layout_guard.py) and `25` of which differ from the rows stored in local Postgres.
- The `tests` directory contains `58` tests across `8` `unittest` files that pass in `34.57` seconds on this machine.

Run these commands from the repository root to regenerate the baseline counts.

```bash
	git rev-parse --short HEAD
	set -a && . ./.env && set +a
	psql "$DATABASE_URL" -tAc "SELECT count(*) FROM curriculum_chunks"
	psql "$DATABASE_URL" -tAc "SELECT count(*) FROM manim_templates"
	.venv/bin/python -m unittest discover -s tests
```

Four failure clusters in the current codebase drive the order of work in this plan.

- **Template RAG contamination and drift.** [db.py](db.py) injects `625` to `860` off-topic template tokens per scene without a similarity threshold. Four templates fail [layout_guard.py](layout_guard.py), and all `25` rows in Postgres hold stale script versions.
- **RAG index bypass and truncation.** Two of three PostgreSQL RAG indexes go unused on `curriculum_chunks`, and `18` percent of math chunks truncate past `512` BGE tokens. The `[subject | grade]` embedding prefix inflates off-topic scores past `0.70`, and the default `grade="9"` filter in [schemas.py](schemas.py) matches zero rows in physics, chemistry, or biology.
- **Render loop and boundary leaks.** Candidate ranking in [renderer.py](renderer.py) can prefer a flawed final attempt, [validator.py](validator.py) allows `11` AST bypasses, and [layout_guard.py](layout_guard.py) misses `ParametricFunction` curves while false-flagging `CurvedArrow` boxes. In addition, [tts.py](tts.py) misreads ion charges and trig exponents, [main.py](main.py) lacks `job_id` path confinement, and [benchmark.py](benchmark.py) leaks template RAG into its no-RAG arm while disabling planner fallback.
- **Test suite fragility.** Four test files query or write to the live `kindus` database, and tests depend on gitignored artifacts plus personal Kokoro weight paths. Fourteen Manim cold starts inflate test runtime, while unit tests pin prompt prose and `11`-mock tautologies instead of real behavior.

## Target architecture

The pipeline keeps one FastAPI process for local jobs and removes Postgres template retrieval from the critical path.

```mermaid
	flowchart LR
		Books["OpenStax CNXML (9 books)"] --> Chunk["ingest.py (token chunker)"]
		Chunk --> PG["Postgres and pgvector (3 active indexes)"]
		Req["POST /lessons"] --> StageA["Stage A Planner (LessonPlan + visual_archetype)"]
		PG -. "Curriculum RAG (exact SQL filter + KNN + GIN)" .-> StageA
		StageA --> TTS["Kokoro ONNX TTS (audio_dur)"]
		TTS -- "target_dur = audio_dur + 0.4s" --> StageB["Stage B Coder (manim_layout.py + 1 skeleton)"]
		StageB --> Loop["AST validator + Manim layout_guard + visual_qa"]
		Loop --> Mux["FFmpeg mux (tpad + apad) and concat"]
		Mux --> Video["output/videos/{job_id}.mp4"]
```

### Core data shapes

Define shared schema contracts and deterministic builder functions before changing downstream callers.

- Update [schemas.py](schemas.py) with `VisualArchetype = Literal["axes_plot", "two_panel_comparison", "process_flow", "energy_stack", "particle_motion", "geometric_diagram"]`.
- Add `visual_archetype: VisualArchetype` to `SceneSpec`, change `LessonRequest.grade` and `LessonStatusResponse.grade` defaults to `Optional[str] = None`, and add `rag_error: Optional[str] = None` to `LessonStatusResponse`.
- Create `manim_layout.py` exposing `make_title`, `CaptionManager`, `make_card`, `make_equation_box`, `layout_two_panels`, `layout_flow_row`, `layout_flow_column`, `layout_energy_stack`, `place_label_with_clearance`, and `fit_to_stage`.

## Execution phases

Work proceeds in four sequential phases, removing obsolete template code before adding deterministic layout helpers and testing every boundary before moving on.

### Phase 1. Replace Template RAG with a deterministic Manim layout layer

Phase 1 eliminates coordinate guessing, stale database templates, and Stage B boundary leaks in one focused wave.

Files touched include [templates/seed_templates.py](templates/seed_templates.py), [db.py](db.py), [ingest.py](ingest.py), [main.py](main.py), [benchmark.py](benchmark.py), [schemas.py](schemas.py), [agent.py](agent.py), [validator.py](validator.py), [renderer.py](renderer.py), [layout_guard.py](layout_guard.py), [tts.py](tts.py), new `manim_layout.py`, and new `templates/layout_skeletons.py`.

1. Delete [templates/seed_templates.py](templates/seed_templates.py), remove `search_templates` and `upsert_manim_templates` from [db.py](db.py), remove `manim_templates` seeding from [ingest.py](ingest.py), and remove template RAG calls from [main.py](main.py) and [benchmark.py](benchmark.py).
2. Create `manim_layout.py` with bounded builders for titles, sequential `CaptionManager` swaps, auto-sized cards, equation boxes, side-by-side panels, row or column flows, energy stacks, bounding-box label placement, and stage fitting.
3. Create `templates/layout_skeletons.py` holding `5` or `6` compact Python skeletons keyed by `VisualArchetype`, each using `manim_layout.py` with `DejaVu Sans`, sequential captions, `set_z_index(10)`, no ending `FadeOut`, and `7` to `9` second pacing.
4. Update [schemas.py](schemas.py) and [agent.py](agent.py) so Stage A picks `SceneSpec.visual_archetype`, while Stage B receives only the matching skeleton and calls `manim_layout` builders instead of raw `[x, y, 0]` coordinates.
5. Allowlist `manim_layout` in [validator.py](validator.py) and close all `11` AST bypasses covering aliased imports, attribute calls like `manim.MathTex`, `getattr`, `__builtins__`, `numpy` file writes and reads, non-literal `include_numbers` and `get_axis_labels`, `Table`, `BarChart`, and top-level executable statements.
6. Fix candidate-rank inversion in [renderer.py](renderer.py) so layout-failed attempts never beat cleaner attempts when Visual QA is enabled or skipped.
7. Update [layout_guard.py](layout_guard.py) to sample `ParametricFunction` curves against `Text` boxes and exclude `CurvedArrow` concave interior false positives.
8. Update [tts.py](tts.py) to normalize chemical ions, reaction arrows, and trigonometric exponents such as `Ca²⁺`, `Cl⁻`, `CaCl₂`, `→`, `cos²(θ)`, and `sin²(θ)` into clean spoken text.

Verify Phase 1 before moving to Phase 2.

```bash
	.venv/bin/python -c "import templates.layout_skeletons as ls, pprint; pprint.pprint(sorted(ls.LAYOUT_SKELETONS))"
	".agents/skills/verify/scripts/control-kindus" launch --seed fixture
	".agents/skills/verify/scripts/control-kindus" api POST /lessons --json '{"topic":"Newton second law","subject":"physics","grade":"10"}' --expect-status 202
```

- Render every skeleton in `templates/layout_skeletons.py` through [layout_guard.py](layout_guard.py) and require `0` violations.
- Run unit checks proving all `11` AST bypasses fail validation and the chemistry and trig strings speak cleanly in [tts.py](tts.py).
- Inspect the rendered Grade 10 lesson output and confirm `0` layout violations and zero database template queries.

### Phase 2. Fix RAG query plans, scoring, and API boundaries

Phase 2 repairs PostgreSQL index usage, hybrid scoring, embedding signatures, and FastAPI boundaries without requiring a corpus re-ingest first.

Files touched include [db.py](db.py), [embeddings.py](embeddings.py), [schemas.py](schemas.py), [main.py](main.py), and [benchmark.py](benchmark.py).

1. Drop `LOWER(subject)` in [db.py](db.py) so `idx_curriculum_subject_grade` serves exact `(subject, grade)` and `(subject)` queries directly.
2. Rewrite `_query_curriculum_once` in [db.py](db.py) into separate vector KNN (`ORDER BY embedding <=> vec LIMIT 40` using `idx_curriculum_embedding_hnsw`) and GIN lexical (`idx_curriculum_tsv` with `websearch_to_tsquery` or ranked `AND`-first with fallback) CTEs fused by RRF, applying the similarity threshold after fusion so exact lexical matches rescue borderline vector hits.
3. Remove `"method"` and `"removal"` from `_TSQUERY_STOPWORDS` in [db.py](db.py).
4. Stop prepending `{subject} grade {grade}:` to query strings in [main.py](main.py) and [benchmark.py](benchmark.py), store the active embedding provider and model signature in Postgres metadata, and calibrate `RAG_MIN_COSINE_SIM` per provider.
5. Update [embeddings.py](embeddings.py) to call `query_embed` for search queries and `passage_embed` for document chunks when the local `fastembed` model provides them.
6. Set `LessonRequest.grade` and `LessonStatusResponse.grade` defaults to `None` in [schemas.py](schemas.py).
7. Update [main.py](main.py) to record database retrieval exceptions in `LessonStatusResponse.rag_error` rather than returning silent empty lists, and enforce resolved path confinement on `job_id` inside `get_video` and `JOBS_WORK_DIR`.

Verify Phase 2 with live PostgreSQL query plans and isolated verification queries.

```bash
	".agents/skills/verify/scripts/control-kindus" rag-search --kind curriculum --query "gamma ray photon energy" --subject physics --grade 10
	".agents/skills/verify/scripts/control-kindus" rag-search --kind curriculum --query "permanent water hardness ion exchange" --subject chemistry --grade 10
```

- Run `EXPLAIN (ANALYZE, BUFFERS)` on `(physics, 10)`, `(physics, None)`, and `(None, None)` queries in [db.py](db.py) and confirm `idx_curriculum_embedding_hnsw`, `idx_curriculum_tsv`, and `idx_curriculum_subject_grade` appear with zero full `Seq Scan` on `curriculum_chunks`.
- Confirm the out-of-corpus ion-exchange query abstains with zero returned chunks and confirm path-traversal `job_id` inputs receive HTTP `400` or `404`.

### Phase 3. Reorganize the test suite and restore benchmark parity

Phase 3 replaces milestone-numbered test files with isolated `pytest` unit and integration suites and fixes the divergence between [main.py](main.py) and [benchmark.py](benchmark.py).

Files touched include [pyproject.toml](pyproject.toml), [main.py](main.py), [benchmark.py](benchmark.py), `tests/conftest.py`, `tests/unit/`, and `tests/integration/`, while deleting `tests/test_phase2.py` through `tests/test_phase46.py` and `tests/test_p0_fixes.py`.

1. Add `pytest` to `[dependency-groups] dev` in [pyproject.toml](pyproject.toml) and register markers `unit`, `manim`, `db`, `tts`, and `ffmpeg`.
2. Add `tests/conftest.py` to clear and pin `os.environ` per test without calling `load_dotenv()`, provide a disposable database fixture seeded from committed fixtures, and generate `1`-second synthetic clips in `tmp_path`.
3. Reorganize tests into `tests/unit/` (pure offline checks under `2` seconds) and `tests/integration/` (real Postgres, Manim, FFmpeg, and Kokoro tests marked `skipif` when local Kokoro weights are absent), then delete `tests/test_phase2.py` through `tests/test_phase46.py` and `tests/test_p0_fixes.py`.
4. Move the `3` `render_with_self_healing` fallback ranking tests off live Manim subprocesses onto stubbed `subprocess.run`.
5. Delete prompt-substring pinning tests, fixed catalog-count assertions, dead `if False` assertions, and the `11`-mock FastAPI tautology.
6. Extract shared lesson execution helpers used by both [main.py](main.py) and [benchmark.py](benchmark.py), fix `_evaluate_ablation_arm` passing `use_rag=use_rag` into `_render_lesson_video`, preserve distinct coder fallback models in `_resolve_benchmark_agents`, and emit all `5` PRISM layout keys.
7. Add behavioral regression tests covering RAG-OFF ablation isolation, planner-to-coder fallback, all `11` AST bypasses, `tts.py` chemistry strings, `get_video` path confinement, and `layout_guard` renders for every layout skeleton.

Verify Phase 3 in both offline and integration modes.

```bash
	.venv/bin/pytest -m unit
	.venv/bin/pytest
```

- Confirm `.venv/bin/pytest -m unit` finishes in under `2` seconds with Postgres stopped and Kokoro weights absent.
- Confirm `.venv/bin/pytest` runs without touching dev `kindus` database rows or reading files under `output/`.

### Phase 4. Fix OpenStax CNXML extraction, switch to token chunking, and re-ingest

Phase 4 cleans mathematical text extraction, eliminates silent 512-token truncation, and records the first clean post-overhaul benchmark report.

Files touched include [fetch_openstax.py](fetch_openstax.py), [ingest.py](ingest.py), [db.py](db.py), and [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).

1. Update [fetch_openstax.py](fetch_openstax.py) to strip spurious spaces before punctuation, resolve self-closing `<link>` cross-references without leaving empty phrases such as `shown in .` or `(see )`, convert `<table>` and `<mtable>` elements into structured lines, and preserve worked `Example:` solutions intact when splitting past `650` characters.
2. Update [ingest.py](ingest.py) to count exact `BAAI/bge-base-en-v1.5` WordPiece tokens (target `350` tokens, hard cap `440` tokens, `40`-token overlap, and intra-paragraph splitting), attach headings cleanly without double headers or orphaned trailing subheadings, stop prepending `[subject | grade]` to passage text, and prune deleted chunk keys during re-ingest.
3. Update `upsert_curriculum_chunks` in [db.py](db.py) to execute batched `executemany` inserts over a single Postgres connection instead of opening one connection per batch with single-row executes.
4. Re-run [fetch_openstax.py](fetch_openstax.py) and `ingest.py --force` against local `kindus`.
5. Run [benchmark.py](benchmark.py) across `rag_retrieval` and unseen US Grade 9 to 12 lessons using a cross-family Vision judge, reporting judge failures separately from `0` scores.

Verify Phase 4 against the re-ingested database and fresh benchmark report.

```bash
	.venv/bin/python fetch_openstax.py
	.venv/bin/python ingest.py --force
	.venv/bin/python benchmark.py --suite rag_retrieval
```

- Query every row in `curriculum_chunks` with the `BAAI/bge-base-en-v1.5` WordPiece tokenizer and require `0` chunks over `512` tokens, `0` heading-only chunks, and `0` orphaned trailing subheadings.
- Confirm `BENCHMARK_REPORT.md` records post-fix unseen US Grade 9 to 12 scores, out-of-corpus abstention accuracy, and separate judge error counts.

## Deferred reminders

Three capabilities stay intentionally outside this plan until local single-user video quality is proven.

- **Non-US Grade 9 to 12 syllabi.** Add Matric, O-Level, and CBSE textbooks or curated packs when expanding beyond OpenStax so topics such as permanent water hardness removal by ion exchange are grounded in retrieved sources.
- **Beat-level audio and visual sync.** Replace scene-level narration and `tpad` final-frame holds with structured `Beat` objects where each spoken sentence drives its exact Manim animation duration.
- **Public multi-user hosting and Phase 5 web UI.** Build the Next.js frontend and add container sandboxing for Manim subprocesses, a persistent external job queue with crash recovery, user authentication, Postgres connection pooling, and object storage before exposing Kindus online.
