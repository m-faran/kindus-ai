# Kindus benchmark report

This report records the latest verified evaluation results for Kindus at commit `2e0bc24` (`2026-12-25`). It covers five distinct evaluation tracks without mixing topic sets across benchmarks: the `2e0bc24` 4-video head-to-head regeneration plus updated 10-video all-subjects RAG-ON plus TinyTeX batch (`output/videos_easy10/`), the `6eae415` initial 10-video all-subjects batch, the 4-video hard non-axes Helium recovery check (`HELIUM_RECOVERY_REPORT.md`), the live OpenStax Hybrid RAG retrieval check (`20206da` and `6eae415`), and the preserved Harness v4 hard-topic baseline (`b51061e`).

Run these commands from the repository root to verify the commit hash, preserved MP4 counts, and clean `control-kindus` state.

```bash
	git rev-parse --short HEAD
	ls -1 output/videos/*.mp4 output/videos_h3/*.mp4 output/videos_h4/*.mp4 output/videos_easy10/*.mp4 | wc -l
	".agents/skills/verify/scripts/control-kindus" status
```

## Evaluation summary across recent runs

The table below compares the active benchmark runs side by side. Keep the topic difficulty difference explicit when comparing rows, because the `6eae415` run used ten simpler OpenStax topics rather than the harder `h3_topics_v2.json` edge cases.

| Benchmark track | Commit and date | Topic set and scope | Exec | Scene Pass@1 | Zero-Fallback | VQA Pass | PRISM total | TEB | Layout | EduVis (3-term) | Curriculum |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Easy all-subjects composite after 4-video regen | `2e0bc24` (`2026-12-25`) | `6` original `6eae415` plus `4` regenerated `2e0bc24` (`02`, `06`, `07`, `10`, Hydrogen-for-Helium), RAG-ON only, `n = 1` | `10/10` (`31` scenes) | `46.4%` (`13/28` tracked) | `96.4%` (`27/28` tracked) | `96.4%` (`27/28` tracked) | `0` (`0` axes, `0` non-axes) | `4.04` | `3.70` | `4.17` | `4.40` |
| Easy all-subjects initial RAG-ON plus TinyTeX | `6eae415` (`2026-12-24`) | `10` simple OpenStax topics across all `4` subjects, RAG-ON only, `n = 1` | `10/10` (`31` scenes) | `50.0%` (`14/28` tracked) | `89.3%` (`25/28` tracked) | `100.0%` (`28/28` tracked) | `9` (`0` axes, `9` non-axes) | `3.86` | `3.40` | `3.90` | `4.27` |
| Helium recovery non-axes diagnostic | `b51061e` plus `60s` cooldown (`2026-12-22`) | `4` hardest v4 non-axes topics (`#4`, `#5`, `#9`, `#10`), RAG-ON, `n = 1` | `4/4` (`14` scenes) | `28.6%` (`4/14`, `4/4` axes, `0/10` non-axes) | `57.1%` (`8/14`) | `85.7%` (`12/14`) | `13` (`0` axes, `13` non-axes) | `4.15` | `3.75` | `4.25` | Not scored |
| Harness v4 hard baseline | `b51061e` (`2026-12-21`) | `10` `h3_topics_v2.json` topics, RAG-ON only, `n = 1` | `10/10` (`31` scenes) | `51.6%` (`16/31`, `13/15` axes, `3/16` non-axes) | `67.7%` (`21/31`) | `86.7%` (`26/30`) | `25` (`0` axes, `25` non-axes) | `3.30` | `2.70` | `3.05` (2-term) | `3.50` |

## Latest 10-video all-subjects RAG-ON plus TinyTeX run (`6eae415`)

This batch evaluated `10` simple OpenStax topics (`3` math, `3` physics, `2` chemistry, and `2` biology across Grades 9 through 12) on `6eae415`, which includes isolated repair cooldowns and `180`-second escalation timeouts (`984164a`), context-engineering prompt and repair-prefix fixes (`2f706d0`), section deduplication and `filter_tier` RAG telemetry (`20206da`), and sanitized TinyTeX `v2026.12.04` `make_math` wiring with leaf-opacity `MathTex` tracking (`6eae415`). No RAG-OFF videos were run per operator request.

Generation ran against an isolated cloned PostgreSQL database (`kindus_verify_easy10_math`, `9,681` OpenStax chunks, `0` jobs, torn down cleanly after the run) with host load starting at `0.65` on `12` CPU cores. MP4 outputs live in `output/videos_easy10/` (`10` files, durations `28.5s` to `55.5s`). Contact sheets were shuffled into two leak-free blind packs (`A` through `E` and `F` through `J`) and graded by two parallel read-only vision subagents using `judge.py` rubrics (`cross_family=False`, `n = 1` trial per topic). Five contact sheets (`D`, `H`, `E`, `C`, and `J`) were also inspected directly with `read_file`.

### Deterministic telemetry (`6eae415`)

- **Execution and isolation.** `10` of `10` videos (`31` of `31` scenes) rendered and stitched cleanly. Dev PostgreSQL stayed untouched (`25` jobs, `9,681` chunks).
- **RAG retrieval.** `10` of `10` topics matched `tier=subject_grade` on the first pass with top cosine similarity ranging from `0.7290` to `0.8610` and zero abstentions.
- **TinyTeX math adoption.** `27` of `31` scenes (`87.1%`) used `make_math` or `make_equation_box`.
- **Scene telemetry across the `9` fully tracked videos (`28` scenes).** `01_linear_slope` was recovered from its completed render on disk after a runner attribute typo, so per-scene retry and PRISM counts span the other `9` videos (`28` scenes). Scene Pass@1 was `50.0%` (`14` of `28`, split into `11` of `14` on `axes_plot` and `3` of `14` on non-axes). Zero-Fallback was `89.3%` (`25` of `28`). Visual QA Pass was `100.0%` (`28` of `28`).
- **PRISM layout defects (`28` tracked scenes).** Overlap `0`, Out-of-Bounds `0`, Leakage `2`, Occlusion `0`, and Shape-Overlap `7`, totaling `9` defects (`0` on `axes_plot`, `9` on non-axes, and `0` PRISM on `7` of `9` tracked videos).

### Blinded rubric scores (`N = 10`, `cross_family=False`)

Mean blinded scores across all `10` videos were TEB Overall `3.86` (range `2.60` to `4.80`), Element Layout `3.40` (range `2` to `4`), Accuracy `4.10` (range `2` to `5`), three-term EduVis Overall `3.90` (range `2.67` to `5.00`), Curriculum Overall `4.27` (range `3.00` to `5.00`), and Math Typesetting `3.90` (range `2` to `5`).

| Video slug | Blind label | Subject and grade | Scenes (axes, non-axes) | Pass@1 | ZFB | PRISM | Math scenes | MP4 length | Wall time | TEB | Layout | EduVis | Curr | Math |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `01_linear_slope` | `D` | math g9 | `3` (recovered) | recovered | recovered | recovered | `3/3` | `31.7s` | `469.0s` | `4.00` | `4` | `4.00` | `4.33` | `4` |
| `02_quadratic_vertex` | `J` | math g10 | `3` (`2`, `1`) | `2/3` | `3/3` | `0` | `3/3` | `30.5s` | `388.2s` | `3.00` | `4` | `3.00` | `3.00` | `5` |
| `03_derivative_tangent` | `E` | math g12 | `3` (`2`, `1`) | `2/3` | `3/3` | `0` | `3/3` | `28.5s` | `453.5s` | `4.60` | `4` | `5.00` | `4.67` | `4` |
| `04_ohms_law` | `B` | physics g10 | `3` (`1`, `2`) | `1/3` | `3/3` | `0` | `3/3` | `35.1s` | `248.8s` | `3.80` | `4` | `4.00` | `4.00` | `4` |
| `05_velocity_time` | `G` | physics g10 | `3` (`2`, `1`) | `1/3` | `3/3` | `0` | `3/3` | `34.9s` | `210.0s` | `3.80` | `3` | `4.00` | `4.33` | `5` |
| `06_hookes_law` | `A` | physics g12 | `3` (`1`, `2`) | `1/3` | `1/3` | `8` | `3/3` | `35.5s` | `527.8s` | `3.80` | `3` | `3.67` | `4.67` | `4` |
| `07_boyles_law` | `I` | chemistry g10 | `3` (`1`, `2`) | `2/3` | `3/3` | `0` | `1/3` | `30.6s` | `103.7s` | `3.60` | `2` | `3.33` | `4.67` | `4` |
| `08_ph_scale` | `H` | chemistry g10 | `4` (`1`, `3`) | `2/4` | `4/4` | `0` | `3/4` | `55.5s` | `463.0s` | `4.80` | `4` | `4.67` | `5.00` | `4` |
| `09_population_growth` | `F` | biology g11 | `3` (`2`, `1`) | `2/3` | `3/3` | `0` | `3/3` | `39.1s` | `276.1s` | `4.60` | `4` | `4.67` | `4.67` | `3` |
| `10_enzyme_activation` | `C` | biology g11 | `3` (`2`, `1`) | `1/3` | `2/3` | `1` | `2/3` | `39.6s` | `241.2s` | `2.60` | `2` | `2.67` | `3.33` | `2` |

Subject averages across the `10` videos were:

| Subject | Videos | TEB | Layout | EduVis (3-term) | Curriculum | Math Typesetting |
|---|---|---|---|---|---|---|
| chemistry | `2` | `4.20` | `3.00` | `4.00` | `4.83` | `4.00` |
| math | `3` | `3.87` | `4.00` | `4.00` | `4.00` | `4.33` |
| physics | `3` | `3.80` | `3.33` | `3.89` | `4.33` | `4.33` |
| biology | `2` | `3.60` | `3.00` | `3.67` | `4.00` | `2.50` |

### Verified wins and limiters (`6eae415`)

Direct visual inspection confirmed that TinyTeX `make_math` and `make_equation_box` produced publication-grade stacked fractions, limits (`f'(a) = \lim_{x \to a} \frac{f(x) - f(a)}{x - a}`), and `pH = -\log[H_3O^+]` boxes on top-scoring videos (`08_ph_scale` at `4.80` TEB and `5.00` Curriculum, `03_derivative_tangent` at `4.60` TEB and `5.00` EduVis, and `09_population_growth` at `4.60` TEB). Three concrete defects explained the lower outliers:

1. **Raw LaTeX leaked into `Text`-only titles and captions.** In `10_enzyme_activation` (`2.60` TEB, `2` Math), Stage A wrote `$\Delta G$` into a slide title and caption rendered through Pango `Text`, printing literal dollar signs and backslashes on screen.
2. **Vertical line mis-specified as an explicit `y = f(x)` curve.** In `02_quadratic_vertex` (`3.00` TEB despite `5` Math), `axes_plot` drew the axis of symmetry `x = 2` as a horizontal line at `y = 2` across three panels because the JSON spec used `expr: "2"` instead of a parametric vertical line.
3. **Transient API `503` and `429` repair fallbacks.** Transient Google AI Studio errors pushed some Stage B repairs off `gemini-helium` and `gemini-4-hydrogen` onto `gemini-3.5-flash-lite`, leaving `8` PRISM violations in `06_hookes_law` (mis-anchored PE bar) and a blank third panel in `07_boyles_law`.

Treat this run as a single-trial (`n = 1`, `cross_family=False`) easy-topic ceiling check rather than an apples-to-apples gain over the harder `h3_topics_v2.json` benchmark.

## Four-video regeneration and single-pass head-to-head (`2e0bc24`, `2026-12-25`)

After landing commit `2e0bc24` (inline LaTeX Unicode normalization in `make_title` and `CaptionManager.build`, plus vertical-line coercion in `scene_compiler.py`), the four flawed videos from the initial batch (`02_quadratic_vertex`, `06_hookes_law`, `07_boyles_law`, and `10_enzyme_activation`) were regenerated against an isolated cloned PostgreSQL database (`kindus_verify_easy10_regen4`, torn down cleanly after the run) with `PLANNER_MODEL=gemini-4-hydrogen`, `REPAIR_ESCALATION_MODEL=gemini-4-hydrogen`, and `REPAIR_ESCALATION_FALLBACK_MODEL=gemini-3.8-flash` because `gemini-helium` quota was exhausted. During generation, `gemini-4-hydrogen` returned transient HTTP `503` on Stage A and fell back to `gemini-3.8-flash` on several calls.

One read-only vision subagent graded all eight shuffled contact sheets (`4` old `6eae415` sheets plus `4` regenerated `2e0bc24` sheets, labeled `A` through `H`) in a single pass on one scale (`cross_family=False`, `n = 1`), and all four new sheets were inspected directly with `read_file`. The four regenerated MP4s replaced their earlier files in `output/videos_easy10/`.

| Video slug | Old to New PRISM | Old to New ZFB | Old to New TEB | Old to New Layout | Old to New Acc | Old to New EduVis | Old to New Curr | Old to New Math | Key visual change |
|---|---|---|---|---|---|---|---|---|---|
| `02_quadratic_vertex` | `0` to `0` | `3/3` to `3/3` | `2.40` to `4.00` (`+1.60`) | `3` to `4` (`+1`) | `1` to `5` (`+4`) | `2.67` to `4.00` (`+1.33`) | `3.00` to `4.33` (`+1.33`) | `4` to `4` (`+0`) | Vertical orange `x = 2` line through vertex on all panels. |
| `06_hookes_law` | `8` to `0` | `1/3` to `3/3` | `4.00` to `3.60` (`-0.40`) | `3` to `3` (`+0`) | `4` to `4` (`+0`) | `4.00` to `3.67` (`-0.33`) | `4.67` to `4.33` (`-0.34`) | `4` to `3` (`-1`) | Eliminated all `8` PRISM violations and overflowing PE bar, though mass `m` sat detached from spring coils. |
| `07_boyles_law` | `0` to `0` | `3/3` to `2/3` | `3.60` to `4.60` (`+1.00`) | `3` to `4` (`+1`) | `4` to `5` (`+1`) | `3.33` to `5.00` (`+1.67`) | `4.33` to `5.00` (`+0.67`) | `4` to `5` (`+1`) | Eliminated blank third panel and floating arrows with clean piston compression and `P = 4/V` curve. |
| `10_enzyme_activation` | `1` to `0` | `2/3` to `3/3` | `3.20` to `2.60` (`-0.60`) | `3` to `3` (`+0`) | `2` to `2` (`+0`) | `3.67` to `2.67` (`-1.00`) | `3.67` to `3.33` (`-0.34`) | `1` to `3` (`+2`) | Eliminated literal `$\Delta G$` leakage and border collisions, though energy curves still ended at `G = 3` above detached `Products` dot `(7, 1.5)`. |
| Mean (`N = 4`) | `9` to `0` total | `75.0%` to `91.7%` | `3.30` to `3.70` (`+0.40`) | `3.00` to `3.50` (`+0.50`) | `2.75` to `4.00` (`+1.25`) | `3.42` to `3.83` (`+0.42`) | `3.92` to `4.25` (`+0.33`) | `3.25` to `3.75` (`+0.50`) | All `4` videos reached `0` PRISM (`-100%`). |

Replacing the four earlier videos in `output/videos_easy10/` yields a `10`-video composite (`6` untouched `6eae415` videos plus `4` regenerated `2e0bc24` videos) with `0` total PRISM defects across all `28` tracked scenes, `96.4%` Zero-Fallback (`27` of `28`), `96.4%` VQA pass (`27` of `28`), `4.04` TEB, `3.70` Layout, `4.40` Accuracy, `4.17` three-term EduVis, `4.40` Curriculum, and `3.90` Math Typesetting. Keep the `6eae415` and `2e0bc24` judge passes distinct when interpreting that composite because the six untouched videos were scored in the initial pass.

## Helium recovery evaluation on hard non-axes topics (`2026-12-22`)

Before wiring TinyTeX, a controlled `4`-video diagnostic run (`HELIUM_RECOVERY_REPORT.md`) tested unmodified `b51061e` code with a `60`-second cooldown and `gemini-helium` falling back to `gemini-4-hydrogen` on the four hardest v4 non-axes topics (`#4` Double-slit, `#5` DNA, `#9` Torque, and `#10` Neuron). One blinded vision judge graded all eight shuffled contact sheets (`4` old v4 downgraded MP4s plus `4` new recovery MP4s) in a single pass (`cross_family=False`, `n = 1`).

- **TEB Overall.** Rose from `2.80` to `4.15` (`+1.35`).
- **Element Layout.** Rose from `2.50` to `3.75` (`+1.25`).
- **EduVis Overall (3-term).** Rose from `3.08` to `4.25` (`+1.17`).
- **PRISM violations.** Dropped from `24` to `13` (`-45.8%`).

That diagnostic refuted the premise that Manim could not render non-axes layouts cleanly and ended the web renderer pivot (`plans/WEB_RENDERER_PIVOT_PLAN.md`, removed from the working tree). It also exposed the `45.0s` `CODER_TIMEOUT` repair bug and shared repair-to-planner circuit breaker later fixed in `984164a`.

## OpenStax Hybrid RAG retrieval benchmark (`20206da` and `6eae415`)

A live read-only retrieval probe across all `12` in-domain queries and `4` out-of-corpus abstention queries on the `9,681`-chunk OpenStax corpus (`local:BAAI/bge-base-en-v1.5:768`) verified commit `20206da` section deduplication and `filter_tier` tagging:

- **Hit@1.** `0.833` (`10` of `12`, unchanged from `output/benchmarks/rag_retrieval_report.json`).
- **Recall@3.** `0.917` (`11` of `12`, unchanged).
- **MRR.** `0.861` (unchanged).
- **Abstention accuracy.** `1.000` (`4` of `4` returned `[]`).
- **Duplicate section parts.** Dropped from `7` of `12` queries before `20206da` to `0` of `12` queries after `20206da`.
- **Filter tiers matched.** `12` `subject_grade` and `4` `abstained` (`0` cross-subject fallbacks).

Paired post-PR-03 RAG-ON versus RAG-OFF ablation (testing `550`-character fact compaction against Harness v3's `-0.25` layout penalty) remains unmeasured because both Harness v4 and the `6eae415` batch ran RAG-ON only.

## Preserved Harness v4 hard-topic baseline (`b51061e`, `2026-12-21`)

All `10` hard-topic RAG-ON videos from `h3_topics_v2.json` remain preserved in `output/videos_h4/` (`31` scenes total). Earlier baselines stay intact with `20` v1 and v2 MP4s in `output/videos/` and `13` v3 MP4s in `output/videos_h3/`.

- **Telemetry.** `10` of `10` exec, `51.6%` Pass@1 (`13` of `15` `axes_plot` versus `3` of `16` non-axes), `67.7%` Zero-Fallback (`21` of `31`), `86.7%` VQA (`26` of `30`), `25` PRISM total (`0` `axes_plot`, `25` non-axes, down `-46.8%` from `47` in v3).
- **Blinded means (`N = 10`).** TEB `3.30`, Element Layout `2.70` (axes-heavy `3.50`, non-axes `1.50`), EduVis `3.05` (2-term), Curriculum `3.50`.
- **Planner stratification confound.** `gemini-helium` planned only `2` of `10` videos (`#1` and `#2`, averaging `4.80` TEB, `4.50` Layout, `0` PRISM) before `600`-second `503` cooldowns downgraded `5` videos to `gemini-3.8-flash` (`3.00` TEB, `2.40` Layout, `21` PRISM) and `3` videos to `gemini-3.5-flash-lite` (`2.80` TEB, `2.00` Layout, `4` PRISM).

Full Harness v3 (`0936c9f`) and per-video Harness v4 (`b51061e`) tables remain preserved in git history (`git show b51061e:BENCHMARK_REPORT.md` and `git show b950ad1:BENCHMARK_REPORT.md`).

## Current engineering verdict and next steps

Stay on Manim with TinyTeX `make_math` and keep the web renderer pivot closed. Two concrete next steps remain after landing `2e0bc24`:

1. **Run the paired post-PR-03 RAG-ON versus RAG-OFF ablation on hard topics.** Measure `2e0bc24` on `h3_topics_v2.json` with paired RAG-OFF controls to close the unmeasured `550`-character compaction gap and compare apples-to-apples against `b51061e`.
2. **Tighten asymmetric reaction curves and spring-mass anchoring in prompts or templates.** `10_enzyme_activation` still plotted a symmetric Gaussian ending above a detached `Products` dot, and `06_hookes_law` detached mass `m` from the coiled spring under `gemini-3.8-flash` fallback.
