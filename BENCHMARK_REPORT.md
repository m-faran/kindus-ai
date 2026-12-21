# Kindus STEM Video Agent Benchmark Report (Harness v4, 10-Video RAG-ON)

Generated: **2026-12-21** | Product code: **`b51061e`** (report committed on `main` after `1b08707`, 5 commits ahead of `origin/main` at `f43ff41`)

Evaluation Scope: **All 10 RAG-ON Harness v4 videos** (`31` scenes total) from `h3_topics_v2.json` (`#1–#5` regression anchors plus `#6–#10` OpenStax edge cases). Per operator scope change, **RAG-OFF runs were skipped**. Generated in two 5-video passes (`#3, #4, #7, #8, #10` then `#1, #2, #5, #6, #9`), shuffled into two leak-free blind packs (`A–E`, `F–J`), and graded strictly using `judge.py` rubrics by read-only `research` vision subagents (`cross_family=False`). Every contact sheet (`10/10`) was also inspected directly via `read_file`.

MP4s live in `output/videos_h4/` (`10` files). Baselines in `output/videos/` (`20` MP4s) and `output/videos_h3/` (`13` MP4s) were left untouched. Dev Postgres stayed unchanged (`DEV_JOBS_BEFORE=25 == DEV_JOBS_AFTER=25`, `curriculum_chunks=9681`). Part 2 artifacts persist under the session scratch directory (`scratch/h4_part2/`); Part 1 `/tmp` scratch cleared on restart after its results were committed in `1b08707`.

## 1. Stay-or-Pivot Exit Gate Verdict (`N=10`, RAG-ON): **FAIL (Pivot Triggered)**

| Exit Gate Bar | Target (Stay on Manim) | Harness v4 (`N=10`, RAG-ON) | Status |
|---|---|---|---|
| Video execution | `10/10` main + `5/5` RAG-OFF | **`10/10`** (`100%`, `31/31` scenes); RAG-OFF skipped | PASS (main 10/10) |
| Scene Pass@1 | `>= 70.0%` | **`51.6%`** (`16/31`) — `axes_plot`: **`86.7%`** (`13/15`), non-axes: **`18.8%`** (`3/16`) | **FAIL** |
| Overall Element Layout | `>= 3.30` (hard stop `< 3.20`) | **`2.70 / 5.00`** (axes-heavy `3.50`, non-axes `1.50`) | **FAIL** |
| Non-axes Element Layout | `>= 2.50` | **`1.50 / 5.00`** (`#4:2, #5:1, #9:2, #10:1`) | **FAIL** |
| Paired RAG-ON vs. RAG-OFF | Align `>= +0.25`, Layout `>= 0.00` | Not run (operator dropped RAG-OFF) | SKIPPED |

## 2. Full 10-Video Execution Telemetry, PRISM Layout, and Blind Scores

- **Videos Executed:** **`10/10`** (`31/31` scenes, up from `9/10` / `34/35` in v3)
- **Scene Pass@1:** **`51.6%`** (`16/31`, up from `37.1%` in v3)
- **Scene Zero-Fallback Rate:** **`67.7%`** (`21/31`, up from `48.6%` in v3)
- **Scene Visual QA Pass Rate:** **`86.7%`** (`26/30` evaluated; `1` transport skip handled cleanly as `passed=None`; up from `65.7%` in v3)
- **PRISM Totals (31 scenes):** Overlap=`3`, Out-of-Bounds=`2`, Leakage=`9`, Occlusion=`0`, Shape-Overlap=`11` (**`25` total**, down **`-46.8%`** from `47` in v3)
- **`axes_plot` vs. Non-Axes Split:**
  - `axes_plot` (`n=15`): Pass@1 **`86.7%`** (`13/15`), Zero-Fallback **`100%`** (`15/15`), VQA **`100%`** (`15/15`), PRISM **`0`**
  - Non-axes (`n=16`): Pass@1 **`18.8%`** (`3/16`), Zero-Fallback **`37.5%`** (`6/16`), VQA **`73.3%`** (`11/15`), PRISM **`25`** (`100%` of all violations)
- **Blind Rubric Averages (1–5, `N=10`):** TEB **`3.30`** (`Acc 3.00 / Depth 3.10 / Flow 3.90 / Vis 3.80 / Layout 2.70`), EduVis **`3.05`** (`Clarity 2.90 / Scaffolding 3.20`), Curriculum **`3.50`** (`Align 3.70 / Grade 3.80 / Visual Ped 3.00`)
- **Element Layout Split:** Axes-heavy (`#1,#2,#3,#6,#7,#8`) **`3.50`** vs. Non-axes (`#4,#5,#9,#10`) **`1.50`**

| # | Subject / Grade | Topic | Scenes (Axes / Non) | Pass@1 | ZFB | VQA | PRISM (O/B/L/Occ/Shp) | Planner Used | Wall (Plan / Render) | TEB | EduVis | Layout | Curr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | math g9 | Factor quadratic trinomial | 3 (`1` / `2`) | 3/3 | 3/3 | 3/3 | 0/0/0/0/0 | `gemini-helium` | 127.6s (49.9s / 75.0s) | 4.80 | 4.00 | 5 | 5.00 |
| 2 | math g11 | Sinusoidal wave transforms | 4 (`3` / `1`) | 3/4 | 4/4 | 4/4 | 0/0/0/0/0 | `gemini-helium` | 223.6s (63.1s / 159.2s) | 4.80 | 4.50 | 4 | 4.67 |
| 3 | math g12 | Area between two curves | 3 (`3` / `0`) | 2/3 | 3/3 | 3/3 | 0/0/0/0/0 | `gemini-3.8-flash` | 183.6s (122.2s / 60.1s) | 4.00 | 4.00 | 3 | 4.00 |
| 4 | physics g12 | Young's double-slit | 3 (`0` / `3`) | 0/3 | 0/3 | 2/3 | 2/2/3/0/3 | `gemini-3.8-flash` | 204.2s (124.8s / 78.7s) | 3.20 | 3.00 | 2 | 3.67 |
| 5 | biology g11 | DNA transcription/translation | 3 (`0` / `3`) | 0/3 | 0/3 | 1/3 | 1/0/4/0/5 | `gemini-3.8-flash` | 457.5s (271.5s / 184.7s) | 1.80 | 1.50 | 1 | 2.00 |
| 6 | math g11 | Normal distribution (68-95-99.7) | 3 (`3` / `0`) | 2/3 | 3/3 | 3/3 | 0/0/0/0/0 | `gemini-3.5-flash-lite` | 396.9s (295.7s / 99.9s) | 3.40 | 3.00 | 3 | 3.33 |
| 7 | math g10 | Ellipse conics | 3 (`1` / `2`) | 1/3 | 2/3 | 2/2 | 0/0/0/0/1 | `gemini-3.5-flash-lite` | 124.6s (18.5s / 105.5s) | 2.80 | 3.00 | 2 | 3.67 |
| 8 | chemistry g10 | Acid-base titration | 3 (`3` / `0`) | 3/3 | 3/3 | 3/3 | 0/0/0/0/0 | `gemini-3.8-flash` | 217.1s (174.9s / 41.5s) | 3.40 | 3.00 | 4 | 3.33 |
| 9 | physics g12 | Statics and torque | 3 (`0` / `3`) | 1/3 | 2/3 | 3/3 | 0/0/1/0/0 | `gemini-3.8-flash` | 215.1s (88.1s / 125.8s) | 2.60 | 2.50 | 2 | 2.67 |
| 10 | biology g11 | Neuron action potential | 3 (`1` / `2`) | 1/3 | 1/3 | 2/3 | 0/0/1/0/2 | `gemini-3.5-flash-lite` | 63.3s (6.9s / 55.7s) | 2.20 | 2.00 | 1 | 2.67 |

## 3. Matched v3 (`0936c9f`) to v4 (`b51061e`) Deltas (`N=9`, `#3` Failed in v3)

| # | Subject / Grade | v4 Planner | TEB (v3 → v4) | EduVis (v3 → v4) | Layout (v3 → v4) | Curr (v3 → v4) |
|---|---|---|---|---|---|---|
| 1 | math g9 | `gemini-helium` | `4.60 → 4.80` (`+0.20`) | `4.67 → 4.00` (`-0.67`) | `4 → 5` (`+1`) | `5.00 → 5.00` (`+0.00`) |
| 2 | math g11 | `gemini-helium` | `4.60 → 4.80` (`+0.20`) | `4.67 → 4.50` (`-0.17`) | `3 → 4` (`+1`) | `5.00 → 4.67` (`-0.33`) |
| 4 | physics g12 | `gemini-3.8-flash` | `3.20 → 3.20` (`+0.00`) | `3.33 → 3.00` (`-0.33`) | `1 → 2` (`+1`) | `3.67 → 3.67` (`+0.00`) |
| 5 | biology g11 | `gemini-3.8-flash` | `4.20 → 1.80` (`-2.40`) | `4.00 → 1.50` (`-2.50`) | `2 → 1` (`-1`) | `4.67 → 2.00` (`-2.67`) |
| 6 | math g11 | `gemini-3.5-flash-lite` | `4.00 → 3.40` (`-0.60`) | `4.00 → 3.00` (`-1.00`) | `5 → 3` (`-2`) | `4.00 → 3.33` (`-0.67`) |
| 7 | math g10 | `gemini-3.5-flash-lite` | `3.40 → 2.80` (`-0.60`) | `3.33 → 3.00` (`-0.33`) | `3 → 2` (`-1`) | `3.67 → 3.67` (`+0.00`) |
| 8 | chemistry g10 | `gemini-3.8-flash` | `3.60 → 3.40` (`-0.20`) | `4.00 → 3.00` (`-1.00`) | `4 → 4` (`+0`) | `3.67 → 3.33` (`-0.34`) |
| 9 | physics g12 | `gemini-3.8-flash` | `2.60 → 2.60` (`+0.00`) | `2.67 → 2.50` (`-0.17`) | `1 → 2` (`+1`) | `3.00 → 2.67` (`-0.33`) |
| 10 | biology g11 | `gemini-3.5-flash-lite` | `2.60 → 2.20` (`-0.40`) | `2.67 → 2.00` (`-0.67`) | `1 → 1` (`+0`) | `3.33 → 2.67` (`-0.66`) |
| **Mean (9)** | All matched | mixed (`2/5/3`) | **`3.64 → 3.22`** (`-0.42`) | **`3.70 → 2.94`** (`-0.76`) | **`2.67 → 2.67`** (`+0.00`) | **`4.00 → 3.45`** (`-0.56`) |

## 4. Planner Stratification (`gemini-helium` vs. Fallback Tiers)

`gemini-4-hydrogen` returned `HTTP 503` on every attempt across both passes. `gemini-helium` stayed healthy only for `#1` and `#2` (`2/10`), then hit `503` cooldowns (`600s`) for the remaining `8/10` videos (versus `14/15` planned on `gemini-helium` in v3).

| Planner Actually Used | Videos (`n`) | TEB Avg | EduVis Avg | Layout Avg | Curr Avg | Pass@1 | PRISM Total |
|---|---|---|---|---|---|---|---|
| `gemini-helium` | `2` (`#1, #2`) | **`4.80`** | **`4.25`** | **`4.50`** | **`4.83`** | **`6/7`** (`85.7%`) | **`0`** |
| `gemini-3.8-flash` | `5` (`#3,#4,#5,#8,#9`) | `3.00` | `2.80` | `2.40` | `3.13` | `6/15` (`40.0%`) | `21` |
| `gemini-3.5-flash-lite` | `3` (`#6,#7,#10`) | `2.80` | `2.67` | `2.00` | `3.22` | `4/9` (`44.4%`) | `4` |

Note the topic-mix confound: `#1` and `#2` are simpler math topics (`4` of `7` scenes were `axes_plot`), while `#4`, `#5`, and `#9` were `0`-axes diagram topics. Even with that confound, `#1` (`4.60 → 4.80` TEB, `4 → 5` Layout) and `#2` (`4.60 → 4.80` TEB, `3 → 4` Layout) both **beat v3** when `gemini-helium` was available, whereas `#6` (pure `axes_plot` math) dropped (`4.00 → 3.40` TEB, `5 → 3` Layout) when downgraded to `gemini-3.5-flash-lite`.

## 5. Key Visual Observations (Direct `read_file` Audit, All 10 Sheets)

- **Best overall:** `#1` Factoring (`3/3` Pass@1, `0` PRISM, AC X-diagram + grouping + separated `-1` / `-2/3` roots), `#2` Sinusoidal (`4/4` ZFB, `0` PRISM, amplitude/period/phase-shift overlays), and `#3` Area between curves (`3/3` ZFB, `0` PRISM, recovered v3 execution crash).
- **Clean axes, weak data details:** `#6` Normal distribution (`±1σ`/`±2σ` dots floating off curve as standalone `points`; `68%`/`99.7%` omitted), `#8` Titration (nonlinear y-ticks, floating half-equiv dot, S2 kink, repeated buffer box).
- **Improved vs. v3 but still flawed:** `#9` Torque (`PRISM 7 → 1`, `Layout 1 → 2`, though S1 attaches `F=20 N` in empty space and S3 draws `r1=3 m` and `r2=2 m` equal), `#4` Double-slit (`Layout 1 → 2`, though S1 box crashes onto subtitle caption and S3 wave overflows y-axis), `#7` Ellipse (closed parametric ellipses work, but S1/S2 raw geometry overlaps labels).
- **Worst regressions / collisions:** `#5` DNA (`PRISM 10`, `Layout 2 → 1`, `TEB 4.20 → 1.80`: RNA Pol and mRNA strip smash directly over anticodons and `Large Subunit`) and `#10` Neuron (`PRISM 3`, `Layout 1`: `Resting Potential / -70mV` box hits membrane bar, `Na+ Influx` crushed inside channel box, S3 action-potential clipping gap).

## 6. Recommendation

Two clear conclusions hold together across all `10` videos (`31` scenes):

1. **Deterministic `axes_plot` works (`13/15` Pass@1, `15/15` VQA, `0` PRISM).** Keep `scene_compiler.py` intact and add a small guardrail nudging the planner to use `points_on_curve` for curve-bound dots (`#6`, `#8`).
2. **Freehand non-axes Manim remains structurally fragile (`3/16` Pass@1, `25/25` PRISM violations), even though `gemini-helium` availability clearly confounded the subjective mean.** For the cleanest decision, either run the 1-day 3-topic HTML/CSS/KaTeX/SVG prototype bakeoff (`Double-slit`, `Titration`, `Torque`) now per the triggered kill switch, or keep a single `axes_plot` + HTML/CSS/SVG hybrid in view while treating `gemini-helium` `503` instability as a real production constraint.

Full Harness v3 report (`0936c9f`) remains preserved in git history (`git show b51061e:BENCHMARK_REPORT.md`).
