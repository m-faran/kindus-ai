# Kindus STEM Video Agent Benchmark Report (Harness v4, PR-05)

Generated: **2026-12-21** | Commit: **`b51061e`** (`main`, 4 unpushed commits ahead of `f43ff41`)

Evaluation Scope: **5 RAG-ON Harness v4 videos** (`15` scenes total) covering all 4 STEM subjects plus both axes-heavy and non-axes topics (`#3` Area between curves, `#4` Double-slit interference, `#7` Ellipse conics, `#8` Acid-base titration, `#10` Neuron action potential). Per operator scope change, **RAG-OFF runs were dropped** and the batch was shortened from `10` to `5` videos. All `5` scene-aware late-hold 2x2 contact sheets were shuffled into sanitized labels (`A`–`E`) and graded blindly in one pass by a read-only `research` vision subagent using `judge.py` rubrics (`cross_family=False`). Every contact sheet was also inspected directly with `read_file`.

Artifacts live in `/tmp/kindus-verify-evidence/v4_v2_eval/` (`h4_eval_results.json`, `sheets/`, `blind/`, `blind_map.json`, `blind_scores_unblinded.json`), MP4s in `output/videos_h4/`. Earlier baselines in `output/videos/` (`20` MP4s) and `output/videos_h3/` (`13` MP4s) were left untouched. Dev Postgres stayed unchanged (`DEV_JOBS_BEFORE=25 == DEV_JOBS_AFTER=25`, `curriculum_chunks=9681`).

## 1. Stay-or-Pivot Exit Gate Verdict: **PIVOT TRIGGERED (Operator Review Pending)**

| Exit Gate Bar | Target (Stay on Manim) | Harness v4 (`N=5`, RAG-ON) | Status |
|---|---|---|---|
| Video execution | `10/10` main + `5/5` RAG-OFF | `5/5` (`100%`) RAG-ON (`15/15` scenes, incl. `#3` which failed in v3); RAG-OFF skipped | PASS (reduced scope) |
| Scene Pass@1 | `>= 70.0%` | **`46.7%`** (`7/15`) — `axes_plot`: **`87.5%`** (`7/8`), non-axes: **`0.0%`** (`0/7`) | **FAIL** |
| Overall Element Layout | `>= 3.30` (hard stop `< 3.20`) | **`2.40 / 5.00`** (`#3:3, #4:2, #7:2, #8:4, #10:1`) | **FAIL** |
| Non-axes Element Layout | `>= 2.50` | **`1.50 / 5.00`** (`#4:2, #10:1`; `1.67` if including mixed `#7`) | **FAIL** |
| Paired RAG-ON vs. RAG-OFF | Align `>= +0.25`, Layout `>= 0.00` | Not run (operator dropped RAG-OFF) | SKIPPED |

**Decision trigger:** Non-axes Element Layout (`1.50`) and overall Element Layout (`2.40`) both missed the pre-committed bars in [HARNESS_V4_V2_PLAN.md](plans/HARNESS_V4_V2_PLAN.md). Under the kill switch, stop raw Manim non-axes tuning and run a 1-day 3-topic HTML/CSS/KaTeX/SVG prototype bakeoff (`Double-slit`, `Titration`, `Torque`) at equal model tier, pending operator approval. Keep `axes_plot` intact as a strong deterministic baseline (`7/8` Pass@1, `0` PRISM violations).

## 2. Execution Telemetry, PRISM Layout, and Visual Quality

- **Videos Executed:** `5/5` (`15/15` scenes passed) | **Duration range:** `25.67s`–`32.33s`
- **Scene Pass@1:** **`46.7%`** (`7/15`; up from `37.1%` in v3)
- **Scene Zero-Fallback Rate:** **`60.0%`** (`9/15`; up from `48.6%` in v3)
- **Scene Visual QA Pass Rate:** **`85.7%`** (`12/14` evaluated; `1` transport skip returned `passed=None` cleanly without triggering repair; up from `65.7%` in v3)
- **PRISM Totals (15 scenes):** Overlap=`2`, Out-of-Bounds=`2`, Leakage=`4`, Occlusion=`0`, Shape-Overlap=`6` (`14` total across `5` videos; `0` on `axes_plot`, `14` on non-axes)
- **`axes_plot` vs. Raw Non-Axes Split:**
  - `axes_plot` (`n=8`): Pass@1 **`87.5%`** (`7/8`), Zero-Fallback **`100%`** (`8/8`), VQA **`100%`** (`8/8`), PRISM **`0`**
  - Non-axes (`n=7`): Pass@1 **`0.0%`** (`0/7`), Zero-Fallback **`14.3%`** (`1/7`), VQA **`66.7%`** (`4/6`), PRISM **`14`** (`2/2/4/0/6`)
- **Blind Rubric Averages (1–5, `N=5`):** TEB **`3.12`** (`Acc 2.60 / Depth 2.80 / Flow 4.00 / Vis 3.80 / Layout 2.40`), EduVis **`3.00`** (`Clarity 3.00 / Scaffolding 3.00`), Curriculum **`3.47`** (`Align 3.60 / Grade 3.80 / Visual Ped 3.00`)
- **Element Layout Split:** Axes-heavy (`#3, #8`) **`3.50`** vs. Non-axes (`#4, #10`) **`1.50`**

| # | Subject / Grade | Archetypes (S1 / S2 / S3) | Pass@1 | ZFB | VQA | PRISM (O/B/L/Occ/Shp) | Planner Used | Wall (Plan / Render) | TEB | EduVis | Layout | Curr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | math g12 | `axes` / `axes` / `axes` | 2/3 | 3/3 | 3/3 | 0/0/0/0/0 | `gemini-3.8-flash` | 183.6s (122.2s / 60.1s) | 4.00 | 4.00 | 3 | 4.00 |
| 4 | physics g12 | `geom` / `geom` / `2panel` | 0/3 | 0/3 | 2/3 | 2/2/3/0/3 | `gemini-3.8-flash` | 204.2s (124.8s / 78.7s) | 3.20 | 3.00 | 2 | 3.67 |
| 7 | math g10 | `geom` / `geom` / `axes` | 1/3 | 2/3 | 2/2 | 0/0/0/0/1 | `gemini-3.5-flash-lite` | 124.6s (18.5s / 105.5s) | 2.80 | 3.00 | 2 | 3.67 |
| 8 | chemistry g10 | `axes` / `axes` / `axes` | 3/3 | 3/3 | 3/3 | 0/0/0/0/0 | `gemini-3.8-flash` | 217.1s (174.9s / 41.5s) | 3.40 | 3.00 | 4 | 3.33 |
| 10 | biology g11 | `geom` / `part` / `axes` | 1/3 | 1/3 | 2/3 | 0/0/1/0/2 | `gemini-3.5-flash-lite` | 63.3s (6.9s / 55.7s) | 2.20 | 2.00 | 1 | 2.67 |

## 3. Matched v3 (`0936c9f`) to v4 (`b51061e`) Deltas (`N=4`, `#3` Failed in v3)

| # | Topic | TEB (v3 → v4) | EduVis (v3 → v4) | Layout (v3 → v4) | Curr (v3 → v4) |
|---|---|---|---|---|---|
| 4 | Double-slit g12 | `3.20 → 3.20` (`+0.00`) | `3.33 → 3.00` (`-0.33`) | `1 → 2` (`+1`) | `3.67 → 3.67` (`+0.00`) |
| 7 | Ellipse conics g10 | `3.40 → 2.80` (`-0.60`) | `3.33 → 3.00` (`-0.33`) | `3 → 2` (`-1`) | `3.67 → 3.67` (`+0.00`) |
| 8 | Acid-base titration g10 | `3.60 → 3.40` (`-0.20`) | `4.00 → 3.00` (`-1.00`) | `4 → 4` (`+0`) | `3.67 → 3.33` (`-0.34`) |
| 10 | Neuron action potential g11 | `2.60 → 2.20` (`-0.40`) | `2.67 → 2.00` (`-0.67`) | `1 → 1` (`+0`) | `3.33 → 2.67` (`-0.66`) |
| **Mean (4)** | Matched topics | **`3.20 → 2.90`** (`-0.30`) | **`3.33 → 2.75`** (`-0.58`) | **`2.25 → 2.25`** (`+0.00`) | **`3.58 → 3.33`** (`-0.25`) |

## 4. Routing Confound, Direct Visual Audit, and Verify Pass

- **Confound (API `503` cooldowns):** `gemini-4-hydrogen` and `gemini-helium` both returned `HTTP 503` during the batch and entered the `600s` cooldown. Stage A planned `3/5` videos on `gemini-3.8-flash` (`122.2s`–`174.9s`) and `2/5` on `gemini-3.5-flash-lite` (`6.9s`–`18.5s`), vs. `14/15` on `gemini-helium` in v3. Attempt-3 `gemini-helium` escalation was skipped to `gemini-3.5-flash-lite` on cooldown. Note that `gemini-3.8-flash` planning accounted for `61%`–`81%` of total wall-clock on `#3`, `#4`, and `#8`.
- **Direct visual audit (`read_file` on all 5 sheets):**
  - `#3` Area between curves: crisp shaded integral, strip, and leader line; minor stray `\` in S1 box, crowded `(0,0)`/`ΔA Strip` in S2, floating `Enclosed Area` tick in S3.
  - `#4` Double-slit: S1 yellow `Coherent Waves Interfere` box crashes across the subtitle caption; S2 `S1` label clips the `d` brace; S3 intensity wave overflows left of the y-axis.
  - `#7` Ellipse: clean closed parametric ellipse in S1–S3; S1 overlaps `y` label and vertices; S2 shows a detached green dot with broken dashed line.
  - `#8` Titration: clean 3-scene `axes_plot` progression; S1 has nonlinear y-ticks and a floating half-equivalence dot below the curve; S2 has a non-monotonic kink; S3 repeats the buffer equation on the excess-base plateau.
  - `#10` Neuron: S1 crashes the `Resting Potential / -70mV` box across the membrane bar and leaks `-70mV` past its edge; S2 crushes `Na+ Influx` onto the membrane border; S3 `axes_plot` shows a clipping discontinuity gap around `x≈2.5–3.5`.
- **PR-05 verify pass (`v4_v2_check`, fixture seed):** Completed cleanly (`JOB_ID=14fcdfe11471`, `3` scenes, `36.67s`, `['particle_motion', 'two_panel_comparison', 'axes_plot']`), `control-kindus status` reported `runs: []`, and full pytest at `b51061e` passed (`130 passed, 1 warning in 166.83s`).
- **PR-01 to PR-04 targeted gate summary:** PR-01 `0/5` false VQA rejects on `axes_plot` (`5/5` pass vs. `10/24` baseline); PR-02 `1.994 ms` median validation latency (`<50 ms` gate) and `7/7` skeletons; PR-03 `0.67` avg repairs/scene (`<=1.0` gate) and `256.5s` median wall-clock (`>180s` gate, planning-bound); PR-04 `7/7` Manim-guarded `test_scene_compiler.py` fixtures (`0` violations) and `6/6` `vqa=True` / `0` fallbacks on live `v4_pr04` (`ellipse` + `titration`).

Full Harness v3 report (`0936c9f`) remains preserved in git history (`git show b51061e:BENCHMARK_REPORT.md`).
