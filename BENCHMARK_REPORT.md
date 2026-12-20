# Kindus STEM Video Agent Benchmark Report (Harness v3)

Generated: **2026-12-19 10:31 UTC**

Evaluation Scope: **10 Harness v3 videos** (`5` worst regression anchors from Harness 2.0 edge cases `[#3, #4, #5, #8, #10]` plus `5` new OpenStax edge-case topics spanning Statistics, Conics, Acid-Base Titration, Statics and Torque, and Neuron Action Potential; `35` scenes total) plus **5 paired `RAG-OFF` renders** (`#3, #4, #5, #8, #10`). All `13` completed late-hold, scene-aware 2x2 contact sheets were shuffled into a leak-free blind pack and graded by 3 parallel `antigravity-flash` subagents (`judge.py` rubrics, `cross_family=False`, each `RAG-ON`/`RAG-OFF` pair scored together by one judge).

Artifacts live in the session scratch directory under `h3_eval_v2/` (`items/`, `blind_sheets/`, `blind_key.json`, `blind_scores_unblinded.json`). Harness 2.0 baseline videos in `output/videos/` were left untouched.

## 1. Execution Telemetry, PRISM Layout, and Visual Alignment

- **Videos Evaluated (Main):** 10 (`35` scenes) | **Video Exec Success:** **90.0%** (`9/10`; `34/35` scenes passed)
- **Scene Pass@1 (No Retry, No Fallback):** **37.1%** (`13/35`, up from `30.3%` in Harness 2.0)
- **Scene Zero-Fallback Rate:** **48.6%** (`17/35`, down from `63.6%` in Harness 2.0)
- **Scene Visual QA Pass Rate:** **65.7%** (`23/35`, down from `93.9%` in Harness 2.0)
- **Visual Alignment Score (0-5):** **3.20 / 5.00** (Judged: `9/10` completed main videos, up from `2.88` in Harness 2.0)
- **Deduplicated PRISM Issues (Main 10):** Overlap=`4`, Out-of-Bounds=`1`, Layout Leakage=`11`, Occlusion=`0`, Shape-Overlap=`31` (`47` total, down from `106` in Harness 2.0)
- **Compiled `axes_plot` vs Raw Non-Axes `shape_overlap`:** `axes_plot` (`n=18`) averaged **`0.11`** (`2` total) vs non-axes raw scenes (`n=17`) averaging **`1.71`** (`29` total), a **`-93.6%`** reduction.
- **Tracked Execution Failure:** Both `main_03_math_g12` and `rag_off_03_math_g12` (Area between curves) compiled Scenes 1 and 2 (`axes_plot`) cleanly, then failed on Scene 3 (`two_panel_comparison`) because raw `gemini-3.5-flash-lite` repeatedly hallucinated `Polygon(..., bottom_curve=...)` and `axes.get_under_graph(..., x_range=...)`.

| # | Kind | Subject / Grade | Topic | Scenes Passed | Pass@1 | Fallback | Align (/5) | PRISM (O/B/L/Occ/Shp) | Planner | Axes Compiled |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | anchor (H2 #3) | math g9 | Factor quadratic trinomial by grouping | 3/3 | 3/3 | 0/3 | 4.50 | 0/0/0/0/0 | `gemini-helium` | 1 |
| 2 | anchor (H2 #4) | math g11 | Sinusoidal wave transformations | 4/4 | 2/4 | 1/4 | 4.30 | 0/1/0/0/1 | `gemini-helium` | 3 |
| 3 | anchor (H2 #5) | math g12 | Area enclosed between two curves | 2/3 (FAIL) | 0/3 | 2/3 | N/A | 0/0/0/0/0 | `gemini-helium` | 2 |
| 4 | anchor (H2 #8) | physics g12 | Young's double-slit interference | 4/4 | 1/4 | 3/4 | 2.60 | 2/0/0/0/7 | `gemini-helium` | 1 |
| 5 | anchor (H2 #10) | biology g11 | DNA transcription and translation | 4/4 | 0/4 | 3/4 | 3.80 | 0/0/9/0/6 | `gemini-helium` | 0 |
| 6 | new edge case | math g11 | Normal distribution (68-95-99.7 rule) | 3/3 | 2/3 | 1/3 | 3.50 | 0/0/0/0/0 | `gemini-helium` | 3 |
| 7 | new edge case | math g10 | Ellipse foci, vertices, and axes | 3/3 | 2/3 | 1/3 | 2.80 | 0/0/1/0/1 | `gemini-helium` | 2 |
| 8 | new edge case | chemistry g10 | Weak acid-strong base titration | 4/4 | 1/4 | 2/4 | 3.20 | 0/0/0/0/1 | `gemini-helium` | 3 |
| 9 | new edge case | physics g12 | Statics and torque equilibrium | 4/4 | 1/4 | 3/4 | 2.10 | 0/0/0/0/7 | `gemini-helium` | 1 |
| 10 | new edge case | biology g11 | Neuron action potential (Na+/K+) | 3/3 | 1/3 | 1/3 | 2.00 | 2/0/1/0/8 | `gemini-3.8-flash` | 1 |

## 2. TheoremExplainBench (TEB) and EduVisBench End-to-End Evaluation

- **Videos Judged (Main):** `9/10` (`main_03_math_g12` excluded from score averages because Scene 3 failed)
- **Judge:** `antigravity-flash` blinded contact-sheet judges (`cross_family=False`)
- **TEB Overall Score (1-5):** **3.64 / 5.00** (up from `3.34` in Harness 2.0)
- **EduVisBench Overall Score (1-5):** **3.70 / 5.00** (up from `3.23` in Harness 2.0)
- **TEB Dimension Averages:** Accuracy=`3.89`, Depth=`3.78`, Logical Flow=`4.11`, Visual Relevance=`3.78`, Element Layout=`2.67` (vs H2: `3.90 / 3.20 / 3.60 / 3.50 / 2.50`)
- **EduVisBench Averages:** Clarity=`3.22`, Scaffolding=`3.78` (vs H2: `3.00 / 3.10`)
- **Element Layout Split by Archetype Mix:** Heavy `axes_plot` topics (`#1, #2, #6, #7, #8`) averaged **`3.80`** (`4, 3, 5, 3, 4`). Non-axes-dominated geometric/card topics (`#4, #5, #9, #10`) averaged **`1.25`** (`1, 2, 1, 1`).

| # | Subject / Grade | Duration | TEB (/5) | EduVis (/5) | Acc / Depth / Flow / Vis / Layout | Curr (/5) | Panel Badges | RAG Chunks |
|---|---|---|---|---|---|---|---|---|
| 1 | math g9 | 29.6s | 4.60 | 4.67 | 5 / 4 / 5 / 5 / 4 | 5.00 | `1/3, 2/3, 3/3, 3/3` | `13997, 5049, 5047` |
| 2 | math g11 | 41.4s | 4.60 | 4.67 | 5 / 5 / 5 / 5 / 3 | 5.00 | `1/4, 2/4, 3/4, 4/4` | `15722, 15720, 6308` |
| 4 | physics g12 | 45.8s | 3.20 | 3.33 | 3 / 4 / 4 / 4 / 1 | 3.67 | `1/4, 2/4, 3/4, 4/4` | `4394, 4398, 4396` |
| 5 | biology g11 | 57.33s | 4.20 | 4.00 | 5 / 5 / 5 / 4 / 2 | 4.67 | `1/4, 2/4, 3/4, 4/4` | `884, 854, 889` |
| 6 | math g11 | 30.67s | 4.00 | 4.00 | 4 / 3 / 4 / 4 / 5 | 4.00 | `1/3, 2/3, 3/3, 3/3` | `6739, 16438, 16386` |
| 7 | math g10 | 34.8s | 3.40 | 3.33 | 4 / 3 / 4 / 3 / 3 | 3.67 | `1/3, 2/3, 3/3, 3/3` | `14527, 5421, 14528` |
| 8 | chemistry g10 | 46.87s | 3.60 | 4.00 | 3 / 3 / 4 / 4 / 4 | 3.67 | `1/4, 2/4, 3/4, 4/4` | `2874, 10730, 10724` |
| 9 | physics g12 | 43.27s | 2.60 | 2.67 | 2 / 4 / 3 / 3 / 1 | 3.00 | `1/4, 2/4, 3/4, 4/4` | `11812, 3562, 3579` |
| 10 | biology g11 | 33.07s | 2.60 | 2.67 | 4 / 3 / 3 / 2 / 1 | 3.33 | `1/3, 2/3, 3/3, 3/3` | `1353, 1347, 1355` |

### Regression Anchor Deltas (Harness 2.0 to Harness v3)

| Anchor | Align | TEB | EduVis | Layout | PRISM Total |
|---|---|---|---|---|---|
| H2 #3 Factoring g9 | `1.50 -> 4.50` (`+3.00`) | `3.00 -> 4.60` (`+1.60`) | `2.67 -> 4.67` (`+2.00`) | `4.0 -> 4.0` | `0 -> 0` |
| H2 #4 Sinusoidal g11 | `3.30 -> 4.30` (`+1.00`) | `3.80 -> 4.60` (`+0.80`) | `4.00 -> 4.67` (`+0.67`) | `2.0 -> 3.0` | `31 -> 2` |
| H2 #8 Double-slit g12 | `2.80 -> 2.60` (`-0.20`) | `3.20 -> 3.20` (`+0.00`) | `3.33 -> 3.33` (`+0.00`) | `2.0 -> 1.0` | `3 -> 9` |
| H2 #10 DNA transcription g11 | `2.80 -> 3.80` (`+1.00`) | `3.20 -> 4.20` (`+1.00`) | `3.00 -> 4.00` (`+1.00`) | `2.0 -> 2.0` | `18 -> 15` |

## 3. Stage A Routing and API Telemetry (All 15 Runs)

Stage A chain: `gemini-4-hydrogen` -> `gemini-helium` -> `gemini-3.8-flash` -> `gemini-3.5-flash-lite` (`reasoning_effort` unset, `max_retries=0`, `600.0s` planner timeout). Stage B generation, `AxesPlotSpec`, and repairs all routed exclusively to `gemini-3.5-flash-lite`.

| Role | Model | OK | Fail | Median Latency | Max Latency | Error Breakdown |
|---|---|---|---|---|---|---|
| `stage_a_plan` | `gemini-4-hydrogen` | 0 | 7 | N/A | N/A | `7` x `503` |
| `stage_a_plan` | `gemini-helium` | 14 | 2 | `25.24s` | `38.09s` | `2` x `503` |
| `stage_a_plan` | `gemini-3.8-flash` | 1 | 1 | `108.41s` | `108.41s` | `1` x `503` |
| `stage_a_plan` | `gemini-3.5-flash-lite` | 1 | 1 | `3.57s` | `3.57s` | `1` x `503` |
| `stage_b_axes_spec` | `gemini-3.5-flash-lite` | 25 | 10 | `1.92s` | `10.88s` | `10` x `503` |
| `stage_b_gen` | `gemini-3.5-flash-lite` | 30 | 14 | `4.70s` | `12.78s` | `14` x `503` |
| `stage_b_repair` | `gemini-3.5-flash-lite` | 67 | 19 | `3.55s` | `11.38s` | `18` x `503`, `1` x timeout |

Zero `429` rate-limit errors occurred across all `182` API calls. The raised `600.0s` planner timeout prevented `gemini-3.8-flash` (`108.41s`) from timing out on `main_10_biology_g11` (the old `60.0s` default would have aborted it).

## 4. Grade 9-12 Curriculum Alignment and Paired RAG-ON vs RAG-OFF Ablation

- **All Completed Main Videos (`9/10` judged):** Curriculum Overall = **4.00 / 5.00** (Alignment `4.00`, Grade Appropriateness `4.44`, Visual Pedagogy `3.56`; up from `3.67` in Harness 2.0)
- **Valid Paired Ablation Topics:** `4/5` (`#4, #5, #8, #10`; `#3` Area between curves failed Scene 3 in both arms)
- **Curriculum Alignment:** RAG-ON `4.00` vs RAG-OFF `3.75` (**Δ +0.25**)
- **Grade Appropriateness:** RAG-ON `4.25` vs RAG-OFF `4.00` (**Δ +0.25**)
- **Visual Pedagogy:** RAG-ON `3.25` vs RAG-OFF `3.00` (**Δ +0.25**)
- **Curriculum Overall (1-5):** RAG-ON **`3.83`** vs RAG-OFF **`3.58`** (**Δ +0.25**, reversing Harness 2.0's **`-0.50`** regression)
- **TEB Overall (1-5):** RAG-ON `3.40` vs RAG-OFF `3.50` (**Δ -0.10**)
- **Element Layout (1-5):** RAG-ON `2.00` vs RAG-OFF `2.25` (**Δ -0.25**)

| # | Subject / Grade | Topic | RAG-ON Curr | RAG-OFF Curr | Δ Curr | RAG-ON TEB | RAG-OFF TEB | Chunk IDs |
|---|---|---|---|---|---|---|---|---|
| 4 | physics g12 | Young's double-slit interference | 3.67 | 3.33 | +0.34 | 3.20 | 3.60 | `4394, 4398, 4396` |
| 5 | biology g11 | DNA transcription and translation | 4.67 | 3.67 | +1.00 | 4.20 | 3.60 | `884, 854, 889` |
| 8 | chemistry g10 | Weak acid-strong base titration | 3.67 | 3.67 | +0.00 | 3.60 | 3.40 | `2874, 10730, 10724` |
| 10 | biology g11 | Neuron action potential (Na+/K+) | 3.33 | 3.67 | -0.34 | 2.60 | 3.40 | `1353, 1347, 1355` |

## 5. Harness v3 Exit Criteria Check

1. **Every contact sheet shows all scenes (`0` skipped, `0` premature blank hold frames):** **PARTIAL.** `0/13` skipped scenes (PASS). `2/13` sheets flagged `blank_or_premature_frame=True` (`main_07_math_g10` half-drawn ellipse in Scene 3; `rag_off_05_biology_g11` faded tRNA mid-transition). Zero empty/blank canvases.
2. **Planners complete without premature SDK retries or wasted `429` probes:** **PASS.** `max_retries=0`, `0` `429` errors across `182` calls, `gemini-helium` planned `14/15` videos, `gemini-3.8-flash` planned `1/15` at `108.41s`, and circuit breaker skipped `gemini-4-hydrogen` cleanly after `503`s.
3. **Deduplicated `axes_plot` `shape_overlap` drops >= 70% vs raw non-compiled scenes:** **PASS.** `0.11` vs `1.71` (`-93.6%`).
4. **`Element Layout` reaches `3.20` or higher (up from `2.50`):** **FAIL.** Main-9 averaged `2.67`. Compiled `axes_plot` topics reached `3.80`, while raw non-axes geometric/card topics (`#4, #5, #9, #10`) dragged the mean down at `1.25`.
5. **Paired `RAG-ON` vs `RAG-OFF` `Curriculum Overall` delta >= `0.00`:** **PASS.** `+0.25` (`3.83` vs `3.58`), reversing `-0.50`.
