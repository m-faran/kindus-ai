# Kindus STEM Video Agent — Benchmark Report

Generated: **2026-12-16 14:18 UTC**

Evaluation Scope: **All 10 post-refactor videos in `output/videos/`** (commit `8da9d78`, post-backfill 9,681-chunk OpenStax corpus) plus `4` paired `RAG-OFF` counterfactual renders, graded by one consistent blinded judge (`antigravity-pro`) using the `judge.py` 2x2 contact-sheet rubrics (`cross_family=False`, zero Google AI Studio judge quota).

## 1. Execution Telemetry, PRISM Layout & Visual Alignment (10 Videos / 30 Scenes)

- **Videos Evaluated:** 10 (`30` scenes) | **Video Exec Success:** **100.0%**
- **Scene Pass@1 (No Retry, No Fallback):** **36.7%** (`11/30`)
- **Scene Zero-Fallback Rate:** **63.3%** (`19/30`)
- **Scene Visual QA Pass Rate:** **90.0%** (`27/30`)
- **Visual Alignment Score (0-5):** **3.03 / 5.00** (Judged: 10/10, Judge: `antigravity-pro (blinded contact-sheet judge, judge.py rubrics)`, cross_family=False)
- **PRISM Issues Logged Across Scenes:** Overlap=`0`, Out-of-Bounds=`0`, Layout Leakage=`0`, Occlusion=`0`, Shape-Overlap=`33`

| Job ID | Subject / Grade | Topic | Pass@1 Scenes | Fallback Scenes | Alignment (/5) | PRISM (O/B/L/Occ/Shp) | Archetypes |
|---|---|---|---|---|---|---|---|
| `0c425a1e3dd3` | biology g11 | How do passive transport, osmosis, and active tr... | 0/3 | 2/3 | 2.00 | 0/0/0/0/3 | particle_motion, geometric_diagram, process_flow |
| `c1506e6577b2` | biology g11 | How do photosynthesis light-dependent reactions ... | 1/3 | 1/3 | 3.50 | 0/0/0/0/0 | particle_motion, process_flow, geometric_diagram |
| `bec711ab6d0a` | chemistry g10 | How is blistered copper purified further? | 2/3 | 1/3 | 3.30 | 0/0/0/0/8 | geometric_diagram, particle_motion, process_flow |
| `f8313059a9a3` | chemistry g10 | Why magnesium reacts with steam, and not with ho... | 2/3 | 1/3 | 3.00 | 0/0/0/0/3 | two_panel_comparison, particle_motion, axes_plot |
| `b597b6b58092` | math g9 | How do you solve a system of two linear equation... | 2/3 | 0/3 | 2.00 | 0/0/0/0/0 | axes_plot |
| `d5a76aefe513` | math g10 | How do exponential functions and logarithmic fun... | 1/3 | 2/3 | 3.50 | 0/0/0/0/9 | axes_plot, two_panel_comparison, process_flow |
| `fc41b1b00706` | math g11 | How does a box plot display quartiles, the media... | 1/3 | 0/3 | 3.00 | 0/0/0/0/0 | geometric_diagram, axes_plot |
| `10c8e730583b` | math g12 | How does the Mean Value Theorem guarantee a poin... | 1/3 | 1/3 | 3.70 | 0/0/0/0/2 | axes_plot |
| `923ebac36577` | physics g10 | Why do objects in uniform circular motion accele... | 0/3 | 2/3 | 3.80 | 0/0/0/0/8 | particle_motion, axes_plot |
| `1009c2a85b36` | physics g12 | How does Bohr's model of the hydrogen atom expla... | 1/3 | 1/3 | 2.50 | 0/0/0/0/0 | geometric_diagram, energy_stack, axes_plot |

## 2. TheoremExplainBench (TEB) & EduVisBench End-to-End Evaluation

- **Videos Evaluated:** 10 (Judged: 10/10, Render Errors: 0, Judge Errors: 0) | **Coder:** `gemini-3.5-flash-lite` | **Planner:** `gemini-3.5-flash-lite` (8 new) + `gemini-4-hydrogen` (2 chem) | **Judge:** `antigravity-pro (blinded contact-sheet judge, judge.py rubrics)` (cross_family=False)
- **TEB Overall Score (1-5):** **3.00 / 5.00**
- **EduVisBench Overall Score (1-5):** **2.95 / 5.00**
- **TEB Dimension Averages:** Accuracy=3.35, Depth=2.70, Logical Flow=3.35, Visual Relevance=3.20, Element Layout=2.40
- **EduVisBench Averages:** Clarity=2.60, Scaffolding=2.90

| Job ID | Subject / Grade | Topic | Duration | TEB (/5) | EduVis (/5) | Acc / Depth / Flow / Vis / Layout | RAG Chunks |
|---|---|---|---|---|---|---|---|
| `0c425a1e3dd3` | biology g11 | How do passive transport, osmosis, and active ... | 31.4s | 2.20 | 2.00 | 3.0/2.0/2.0/2.0/2.0 | `479, 485, 465` |
| `c1506e6577b2` | biology g11 | How do photosynthesis light-dependent reaction... | 34.8s | 3.60 | 3.67 | 4.0/3.0/4.0/4.0/3.0 | `623, 7390, 7403` |
| `bec711ab6d0a` | chemistry g10 | How is blistered copper purified further? | 33.27s | 3.20 | 3.33 | 4.0/3.0/4.0/3.0/2.0 | `abstained` |
| `f8313059a9a3` | chemistry g10 | Why magnesium reacts with steam, and not with ... | 36.6s | 3.00 | 3.00 | 3.0/3.0/4.0/3.0/2.0 | `2984, 3026, 10745` |
| `b597b6b58092` | math g9 | How do you solve a system of two linear equati... | 30.0s | 2.40 | 2.00 | 2.0/2.0/2.0/3.0/3.0 | `4997, 4998, 4995` |
| `d5a76aefe513` | math g10 | How do exponential functions and logarithmic f... | 34.0s | 3.40 | 3.67 | 4.0/3.0/4.0/4.0/2.0 | `5405, 14492, 5399` |
| `fc41b1b00706` | math g11 | How does a box plot display quartiles, the med... | 28.73s | 2.80 | 2.83 | 2.5/3.0/3.0/3.0/2.5 | `6644, 6645, 16240` |
| `10c8e730583b` | math g12 | How does the Mean Value Theorem guarantee a po... | 30.4s | 3.40 | 3.17 | 4.0/3.0/3.5/4.0/2.5 | `2182, 2179, 2177` |
| `923ebac36577` | physics g10 | Why do objects in uniform circular motion acce... | 33.0s | 3.60 | 3.50 | 4.0/3.0/4.0/4.0/3.0 | `5587, 5588, 14753` |
| `1009c2a85b36` | physics g12 | How does Bohr's model of the hydrogen atom exp... | 33.53s | 2.40 | 2.33 | 3.0/2.0/3.0/2.0/2.0 | `4563, 4559, 13334` |

### Diagnostic Highlights (Strengths & Weaknesses)

- **`0c425a1e3dd3` (biology g11):** How do passive transport, osmosis, and active transport move molecules across a cell membrane?
  - Strengths: Panel 2 clearly distinguishes water (blue) and solute (yellow) across a semipermeable membrane with a legible caption.; Panel 2 explicitly links water movement to solute concentration differences.
  - Weaknesses: Panel 3 has garbled overlapping title characters on an empty canvas, and Panel 4 omits any pump, membrane, or ATP diagram.; Panel 1 has a barely visible mid-fade caption and shows more dots on the Low Concentration side than High Concentration.
- **`c1506e6577b2` (biology g11):** How do photosynthesis light-dependent reactions and the Calvin cycle convert sunlight into glucose?
  - Strengths: Clear pathway progression linking Sunlight -> ATP/NADPH -> RuBP/RuBisCO -> 3-C G3P -> 6-C Glucose.; Effective carbon accounting (two 3-C G3P to one 6-C C6H12O6) with uncluttered panel layouts.
  - Weaknesses: Panel 4 clips 'Light' inside the summary box and uses tiny font for 'Long-Term Storage'.; Panel 2 leaves a dangling arrow into blank space omitting RuBP regeneration, and Panel 3's caption is dim mid-fade.
- **`bec711ab6d0a` (chemistry g10):** How is blistered copper purified further?
  - Strengths: Accurately tracks Cu -> Cu^2+ + 2e^- oxidation, CuSO_4 electrolyte, Cu^2+ migration, gold/silver sludge, and 99.99% purity.; Clear three-step progression from cell setup to ion migration and impurity separation.
  - Weaknesses: Frame 1 cell border cuts directly through Anode and Cathode labels, and frame 3 has a sparse layout with a nearly invisible mid-fade caption.; Scene 3 abandons the cell diagram for tight-padded flowchart boxes, dims the equation, and omits cathode reduction Cu^2+ + 2e^- -> Cu and DC polarity.
- **`f8313059a9a3` (chemistry g10):** Why magnesium reacts with steam, and not with hot and cold water?
  - Strengths: Clear temperature comparison (20°C cold water vs 80°C hot water vs heated steam) and balanced steam equation.; Frame 4 links thermal energy from steam to overcoming an activation energy barrier.
  - Weaknesses: H_2 Gas hits the vessel border with unlabeled dots in frame 2; equation box overlaps title descenders in frames 3-4; curve intersects Activation Energy (Steam) in frame 4.; Frame 3 has a blank caption, empty incomplete plot, and garbled Reaction Coordinate label; energy curve shows ΔH = 0 and omits surface passivation.
- **`b597b6b58092` (math g9):** How do you solve a system of two linear equations by graphing and finding their intersection?
  - Strengths: Panel 1 accurately plots y = -x + 3 and marks point (1, 2) with clear contrast.; Panel 4 uses dashed projections to both axes to highlight coordinates (2, 1).
  - Weaknesses: Changes equations between scenes (y = -x + 3, then y = -0.5x + 2 and y = 2x - 3, then y = 0.5x and y = -x + 3) and swaps line colors.; Panel 3 is mostly blank, axes lack numeric tick labels, and Panel 4's caption is barely readable mid-fade.
- **`d5a76aefe513` (math g10):** How do exponential functions and logarithmic functions behave as inverses of each other?
  - Strengths: Concrete base-2 walkthrough connects (1, 2) on y = 2^x to (2, 1) on y = log_2(x) across y = x.; Clean 3-stage flow from exponential curve to geometric reflection and algebraic cancellation.
  - Weaknesses: Curve cuts the (1, 2) label in frame 1, y = x cuts its label in frames 2-3, and apply labels overlap box borders in frame 4.; Frame 3 caption is mid-fade and nearly invisible, Result: x box is dimmed in frame 4, and log_2(x) is cropped at Quadrant I without log_2(2^x) = x or x > 0.
- **`fc41b1b00706` (math g11):** How does a box plot display quartiles, the median, and the interquartile range of a data set?
  - Strengths: 70% keyframe clearly constructs a scaled box-and-whisker plot (1, 2, 7, 9, 11.5) with IQR = Q3 - Q1.; Clean color separation of whiskers, box (Q1 to Q3), and median line.
  - Weaknesses: 45% panel is almost completely blank (only one floating dash) and 20% panel shows a very dim mid-fade summary box.; 90% panel uses an irrelevant vertical y-axis and displays 'IQR = 11 - 4 = 7', contradicting both Scene 2 (Q1=2, Q3=9) and its own axis ticks.
- **`10c8e730583b` (math g12):** How does the Mean Value Theorem guarantee a point where instantaneous rate of change equals average rate of change?
  - Strengths: Color-codes endpoints, secant line, and parallel tangent line consistently across diagrams.; States the continuity/differentiability assumption on [a, b] and exact MVT equation.
  - Weaknesses: Formula box top border touches the title in both 3/3 frames, 'a' sits against the y-axis in Scene 1, and 'c' overlaps the axes in Scenes 2 and 3.; Changes curve geometry across all three scenes, switches y-axis label from f(x) to y, and pairs Scene 2 with a secant-setup caption.
- **`923ebac36577` (physics g10):** Why do objects in uniform circular motion accelerate toward the center even at constant speed?
  - Strengths: Clear circular tangent/inward vectors and clean a_c = v^2 / r and F_c = m v^2 / r formula boxes.; Includes a quadratic a_c vs. v graph showing nonlinear velocity scaling.
  - Weaknesses: Label 'v=2, a_c=4' crosses directly through the parabolic curve on an unlabeled-tick plot, and tiny 'a_c' touches the circle stroke.; Skips vector subtraction (delta v) to explain why direction change causes inward acceleration, and uses literal underscores ('a_c', 'F_c').
- **`1009c2a85b36` (physics g12):** How does Bohr's model of the hydrogen atom explain discrete photon emission and absorption energy levels?
  - Strengths: Correctly states the quantized photon energy relation ΔE = E_i - E_f = hf.; Frame 2 downward arrow from n = 3* to n = 2 correctly shows emission direction.
  - Weaknesses: Frame 1 atom is minuscule and unlabeled, frames 3-4 place the equation inside completely empty E vs n axes, and frame 3 has a blank caption.; Equal n = 1, 2, 3* spacing misrepresents hydrogen 1/n^2 levels, mixes E_i with literal E_f, and omits photon absorption.

## 3. Grade 9–12 Curriculum RAG Retrieval Benchmark (9,681-Chunk Corpus)

- **Queries Evaluated:** 12 in-domain + 4 out-of-corpus abstention checks
- **Live 10-Video RAG Routing:** 9/9 in-corpus topics retrieved 3 OpenStax chunks; 1/1 out-of-corpus topic (`bec711ab6d0a`, blister copper) abstained cleanly
- **Hit@1:** **83.3%** | **Recall@3:** **91.7%** | **MRR:** **0.861** | **Abstention Accuracy:** **100.0%**

| Grade | Queries | Hit@1 | Recall@3 | MRR |
|---|---|---|---|---|
| Grade 10 | 5 | 80.0% | 100.0% | 0.867 |
| Grade 11 | 3 | 100.0% | 100.0% | 1.000 |
| Grade 12 | 2 | 50.0% | 50.0% | 0.500 |
| Grade 9 | 2 | 100.0% | 100.0% | 1.000 |

## 4. Grade 9–12 Curriculum Alignment & RAG-ON vs. RAG-OFF Ablation

- **All In-Corpus Videos (9/9 judged):** Curriculum Overall = **3.15 / 5.00** (Alignment `3.39`, Grade Appropriateness `3.50`, Visual Pedagogy `2.56`)
- **Paired Ablation Topics:** 4 (Valid Curr Pairs: 4/4, Valid TEB Pairs: 4/4, RAG-OFF Render Errors: 0) | **Planner/Coder:** `gemini-3.5-flash-lite` | **Judge:** `antigravity-pro (blinded contact-sheet judge, judge.py rubrics)`
- **Curriculum Alignment:** RAG-ON `3.50` vs. RAG-OFF `2.50` (**Δ +1.00**)
- **Grade Appropriateness:** RAG-ON `3.38` vs. RAG-OFF `2.75` (**Δ +0.63**)
- **Visual Pedagogy:** RAG-ON `2.50` vs. RAG-OFF `1.62` (**Δ +0.88**)
- **Curriculum Overall (1-5):** RAG-ON **`3.12`** vs. RAG-OFF **`2.29`** (**Δ +0.83**)
- **TEB Overall (1-5):** RAG-ON `2.95` vs. RAG-OFF `2.35` (**Δ +0.60**)

| Job ID | Subject / Grade | Topic | RAG-ON Curr | RAG-OFF Curr | Δ Curr | RAG-ON TEB | RAG-OFF TEB | Chunk IDs |
|---|---|---|---|---|---|---|---|---|
| `b597b6b58092` | math g9 | How do you solve a system of two linear eq... | 2.67 | 1.67 | +1.00 | 2.40 | 2.20 | `4997, 4998, 4995` |
| `10c8e730583b` | math g12 | How does the Mean Value Theorem guarantee ... | 3.83 | 2.67 | +1.16 | 3.40 | 2.80 | `2182, 2179, 2177` |
| `1009c2a85b36` | physics g12 | How does Bohr's model of the hydrogen atom... | 2.33 | 2.83 | -0.50 | 2.40 | 2.50 | `4563, 4559, 13334` |
| `c1506e6577b2` | biology g11 | How do photosynthesis light-dependent reac... | 3.67 | 2.00 | +1.67 | 3.60 | 1.90 | `623, 7390, 7403` |
