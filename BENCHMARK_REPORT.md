# Kindus STEM Video Agent — Benchmark Report (Harness 2.0)

Generated: **2026-12-17 08:43 UTC**

Evaluation Scope: **10 Harness 2.0 videos in `output/videos/`** (`2` regression anchors + `8` new OpenStax edge-case topics, `33` scenes total across all `9` OpenStax textbooks) plus `4` paired `RAG-OFF` renders in `output/benchmarks/rag_ablation_off_v2/`. All `14` steady-state 2x2 contact sheets were graded blindly by one consistent model (`antigravity-flash`, `judge.py` rubrics, `cross_family=False`, zero AI Studio judge quota).

## 1. Execution Telemetry, PRISM Layout & Visual Alignment (10 Videos / 33 Scenes)

- **Videos Evaluated:** 10 (`33` scenes) | **Video Exec Success:** **100.0%** (`10/10`)
- **Scene Pass@1 (No Retry, No Fallback):** **30.3%** (`10/33`)
- **Scene Zero-Fallback Rate:** **63.6%** (`21/33`)
- **Scene Visual QA Pass Rate:** **93.9%** (`31/33`)
- **Visual Alignment Score (0-5):** **2.88 / 5.00** (Judged: 10/10, Judge: `antigravity-flash (blinded contact-sheet judge, judge.py rubrics)`, cross_family=False)
- **PRISM Issues Logged Across Scenes:** Overlap=`3`, Out-of-Bounds=`4`, Layout Leakage=`11`, Occlusion=`0`, Shape-Overlap=`88`

| # | Kind | Job ID | Subject / Grade | Topic | Pass@1 Scenes | Fallback Scenes | Alignment (/5) | PRISM (O/B/L/Occ/Shp) | Archetypes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | anchor | `04dbae839953` | math g9 | How do you solve a system of two linear equa... | 2/4 | 1/4 | 2.40 | 0/0/0/0/7 | axes_plot, two_panel_comparison |
| 2 | anchor | `95049fe99d05` | math g10 | How do exponential functions and logarithmic... | 1/4 | 3/4 | 2.80 | 0/0/0/0/22 | axes_plot, two_panel_comparison |
| 3 | edge_case | `9af943058c7d` | math g9 | How do you factor a quadratic trinomial ax^2... | 1/3 | 0/3 | 1.50 | 0/0/0/0/0 | geometric_diagram, process_flow, two_panel_comparison |
| 4 | edge_case | `9f09486a9a67` | math g11 | How do amplitude, period, and phase shift tr... | 0/4 | 2/4 | 3.30 | 0/4/0/0/27 | axes_plot, two_panel_comparison |
| 5 | edge_case | `a61bc4d81e66` | math g12 | How do you compute the area enclosed between... | 0/3 | 1/3 | 2.80 | 0/0/0/0/9 | axes_plot |
| 6 | edge_case | `fdc8e2e8daff` | physics g10 | Why does a projectile follow a parabolic pat... | 2/3 | 1/3 | 3.70 | 0/0/0/0/6 | two_panel_comparison, particle_motion, axes_plot |
| 7 | edge_case | `2bec8fa846f6` | physics g10 | How does Snell's law n1 sin(theta1) = n2 sin... | 1/3 | 1/3 | 3.50 | 3/0/0/0/5 | geometric_diagram, particle_motion, axes_plot |
| 8 | edge_case | `8f24107be99d` | physics g12 | How does constructive and destructive wave i... | 1/3 | 1/3 | 2.80 | 0/0/0/0/3 | geometric_diagram, particle_motion, axes_plot |
| 9 | edge_case | `6ddfec8dfdd9` | chemistry g10 | How does Le Chatelier's principle predict th... | 1/3 | 1/3 | 3.20 | 0/0/2/0/0 | geometric_diagram, process_flow, two_panel_comparison |
| 10 | edge_case | `eae868332069` | biology g11 | How do DNA transcription into mRNA and ribos... | 1/3 | 1/3 | 2.80 | 0/0/9/0/9 | process_flow, geometric_diagram, particle_motion |

## 2. TheoremExplainBench (TEB) & EduVisBench End-to-End Evaluation

- **Videos Evaluated:** 10 (Judged: 10/10, Render Errors: 0, Judge Errors: 0)
- **Tiered Generation Routing:** Primary Planner `gemini-4-hydrogen` -> Secondary Planner/Repair `gemini-3.8-flash` -> Workhorse/Fallback `gemini-3.5-flash-lite` (Live planning outcomes across 14 renders: `gemini-4-hydrogen` planned `2/14` videos [#1, #4], `gemini-3.8-flash` planned `1/14` [#3 retry], and `11/14` fell back to `gemini-3.5-flash-lite`; `46/46` Stage B repair escalations fell back from `gemini-3.8-flash` to `gemini-3.5-flash-lite` due to 503/429/25s timeouts).
- **Judge:** `antigravity-flash (blinded contact-sheet judge, judge.py rubrics)` (cross_family=False)
- **TEB Overall Score (1-5):** **3.34 / 5.00**
- **EduVisBench Overall Score (1-5):** **3.23 / 5.00**
- **TEB Dimension Averages:** Accuracy=3.90, Depth=3.20, Logical Flow=3.60, Visual Relevance=3.50, Element Layout=2.50
- **EduVisBench Averages:** Clarity=3.00, Scaffolding=3.10

| # | Job ID | Subject / Grade | Topic | Duration | TEB (/5) | EduVis (/5) | Acc / Depth / Flow / Vis / Layout | RAG Chunks |
|---|---|---|---|---|---|---|---|---|
| 1 | `04dbae839953` | math g9 | How do you solve a system of two linear equa... | 46.8s | 3.20 | 3.00 | 3.0/4.0/3.0/4.0/2.0 | `4997, 4998, 4995` |
| 2 | `95049fe99d05` | math g10 | How do exponential functions and logarithmic... | 51.13s | 3.40 | 3.00 | 4.0/3.0/3.0/4.0/3.0 | `5405, 14492, 5399` |
| 3 | `9af943058c7d` | math g9 | How do you factor a quadratic trinomial ax^2... | 28.07s | 3.00 | 2.67 | 4.0/2.0/2.0/3.0/4.0 | `13997, 5049, 5047` |
| 4 | `9f09486a9a67` | math g11 | How do amplitude, period, and phase shift tr... | 42.27s | 3.80 | 4.00 | 4.0/4.0/5.0/4.0/2.0 | `15722, 15720, 6308` |
| 5 | `a61bc4d81e66` | math g12 | How do you compute the area enclosed between... | 29.93s | 3.00 | 3.00 | 3.0/3.0/3.0/4.0/2.0 | `9706, 2262, 9738` |
| 6 | `fdc8e2e8daff` | physics g10 | Why does a projectile follow a parabolic pat... | 28.87s | 3.60 | 3.33 | 4.0/3.0/4.0/4.0/3.0 | `14724, 5565, 5564` |
| 7 | `2bec8fa846f6` | physics g10 | How does Snell's law n1 sin(theta1) = n2 sin... | 29.33s | 3.80 | 3.67 | 5.0/4.0/4.0/4.0/2.0 | `5764, 5758, 14984` |
| 8 | `8f24107be99d` | physics g12 | How does constructive and destructive wave i... | 32.13s | 3.20 | 3.33 | 4.0/3.0/4.0/3.0/2.0 | `4394, 4398, 4396` |
| 9 | `6ddfec8dfdd9` | chemistry g10 | How does Le Chatelier's principle predict th... | 28.6s | 3.20 | 3.33 | 4.0/3.0/4.0/2.0/3.0 | `2826, 2832, 10616` |
| 10 | `eae868332069` | biology g11 | How do DNA transcription into mRNA and ribos... | 37.6s | 3.20 | 3.00 | 4.0/3.0/4.0/3.0/2.0 | `884, 854, 889` |

### Diagnostic Highlights (Strengths & Weaknesses)

- **`04dbae839953` (math g9):** How do you solve a system of two linear equations by graphing and finding their intersection?
  - Strengths: Accurate algebraic check substituting (4, -1) into both 2x + y = 7 and x - 2y = 6.; Includes all three solution outcomes (one solution, no solution, infinite solutions).
  - Weaknesses: In 4/4, 'Parallel: No Solution' draws two non-parallel lines that touch near the y-axis, and the left blue line overflows its frame.; Scene 2/4 is absent while 3/4 appears twice, with the top-right verification card completely blank.
- **`95049fe99d05` (math g10):** How do exponential functions and logarithmic functions behave as inverses of each other?
  - Strengths: Clear concrete numerical examples showing 2^(log_2(2)) = 2 and log_2(2^1) = 1.; Summary graph cleanly contrasts the two reflected points (1, 2) and (2, 1) across y = x.
  - Weaknesses: Scene 2/4 is absent while Scene 3/4 is duplicated, breaking the transition from y = 2^x to inverse cancellation.; The (1, 2) label overlaps the y-axis in panels 1/4 and 4/4, and the curves in panel 4/4 lack equation labels.
- **`9af943058c7d` (math g9):** How do you factor a quadratic trinomial ax^2 + bx + c by grouping and verify the roots?
  - Strengths: Clean, legible card layout and color-coded coefficients a=3, b=5, c=2.; Correctly demonstrates grouping pairs and extracting GCF to reach 3x(x + 1) + 2(x + 1).
  - Weaknesses: Scene 2 (AC method and splitting 5x) is completely missing, jumping from 1/3 directly to 3/3 with duplicate/near-duplicate panels.; Stops at 'Factor out (x + 1)' without showing the final product (3x + 2)(x + 1) or verifying the roots.
- **`9f09486a9a67` (math g11):** How do amplitude, period, and phase shift transform a sinusoidal wave y = A sin(Bx - C)?
  - Strengths: Strong pedagogical progression isolating A, B, and C/B before combining them into y = 2 sin(2x - pi).; Overlaid reference sine waves in Scenes 1, 2, and 4 clearly anchor each geometric transformation.
  - Weaknesses: Scene 2 title collides directly with the 'y = 2 sin(Bx)' box and '2 / 4' counter in the top-right corner.; Scene 4 has dimmed axes, tiny tick labels colliding with the curve/arrowhead, and the |A|=2 arrow placed at x=pi/2 instead of a peak.
- **`a61bc4d81e66` (math g12):** How do you compute the area enclosed between two intersecting curves f(x) and g(x) using a definite integral?
  - Strengths: Accurately plots f(x) = 4 - x^2 and g(x) = x^2 - 2 with intersection points at -sqrt(3) and sqrt(3).; Shaded bounded region clearly distinguishes the enclosed area between upper and lower curves.
  - Weaknesses: Scene 1 labels collide with visuals (f(x) overlaps the y-axis arrowhead; sqrt(3) crosses the blue curve), and Scene 3 is duplicated.; Scene 2 shows only one tiny wedge instead of vertical rectangles, and the definite integral omits the integration bounds.
- **`fdc8e2e8daff` (physics g10):** Why does a projectile follow a parabolic path when horizontal velocity is constant and gravity accelerates it downward?
  - Strengths: Clearly pairs constant horizontal velocity and downward gravitational acceleration with a parabolic path.; Consistent color-coding separates horizontal velocity (green), vertical velocity/gravity (red), and trajectory (blue).
  - Weaknesses: Skips the intermediate kinematic equations (x = v0*t, y = -0.5*g*t^2) and omits that y = -(g/(2v0^2))x^2 assumes horizontal launch.; Tiny vector labels intersect the parabola in 2/3, arrowheads overlap dots in 1/3, and 2/3 is duplicated.
- **`2bec8fa846f6` (physics g10):** How does Snell's law n1 sin(theta1) = n2 sin(theta2) explain why light bends when crossing from air into glass?
  - Strengths: Numerically accurate Snell's law example (n1=1.00, theta1=45 deg -> n2=1.50, theta2=28.1 deg).; Clearly depicts the air-glass boundary and ray bending toward the dashed normal in panels 1-3.
  - Weaknesses: Severe text overlap in panels 2 and 3: 'Air (n1 = 1.00)' collides with the header title and 'Glass (n2 = 1.50)' collides with the bottom caption.; Angle labels sit directly on top of the rays without angle arcs, and panel 4 reverts to unlabeled x/y axes.
- **`8f24107be99d` (physics g12):** How does constructive and destructive wave interference produce bright and dark fringes in Young's double-slit experiment?
  - Strengths: Correct constructive and destructive fringe formulas d sin(theta) = m * lambda and (m + 0.5) * lambda.; Clear path-length ray diagram (r_1 and r_2 meeting at Point P) in Scene 2.
  - Weaknesses: Scene 1 leaves the right half empty without wave fronts and renders slit/wavelength labels far too small to read.; In bottom-right 3/3, 'Bright' overlaps the y-axis arrowhead and 'I' label, and 3/3 is duplicated.
- **`6ddfec8dfdd9` (chemistry g10):** How does Le Chatelier's principle predict the shift in a reversible chemical equilibrium when concentration or temperature changes?
  - Strengths: Accurately connects dynamic rate balance, Q < K concentration stress, and temperature effects on K.; Clean 3-step flowchart structure in Scene 2 and clear endo/exo comparison cards in Scene 3.
  - Weaknesses: Relies almost entirely on static text boxes; even references 'Excess BLUE particles' without showing any particles.; Scene 1 Reactants/Products boxes have tiny low-contrast text and floating arrows, and frame 2/3 is duplicated.
- **`eae868332069` (biology g11):** How do DNA transcription into mRNA and ribosome translation synthesize a polypeptide chain from codons?
  - Strengths: Covers key AP Biology details including 5'-AUG-3' start codon, UAC anticodon, Methionine, and P-site binding.; Follows the central dogma sequence cleanly from transcription through initiation to elongation.
  - Weaknesses: In both 2/3 panels, the green 'Ribosome' label overlaps the orange tRNA box and collides with '5'-AUG-3'' on the mRNA.; Scene 1 depicts transcription purely as three text boxes rather than DNA unwinding and synthesizing an mRNA strand.

## 3. Grade 9–12 Curriculum RAG Retrieval Benchmark (9,681-Chunk Corpus)

- **Queries Evaluated:** 12 in-domain + 4 out-of-corpus abstention checks
- **Live 10-Video RAG Routing:** 10/10 Harness 2.0 topics retrieved 3 relevant OpenStax chunks across all 9 books
- **Hit@1:** **83.3%** | **Recall@3:** **91.7%** | **MRR:** **0.861** | **Abstention Accuracy:** **100.0%**

| Grade | Queries | Hit@1 | Recall@3 | MRR |
|---|---|---|---|---|
| Grade 10 | 5 | 80.0% | 100.0% | 0.867 |
| Grade 11 | 3 | 100.0% | 100.0% | 1.000 |
| Grade 12 | 2 | 50.0% | 50.0% | 0.500 |
| Grade 9 | 2 | 100.0% | 100.0% | 1.000 |

## 4. Grade 9–12 Curriculum Alignment & RAG-ON vs. RAG-OFF Ablation

- **All In-Corpus Videos (10/10 judged):** Curriculum Overall = **3.67 / 5.00** (Alignment `4.00`, Grade Appropriateness `4.30`, Visual Pedagogy `2.70`)
- **Paired Ablation Topics:** 4 (Valid Curr Pairs: 4/4, Valid TEB Pairs: 4/4, RAG-OFF Render Errors: 0) | **Judge:** `antigravity-flash (blinded contact-sheet judge, judge.py rubrics)`
- **Curriculum Alignment:** RAG-ON `4.00` vs. RAG-OFF `4.00` (**Δ +0.00**)
- **Grade Appropriateness:** RAG-ON `4.00` vs. RAG-OFF `4.50` (**Δ -0.50**)
- **Visual Pedagogy:** RAG-ON `2.50` vs. RAG-OFF `3.50` (**Δ -1.00**)
- **Curriculum Overall (1-5):** RAG-ON **`3.50`** vs. RAG-OFF **`4.00`** (**Δ -0.50**)
- **TEB Overall (1-5):** RAG-ON `3.15` vs. RAG-OFF `3.65` (**Δ -0.50**)

| # | Job ID | Subject / Grade | Topic | RAG-ON Curr | RAG-OFF Curr | Δ Curr | RAG-ON TEB | RAG-OFF TEB | Chunk IDs |
|---|---|---|---|---|---|---|---|---|---|
| 5 | `a61bc4d81e66` | math g12 | How do you compute the area enclosed bet... | 3.67 | 4.33 | -0.66 | 3.00 | 4.20 | `9706, 2262, 9738` |
| 8 | `8f24107be99d` | physics g12 | How does constructive and destructive wa... | 3.67 | 4.33 | -0.66 | 3.20 | 3.80 | `4394, 4398, 4396` |
| 9 | `6ddfec8dfdd9` | chemistry g10 | How does Le Chatelier's principle predic... | 3.33 | 3.67 | -0.34 | 3.20 | 3.20 | `2826, 2832, 10616` |
| 10 | `eae868332069` | biology g11 | How do DNA transcription into mRNA and r... | 3.33 | 3.67 | -0.34 | 3.20 | 3.40 | `884, 854, 889` |
