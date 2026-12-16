# Kindus STEM Video Agent — Benchmark Report

Generated: **2026-12-15 10:25 UTC**

Benchmarks evaluated: **ManiBench**, **PRISM (Spatial-Temporal Layout)**, **TheoremExplainBench (TEB)**, **EduVisBench**, and **Grade 9–12 Curriculum RAG Retrieval & Ablation**.

## 1. ManiBench & PRISM Code/Layout Evaluation

- **Samples:** 5 | **Provider/Model:** `gemini/gemini-3.5-flash-lite`
- **Pass@1 Executability:** 60.0%
- **Self-Healed Exec Success Rate:** 100.0%
- **Version-Conflict Error Rate (ManimGL hallucinations):** 0.0%
- **Average Coverage Score (0-1):** 0.75
- **Average Visual Alignment Score (0-5):** 4.50
- **PRISM Violations Triggered During Render:** Overlap=`0`, Out-of-Bounds=`16`, Layout Leakage=`0`, Occlusion=`0`, Shape-Overlap=`0`

| ID | Title | Difficulty | Pass@1 | Final Pass | Version Conflicts | Coverage | Alignment (/5) | PRISM (O/B/L/Occ/Shp) | Remaining Layout Issues |
|---|---|---|---|---|---|---|---|---|---|
| `MB-001` | Colliding Blocks Compute π | 4 | No | Yes (3 att) | 0 | 0.50 | 4.80 | 0/4/0/0/0 | 4 |
| `MB-002` | Gradient Descent, How Neural Networks Learn | 3 | Yes | Yes (1 att) | 0 | 1.00 | 4.20 | 0/0/0/0/0 | 0 |
| `MB-005` | The Determinant | Chapter 6 | 2 | No | Yes (3 att) | 0 | 0.75 | 5.00 | 0/12/0/0/0 | 12 |
| `MB-011` | The Hairy Ball Theorem | 5 | Yes | Yes (1 att) | 0 | 0.75 | 3.50 | 0/0/0/0/0 | 0 |
| `MB-004` | Eigenvectors & Eigenvalues | Chapter 14 | 4 | Yes | Yes (1 att) | 0 | 0.75 | 5.00 | 0/0/0/0/0 | 0 |

## 2. TheoremExplainBench (TEB) & EduVisBench End-to-End Evaluation

- **Theorems Evaluated:** 4 (Judged: 4/4, Render Errors: 0, Judge Errors: 0) | **Planner:** `gemini-3.5-flash-lite` | **Coder:** `gemini-3.5-flash-lite` | **Judge:** `default` (cross_family=False)
- **End-to-End Lesson Success Rate:** 100.0%
- **TEB Overall Score (1-5):** **4.95 / 5.00**
- **EduVisBench Overall Score (1-5):** **4.92 / 5.00**
- **TEB Dimension Averages:** Accuracy=5.00, Depth=5.00, Logical Flow=5.00, Visual Relevance=5.00, Element Layout=4.75
- **EduVisBench Averages:** Clarity=4.75, Scaffolding=5.00
- **PRISM Pre-Heal Detections Across Scenes:** Overlap=`0`, Out-of-Bounds=`10`, Layout Leakage=`0`, Occlusion=`0`, Shape-Overlap=`0`

| UID | Subject | Theorem | Scenes | Duration | TEB (/5) | EduVis (/5) | Acc / Depth / Flow / Vis / Layout | RAG Chunks | Video |
|---|---|---|---|---|---|---|---|---|---|
| `theorem_000` | math | The Pythagorean Theorem | 4/4 | 31.47s | 5.00 | 5.00 | 5.0/5.0/5.0/5.0/5.0 | `6, 50, 47` | `output/benchmarks/teb/theorem_000_final.mp4` |
| `theorem_020` | physics | Ohm's Law | 4/4 | 33.27s | 4.80 | 4.67 | 5.0/5.0/5.0/5.0/4.0 | `11, 7, 8` | `output/benchmarks/teb/theorem_020_final.mp4` |
| `theorem_060` | chemistry | The Aufbau Principle | 4/4 | 40.4s | 5.00 | 5.00 | 5.0/5.0/5.0/5.0/5.0 | `43, 44, 45` | `output/benchmarks/teb/theorem_060_final.mp4` |
| `theorem_001` | math | Properties of Kites | 4/4 | 34.0s | 5.00 | 5.00 | 5.0/5.0/5.0/5.0/5.0 | `49, 47, 48` | `output/benchmarks/teb/theorem_001_final.mp4` |

### Diagnostic Highlights (Strengths & Weaknesses)

- **The Pythagorean Theorem (math)**
  - Strengths: Excellent geometric proof by rearrangement of four right triangles inside a square.; Clear progressive disclosure from visual intuition to algebraic derivation and numerical verification (3-4-5 triangle).; High visual clarity with distinct color coding for $a^2$, $b^2$, and $c^2$ areas.
- **Ohm's Law (physics)**
  - Strengths: Clear multi-scene progression from circuit basics to linear graphing and slope analysis.; Accurate mathematical representation of Ohm's Law (V = IR) and relationship variables.; Strong visual distinction between voltage, current, and resistance using color coding.
  - Weaknesses: Slight text overlap and crowding at the bottom of scene 4/4.; Scene 2/4 circuit diagram visualization could be slightly more expressive regarding particle flow.
- **The Aufbau Principle (chemistry)**
  - Strengths: Clear and accurate representation of orbital energy levels and electron filling order; Effective use of side-by-side Bohr model and quantum box notation for intuitive understanding; Well-structured progression from basic hydrogen/helium filling to complex examples like sodium, calcium, and scandium
  - Weaknesses: None identified
- **Properties of Kites (math)**
  - Strengths: Clear, logical progression starting from definitions of sides, moving to diagonals and angles, exploring area derivation, and concluding with a comprehensive summary.; Excellent visual representation of the area formula using the bounding rectangle method.; Clean layout, high contrast, readable typography, and well-placed labels that prevent cognitive overload.

## 3. Grade 9–12 Curriculum RAG Retrieval Benchmark

- **Queries Evaluated:** 12 in-domain + 4 out-of-corpus abstention checks
- **Hit@1:** **83.3%**
- **Recall@3:** **91.7%**
- **MRR:** **0.861**
- **Abstention Accuracy:** **100.0%**

| Grade | Queries | Hit@1 | Recall@3 | MRR |
|---|---|---|---|---|
| Grade 10 | 5 | 80.0% | 100.0% | 0.867 |
| Grade 11 | 3 | 100.0% | 100.0% | 1.000 |
| Grade 12 | 2 | 50.0% | 50.0% | 0.500 |
| Grade 9 | 2 | 100.0% | 100.0% | 1.000 |

**Retrieval Misses:**
- Grade 12 (`electromagnetism`): expected `Induced Emf and Magnetic Flux`, got `Electromagnetic Induction, AC Circuits, and Electrical Technologies — Faraday’s Law of Induction: Lenz’s Law (Part 1)`

## 4. Grade 9–12 Curriculum RAG-ON vs. RAG-OFF Video Ablation

- **Topics Evaluated:** 3 | **Planner:** `gemini-3.5-flash-lite` | **Coder:** `gemini-3.5-flash-lite`
- **Curriculum Alignment:** RAG-ON `4.67` vs. RAG-OFF `3.00` (**Δ +1.67**)
- **Grade Appropriateness:** RAG-ON `5.00` vs. RAG-OFF `3.00` (**Δ +2.00**)
- **Visual Pedagogy:** RAG-ON `4.33` vs. RAG-OFF `3.00` (**Δ +1.33**)
- **Curriculum Overall (1-5):** RAG-ON **`4.67`** vs. RAG-OFF **`3.00`** (**Δ +1.67**)
- **TEB Overall (1-5):** RAG-ON `4.33` vs. RAG-OFF `2.47` (**Δ +1.86**)

| Topic | Grade | Subject | RAG-ON Curr (/5) | RAG-OFF Curr (/5) | Δ Curr | RAG-ON TEB | RAG-OFF TEB | Chunk IDs Used |
|---|---|---|---|---|---|---|---|---|
| Parabola Vertex and Axis of Symmetry | 9 | algebra | 4.67 | 4.00 | +0.67 | 5.00 | 2.80 | `3, 2, 5` |
| Ionic vs. Covalent Bonding | 10 | chemistry | 4.33 | 5.00 | -0.67 | 3.60 | 4.60 | `44, 43, 45` |
| Double-Angle Trigonometric Identities | 11 | trigonometry | 5.00 | 0.00 | +5.00 | 4.40 | 0.00 | `138, 78, 77` |
