# Kindus STEM Video Agent — Benchmark Report

Generated: **2026-12-07 06:45 UTC**

Benchmarks evaluated: **ManiBench**, **PRISM (Spatial-Temporal Layout)**, **TheoremExplainBench (TEB)**, and **EduVisBench**.

## 1. ManiBench & PRISM Code/Layout Evaluation

- **Samples:** 5 | **Provider/Model:** `gemini/gemini-3.5-flash-lite`
- **Pass@1 Executability:** 0.0%
- **Self-Healed Exec Success Rate:** 80.0%
- **Version-Conflict Error Rate (ManimGL hallucinations):** 0.0%
- **Average Coverage Score (0-1):** 0.90
- **Average Visual Alignment Score (0-5):** 3.28
- **PRISM Violations Triggered During Render:** Overlap=`0`, Out-of-Bounds=`17`, Layout Leakage=`0`

| ID | Title | Difficulty | Pass@1 | Final Pass | Version Conflicts | Coverage | Alignment (/5) | PRISM (O/B/L) | Remaining Layout Issues |
|---|---|---|---|---|---|---|---|---|---|
| `MB-001` | Colliding Blocks Compute π | 4 | No | Yes (3 att) | 0 | 0.75 | 4.80 | 0/8/0 | 8 |
| `MB-002` | Gradient Descent, How Neural Networks Learn | 3 | No | Yes (3 att) | 0 | 1.00 | 4.80 | 0/0/0 | 0 |
| `MB-005` | The Determinant | Chapter 6 | 2 | No | No (3 att) | 0 | 1.00 | 0.00 | 0/6/0 | 6 |
| `MB-011` | The Hairy Ball Theorem | 5 | No | Yes (2 att) | 0 | 0.75 | 3.80 | 0/0/0 | 0 |
| `MB-004` | Eigenvectors & Eigenvalues | Chapter 14 | 4 | No | Yes (3 att) | 0 | 1.00 | 3.00 | 0/3/0 | 3 |

## 2. TheoremExplainBench (TEB) & EduVisBench End-to-End Evaluation

- **Theorems Evaluated:** 4 | **Planner:** `gemini-3.5-flash-lite` | **Coder:** `gemini-3.5-flash-lite`
- **End-to-End Lesson Success Rate:** 100.0%
- **TEB Overall Score (1-5):** **4.35 / 5.00**
- **EduVisBench Overall Score (1-5):** **4.17 / 5.00**
- **TEB Dimension Averages:** Accuracy=4.75, Depth=4.50, Logical Flow=4.25, Visual Relevance=4.50, Element Layout=3.75
- **EduVisBench Averages:** Clarity=4.00, Scaffolding=4.25
- **PRISM Pre-Heal Detections Across Scenes:** Overlap=`1`, Out-of-Bounds=`2`, Layout Leakage=`3`

| UID | Subject | Theorem | Scenes | Duration | TEB (/5) | EduVis (/5) | Acc / Depth / Flow / Vis / Layout | Video |
|---|---|---|---|---|---|---|---|---|
| `theorem_000` | math | The Pythagorean Theorem | 4/4 | 49.67s | 3.80 | 3.67 | 4.0/4.0/4.0/4.0/3.0 | `output/benchmarks/teb/theorem_000_final.mp4` |
| `theorem_020` | physics | Ohm's Law | 4/4 | 44.13s | 4.40 | 4.00 | 5.0/4.0/4.0/5.0/4.0 | `output/benchmarks/teb/theorem_020_final.mp4` |
| `theorem_060` | chemistry | The Aufbau Principle | 4/4 | 43.27s | 4.20 | 4.00 | 5.0/5.0/4.0/4.0/3.0 | `output/benchmarks/teb/theorem_060_final.mp4` |
| `theorem_001` | math | Properties of Kites | 4/4 | 51.0s | 5.00 | 5.00 | 5.0/5.0/5.0/5.0/5.0 | `output/benchmarks/teb/theorem_001_final.mp4` |

### Diagnostic Highlights (Strengths & Weaknesses)

- **The Pythagorean Theorem (math)**
  - Strengths: Covers multiple facets of the Pythagorean theorem including geometric rearrangement, area representation with a 3-4-5 triangle, and the connection to the coordinate distance formula.; Clear labeling of numerical areas (9, 16, 25) in the grid representation aids immediate comprehension.
  - Weaknesses: The first scene (top left) lacks a visual graphic, showing only text with an empty frame.; Text collision and overlapping in the coordinate distance formula scene (bottom right), particularly around the square root equation.
- **Ohm's Law (physics)**
  - Strengths: Clear breakdown of variables (Voltage, Resistance, Current) and their relationships.; Effective use of graphical representation showing direct proportionality (V vs I plot).; Good comparative analysis between high and low resistance slopes.
  - Weaknesses: Minor text overlap at the bottom caption in the final scene.; Could include more animated particle representations of current flow in the initial scenes.
- **The Aufbau Principle (chemistry)**
  - Strengths: Accurately explains both the standard Aufbau filling sequence and the underlying n+l rule for energy levels.; Provides concrete examples such as Magnesium and Potassium configurations.; Connects electron configuration to periodic element properties effectively in the final scene.
  - Weaknesses: The first scene (top-left) appears almost entirely empty or missing key visual content, representing an incomplete rendering or poor initial state.; Some bottom caption text overlaps or lacks sufficient contrast, slightly hindering readability.
- **Properties of Kites (math)**
  - Strengths: Clear step-by-step progression from basic definition and symmetry to diagonal properties and area derivation; Excellent visual scaffolding showing the bounding rectangle to intuitively explain the kite area formula; Clean layout with well-contrasted colors and readable mathematical notation and labels
