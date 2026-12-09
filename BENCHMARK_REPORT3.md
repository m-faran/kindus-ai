# Kindus STEM Video Agent — Benchmark Report 3 (Addendum)

Generated: **2026-12-09 09:44 UTC**

Follow-up addendum to [BENCHMARK_REPORT2.md](BENCHMARK_REPORT2.md) documenting the Vision/JSON judge hardening changes and the re-graded TheoremExplainBench (TEB) & EduVisBench results (using the exact same rendered videos, with no re-rendering).

---

## 1. Note on Recent Hardening Changes

To eliminate transient judge failures like the `Extra data: line 1 column 599` JSON parsing error seen on `theorem_001` in Report 2:

1. **Trailing-Junk-Safe JSON Decoding (`agent.py`):** Added `parse_first_json_object()` using `json.JSONDecoder().raw_decode()` to extract the first complete JSON object cleanly and ignore trailing LLM tokens.
2. **Structured Outputs + Retry/Backoff (`judge.py`):** Updated `_call_vision_json()` to prefer `json_schema` (with automatic `BadRequestError` fallback to `json_object`) and up to 3 retries with exponential backoff on malformed JSON, `429`, or `5xx` errors.
3. **Resilient Visual QA Parsing (`visual_qa.py`):** Switched `inspect_video_keyframes()` from strict `json.loads()` to `parse_first_json_object()`.
4. **Honest Benchmark Averaging (`benchmark.py`):** Tracked `judge_failed` and `judged_count` explicitly across suites so grader glitches report as `Judge Error` instead of corrupting numeric averages as `0.0`.
5. **Verification (`tests/test_benchmarks.py`):** Added unit tests covering trailing-data recovery, `json_schema` fallback + retry, and `Judge Error` reporting (**44/44 unit tests passing** in 26.80s).

---

## 2. Updated TEB & EduVisBench Scores (After Re-Grading `theorem_001_final.mp4`)

Re-grading the existing `output/benchmarks/teb/theorem_001_final.mp4` (`4/4` scenes, `0/0/0` PRISM issues) recovered the `0.00` judge artifact cleanly:

- **Theorems Evaluated:** 4 (**Judged: 4/4**) | **End-to-End Lesson Success Rate:** `100.0%`
- **TEB Overall Score (1-5):** `3.70` $\rightarrow$ **`4.95 / 5.00`**
- **EduVisBench Overall Score (1-5):** `3.67` $\rightarrow$ **`4.92 / 5.00`**
- **TEB Dimension Averages:** Accuracy=`5.00`, Depth=`5.00`, Logical Flow=`5.00`, Visual Relevance=`5.00`, Element Layout=`4.75`
- **EduVisBench Averages:** Clarity=`4.75`, Scaffolding=`5.00`

| UID | Subject | Theorem | Scenes | Duration | TEB (/5) | EduVis (/5) | Acc / Depth / Flow / Vis / Layout | RAG Chunks | Video |
|---|---|---|---|---|---|---|---|---|---|
| `theorem_000` | math | The Pythagorean Theorem | 4/4 | 31.47s | 5.00 | 5.00 | 5.0/5.0/5.0/5.0/5.0 | `6, 50, 47` | `output/benchmarks/teb/theorem_000_final.mp4` |
| `theorem_020` | physics | Ohm's Law | 4/4 | 33.27s | 4.80 | 4.67 | 5.0/5.0/5.0/5.0/4.0 | `11, 7, 8` | `output/benchmarks/teb/theorem_020_final.mp4` |
| `theorem_060` | chemistry | The Aufbau Principle | 4/4 | 40.4s | 5.00 | 5.00 | 5.0/5.0/5.0/5.0/5.0 | `43, 44, 45` | `output/benchmarks/teb/theorem_060_final.mp4` |
| `theorem_001` | math | Properties of Kites | 4/4 | 34.0s | **5.00** | **5.00** | **5.0/5.0/5.0/5.0/5.0** | `49, 47, 48` | `output/benchmarks/teb/theorem_001_final.mp4` |

- **`theorem_001` Re-Graded Diagnostic:** Clear step-by-step progression (side definitions $\rightarrow$ diagonals/angles $\rightarrow$ area via bounding rectangle $\rightarrow$ summary), clean layout, high contrast, zero weaknesses.

---

## 3. Unchanged Suites (Carried Over from Report 2)

- **ManiBench & PRISM (5 samples):** Pass@1=`60.0%`, Self-Healed Exec Success=`100.0%` (`5/5`), Version Conflicts=`0.0%`, Average Visual Alignment=`4.50 / 5.00`.
- **Grade 9–12 RAG Retrieval (24 queries, 12 chapters):** Hit@1=`100.0%`, Recall@3=`100.0%`, MRR=`1.000`.
- **Grade 9–12 RAG-ON vs. RAG-OFF Video Ablation (3 topics):** Curriculum Overall=`4.67` vs. `3.00` (**$\Delta$ +1.67**); TEB Overall=`4.33` vs. `2.47` (**$\Delta$ +1.86**).
