"""Kindus STEM video agent benchmark suite: ManiBench, PRISM, TheoremExplainBench, and EduVisBench."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import re
import shutil
import statistics
import tempfile
import time
import urllib.request
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from dotenv import load_dotenv

import db
import video_stitcher
from agent import (
    ManimAgent,
    format_curriculum_context,
    resolve_llm_config,
)
from embeddings import embed_text
from judge import (
    CurriculumAlignmentScore,
    ManiBenchAlignmentScore,
    TEBScore,
    compute_manibench_coverage,
    detect_version_conflicts,
    evaluate_curriculum_alignment,
    evaluate_manibench_alignment,
    evaluate_teb_video,
    resolve_judge_config,
)
from lesson_runner import execute_lesson_scenes
from renderer import render_with_self_healing
from templates.layout_skeletons import format_skeleton_context

if TYPE_CHECKING:
    from kindus_agent.orchestrator import OrchestratorResult

EngineMode = Literal["workflow", "agent"]

_PRISM_KEYS: tuple[str, ...] = (
    "overlap",
    "out_of_bounds",
    "leakage",
    "occlusion",
    "shape_overlap",
)

MANIBENCH_PILOT_URL = (
    "https://raw.githubusercontent.com/nabin2004/ManiBench/main/ManiBench_Pilot_Dataset.json"
)
TEB_HF_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=TIGER-Lab/TheoremExplainBench&config=default&split=train"
)

CACHE_DIR = Path("data/benchmarks")
OUTPUT_DIR = Path("output/benchmarks")
REPORT_MD_PATH = Path("BENCHMARK_REPORT.md")

logger = logging.getLogger(__name__)


def _fetch_json(url: str, timeout: int = 30) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "Kindus-Benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _safe_slug(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (slug[:max_len].strip("_") or "item")


def fetch_manibench_problems(limit: int = 5) -> list[dict[str, Any]]:
    """Fetch and cache balanced ManiBench Pilot problems across difficulty tiers."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "manibench_pilot.json"

    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        payload = _fetch_json(MANIBENCH_PILOT_URL)
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    problems = payload.get("problems", [])
    if limit <= 0 or limit >= len(problems):
        return list(problems)

    by_diff: dict[str, list[dict[str, Any]]] = {}
    for item in problems:
        diff = str(item.get("difficulty_level", "unknown")).lower()
        by_diff.setdefault(diff, []).append(item)

    selected: list[dict[str, Any]] = []
    buckets = list(by_diff.values())
    idx = 0
    while len(selected) < limit and any(buckets):
        bucket = buckets[idx % len(buckets)]
        if bucket:
            selected.append(bucket.pop(0))
        else:
            buckets.pop(idx % len(buckets))
            continue
        idx += 1
    return selected


def fetch_teb_theorems(limit: int = 4) -> list[dict[str, Any]]:
    """Fetch and cache TheoremExplainBench theorems stratified across STEM subjects."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "teb_sample.json"

    if cache_path.exists():
        rows = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        rows = []
        for offset in (0, 100):
            data = _fetch_json(f"{TEB_HF_ROWS_URL}&offset={offset}&length=100")
            batch = [r["row"] for r in data.get("rows", []) if isinstance(r, dict) and "row" in r]
            rows.extend(batch)
            subjects_seen = {str(r.get("subject", "")).lower() for r in rows}
            if len(subjects_seen) >= 4:
                break
        cache_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    if limit <= 0 or limit >= len(rows):
        return list(rows)

    target_subjects = ["math", "physics", "chemistry", "comp_sci"]
    selected: list[dict[str, Any]] = []
    used_uids: set[str] = set()

    for subj in target_subjects:
        if len(selected) >= limit:
            break
        for row in rows:
            uid = str(row.get("uid", row.get("theorem", "")))
            if str(row.get("subject", "")).lower() == subj and uid not in used_uids:
                selected.append(row)
                used_uids.add(uid)
                break

    for row in rows:
        if len(selected) >= limit:
            break
        uid = str(row.get("uid", row.get("theorem", "")))
        if uid not in used_uids:
            selected.append(row)
            used_uids.add(uid)

    return selected


def _retrieve_curriculum_safe(
    query: str,
    subject: str,
    grade: str | None = None,
    use_rag: bool = True,
) -> tuple[str | None, list[dict[str, Any]]]:
    if not use_rag:
        return None, []
    try:
        query_text = db.build_curriculum_query(query)
        vec = embed_text(query_text, mode="query")
        chunks = db.search_curriculum(query_text, vec, subject=subject, grade=grade, top_k=3)
        chunks_meta = [
            {
                "id": c.id,
                "source_title": c.source_title,
                "section_heading": c.section_heading,
                "subject": c.subject,
                "grade": c.grade,
                "score": round(c.score, 4),
                "filter_tier": c.filter_tier,
            }
            for c in chunks
        ]
        return format_curriculum_context(chunks) or None, chunks_meta
    except Exception as exc:
        logger.warning("Benchmark curriculum RAG retrieval failed for query=%r: %s", query, exc)
        return None, []


CURRICULUM_RETRIEVAL_QUERIES: list[dict[str, Any]] = [
    # Grade 9–12 OpenStax In-Domain Queries (12)
    {
        "query": "How do you solve linear equations and inequalities with variables on both sides?",
        "subject": "algebra",
        "grade": "9",
        "expected_section": "Solving Linear Equations and Inequalities",
    },
    {
        "query": "How do you find the vertex and graph a quadratic equation?",
        "subject": "math",
        "grade": "9",
        "expected_section": "Quadratic Equations — Graphing Quadratic Equations",
    },
    {
        "query": "How do you multiply and divide rational expressions?",
        "subject": "algebra2",
        "grade": "10",
        "expected_section": "Rational Expressions and Functions",
    },
    {
        "query": "What are the double-angle trigonometric identities for sin(2theta) and cos(2theta)?",
        "subject": "trigonometry",
        "grade": "11",
        "expected_section": "Double-Angle, Half-Angle, and Reduction Formulas",
    },
    {
        "query": "How do normal distribution mean and standard deviation describe data?",
        "subject": "math",
        "grade": "11",
        "expected_section": "The Normal Distribution",
    },
    {
        "query": "How does the Fundamental Theorem of Calculus connect derivatives and definite integrals?",
        "subject": "calculus",
        "grade": "12",
        "expected_section": "The Fundamental Theorem of Calculus",
    },
    {
        "query": "How does acceleration depend on net force and mass in Newton's Second Law F = ma?",
        "subject": "mechanics",
        "grade": "10",
        "expected_section": "Newton's Second Law of Motion",
    },
    {
        "query": "How are voltage, current, and resistance related in Ohm's law V = IR?",
        "subject": "electricity",
        "grade": "10",
        "expected_section": "Ohm's law",
    },
    {
        "query": "Explain the emission of Gamma Rays from an excited atomic nucleus",
        "subject": "physics",
        "grade": "10",
        "expected_section": "Nuclear Forces and Radioactivity",
    },
    {
        "query": "How does changing magnetic flux induce emf in Faraday's law of electromagnetic induction?",
        "subject": "electromagnetism",
        "grade": "12",
        "expected_section": "Induced Emf and Magnetic Flux",
    },
    {
        "query": "What is the difference between ionic and covalent chemical bonding?",
        "subject": "chemistry",
        "grade": "10",
        "expected_section": "Chemical Bonding and Molecular Geometry",
    },
    {
        "query": "How does cellular respiration produce ATP inside living systems?",
        "subject": "biology",
        "grade": "11",
        "expected_section": "Cellular Respiration — Energy in Living Systems",
    },
    # Out-of-Corpus Abstention Queries (4) — must return [] under threshold
    {
        "query": "Explain the removal of permanent hardness of water by the ion exchange method",
        "subject": "chemistry",
        "grade": "10",
        "expected_section": "",
        "expect_abstain": True,
    },
    {
        "query": "How to bake sourdough bread fermentation and oven spring",
        "subject": "chemistry",
        "grade": "10",
        "expected_section": "",
        "expect_abstain": True,
    },
    {
        "query": "Political causes of the fall of the Western Roman Empire",
        "subject": "physics",
        "grade": "10",
        "expected_section": "",
        "expect_abstain": True,
    },
    {
        "query": "Black-Scholes stock market options pricing formula",
        "subject": "math",
        "grade": "11",
        "expected_section": "",
        "expect_abstain": True,
    },
]


RAG_ABLATION_TOPICS: list[dict[str, Any]] = [
    {
        "uid": "g9_parabola_vertex",
        "topic": "Parabola Vertex and Axis of Symmetry",
        "subject": "algebra",
        "grade": "9",
        "description": (
            "Visualize quadratic functions f(x) = ax^2 + bx + c, locating the vertex at x = -b/(2a), "
            "the vertical axis of symmetry, and how the sign of a determines whether the parabola opens upward or downward."
        ),
        "expected_concepts": [
            "Parabola y = ax^2 + bx + c",
            "Axis of symmetry line x = -b / (2a)",
            "Vertex coordinates (h, k) as minimum or maximum",
            "Direction of opening based on sign of a",
        ],
    },
    {
        "uid": "g10_ionic_covalent",
        "topic": "Ionic vs. Covalent Bonding",
        "subject": "chemistry",
        "grade": "10",
        "description": (
            "Contrast ionic bonding (valence electron transfer forming Na+ and Cl- ions attracted electrostatically) "
            "with covalent bonding (shared valence electron pairs between nonmetals such as H2O)."
        ),
        "expected_concepts": [
            "Valence electrons and full outer shell stability",
            "Electron transfer in ionic bonding (e.g., NaCl / positive and negative ions)",
            "Electron sharing in covalent bonding (e.g., H2O or shared pair)",
        ],
    },
    {
        "uid": "g11_double_angle",
        "topic": "Double-Angle Trigonometric Identities",
        "subject": "trigonometry",
        "grade": "11",
        "description": (
            "Visualize sin(2theta) = 2*sin(theta)*cos(theta) and cos(2theta) = cos^2(theta) - sin^2(theta) "
            "using both angle doubling on the unit circle and doubled-frequency sinusoidal waveforms."
        ),
        "expected_concepts": [
            "Angle theta and 2theta on unit circle",
            "sin(2theta) = 2 sin(theta) cos(theta)",
            "cos(2theta) = cos^2(theta) - sin^2(theta)",
            "Doubled frequency waveform comparison",
        ],
    },
    {
        "uid": "g12_riemann_sums",
        "topic": "Riemann Sums and Definite Integrals",
        "subject": "calculus",
        "grade": "12",
        "description": (
            "Approximate the area under a curve f(x) on [a, b] using n rectangles of width delta_x, "
            "then take the limit as n grows large to show convergence to the definite integral."
        ),
        "expected_concepts": [
            "Partitioning interval [a, b] into subintervals of width delta_x",
            "Summing rectangle areas sum(f(x_i) * delta_x)",
            "Increasing rectangle count n narrows approximation error",
            "Limit equals exact area / definite integral",
        ],
    },
]

PAIRED_EVAL_TOPICS: list[dict[str, str]] = [
    {
        "slug": "02_quadratic_vertex",
        "topic": "How do you find the vertex and axis of symmetry of a quadratic function f(x) = ax^2 + bx + c?",
        "subject": "math",
        "grade": "10",
    },
    {
        "slug": "06_hookes_law",
        "topic": "How does Hooke's law F = -kx describe the restoring force and elastic potential energy of a spring?",
        "subject": "physics",
        "grade": "12",
    },
    {
        "slug": "07_boyles_law",
        "topic": "Explain Boyle's Law P1V1 = P2V2: inverse relationship between gas pressure and volume at constant temperature",
        "subject": "chemistry",
        "grade": "10",
    },
    {
        "slug": "10_enzyme_activation",
        "topic": "How do enzymes lower the activation energy of a chemical reaction without changing the overall free energy change?",
        "subject": "biology",
        "grade": "11",
    },
]


def run_manibench(
    problems: list[dict[str, Any]],
    provider: str = "gemini",
    coder_model: str | None = None,
    use_rag: bool = True,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Run ManiBench code generation, PRISM checks, static analysis, and Vision Alignment."""
    cfg = resolve_llm_config(provider=provider, model=coder_model or os.getenv("CODER_MODEL") or None)
    agent = ManimAgent(cfg)
    out_dir = OUTPUT_DIR / "manibench"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for item in problems:
        pid = str(item.get("id", "unknown"))
        title = str(item.get("title", pid))
        prompt = str(item.get("full_prompt") or item.get("brief_description") or title).strip()
        required_events = [str(e) for e in item.get("required_visual_events", [])]
        skeleton_ctx = format_skeleton_context("geometric_diagram") if use_rag else None

        render_res = render_with_self_healing(
            topic=f"{title}\n\n{prompt}",
            agent=agent,
            output_dir=out_dir,
            output_name=_safe_slug(pid),
            max_attempts=max_attempts,
            timeout_seconds=120,
            extra_context=skeleton_ctx,
            enable_layout_guard=True,
            enable_visual_qa=True,
        )

        conflicts = detect_version_conflicts(render_res.final_code)
        coverage = compute_manibench_coverage(render_res.final_code)
        prism = {
            "overlap": int(render_res.prism_counts.get("overlap", 0)),
            "out_of_bounds": int(render_res.prism_counts.get("out_of_bounds", 0)),
            "leakage": int(render_res.prism_counts.get("leakage", 0)),
            "occlusion": int(render_res.prism_counts.get("occlusion", 0)),
            "shape_overlap": int(render_res.prism_counts.get("shape_overlap", 0)),
        }

        judge_failed = False
        if render_res.success and render_res.mp4_path:
            try:
                alignment = evaluate_manibench_alignment(
                    Path(render_res.mp4_path),
                    title=title,
                    full_prompt=prompt,
                    required_events=required_events,
                )
            except Exception as exc:  # noqa: BLE001
                judge_failed = True
                alignment = ManiBenchAlignmentScore(rationale=f"Judge error: {exc}")
        else:
            alignment = ManiBenchAlignmentScore(rationale="Render failed; skipped Vision alignment.")

        results.append(
            {
                "id": pid,
                "title": title,
                "difficulty": item.get("difficulty_level", "unknown"),
                "domain": item.get("domain", "unknown"),
                "success": render_res.success,
                "pass_at_1": render_res.success and render_res.attempts == 1,
                "attempts": render_res.attempts,
                "duration_seconds": render_res.duration_seconds,
                "mp4_path": render_res.mp4_path,
                "version_conflicts": conflicts,
                "has_version_conflict": bool(conflicts),
                "coverage": coverage,
                "prism_counts": prism,
                "layout_issues_remaining": len(render_res.layout_issues),
                "visual_qa_passed": render_res.visual_qa_passed,
                "used_fallback": render_res.used_fallback,
                "judge_failed": judge_failed,
                "alignment": alignment.model_dump(),
                "errors": render_res.errors[-2:],
            }
        )

    jcfg = resolve_judge_config()
    n = max(len(results), 1)
    align_rows = [r for r in results if r["success"] and not r.get("judge_failed")]
    an = max(len(align_rows), 1)
    summary = {
        "count": len(results),
        "judged_count": len(align_rows),
        "render_errors": sum(1 for r in results if not r["success"]),
        "judge_errors": sum(1 for r in results if r["success"] and r.get("judge_failed")),
        "provider": cfg.provider,
        "coder_model": cfg.model,
        "judge_model": jcfg["model"],
        "cross_family_judge": jcfg["cross_family"],
        "pass_at_1_rate": round(sum(1 for r in results if r["pass_at_1"]) / n, 3),
        "exec_success_rate": round(sum(1 for r in results if r["success"]) / n, 3),
        "version_conflict_rate": round(sum(1 for r in results if r["has_version_conflict"]) / n, 3),
        "avg_coverage_score": round(sum(r["coverage"]["coverage_score"] for r in results) / n, 3),
        "avg_alignment_score": round(sum(r["alignment"]["alignment_score"] for r in align_rows) / an, 3),
        "prism_totals": {
            "overlap": sum(r["prism_counts"]["overlap"] for r in results),
            "out_of_bounds": sum(r["prism_counts"]["out_of_bounds"] for r in results),
            "leakage": sum(r["prism_counts"]["leakage"] for r in results),
            "occlusion": sum(r["prism_counts"].get("occlusion", 0) for r in results),
            "shape_overlap": sum(r["prism_counts"].get("shape_overlap", 0) for r in results),
        },
        "results": results,
    }
    return summary


def _empty_prism_counts() -> dict[str, int]:
    return {key: 0 for key in _PRISM_KEYS}


def _empty_agent_telemetry() -> dict[str, Any]:
    return {
        "kv_cache_hit_ratio": 0.0,
        "worker_kv_cache_hit_ratio": 0.0,
        "compaction_count": 0,
        "rag_queries_count": 0,
        "rag_filter_tiers": [],
        "episode_recalls": 0,
        "reflexion_count": 0,
        "tool_calls_total": 0,
        "models_used": [],
        "beat_sync_max_freeze_s": None,
    }


def _compute_worker_kv_cache_hit_ratio(worker_traces: Sequence[Any]) -> float:
    total_prompt = sum(
        int(wt.get("subsequent_prompt_tokens", 0) or 0)
        for wt in worker_traces
        if isinstance(wt, dict)
    )
    total_cached = sum(
        int(wt.get("subsequent_cached_tokens", 0) or 0)
        for wt in worker_traces
        if isinstance(wt, dict)
    )
    if total_prompt > 0:
        return round(total_cached / total_prompt, 4)
    non_zero_ratios = [
        float(wt.get("kv_cache_hit_ratio", 0.0) or 0.0)
        for wt in worker_traces
        if isinstance(wt, dict) and float(wt.get("kv_cache_hit_ratio", 0.0) or 0.0) > 0.0
    ]
    if non_zero_ratios:
        return round(sum(non_zero_ratios) / len(non_zero_ratios), 4)
    return 0.0


def _extract_agent_telemetry(orch_result: OrchestratorResult) -> dict[str, Any]:
    """Extract normalized agent telemetry from an OrchestratorResult."""
    response = orch_result.response
    telemetry = response.telemetry or {}
    trace = orch_result.trace or {}
    scenes = response.scenes or []

    kv_cache_hit_ratio = float(
        telemetry.get("kv_cache_hit_ratio", trace.get("kv_cache_hit_ratio", 0.0)) or 0.0
    )
    orch_compactions = int(
        telemetry.get("orchestrator_compactions", trace.get("orchestrator_compactions", 0)) or 0
    )
    scene_compactions = sum(int(getattr(scene, "compactions_used", 0) or 0) for scene in scenes)
    rag_queries_count = int(
        telemetry.get("rag_queries_count", trace.get("rag_queries_count", 0)) or 0
    )
    raw_tiers = telemetry.get("rag_filter_tiers", trace.get("rag_filter_tiers", [])) or []
    rag_filter_tiers = [str(tier) for tier in raw_tiers]
    episode_recalls = int(
        telemetry.get("episode_recalls", trace.get("episode_recalls", 0)) or 0
    )
    reflexion_count = sum(len(getattr(scene, "reflexions", []) or []) for scene in scenes)

    orch_tool_calls = int(
        telemetry.get("tool_calls_total", trace.get("tool_calls_total", 0)) or 0
    )
    worker_traces = trace.get("worker_traces") or []
    raw_worker_kv = telemetry.get("worker_kv_cache_hit_ratio")
    if raw_worker_kv is None:
        raw_worker_kv = trace.get("worker_kv_cache_hit_ratio")
    if raw_worker_kv is not None:
        worker_kv_cache_hit_ratio = float(raw_worker_kv)
    else:
        worker_kv_cache_hit_ratio = _compute_worker_kv_cache_hit_ratio(worker_traces)
    worker_tool_calls = sum(
        int(wt.get("tool_calls_total", 0) or 0)
        for wt in worker_traces
        if isinstance(wt, dict)
    )

    models_used: list[str] = []
    for raw_model in telemetry.get("models_used", trace.get("models_used", [])) or []:
        if raw_model and str(raw_model) not in models_used:
            models_used.append(str(raw_model))
    for wt in worker_traces:
        if isinstance(wt, dict):
            for raw_model in wt.get("models_used") or []:
                if raw_model and str(raw_model) not in models_used:
                    models_used.append(str(raw_model))

    freeze_values: list[float] = []
    for scene in scenes:
        metrics = getattr(scene, "beat_sync_metrics", None)
        if isinstance(metrics, dict) and metrics.get("tpad_freeze_s") is not None:
            freeze_values.append(float(metrics["tpad_freeze_s"]))
    beat_sync_max_freeze_s = round(max(freeze_values), 3) if freeze_values else None

    return {
        "kv_cache_hit_ratio": round(kv_cache_hit_ratio, 4),
        "worker_kv_cache_hit_ratio": round(worker_kv_cache_hit_ratio, 4),
        "compaction_count": orch_compactions + scene_compactions,
        "rag_queries_count": rag_queries_count,
        "rag_filter_tiers": rag_filter_tiers,
        "episode_recalls": episode_recalls,
        "reflexion_count": reflexion_count,
        "tool_calls_total": orch_tool_calls + worker_tool_calls,
        "models_used": models_used,
        "beat_sync_max_freeze_s": beat_sync_max_freeze_s,
    }


def _summarize_agent_result(
    orch_result: OrchestratorResult,
    mp4_path: Path | None,
    wall_seconds: float,
) -> dict[str, Any]:
    """Convert an OrchestratorResult into the canonical benchmark video result dict."""
    response = orch_result.response
    scenes = response.scenes or []
    scenes_total = len(scenes)
    scenes_passed = sum(1 for scene in scenes if scene.status == "completed")
    scene_durations = [
        round(float(scene.duration_seconds), 3)
        for scene in scenes
        if scene.status == "completed" and scene.duration_seconds is not None
    ]
    video_duration_seconds = round(sum(scene_durations), 3)
    prism_counts = {
        key: sum(int((scene.prism_counts or {}).get(key, 0) or 0) for scene in scenes)
        for key in _PRISM_KEYS
    }
    all_scenes_ok = (scenes_passed == scenes_total) if scenes_total > 0 else True
    success = response.status == "completed" and mp4_path is not None and all_scenes_ok
    partial_success = not success and scenes_passed > 0

    result: dict[str, Any] = {
        "success": success,
        "partial_success": partial_success,
        "mp4_path": str(mp4_path) if mp4_path is not None else None,
        "video_duration_seconds": video_duration_seconds,
        "scene_durations": scene_durations,
        "scenes_total": scenes_total,
        "scenes_passed": scenes_passed,
        "used_fallback_scenes": 0,
        "duration_seconds": round(float(wall_seconds), 2),
        "prism_counts": prism_counts,
        "engine": "agent",
        "agent_telemetry": _extract_agent_telemetry(orch_result),
    }
    if response.error:
        result["error"] = response.error
    return result


def _aggregate_agent_telemetry(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-run agent telemetry dicts into a single summary dict."""
    valid = [item for item in items if isinstance(item, dict)]
    if not valid:
        return {
            "mean_kv_cache_hit_ratio": 0.0,
            "mean_worker_kv_cache_hit_ratio": 0.0,
            "total_compactions": 0,
            "total_rag_queries": 0,
            "rag_filter_tiers": [],
            "total_episode_recalls": 0,
            "total_reflexions": 0,
            "total_tool_calls": 0,
            "max_beat_sync_freeze_s": None,
        }

    tiers: list[str] = []
    freeze_vals: list[float] = []
    for item in valid:
        for tier in item.get("rag_filter_tiers") or []:
            tier_str = str(tier)
            if tier_str not in tiers:
                tiers.append(tier_str)
        freeze = item.get("beat_sync_max_freeze_s")
        if freeze is not None:
            freeze_vals.append(float(freeze))

    return {
        "mean_kv_cache_hit_ratio": round(
            sum(float(item.get("kv_cache_hit_ratio", 0.0) or 0.0) for item in valid) / len(valid),
            4,
        ),
        "mean_worker_kv_cache_hit_ratio": round(
            sum(float(item.get("worker_kv_cache_hit_ratio", 0.0) or 0.0) for item in valid)
            / len(valid),
            4,
        ),
        "total_compactions": sum(int(item.get("compaction_count", 0) or 0) for item in valid),
        "total_rag_queries": sum(int(item.get("rag_queries_count", 0) or 0) for item in valid),
        "rag_filter_tiers": tiers,
        "total_episode_recalls": sum(int(item.get("episode_recalls", 0) or 0) for item in valid),
        "total_reflexions": sum(int(item.get("reflexion_count", 0) or 0) for item in valid),
        "total_tool_calls": sum(int(item.get("tool_calls_total", 0) or 0) for item in valid),
        "max_beat_sync_freeze_s": round(max(freeze_vals), 3) if freeze_vals else None,
    }


def _render_workflow_lesson_video(
    *,
    uid: str,
    topic_prompt: str,
    subject: str,
    grade: str | None,
    planner: ManimAgent | None,
    coder: ManimAgent | None,
    out_dir: Path,
    curriculum_ctx: str | None,
    template_ctx: str | None = None,
    use_rag: bool = True,
    max_attempts: int = 3,
    enable_tts: bool = True,
    enable_vqa: bool = True,
    provider: str = "gemini",
    planner_model: str | None = None,
    coder_model: str | None = None,
    max_concurrency: int = 1,
    orchestrator_factory: Callable[..., Any] | None = None,
    exhausted_models: set[str] | None = None,
) -> dict[str, Any]:
    """Run Stage A + shared lesson_runner + PRISM/Visual QA + FFmpeg stitch for one multi-scene lesson."""
    del (
        template_ctx,
        use_rag,
        enable_vqa,
        provider,
        planner_model,
        coder_model,
        max_concurrency,
        orchestrator_factory,
        exhausted_models,
    )
    if planner is None or coder is None:
        raise ValueError("workflow engine requires planner and coder agents.")
    lesson_dir = out_dir / uid
    lesson_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    try:
        plan = planner.plan_lesson(
            topic=topic_prompt,
            subject=subject,
            grade=grade,
            extra_context=curriculum_ctx,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "success": False,
            "partial_success": False,
            "mp4_path": None,
            "video_duration_seconds": 0.0,
            "scenes_total": 0,
            "scenes_passed": 0,
            "used_fallback_scenes": 0,
            "duration_seconds": round(time.monotonic() - start, 2),
            "prism_counts": _empty_prism_counts(),
            "error": f"Stage A planning failed: {exc}",
        }

    final_mp4 = out_dir / f"{uid}_final.mp4"
    exec_res = execute_lesson_scenes(
        plan=plan,
        work_dir=lesson_dir,
        final_mp4_path=final_mp4,
        coder=coder,
        max_attempts=max_attempts,
        timeout_seconds=120,
        enable_tts=enable_tts,
        strict=False,
        fail_on_tts_error=False,
    )
    return {
        "success": exec_res.success,
        "partial_success": exec_res.partial_success,
        "mp4_path": exec_res.mp4_path,
        "video_duration_seconds": exec_res.video_duration_seconds,
        "scene_durations": exec_res.scene_durations,
        "scenes_total": exec_res.scenes_total,
        "scenes_passed": exec_res.scenes_passed,
        "used_fallback_scenes": exec_res.used_fallback_scenes,
        "duration_seconds": round(time.monotonic() - start, 2),
        "prism_counts": exec_res.prism_counts,
    }


def _render_agent_lesson_video(
    *,
    uid: str,
    topic_prompt: str,
    subject: str,
    grade: str | None,
    planner: ManimAgent | None = None,
    coder: ManimAgent | None = None,
    out_dir: Path,
    curriculum_ctx: str | None = None,
    template_ctx: str | None = None,
    use_rag: bool = True,
    max_attempts: int = 3,
    enable_tts: bool = True,
    enable_vqa: bool = True,
    provider: str = "gemini",
    planner_model: str | None = None,
    coder_model: str | None = None,
    max_concurrency: int = 1,
    orchestrator_factory: Callable[..., Any] | None = None,
    exhausted_models: set[str] | None = None,
) -> dict[str, Any]:
    """Run the autonomous LessonOrchestrator for one multi-scene lesson."""
    del planner, coder, curriculum_ctx, template_ctx, max_attempts
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_base_dir = out_dir / f"{uid}_runs"
    start = time.monotonic()
    episodic_memory: Any | None = None

    try:
        if orchestrator_factory is not None:
            factory_kwargs: dict[str, Any] = {
                "runs_base_dir": runs_base_dir,
                "videos_dir": out_dir,
                "enable_tts": enable_tts,
                "enable_vqa": enable_vqa,
                "use_rag": use_rag,
                "provider": provider,
                "planner_model": planner_model,
                "coder_model": coder_model,
                "max_concurrency": max_concurrency,
            }
            if exhausted_models is not None:
                params = inspect.signature(orchestrator_factory).parameters
                if "exhausted_models" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                ):
                    factory_kwargs["exhausted_models"] = exhausted_models
            orchestrator = orchestrator_factory(**factory_kwargs)
        else:
            from kindus_agent.llm_client import AgentLLMClient
            from kindus_agent.memory.episodic import EpisodicMemory
            from kindus_agent.memory.semantic import SemanticMemory
            from kindus_agent.orchestrator import LessonOrchestrator

            cfg = _resolve_agent_llm_config(
                provider=provider,
                planner_model=planner_model,
                coder_model=coder_model,
            )
            llm_client = AgentLLMClient(cfg, exhausted_models=exhausted_models)

            if use_rag:
                semantic_memory = SemanticMemory()
                episodic_memory: Any | None = None
                try:
                    ep = EpisodicMemory()
                    ep.init_schema()
                    episodic_memory = ep
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "EpisodicMemory unavailable for agent benchmark run %s; continuing without it: %s",
                        uid,
                        exc,
                    )
            else:
                semantic_memory = SemanticMemory(
                    embed_fn=lambda *_args, **_kwargs: [],
                    search_fn=lambda *_args, **_kwargs: [],
                )
                episodic_memory = None

            orchestrator = LessonOrchestrator(
                llm_client=llm_client,
                semantic_memory=semantic_memory,
                episodic_memory=episodic_memory,
                runs_base_dir=runs_base_dir,
                videos_dir=out_dir,
                max_concurrency=max_concurrency,
                max_wall_seconds=1800.0 if max_concurrency == 1 else 900.0,
                enable_tts=enable_tts,
                enable_vqa=enable_vqa,
            )

        try:
            orch_result = orchestrator.run(
                topic_prompt,
                subject=subject,
                grade=grade,
                run_id=f"bench_{uid}",
            )
        finally:
            if episodic_memory is not None and hasattr(episodic_memory, "close"):
                episodic_memory.close()
    except Exception as exc:  # noqa: BLE001
        return {
            "success": False,
            "partial_success": False,
            "mp4_path": None,
            "video_duration_seconds": 0.0,
            "scene_durations": [],
            "scenes_total": 0,
            "scenes_passed": 0,
            "used_fallback_scenes": 0,
            "duration_seconds": round(time.monotonic() - start, 2),
            "prism_counts": _empty_prism_counts(),
            "engine": "agent",
            "agent_telemetry": _empty_agent_telemetry(),
            "error": f"Agent orchestrator failed: {exc}",
        }

    final_mp4: Path | None = None
    if orch_result.video_path:
        src_mp4 = Path(orch_result.video_path)
        if src_mp4.exists() and src_mp4.is_file():
            dest_mp4 = out_dir / f"{uid}_final.mp4"
            if src_mp4.resolve() != dest_mp4.resolve():
                shutil.copy2(src_mp4, dest_mp4)
            final_mp4 = dest_mp4

    return _summarize_agent_result(orch_result, final_mp4, time.monotonic() - start)


_ENGINE_RUNNERS: dict[EngineMode, Callable[..., dict[str, Any]]] = {
    "workflow": _render_workflow_lesson_video,
    "agent": _render_agent_lesson_video,
}


def _render_lesson_video(
    *,
    uid: str,
    topic_prompt: str,
    subject: str,
    grade: str | None,
    planner: ManimAgent | None = None,
    coder: ManimAgent | None = None,
    out_dir: Path,
    curriculum_ctx: str | None = None,
    template_ctx: str | None = None,
    use_rag: bool = True,
    max_attempts: int = 3,
    enable_tts: bool = True,
    enable_vqa: bool = True,
    engine: EngineMode = "workflow",
    provider: str = "gemini",
    planner_model: str | None = None,
    coder_model: str | None = None,
    max_concurrency: int = 1,
    orchestrator_factory: Callable[..., Any] | None = None,
    exhausted_models: set[str] | None = None,
) -> dict[str, Any]:
    """Run one multi-scene lesson via the selected engine ('workflow' or 'agent')."""
    runner = _ENGINE_RUNNERS.get(engine)
    if runner is None:
        raise ValueError(f"Unsupported engine {engine!r}; expected one of {tuple(_ENGINE_RUNNERS)}.")
    return runner(
        uid=uid,
        topic_prompt=topic_prompt,
        subject=subject,
        grade=grade,
        planner=planner,
        coder=coder,
        out_dir=out_dir,
        curriculum_ctx=curriculum_ctx,
        template_ctx=template_ctx,
        use_rag=use_rag,
        max_attempts=max_attempts,
        enable_tts=enable_tts,
        enable_vqa=enable_vqa,
        provider=provider,
        planner_model=planner_model,
        coder_model=coder_model,
        max_concurrency=max_concurrency,
        orchestrator_factory=orchestrator_factory,
        exhausted_models=exhausted_models,
    )


def _resolve_benchmark_agents(
    provider: str,
    planner_model: str | None,
    coder_model: str | None,
) -> tuple[Any, Any, ManimAgent, ManimAgent]:
    base_cfg = resolve_llm_config(
        provider=provider,
        model=coder_model or os.getenv("CODER_MODEL") or None,
    )
    resolved_planner_name = (
        planner_model
        or os.getenv("PLANNER_MODEL")
        or base_cfg.planner_model
        or base_cfg.model
    )
    planner_cfg = base_cfg.model_copy(
        update={"planner_model": resolved_planner_name}
    )
    return planner_cfg, base_cfg, ManimAgent(planner_cfg), ManimAgent(base_cfg)


def _resolve_agent_llm_config(
    *,
    provider: str,
    planner_model: str | None,
    coder_model: str | None,
) -> LLMConfig:
    cfg = resolve_llm_config(provider=provider)
    updates: dict[str, Any] = {}
    if coder_model:
        updates["model"] = coder_model
    if planner_model:
        updates["planner_model"] = planner_model
    return cfg.model_copy(update=updates) if updates else cfg


def _resolve_engine_runtime(
    *,
    engine: EngineMode,
    provider: str,
    planner_model: str | None,
    coder_model: str | None,
    orchestrator_factory: Callable[..., Any] | None = None,
) -> tuple[str, str, str, ManimAgent | None, ManimAgent | None]:
    if engine not in _ENGINE_RUNNERS:
        raise ValueError(f"Unsupported engine {engine!r}; expected one of {tuple(_ENGINE_RUNNERS)}.")
    if engine == "workflow":
        planner_cfg, coder_cfg, planner, coder = _resolve_benchmark_agents(
            provider=provider,
            planner_model=planner_model,
            coder_model=coder_model,
        )
        return (
            planner_cfg.provider,
            planner_cfg.planner_model or planner_cfg.model,
            coder_cfg.model,
            planner,
            coder,
        )
    if orchestrator_factory is not None:
        return (
            provider,
            planner_model or os.getenv("PLANNER_MODEL") or "agent",
            coder_model or os.getenv("CODER_MODEL") or "agent",
            None,
            None,
        )
    cfg = _resolve_agent_llm_config(
        provider=provider,
        planner_model=planner_model,
        coder_model=coder_model,
    )
    resolved_planner = cfg.planner_model or cfg.model
    return cfg.provider, resolved_planner, cfg.model, None, None


def _probe_media_safe(mp4_path: Path) -> dict[str, Any] | None:
    try:
        streams = video_stitcher.probe_media_streams(mp4_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to probe media streams for %s: %s", mp4_path, exc)
        return None
    video = streams.get("video") or {}
    audio = streams.get("audio") or {}
    return {
        "has_video": bool(video),
        "has_audio": bool(audio),
        "video_codec": video.get("codec_name"),
        "width": video.get("width"),
        "height": video.get("height"),
        "pix_fmt": video.get("pix_fmt"),
        "video_duration_seconds": (
            round(float(video["duration"]), 3) if video.get("duration") is not None else None
        ),
        "audio_codec": audio.get("codec_name"),
        "audio_sample_rate": (
            int(audio["sample_rate"]) if audio.get("sample_rate") is not None else None
        ),
        "audio_channels": audio.get("channels"),
        "audio_duration_seconds": (
            round(float(audio["duration"]), 3) if audio.get("duration") is not None else None
        ),
    }


def run_teb(
    theorems: list[dict[str, Any]],
    provider: str = "gemini",
    planner_model: str | None = None,
    coder_model: str | None = None,
    use_rag: bool = True,
    max_attempts: int = 3,
    enable_tts: bool = True,
    enable_vqa: bool = True,
    engine: EngineMode = "workflow",
    max_concurrency: int = 1,
    orchestrator_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run full Stage A + Stage B + FFmpeg stitch TEB & EduVisBench pipeline."""
    resolved_provider, resolved_planner_model, resolved_coder_model, planner, coder = (
        _resolve_engine_runtime(
            engine=engine,
            provider=provider,
            planner_model=planner_model,
            coder_model=coder_model,
            orchestrator_factory=orchestrator_factory,
        )
    )
    jcfg = resolve_judge_config()

    out_dir = OUTPUT_DIR / ("teb_agent" if engine == "agent" else "teb")
    out_dir.mkdir(parents=True, exist_ok=True)

    shared_exhausted_models: set[str] = set()
    results: list[dict[str, Any]] = []
    for item in theorems:
        uid = _safe_slug(str(item.get("uid", item.get("theorem", "theorem"))))
        subject = str(item.get("subject", "science"))
        theorem = str(item.get("theorem", uid))
        description = str(item.get("description", ""))
        difficulty = str(item.get("difficulty", "unknown"))

        if engine == "workflow":
            curriculum_ctx, retrieved_chunks = _retrieve_curriculum_safe(
                theorem, subject=subject, use_rag=use_rag
            )
        else:
            curriculum_ctx, retrieved_chunks = None, []

        render_info = _render_lesson_video(
            uid=uid,
            topic_prompt=f"{theorem}: {description}",
            subject=subject,
            grade="11",
            planner=planner,
            coder=coder,
            out_dir=out_dir,
            curriculum_ctx=curriculum_ctx,
            template_ctx=None,
            use_rag=use_rag,
            max_attempts=max_attempts,
            enable_tts=enable_tts,
            enable_vqa=enable_vqa,
            engine=engine,
            provider=provider,
            planner_model=planner_model,
            coder_model=coder_model,
            max_concurrency=max_concurrency,
            orchestrator_factory=orchestrator_factory,
            exhausted_models=shared_exhausted_models,
        )

        judge_failed = False
        if render_info["success"] and render_info["mp4_path"]:
            try:
                scores = evaluate_teb_video(
                    Path(render_info["mp4_path"]),
                    theorem=theorem,
                    subject=subject,
                    description=description,
                )
            except Exception as exc:  # noqa: BLE001
                judge_failed = True
                scores = TEBScore(weaknesses=[f"Judge error: {exc}"])
        else:
            scores = TEBScore(
                weaknesses=[render_info.get("error", "Lesson failed (partial or missing scenes).")]
            )

        results.append(
            {
                "uid": uid,
                "theorem": theorem,
                "subject": subject,
                "difficulty": difficulty,
                "retrieved_chunks": retrieved_chunks,
                "judge_failed": judge_failed,
                **render_info,
                "scores": scores.model_dump(),
            }
        )

    passed_scores = [
        r["scores"] for r in results if r["success"] and not r.get("judge_failed")
    ]
    sn = max(len(passed_scores), 1)
    summary: dict[str, Any] = {
        "engine": engine,
        "count": len(results),
        "judged_count": len(passed_scores),
        "render_errors": sum(1 for r in results if not r["success"]),
        "judge_errors": sum(1 for r in results if r["success"] and r.get("judge_failed")),
        "provider": resolved_provider,
        "planner_model": resolved_planner_model,
        "coder_model": resolved_coder_model,
        "judge_model": jcfg["model"],
        "cross_family_judge": jcfg["cross_family"],
        "enable_tts": enable_tts,
        "lesson_success_rate": round(sum(1 for r in results if r["success"]) / max(len(results), 1), 3),
        "avg_teb_overall": round(sum(s["teb_overall"] for s in passed_scores) / sn, 2),
        "avg_eduvis_overall": round(sum(s["eduvis_overall"] for s in passed_scores) / sn, 2),
        "avg_axes": {
            axis: round(sum(s[axis] for s in passed_scores) / sn, 2)
            for axis in (
                "accuracy",
                "depth",
                "logical_flow",
                "visual_relevance",
                "element_layout",
                "eduvis_clarity",
                "eduvis_scaffolding",
            )
        },
        "prism_totals": {
            key: sum(int((r.get("prism_counts") or {}).get(key, 0) or 0) for r in results)
            for key in _PRISM_KEYS
        },
        "results": results,
    }
    if engine == "agent":
        summary["agent_telemetry"] = _aggregate_agent_telemetry(
            [r["agent_telemetry"] for r in results if isinstance(r.get("agent_telemetry"), dict)]
        )
    return summary


def run_rag_retrieval_benchmark(
    queries: list[dict[str, Any]] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Evaluate Grade 9-12 hybrid RAG retrieval (Hit@1, Recall@k, MRR) + abstention accuracy."""
    eval_queries = queries or CURRICULUM_RETRIEVAL_QUERIES
    in_domain_rows: list[dict[str, Any]] = []
    abstention_rows: list[dict[str, Any]] = []
    by_grade: dict[str, list[dict[str, Any]]] = {}
    by_subject: dict[str, list[dict[str, Any]]] = {}

    for item in eval_queries:
        query = str(item["query"])
        subject = str(item["subject"])
        grade = str(item["grade"])
        expected = str(item.get("expected_section", ""))
        expect_abstain = bool(item.get("expect_abstain", False))

        query_text = db.build_curriculum_query(query)
        vec = embed_text(query_text, mode="query")
        chunks = db.search_curriculum(query_text, vec, subject=subject, grade=grade, top_k=top_k)
        matched_tier = chunks[0].filter_tier if chunks else "abstained"

        headings = [c.section_heading for c in chunks]
        if expect_abstain:
            abstained = len(chunks) == 0
            row = {
                "query": query,
                "subject_input": subject,
                "normalized_subject": db.normalize_subject(subject),
                "grade": grade,
                "expect_abstain": True,
                "abstained": abstained,
                "recall_at_k": abstained,
                "matched_tier": matched_tier,
                "retrieved_chunks": [
                    {
                        "id": c.id,
                        "source_title": c.source_title,
                        "section_heading": c.section_heading,
                        "subject": c.subject,
                        "grade": c.grade,
                        "score": round(c.score, 4),
                        "cosine_sim": round(c.cosine_sim, 4),
                        "filter_tier": c.filter_tier,
                    }
                    for c in chunks
                ],
            }
            abstention_rows.append(row)
            continue

        rank: int | None = None
        exp_low = expected.strip().lower()
        for idx, heading in enumerate(headings, start=1):
            h_low = heading.strip().lower()
            if exp_low and (h_low == exp_low or exp_low in h_low):
                rank = idx
                break

        hit_at_1 = rank == 1
        recall_at_k = rank is not None
        rr = round(1.0 / rank, 4) if rank is not None else 0.0

        row = {
            "query": query,
            "subject_input": subject,
            "normalized_subject": db.normalize_subject(subject),
            "grade": grade,
            "expected_section": expected,
            "expect_abstain": False,
            "rank": rank,
            "hit_at_1": hit_at_1,
            "recall_at_k": recall_at_k,
            "reciprocal_rank": rr,
            "matched_tier": matched_tier,
            "retrieved_chunks": [
                {
                    "id": c.id,
                    "source_title": c.source_title,
                    "section_heading": c.section_heading,
                    "subject": c.subject,
                    "grade": c.grade,
                    "score": round(c.score, 4),
                    "cosine_sim": round(c.cosine_sim, 4),
                    "filter_tier": c.filter_tier,
                }
                for c in chunks
            ],
        }
        in_domain_rows.append(row)
        by_grade.setdefault(grade, []).append(row)
        canon_subj = db.normalize_subject(subject) or subject
        by_subject.setdefault(canon_subj, []).append(row)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        count = max(len(rows), 1)
        return {
            "count": len(rows),
            "hit_at_1": round(sum(1 for r in rows if r["hit_at_1"]) / count, 3),
            f"recall_at_{top_k}": round(sum(1 for r in rows if r["recall_at_k"]) / count, 3),
            "mrr": round(sum(r["reciprocal_rank"] for r in rows) / count, 3),
        }

    overall = _agg(in_domain_rows)
    ab_count = len(abstention_rows)
    ab_acc = round(sum(1 for r in abstention_rows if r["abstained"]) / ab_count, 3) if ab_count else 1.0
    return {
        "top_k": top_k,
        **overall,
        "in_domain_count": len(in_domain_rows),
        "abstention_count": ab_count,
        "abstention_accuracy": ab_acc,
        "by_grade": {g: _agg(by_grade[g]) for g in sorted(by_grade)},
        "by_subject": {s: _agg(by_subject[s]) for s in sorted(by_subject)},
        "results": in_domain_rows,
        "abstention_results": abstention_rows,
    }


def _evaluate_ablation_arm(
    *,
    uid: str,
    topic_cfg: dict[str, Any],
    use_rag: bool,
    reference_excerpt: str,
    planner: ManimAgent | None,
    coder: ManimAgent | None,
    out_dir: Path,
    max_attempts: int,
    enable_tts: bool,
    enable_vqa: bool = True,
    engine: EngineMode = "workflow",
    provider: str = "gemini",
    planner_model: str | None = None,
    coder_model: str | None = None,
    max_concurrency: int = 1,
    orchestrator_factory: Callable[..., Any] | None = None,
    exhausted_models: set[str] | None = None,
) -> dict[str, Any]:
    topic = str(topic_cfg["topic"])
    subject = str(topic_cfg["subject"])
    grade = str(topic_cfg["grade"])
    description = str(topic_cfg["description"])
    expected_concepts = [str(x) for x in topic_cfg["expected_concepts"]]

    if engine == "workflow":
        curriculum_ctx, retrieved_chunks = _retrieve_curriculum_safe(
            topic,
            subject=subject,
            grade=grade,
            use_rag=use_rag,
        )
    else:
        curriculum_ctx, retrieved_chunks = None, []

    arm_uid = f"{uid}_{'rag_on' if use_rag else 'rag_off'}"
    render_info = _render_lesson_video(
        uid=arm_uid,
        topic_prompt=f"{topic}: {description}",
        subject=subject,
        grade=grade,
        planner=planner,
        coder=coder,
        out_dir=out_dir,
        curriculum_ctx=curriculum_ctx,
        template_ctx=None,
        use_rag=use_rag,
        max_attempts=max_attempts,
        enable_tts=enable_tts,
        enable_vqa=enable_vqa,
        engine=engine,
        provider=provider,
        planner_model=planner_model,
        coder_model=coder_model,
        max_concurrency=max_concurrency,
        orchestrator_factory=orchestrator_factory,
        exhausted_models=exhausted_models,
    )

    curr_judge_failed = False
    teb_judge_failed = False
    if render_info["success"] and render_info["mp4_path"]:
        mp4 = Path(render_info["mp4_path"])
        try:
            curr_scores = evaluate_curriculum_alignment(
                mp4,
                topic=topic,
                grade=grade,
                subject=subject,
                expected_concepts=expected_concepts,
                reference_excerpt=reference_excerpt,
            )
        except Exception as exc:  # noqa: BLE001
            curr_judge_failed = True
            curr_scores = CurriculumAlignmentScore(gaps=[f"Judge error: {exc}"])
        try:
            teb_scores = evaluate_teb_video(
                mp4,
                theorem=topic,
                subject=subject,
                description=description,
            )
        except Exception as exc:  # noqa: BLE001
            teb_judge_failed = True
            teb_scores = TEBScore(weaknesses=[f"Judge error: {exc}"])
    else:
        curr_scores = CurriculumAlignmentScore(gaps=["Render failed."])
        teb_scores = TEBScore(weaknesses=["Render failed."])

    return {
        "use_rag": use_rag,
        "retrieved_chunks": retrieved_chunks,
        "curr_judge_failed": curr_judge_failed,
        "teb_judge_failed": teb_judge_failed,
        **render_info,
        "curriculum_scores": curr_scores.model_dump(),
        "teb_scores": teb_scores.model_dump(),
    }


_CURR_ABLATION_KEYS: tuple[str, ...] = (
    "curriculum_overall",
    "curriculum_alignment",
    "grade_appropriateness",
    "visual_pedagogy",
)
_TEB_ABLATION_KEYS: tuple[str, ...] = (
    "teb_overall",
    "eduvis_overall",
    "eduvis_clarity",
    "eduvis_scaffolding",
    "accuracy",
    "depth",
    "logical_flow",
    "visual_relevance",
    "element_layout",
)


def _curr_score_key(metric_key: str) -> str:
    return "overall" if metric_key == "curriculum_overall" else metric_key


def run_rag_ablation(
    topics: list[dict[str, Any]] | None = None,
    provider: str = "gemini",
    planner_model: str | None = None,
    coder_model: str | None = None,
    limit: int = 3,
    max_attempts: int = 3,
    enable_tts: bool = True,
    enable_vqa: bool = True,
    engine: EngineMode = "workflow",
    max_concurrency: int = 1,
    orchestrator_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Compare Grade 9-12 curriculum lessons rendered with RAG-ON vs RAG-OFF."""
    selected = (topics or RAG_ABLATION_TOPICS)[:limit]
    resolved_provider, resolved_planner_model, resolved_coder_model, planner, coder = (
        _resolve_engine_runtime(
            engine=engine,
            provider=provider,
            planner_model=planner_model,
            coder_model=coder_model,
            orchestrator_factory=orchestrator_factory,
        )
    )
    jcfg = resolve_judge_config()

    out_dir = OUTPUT_DIR / ("ablation_agent" if engine == "agent" else "ablation")
    out_dir.mkdir(parents=True, exist_ok=True)

    shared_exhausted_models: set[str] = set()
    pairs: list[dict[str, Any]] = []
    for item in selected:
        uid = _safe_slug(str(item["uid"]))
        topic = str(item["topic"])
        subject = str(item["subject"])
        grade = str(item["grade"])
        description = str(item["description"])

        # Neutral rubric description (never leak RAG-ON's top-1 chunk into the judge).
        ref_excerpt = description

        rag_on = _evaluate_ablation_arm(
            uid=uid,
            topic_cfg=item,
            use_rag=True,
            reference_excerpt=ref_excerpt,
            planner=planner,
            coder=coder,
            out_dir=out_dir,
            max_attempts=max_attempts,
            enable_tts=enable_tts,
            enable_vqa=enable_vqa,
            engine=engine,
            provider=provider,
            planner_model=planner_model,
            coder_model=coder_model,
            max_concurrency=max_concurrency,
            orchestrator_factory=orchestrator_factory,
            exhausted_models=shared_exhausted_models,
        )
        rag_off = _evaluate_ablation_arm(
            uid=uid,
            topic_cfg=item,
            use_rag=False,
            reference_excerpt=ref_excerpt,
            planner=planner,
            coder=coder,
            out_dir=out_dir,
            max_attempts=max_attempts,
            enable_tts=enable_tts,
            enable_vqa=enable_vqa,
            engine=engine,
            provider=provider,
            planner_model=planner_model,
            coder_model=coder_model,
            max_concurrency=max_concurrency,
            orchestrator_factory=orchestrator_factory,
            exhausted_models=shared_exhausted_models,
        )

        delta = {
            k: round(
                rag_on["curriculum_scores"][_curr_score_key(k)]
                - rag_off["curriculum_scores"][_curr_score_key(k)],
                2,
            )
            for k in _CURR_ABLATION_KEYS
        }
        for k in _TEB_ABLATION_KEYS:
            delta[k] = round(
                rag_on["teb_scores"][k] - rag_off["teb_scores"][k],
                2,
            )

        pairs.append(
            {
                "uid": uid,
                "topic": topic,
                "subject": subject,
                "grade": grade,
                "rag_on": rag_on,
                "rag_off": rag_off,
                "delta": delta,
            }
        )

    def _avg_arm(key: str) -> dict[str, float]:
        curr_rows = [
            p[key]
            for p in pairs
            if p[key].get("success") and not p[key].get("curr_judge_failed")
        ]
        teb_rows = [
            p[key]
            for p in pairs
            if p[key].get("success") and not p[key].get("teb_judge_failed")
        ]
        cn = max(len(curr_rows), 1)
        tn = max(len(teb_rows), 1)
        avg = {
            k: round(
                sum(arm["curriculum_scores"][_curr_score_key(k)] for arm in curr_rows) / cn, 2
            )
            for k in _CURR_ABLATION_KEYS
        }
        for k in _TEB_ABLATION_KEYS:
            avg[k] = round(sum(arm["teb_scores"][k] for arm in teb_rows) / tn, 2)
        return avg

    on_avg = _avg_arm("rag_on")
    off_avg = _avg_arm("rag_off")
    valid_curr_pairs = [
        p
        for p in pairs
        if p["rag_on"].get("success")
        and p["rag_off"].get("success")
        and not p["rag_on"].get("curr_judge_failed")
        and not p["rag_off"].get("curr_judge_failed")
    ]
    valid_teb_pairs = [
        p
        for p in pairs
        if p["rag_on"].get("success")
        and p["rag_off"].get("success")
        and not p["rag_on"].get("teb_judge_failed")
        and not p["rag_off"].get("teb_judge_failed")
    ]
    vpn_c = max(len(valid_curr_pairs), 1)
    vpn_t = max(len(valid_teb_pairs), 1)
    paired_delta = {
        k: round(
            sum(
                p["rag_on"]["curriculum_scores"][_curr_score_key(k)]
                - p["rag_off"]["curriculum_scores"][_curr_score_key(k)]
                for p in valid_curr_pairs
            )
            / vpn_c,
            2,
        )
        for k in _CURR_ABLATION_KEYS
    }
    for k in _TEB_ABLATION_KEYS:
        paired_delta[k] = round(
            sum(
                p["rag_on"]["teb_scores"][k] - p["rag_off"]["teb_scores"][k]
                for p in valid_teb_pairs
            )
            / vpn_t,
            2,
        )
    summary: dict[str, Any] = {
        "engine": engine,
        "count": len(pairs),
        "valid_pairs": len(valid_curr_pairs),
        "render_errors_on": sum(1 for p in pairs if not p["rag_on"].get("success")),
        "render_errors_off": sum(1 for p in pairs if not p["rag_off"].get("success")),
        "judge_errors_on": sum(
            1
            for p in pairs
            if p["rag_on"].get("success")
            and (p["rag_on"].get("curr_judge_failed") or p["rag_on"].get("teb_judge_failed"))
        ),
        "judge_errors_off": sum(
            1
            for p in pairs
            if p["rag_off"].get("success")
            and (p["rag_off"].get("curr_judge_failed") or p["rag_off"].get("teb_judge_failed"))
        ),
        "provider": resolved_provider,
        "planner_model": resolved_planner_model,
        "coder_model": resolved_coder_model,
        "judge_model": jcfg["model"],
        "cross_family_judge": jcfg["cross_family"],
        "enable_tts": enable_tts,
        "rag_on_avg": on_avg,
        "rag_off_avg": off_avg,
        "avg_delta": paired_delta,
        "results": pairs,
    }
    if engine == "agent":
        summary["agent_telemetry"] = {
            "rag_on": _aggregate_agent_telemetry(
                [
                    p["rag_on"]["agent_telemetry"]
                    for p in pairs
                    if isinstance(p["rag_on"].get("agent_telemetry"), dict)
                ]
            ),
            "rag_off": _aggregate_agent_telemetry(
                [
                    p["rag_off"]["agent_telemetry"]
                    for p in pairs
                    if isinstance(p["rag_off"].get("agent_telemetry"), dict)
                ]
            ),
        }
    return summary


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_name = tmp_file.name
            tmp_file.write(json.dumps(payload, indent=2))
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def run_paired_eval(
    *,
    engine: EngineMode = "agent",
    topics: list[str] | None = None,
    output_dir: Path | None = None,
    save_videos_dir: Path | None = None,
    video_filename_suffix: str = "",
    provider: str = "gemini",
    planner_model: str | None = None,
    coder_model: str | None = None,
    use_rag: bool = True,
    enable_tts: bool = True,
    enable_vqa: bool = True,
    max_attempts: int = 3,
    max_concurrency: int = 1,
    orchestrator_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run paired workflow-vs-agent evaluation across the curated 4-topic OpenStax set."""
    by_slug = {item["slug"]: item for item in PAIRED_EVAL_TOPICS}
    if topics is not None:
        cleaned = [slug.strip() for slug in topics if slug.strip()]
        if not cleaned:
            raise ValueError("topics must contain at least one topic slug.")
        unknown = [slug for slug in cleaned if slug not in by_slug]
        if unknown:
            raise ValueError(
                f"Unknown paired_eval topic slug(s): {unknown}. Valid slugs: {list(by_slug)}"
            )
        requested_slugs = list(dict.fromkeys(cleaned))
        selected_topics = [by_slug[slug] for slug in requested_slugs]
    else:
        selected_topics = list(PAIRED_EVAL_TOPICS)
        requested_slugs = [item["slug"] for item in selected_topics]

    resolved_provider, resolved_planner_model, resolved_coder_model, planner, coder = (
        _resolve_engine_runtime(
            engine=engine,
            provider=provider,
            planner_model=planner_model,
            coder_model=coder_model,
            orchestrator_factory=orchestrator_factory,
        )
    )

    out_dir = Path(output_dir) if output_dir is not None else (OUTPUT_DIR / f"paired_eval_{engine}")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_dir = Path(save_videos_dir) if save_videos_dir is not None else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"paired_eval_{engine}_report.json"

    results: list[dict[str, Any]] = []

    def _build_summary(*, in_progress: bool) -> dict[str, Any]:
        prism_counts = {
            key: sum(int((r.get("prism_counts") or {}).get(key, 0) or 0) for r in results)
            for key in _PRISM_KEYS
        }
        wall_times = [float(r.get("duration_seconds", 0.0) or 0.0) for r in results]
        agent_telemetry_summary = (
            _aggregate_agent_telemetry(
                [r["agent_telemetry"] for r in results if isinstance(r.get("agent_telemetry"), dict)]
            )
            if engine == "agent"
            else None
        )
        return {
            "engine": engine,
            "provider": resolved_provider,
            "planner_model": resolved_planner_model,
            "coder_model": resolved_coder_model,
            "use_rag": use_rag,
            "enable_tts": enable_tts,
            "max_concurrency": max_concurrency,
            "in_progress": in_progress,
            "topics_requested": requested_slugs,
            "topics_total": len(results),
            "topics_completed": sum(1 for r in results if r.get("success")),
            "prism_total": sum(prism_counts.values()),
            "prism_counts": prism_counts,
            "median_wall_seconds": round(float(statistics.median(wall_times)), 2) if wall_times else 0.0,
            "wall_seconds_range": (
                [round(min(wall_times), 2), round(max(wall_times), 2)] if wall_times else [0.0, 0.0]
            ),
            "agent_telemetry_summary": agent_telemetry_summary,
            "results": results,
        }

    shared_exhausted_models: set[str] = set()
    summary = _build_summary(in_progress=False)
    for idx, item in enumerate(selected_topics):
        slug = item["slug"]
        topic = item["topic"]
        subject = item["subject"]
        grade = item["grade"]

        if engine == "workflow":
            curriculum_ctx, retrieved_chunks = _retrieve_curriculum_safe(
                topic,
                subject=subject,
                grade=grade,
                use_rag=use_rag,
            )
        else:
            curriculum_ctx, retrieved_chunks = None, []

        render_info = _render_lesson_video(
            uid=slug,
            topic_prompt=topic,
            subject=subject,
            grade=grade,
            planner=planner,
            coder=coder,
            out_dir=out_dir,
            curriculum_ctx=curriculum_ctx,
            template_ctx=None,
            use_rag=use_rag,
            max_attempts=max_attempts,
            enable_tts=enable_tts,
            enable_vqa=enable_vqa,
            engine=engine,
            provider=provider,
            planner_model=planner_model,
            coder_model=coder_model,
            max_concurrency=max_concurrency,
            orchestrator_factory=orchestrator_factory,
            exhausted_models=shared_exhausted_models,
        )

        slug_mp4: Path | None = None
        saved_mp4: Path | None = None
        raw_mp4 = render_info.get("mp4_path")
        if raw_mp4:
            src_mp4 = Path(str(raw_mp4))
            if src_mp4.exists() and src_mp4.is_file():
                dest_mp4 = out_dir / f"{slug}.mp4"
                if src_mp4.resolve() != dest_mp4.resolve():
                    shutil.copy2(src_mp4, dest_mp4)
                slug_mp4 = dest_mp4
                if save_dir is not None:
                    saved_dest = save_dir / f"{slug}{video_filename_suffix}.mp4"
                    if slug_mp4.resolve() != saved_dest.resolve():
                        shutil.copy2(slug_mp4, saved_dest)
                    saved_mp4 = saved_dest

        media_probe = _probe_media_safe(slug_mp4) if slug_mp4 is not None else None
        entry: dict[str, Any] = {
            "slug": slug,
            "topic": topic,
            "subject": subject,
            "grade": grade,
            "engine": engine,
            "retrieved_chunks": retrieved_chunks,
            **render_info,
            "slug_mp4_path": str(slug_mp4) if slug_mp4 is not None else None,
            "saved_mp4_path": str(saved_mp4) if saved_mp4 is not None else None,
            "media_probe": media_probe,
        }
        if slug_mp4 is not None:
            entry["mp4_path"] = str(slug_mp4)
        if (
            media_probe is not None
            and media_probe.get("video_duration_seconds") is not None
            and not entry.get("video_duration_seconds")
        ):
            entry["video_duration_seconds"] = media_probe["video_duration_seconds"]
        results.append(entry)

        summary = _build_summary(in_progress=idx < len(selected_topics) - 1)
        _atomic_write_json(report_path, summary)

    return summary


def write_benchmark_markdown(
    manibench_summary: dict[str, Any] | None,
    teb_summary: dict[str, Any] | None,
    report_path: Path = REPORT_MD_PATH,
    rag_retrieval_summary: dict[str, Any] | None = None,
    rag_ablation_summary: dict[str, Any] | None = None,
) -> Path:
    """Write a comprehensive human-readable BENCHMARK_REPORT.md summarizing all suites."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        "# Kindus STEM Video Agent — Benchmark Report",
        "",
        f"Generated: **{ts}**",
        "",
        "Benchmarks evaluated: **ManiBench**, **PRISM (Spatial-Temporal Layout)**, "
        "**TheoremExplainBench (TEB)**, **EduVisBench**, and **Grade 9–12 Curriculum RAG Retrieval & Ablation**.",
        "",
    ]

    if manibench_summary is not None:
        pt = manibench_summary.get("prism_totals", {})
        has_standard_source = "provider" in manibench_summary and "coder_model" in manibench_summary
        if has_standard_source:
            source_line = (
                f"- **Samples:** {manibench_summary['count']} | **Provider/Model:** "
                f"`{manibench_summary['provider']}/{manibench_summary['coder_model']}`"
            )
        else:
            eval_source = manibench_summary.get("evaluated_source") or "external harness"
            source_line = (
                f"- **Samples:** {manibench_summary.get('count', 0)} | **Evaluated Source:** "
                f"`{eval_source}`"
            )

        pass_at_1_rate = manibench_summary.get(
            "pass_at_1_rate", manibench_summary.get("scene_pass_at_1_rate")
        )
        exec_success_rate = manibench_summary.get(
            "exec_success_rate", manibench_summary.get("video_exec_success_rate")
        )
        lines.extend(
            [
                "## 1. ManiBench & PRISM Code/Layout Evaluation",
                "",
                source_line,
            ]
        )
        if pass_at_1_rate is not None:
            lines.append(f"- **Pass@1 Executability:** {pass_at_1_rate * 100:.1f}%")
        if exec_success_rate is not None:
            lines.append(f"- **Self-Healed Exec Success Rate:** {exec_success_rate * 100:.1f}%")
        if "version_conflict_rate" in manibench_summary:
            lines.append(
                f"- **Version-Conflict Error Rate (ManimGL hallucinations):** "
                f"{manibench_summary['version_conflict_rate'] * 100:.1f}%"
            )
        if "avg_coverage_score" in manibench_summary:
            lines.append(
                f"- **Average Coverage Score (0-1):** {manibench_summary['avg_coverage_score']:.2f}"
            )
        lines.extend(
            [
                f"- **Average Visual Alignment Score (0-5):** {manibench_summary.get('avg_alignment_score', 0.0):.2f}",
                f"- **PRISM Violations Triggered During Render:** Overlap=`{pt.get('overlap', 0)}`, "
                f"Out-of-Bounds=`{pt.get('out_of_bounds', 0)}`, Layout Leakage=`{pt.get('leakage', 0)}`, "
                f"Occlusion=`{pt.get('occlusion', 0)}`, Shape-Overlap=`{pt.get('shape_overlap', 0)}`",
                "",
                "| ID | Title | Difficulty | Pass@1 | Final Pass | Version Conflicts | Coverage | Alignment (/5) | PRISM (O/B/L/Occ/Shp) | Remaining Layout Issues |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in manibench_summary.get("results", []):
            pc = r.get("prism_counts", {})
            fb = " [fallback]" if r.get("used_fallback") else ""
            difficulty = r.get("difficulty") or r.get("kind", "unknown")
            if "pass_at_1" in r:
                pass_at_1_cell = "Yes" if r["pass_at_1"] else "No"
            elif "scenes_pass_at_1" in r and "scenes_total" in r:
                pass_at_1_cell = f"{r['scenes_pass_at_1']}/{r['scenes_total']}"
            else:
                pass_at_1_cell = "N/A"
            if "attempts" in r:
                final_pass_cell = f"{'Yes' if r.get('success') else 'No'} ({r['attempts']} att){fb}"
            else:
                final_pass_cell = f"{'Yes' if r.get('success') else 'No'}{fb}"
            conflicts_cell = (
                str(len(r["version_conflicts"])) if "version_conflicts" in r else "N/A"
            )
            cov = r.get("coverage")
            coverage_cell = (
                f"{cov['coverage_score']:.2f}"
                if isinstance(cov, dict) and "coverage_score" in cov
                else "N/A"
            )
            align = r.get("alignment")
            alignment_cell = (
                f"{align['alignment_score']:.2f}"
                if isinstance(align, dict) and "alignment_score" in align
                else "N/A"
            )
            layout_issues = r.get("layout_issues_remaining", r.get("layout_issues_count", 0))
            lines.append(
                f"| `{r['id']}` | {r['title']} | {difficulty} | "
                f"{pass_at_1_cell} | "
                f"{final_pass_cell} | "
                f"{conflicts_cell} | {coverage_cell} | "
                f"{alignment_cell} | "
                f"{pc.get('overlap', 0)}/{pc.get('out_of_bounds', 0)}/{pc.get('leakage', 0)}/{pc.get('occlusion', 0)}/{pc.get('shape_overlap', 0)} | "
                f"{layout_issues} |"
            )
        lines.append("")

    if teb_summary is not None:
        axes = teb_summary["avg_axes"]
        pt = teb_summary["prism_totals"]
        judged = teb_summary.get("judged_count", teb_summary["count"])
        lines.extend(
            [
                "## 2. TheoremExplainBench (TEB) & EduVisBench End-to-End Evaluation",
                "",
                f"- **Theorems Evaluated:** {teb_summary['count']} (Judged: {judged}/{teb_summary['count']}, "
                f"Render Errors: {teb_summary.get('render_errors', 0)}, Judge Errors: {teb_summary.get('judge_errors', 0)}) | "
                f"**Planner:** `{teb_summary['planner_model']}` | **Coder:** `{teb_summary['coder_model']}` | "
                f"**Judge:** `{teb_summary.get('judge_model', 'default')}` (cross_family={teb_summary.get('cross_family_judge', False)})",
                f"- **End-to-End Lesson Success Rate:** {teb_summary['lesson_success_rate'] * 100:.1f}%",
                f"- **TEB Overall Score (1-5):** **{teb_summary['avg_teb_overall']:.2f} / 5.00**",
                f"- **EduVisBench Overall Score (1-5):** **{teb_summary['avg_eduvis_overall']:.2f} / 5.00**",
                f"- **TEB Dimension Averages:** Accuracy={axes['accuracy']:.2f}, Depth={axes['depth']:.2f}, "
                f"Logical Flow={axes['logical_flow']:.2f}, Visual Relevance={axes['visual_relevance']:.2f}, "
                f"Element Layout={axes['element_layout']:.2f}",
                f"- **EduVisBench Averages:** Clarity={axes['eduvis_clarity']:.2f}, "
                f"Scaffolding={axes['eduvis_scaffolding']:.2f}",
                f"- **PRISM Pre-Heal Detections Across Scenes:** Overlap=`{pt.get('overlap', 0)}`, "
                f"Out-of-Bounds=`{pt.get('out_of_bounds', 0)}`, Layout Leakage=`{pt.get('leakage', 0)}`, "
                f"Occlusion=`{pt.get('occlusion', 0)}`, Shape-Overlap=`{pt.get('shape_overlap', 0)}`",
                "",
                "| UID | Subject | Theorem | Scenes | Duration | TEB (/5) | EduVis (/5) | Acc / Depth / Flow / Vis / Layout | RAG Chunks | Video |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in teb_summary["results"]:
            s = r["scores"]
            vid_cell = f"`{r['mp4_path']}`" if r.get("mp4_path") else "FAILED"
            chunk_ids = ", ".join(str(c["id"]) for c in r.get("retrieved_chunks", [])) or "-"
            teb_cell = "Judge Error" if r.get("judge_failed") else f"{s['teb_overall']:.2f}"
            edu_cell = "Judge Error" if r.get("judge_failed") else f"{s['eduvis_overall']:.2f}"
            axes_cell = (
                "Judge Error"
                if r.get("judge_failed")
                else f"{s['accuracy']:.1f}/{s['depth']:.1f}/{s['logical_flow']:.1f}/{s['visual_relevance']:.1f}/{s['element_layout']:.1f}"
            )
            lines.append(
                f"| `{r['uid']}` | {r['subject']} | {r['theorem']} | "
                f"{r['scenes_passed']}/{r['scenes_total']} | {r.get('video_duration_seconds', 0)}s | "
                f"{teb_cell} | {edu_cell} | "
                f"{axes_cell} | "
                f"`{chunk_ids}` | {vid_cell} |"
            )
        lines.extend(["", "### Diagnostic Highlights (Strengths & Weaknesses)", ""])
        for r in teb_summary["results"]:
            s = r["scores"]
            lines.append(f"- **{r['theorem']} ({r['subject']})**")
            if s.get("strengths"):
                lines.append(f"  - Strengths: {'; '.join(s['strengths'][:3])}")
            if s.get("weaknesses"):
                lines.append(f"  - Weaknesses: {'; '.join(s['weaknesses'][:3])}")
        lines.append("")

    if rag_retrieval_summary is not None:
        top_k = rag_retrieval_summary["top_k"]
        recall_key = f"recall_at_{top_k}"
        lines.extend(
            [
                "## 3. Grade 9–12 Curriculum RAG Retrieval Benchmark",
                "",
                f"- **Queries Evaluated:** {rag_retrieval_summary['count']} in-domain + {rag_retrieval_summary.get('abstention_count', 0)} out-of-corpus abstention checks",
                f"- **Hit@1:** **{rag_retrieval_summary['hit_at_1'] * 100:.1f}%**",
                f"- **Recall@{top_k}:** **{rag_retrieval_summary[recall_key] * 100:.1f}%**",
                f"- **MRR:** **{rag_retrieval_summary['mrr']:.3f}**",
                f"- **Abstention Accuracy:** **{rag_retrieval_summary.get('abstention_accuracy', 1.0) * 100:.1f}%**",
                "",
                "| Grade | Queries | Hit@1 | Recall@3 | MRR |",
                "|---|---|---|---|---|",
            ]
        )
        for grade, stats in rag_retrieval_summary.get("by_grade", {}).items():
            lines.append(
                f"| Grade {grade} | {stats['count']} | {stats['hit_at_1'] * 100:.1f}% | "
                f"{stats[recall_key] * 100:.1f}% | {stats['mrr']:.3f} |"
            )
        misses = [r for r in rag_retrieval_summary["results"] if not r["recall_at_k"]]
        if misses:
            lines.extend(["", "**Retrieval Misses:**"])
            for m in misses:
                top_got = m["retrieved_chunks"][0]["section_heading"] if m["retrieved_chunks"] else "None"
                lines.append(f"- Grade {m['grade']} (`{m['subject_input']}`): expected `{m['expected_section']}`, got `{top_got}`")
        lines.append("")

    if rag_ablation_summary is not None:
        on = rag_ablation_summary["rag_on_avg"]
        off = rag_ablation_summary["rag_off_avg"]
        d = rag_ablation_summary["avg_delta"]
        lines.extend(
            [
                "## 4. Grade 9–12 Curriculum RAG-ON vs. RAG-OFF Video Ablation",
                "",
                f"- **Topics Evaluated:** {rag_ablation_summary['count']} | **Planner:** `{rag_ablation_summary['planner_model']}` | **Coder:** `{rag_ablation_summary['coder_model']}`",
                f"- **Curriculum Alignment:** RAG-ON `{on['curriculum_alignment']:.2f}` vs. RAG-OFF `{off['curriculum_alignment']:.2f}` (**Δ {d['curriculum_alignment']:+.2f}**)",
                f"- **Grade Appropriateness:** RAG-ON `{on['grade_appropriateness']:.2f}` vs. RAG-OFF `{off['grade_appropriateness']:.2f}` (**Δ {d['grade_appropriateness']:+.2f}**)",
                f"- **Visual Pedagogy:** RAG-ON `{on['visual_pedagogy']:.2f}` vs. RAG-OFF `{off['visual_pedagogy']:.2f}` (**Δ {d['visual_pedagogy']:+.2f}**)",
                f"- **Curriculum Overall (1-5):** RAG-ON **`{on['curriculum_overall']:.2f}`** vs. RAG-OFF **`{off['curriculum_overall']:.2f}`** (**Δ {d['curriculum_overall']:+.2f}**)",
                f"- **TEB Overall (1-5):** RAG-ON `{on['teb_overall']:.2f}` vs. RAG-OFF `{off['teb_overall']:.2f}` (**Δ {d['teb_overall']:+.2f}**)",
                f"- **EduVis Overall (1-5):** RAG-ON `{on.get('eduvis_overall', 0.0):.2f}` vs. RAG-OFF `{off.get('eduvis_overall', 0.0):.2f}` (**Δ {d.get('eduvis_overall', 0.0):+.2f}**)",
                f"- **EduVis Clarity / Scaffolding:** Clarity `{on.get('eduvis_clarity', 0.0):.2f}` vs. `{off.get('eduvis_clarity', 0.0):.2f}` (**Δ {d.get('eduvis_clarity', 0.0):+.2f}**), Scaffolding `{on.get('eduvis_scaffolding', 0.0):.2f}` vs. `{off.get('eduvis_scaffolding', 0.0):.2f}` (**Δ {d.get('eduvis_scaffolding', 0.0):+.2f}**)",
                f"- **TEB Axes (RAG-ON vs. RAG-OFF, Δ):** Accuracy `{on.get('accuracy', 0.0):.2f}` vs. `{off.get('accuracy', 0.0):.2f}` (`{d.get('accuracy', 0.0):+.2f}`), Depth `{on.get('depth', 0.0):.2f}` vs. `{off.get('depth', 0.0):.2f}` (`{d.get('depth', 0.0):+.2f}`), Logical Flow `{on.get('logical_flow', 0.0):.2f}` vs. `{off.get('logical_flow', 0.0):.2f}` (`{d.get('logical_flow', 0.0):+.2f}`), Visual Relevance `{on.get('visual_relevance', 0.0):.2f}` vs. `{off.get('visual_relevance', 0.0):.2f}` (`{d.get('visual_relevance', 0.0):+.2f}`), Element Layout `{on.get('element_layout', 0.0):.2f}` vs. `{off.get('element_layout', 0.0):.2f}` (`{d.get('element_layout', 0.0):+.2f}`)",
                "",
                "| Topic | Grade | Subject | RAG-ON Curr (/5) | RAG-OFF Curr (/5) | Δ Curr | RAG-ON TEB | RAG-OFF TEB | RAG-ON EduVis | Δ EduVis | Δ Layout | Chunk IDs Used |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for p in rag_ablation_summary["results"]:
            cids = ", ".join(str(c["id"]) for c in p["rag_on"].get("retrieved_chunks", [])) or "-"
            lines.append(
                f"| {p['topic']} | {p['grade']} | {p['subject']} | "
                f"{p['rag_on']['curriculum_scores']['overall']:.2f} | "
                f"{p['rag_off']['curriculum_scores']['overall']:.2f} | "
                f"{p['delta']['curriculum_overall']:+.2f} | "
                f"{p['rag_on']['teb_scores']['teb_overall']:.2f} | "
                f"{p['rag_off']['teb_scores']['teb_overall']:.2f} | "
                f"{p['rag_on']['teb_scores'].get('eduvis_overall', 0.0):.2f} | "
                f"{p['delta'].get('eduvis_overall', 0.0):+.2f} | "
                f"{p['delta'].get('element_layout', 0.0):+.2f} | "
                f"`{cids}` |"
            )
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _load_cached_report(filename: str) -> dict[str, Any] | None:
    path = OUTPUT_DIR / filename
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Kindus STEM animation benchmarks.")
    parser.add_argument(
        "--suite",
        choices=("manibench", "teb", "rag_retrieval", "rag_ablation", "paired_eval", "all"),
        default="all",
        help="Which benchmark suite to execute.",
    )
    parser.add_argument(
        "--engine",
        choices=("workflow", "agent"),
        default="workflow",
        help="Execution engine for lesson generation ('workflow' or 'agent').",
    )
    parser.add_argument(
        "--topics",
        default=None,
        help="Comma-separated paired_eval topic slugs (optional).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory override for paired_eval.",
    )
    parser.add_argument(
        "--save-videos-dir",
        default=None,
        help="Optional directory to copy each paired_eval MP4 immediately after completion.",
    )
    parser.add_argument(
        "--video-suffix",
        default="",
        help="Optional filename suffix for --save-videos-dir copies (e.g. _pr06).",
    )
    parser.add_argument(
        "--write-markdown",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write BENCHMARK_REPORT.md (defaults to False for paired_eval, True otherwise).",
    )
    parser.add_argument("--provider", default="gemini", help="LLM provider ('gemini' or 'groq').")
    parser.add_argument("--planner-model", default=None, help="Override Stage A planner model.")
    parser.add_argument("--coder-model", default=None, help="Override Stage B coder model.")
    parser.add_argument("--manibench-limit", type=int, default=5, help="Max ManiBench problems.")
    parser.add_argument("--teb-limit", type=int, default=4, help="Max TEB theorems.")
    parser.add_argument("--ablation-limit", type=int, default=3, help="Max RAG ablation topics.")
    parser.add_argument("--use-rag", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vqa", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=1,
        help="Max concurrent scene workers for agent benchmark runs (default: 1).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manibench_summary: dict[str, Any] | None = None
    teb_summary: dict[str, Any] | None = None
    rag_retrieval_summary: dict[str, Any] | None = None
    rag_ablation_summary: dict[str, Any] | None = None

    if args.suite == "paired_eval":
        parsed_topics = (
            [slug.strip() for slug in args.topics.split(",") if slug.strip()]
            if args.topics
            else None
        )
        paired_summary = run_paired_eval(
            engine=args.engine,
            topics=parsed_topics,
            output_dir=Path(args.output_dir) if args.output_dir else None,
            save_videos_dir=Path(args.save_videos_dir) if args.save_videos_dir else None,
            video_filename_suffix=args.video_suffix,
            provider=args.provider,
            planner_model=args.planner_model,
            coder_model=args.coder_model,
            use_rag=args.use_rag,
            enable_tts=args.tts,
            enable_vqa=args.vqa,
            max_attempts=args.max_attempts,
            max_concurrency=args.max_concurrency,
        )
        print(
            f"Paired eval ({paired_summary['engine']}) finished: "
            f"{paired_summary['topics_completed']}/{paired_summary['topics_total']} completed, "
            f"PRISM={paired_summary['prism_total']}"
        )

    if args.suite in ("manibench", "all"):
        problems = fetch_manibench_problems(limit=args.manibench_limit)
        manibench_summary = run_manibench(
            problems,
            provider=args.provider,
            coder_model=args.coder_model,
            use_rag=args.use_rag,
            max_attempts=args.max_attempts,
        )
        (OUTPUT_DIR / "manibench_report.json").write_text(
            json.dumps(manibench_summary, indent=2), encoding="utf-8"
        )

    if args.suite in ("teb", "all"):
        theorems = fetch_teb_theorems(limit=args.teb_limit)
        teb_summary = run_teb(
            theorems,
            provider=args.provider,
            planner_model=args.planner_model,
            coder_model=args.coder_model,
            use_rag=args.use_rag,
            max_attempts=args.max_attempts,
            enable_tts=args.tts,
            enable_vqa=args.vqa,
            engine=args.engine,
            max_concurrency=args.max_concurrency,
        )
        teb_filename = "teb_agent_report.json" if args.engine == "agent" else "teb_report.json"
        (OUTPUT_DIR / teb_filename).write_text(
            json.dumps(teb_summary, indent=2), encoding="utf-8"
        )

    if args.suite in ("rag_retrieval", "all"):
        rag_retrieval_summary = run_rag_retrieval_benchmark(top_k=3)
        (OUTPUT_DIR / "rag_retrieval_report.json").write_text(
            json.dumps(rag_retrieval_summary, indent=2), encoding="utf-8"
        )

    if args.suite in ("rag_ablation", "all"):
        rag_ablation_summary = run_rag_ablation(
            provider=args.provider,
            planner_model=args.planner_model,
            coder_model=args.coder_model,
            limit=args.ablation_limit,
            max_attempts=args.max_attempts,
            enable_tts=args.tts,
            enable_vqa=args.vqa,
            engine=args.engine,
            max_concurrency=args.max_concurrency,
        )
        ablation_filename = (
            "rag_ablation_agent_report.json"
            if args.engine == "agent"
            else "rag_ablation_report.json"
        )
        (OUTPUT_DIR / ablation_filename).write_text(
            json.dumps(rag_ablation_summary, indent=2), encoding="utf-8"
        )

    should_write_markdown = (
        args.write_markdown if args.write_markdown is not None else args.suite != "paired_eval"
    )
    if should_write_markdown:
        manibench_summary = manibench_summary or _load_cached_report("manibench_report.json")
        teb_summary = teb_summary or _load_cached_report("teb_report.json")
        rag_retrieval_summary = rag_retrieval_summary or _load_cached_report("rag_retrieval_report.json")
        rag_ablation_summary = rag_ablation_summary or _load_cached_report("rag_ablation_report.json")

        md_path = write_benchmark_markdown(
            manibench_summary,
            teb_summary,
            rag_retrieval_summary=rag_retrieval_summary,
            rag_ablation_summary=rag_ablation_summary,
        )
        print(f"Benchmark report written to {md_path.resolve()}")


if __name__ == "__main__":
    main()
