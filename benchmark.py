"""Kindus STEM video agent benchmark suite: ManiBench, PRISM, TheoremExplainBench, and EduVisBench."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

import db
from agent import (
    ManimAgent,
    build_scene_prompt,
    format_curriculum_context,
    format_template_context,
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
)
from renderer import probe_mp4, render_with_self_healing
from video_stitcher import mux_scene_audio, stitch_videos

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

    target_subjects = ["math", "physics", "chemistry", "computer science"]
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


def _retrieve_templates_safe(query: str, use_rag: bool) -> str | None:
    if not use_rag:
        return None
    try:
        vec = embed_text(query)
        templates = db.search_templates(query, vec, top_k=2)
        return format_template_context(templates) or None
    except Exception:  # noqa: BLE001
        return None


def _retrieve_curriculum_safe(
    query: str,
    subject: str,
    grade: str | None = None,
    use_rag: bool = True,
) -> tuple[str | None, str | None, list[dict[str, Any]]]:
    if not use_rag:
        return None, None, []
    try:
        vec = embed_text(query)
        chunks = db.search_curriculum(query, vec, subject=subject, grade=grade, top_k=3)
        templates = db.search_templates(query, vec, top_k=2)
        chunks_meta = [
            {
                "id": c.id,
                "source_title": c.source_title,
                "section_heading": c.section_heading,
                "subject": c.subject,
                "grade": c.grade,
                "score": round(c.score, 4),
            }
            for c in chunks
        ]
        return (
            format_curriculum_context(chunks) or None,
            format_template_context(templates) or None,
            chunks_meta,
        )
    except Exception:  # noqa: BLE001
        return None, None, []


CURRICULUM_RETRIEVAL_QUERIES: list[dict[str, str]] = [
    # Grade 9 Algebra & Geometry
    {
        "query": "How do you find the vertex and axis of symmetry of a parabola y = ax^2 + bx + c?",
        "subject": "algebra",
        "grade": "9",
        "expected_section": "Parabola Vertex and Axis of Symmetry",
    },
    {
        "query": "How does the discriminant b^2 - 4ac determine how many real roots a quadratic equation has?",
        "subject": "math",
        "grade": "9",
        "expected_section": "Discriminant and Roots of a Quadratic",
    },
    {
        "query": "How do sine, cosine, and tangent ratios work in a right triangle (SOH-CAH-TOA)?",
        "subject": "geometry",
        "grade": "9",
        "expected_section": "Right Triangle Trigonometry (SOH-CAH-TOA)",
    },
    {
        "query": "How does an inscribed angle compare to a central angle subtending the same arc of a circle?",
        "subject": "geometry",
        "grade": "9",
        "expected_section": "Inscribed Angles and Central Angles",
    },
    # Grade 10 Algebra 2, Biology, Chemistry, Physics
    {
        "query": "Why is a logarithm the inverse function of an exponential equation?",
        "subject": "algebra2",
        "grade": "10",
        "expected_section": "Logarithms as Inverse Exponentials",
    },
    {
        "query": "How do exponential growth and compound decay curves change over time?",
        "subject": "math",
        "grade": "10",
        "expected_section": "Exponential Growth and Decay",
    },
    {
        "query": "How does cellular respiration convert glucose and oxygen into ATP inside mitochondria?",
        "subject": "biology",
        "grade": "10",
        "expected_section": "Cellular Respiration and ATP Energy",
    },
    {
        "query": "How do adenine, thymine, cytosine, and guanine pair in DNA and transcribe into RNA?",
        "subject": "biology",
        "grade": "10",
        "expected_section": "DNA Base Pairing and Transcription",
    },
    {
        "query": "What is the difference between electron transfer in ionic bonds and electron sharing in covalent bonds?",
        "subject": "chemistry",
        "grade": "10",
        "expected_section": "Ionic vs. Covalent Bonding",
    },
    {
        "query": "How does hydrogen ion concentration relate to acids, bases, and the pH scale?",
        "subject": "chemistry",
        "grade": "10",
        "expected_section": "Acids, Bases, and the pH Scale",
    },
    {
        "query": "How are voltage, current, and resistance related in Ohm's law V = IR?",
        "subject": "electricity",
        "grade": "10",
        "expected_section": "Ohm's Law and Simple Circuits",
    },
    {
        "query": "What is the visual difference between a steady DC voltage and an oscillating AC sine wave?",
        "subject": "physics",
        "grade": "10",
        "expected_section": "Comparing AC and DC Waveforms",
    },
    {
        "query": "How does acceleration depend on net force and mass in Newton's Second Law F = ma?",
        "subject": "mechanics",
        "grade": "10",
        "expected_section": "Newton's Second Law of Motion (F = ma)",
    },
    {
        "query": "Why does a launched projectile follow a parabolic path under constant downward gravity?",
        "subject": "physics",
        "grade": "10",
        "expected_section": "Projectile Motion Trajectory",
    },
    # Grade 11 Physics (Energy, Waves, Relativity) & Precalculus (Trig, Vectors)
    {
        "query": "How do kinetic energy and gravitational potential energy trade off when mechanical energy is conserved?",
        "subject": "physics",
        "grade": "11",
        "expected_section": "Conservation of Mechanical Energy",
    },
    {
        "query": "How do entropy, heat engines, and the laws of thermodynamics govern energy transfer?",
        "subject": "thermodynamics",
        "grade": "11",
        "expected_section": "Laws of Thermodynamics and Heat Engines",
    },
    {
        "query": "How does a moving light clock demonstrate time dilation in special relativity?",
        "subject": "relativity",
        "grade": "11",
        "expected_section": "The Light Clock and Time Dilation",
    },
    {
        "query": "How do amplitude and frequency change the height and spacing of a sine wave?",
        "subject": "waves",
        "grade": "11",
        "expected_section": "Sine Wave Amplitude and Frequency",
    },
    {
        "query": "What are the double-angle trigonometric identities for sin(2theta) and cos(2theta)?",
        "subject": "trigonometry",
        "grade": "11",
        "expected_section": "Double-Angle Trigonometric Identities",
    },
    {
        "query": "What does the vector dot product measure geometrically as a projection?",
        "subject": "precalculus",
        "grade": "11",
        "expected_section": "Dot Product and Geometric Projection",
    },
    # Grade 12 Calculus & Physics (Electromagnetism, Quantum)
    {
        "query": "How do Riemann sum rectangles approximate the definite integral area under a curve?",
        "subject": "calculus",
        "grade": "12",
        "expected_section": "Riemann Sums and Definite Integrals",
    },
    {
        "query": "How does the Fundamental Theorem of Calculus connect derivatives and definite integrals?",
        "subject": "math",
        "grade": "12",
        "expected_section": "The Fundamental Theorem of Calculus",
    },
    {
        "query": "How does changing magnetic flux induce voltage in Faraday's law of electromagnetic induction?",
        "subject": "electromagnetism",
        "grade": "12",
        "expected_section": "Electromagnetic Induction (Faraday's Law)",
    },
    {
        "query": "How does the photoelectric effect prove light carries quantized photon energy E = hf?",
        "subject": "quantum",
        "grade": "12",
        "expected_section": "Wave-Particle Duality and the Photoelectric Effect",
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
        template_ctx = _retrieve_templates_safe(f"{title}: {prompt[:300]}", use_rag=use_rag)

        render_res = render_with_self_healing(
            topic=f"{title}\n\n{prompt}",
            agent=agent,
            output_dir=out_dir,
            output_name=_safe_slug(pid),
            max_attempts=max_attempts,
            timeout_seconds=120,
            extra_context=template_ctx,
            enable_layout_guard=True,
            enable_visual_qa=True,
        )

        conflicts = detect_version_conflicts(render_res.final_code)
        coverage = compute_manibench_coverage(render_res.final_code)
        prism = {
            "overlap": int(render_res.prism_counts.get("overlap", 0)),
            "out_of_bounds": int(render_res.prism_counts.get("out_of_bounds", 0)),
            "leakage": int(render_res.prism_counts.get("leakage", 0)),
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

    n = max(len(results), 1)
    align_rows = [r for r in results if not r.get("judge_failed")]
    an = max(len(align_rows), 1)
    summary = {
        "count": len(results),
        "judged_count": sum(1 for r in results if r["success"] and not r.get("judge_failed")),
        "provider": cfg.provider,
        "coder_model": cfg.model,
        "pass_at_1_rate": round(sum(1 for r in results if r["pass_at_1"]) / n, 3),
        "exec_success_rate": round(sum(1 for r in results if r["success"]) / n, 3),
        "version_conflict_rate": round(sum(1 for r in results if r["has_version_conflict"]) / n, 3),
        "avg_coverage_score": round(sum(r["coverage"]["coverage_score"] for r in results) / n, 3),
        "avg_alignment_score": round(sum(r["alignment"]["alignment_score"] for r in align_rows) / an, 3),
        "prism_totals": {
            "overlap": sum(r["prism_counts"]["overlap"] for r in results),
            "out_of_bounds": sum(r["prism_counts"]["out_of_bounds"] for r in results),
            "leakage": sum(r["prism_counts"]["leakage"] for r in results),
        },
        "results": results,
    }
    return summary


def _render_lesson_video(
    *,
    uid: str,
    topic_prompt: str,
    subject: str,
    grade: str,
    planner: ManimAgent,
    coder: ManimAgent,
    out_dir: Path,
    curriculum_ctx: str | None,
    template_ctx: str | None,
    max_attempts: int = 3,
    enable_tts: bool = False,
) -> dict[str, Any]:
    """Run Stage A + Stage B + PRISM/Visual QA + FFmpeg stitch for one multi-scene lesson."""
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
            "mp4_path": None,
            "video_duration_seconds": 0.0,
            "scenes_total": 0,
            "scenes_passed": 0,
            "used_fallback_scenes": 0,
            "duration_seconds": round(time.monotonic() - start, 2),
            "prism_counts": {"overlap": 0, "out_of_bounds": 0, "leakage": 0},
            "error": f"Stage A planning failed: {exc}",
        }

    scene_mp4s: list[Path] = []
    prism_totals = {"overlap": 0, "out_of_bounds": 0, "leakage": 0}
    used_fallback_scenes = 0
    previous_summary: str | None = None
    has_audio = False

    for idx, scene in enumerate(plan.scenes, start=1):
        scene_audio_duration: float | None = None
        audio_wav: Path | None = None
        if enable_tts and scene.narration_script.strip():
            try:
                from tts import synthesize_narration

                audio_wav = lesson_dir / f"scene_{idx:02d}.wav"
                scene_audio_duration = synthesize_narration(scene.narration_script, audio_wav)
            except Exception:  # noqa: BLE001
                audio_wav = None
                scene_audio_duration = None

        scene_prompt = build_scene_prompt(
            lesson_topic=plan.topic,
            scene=scene,
            total_scenes=len(plan.scenes),
            previous_summary=previous_summary,
            style_guide=plan.style_guide,
            target_duration_seconds=scene_audio_duration,
        )
        render_res = render_with_self_healing(
            topic=scene_prompt,
            agent=coder,
            output_dir=lesson_dir,
            output_name=f"scene_{idx:02d}",
            max_attempts=max_attempts,
            timeout_seconds=120,
            extra_context=template_ctx,
            enable_layout_guard=True,
            enable_visual_qa=True,
            style_guide=plan.style_guide,
            scene_badge=f"Scene {idx}/{len(plan.scenes)}",
        )
        for key in ("overlap", "out_of_bounds", "leakage"):
            prism_totals[key] += int(render_res.prism_counts.get(key, 0))
        if render_res.used_fallback:
            used_fallback_scenes += 1

        if render_res.success and render_res.mp4_path:
            scene_mp4 = Path(render_res.mp4_path)
            if audio_wav is not None and audio_wav.exists():
                muxed_mp4 = lesson_dir / f"scene_{idx:02d}_muxed.mp4"
                mux_scene_audio(scene_mp4, audio_wav, muxed_mp4)
                scene_mp4s.append(muxed_mp4)
                has_audio = True
            else:
                scene_mp4s.append(scene_mp4)
        previous_summary = f"Scene {idx} ({scene.scene_title}) visually covered: {scene.caption_summary}"

    final_mp4 = out_dir / f"{uid}_final.mp4"
    video_duration = 0.0
    if scene_mp4s:
        stitch_videos(scene_mp4s, final_mp4, has_audio=has_audio)
        meta = probe_mp4(final_mp4)
        video_duration = round(float(meta.get("duration", "0")), 2)
        success = True
    else:
        final_mp4 = None
        success = False

    return {
        "success": success,
        "mp4_path": str(final_mp4) if final_mp4 else None,
        "video_duration_seconds": video_duration,
        "scenes_total": len(plan.scenes),
        "scenes_passed": len(scene_mp4s),
        "used_fallback_scenes": used_fallback_scenes,
        "duration_seconds": round(time.monotonic() - start, 2),
        "prism_counts": prism_totals,
    }


def run_teb(
    theorems: list[dict[str, Any]],
    provider: str = "gemini",
    planner_model: str | None = None,
    coder_model: str | None = None,
    use_rag: bool = True,
    max_attempts: int = 3,
    enable_tts: bool = False,
) -> dict[str, Any]:
    """Run full Stage A + Stage B + FFmpeg stitch TEB & EduVisBench pipeline."""
    planner_cfg = resolve_llm_config(
        provider=provider,
        model=planner_model or os.getenv("PLANNER_MODEL") or None,
    )
    coder_cfg = resolve_llm_config(
        provider=provider,
        model=coder_model or os.getenv("CODER_MODEL") or None,
    )
    planner = ManimAgent(planner_cfg)
    coder = ManimAgent(coder_cfg)

    out_dir = OUTPUT_DIR / "teb"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for item in theorems:
        uid = _safe_slug(str(item.get("uid", item.get("theorem", "theorem"))))
        subject = str(item.get("subject", "science"))
        theorem = str(item.get("theorem", uid))
        description = str(item.get("description", ""))
        difficulty = str(item.get("difficulty", "unknown"))

        curriculum_ctx, template_ctx, retrieved_chunks = _retrieve_curriculum_safe(
            f"{theorem} {description}", subject=subject, use_rag=use_rag
        )

        render_info = _render_lesson_video(
            uid=uid,
            topic_prompt=f"{theorem}: {description}",
            subject=subject,
            grade="11",
            planner=planner,
            coder=coder,
            out_dir=out_dir,
            curriculum_ctx=curriculum_ctx,
            template_ctx=template_ctx,
            max_attempts=max_attempts,
            enable_tts=enable_tts,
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
            scores = TEBScore(weaknesses=[render_info.get("error", "All scenes failed to render.")])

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
    summary = {
        "count": len(results),
        "judged_count": len(passed_scores),
        "provider": planner_cfg.provider,
        "planner_model": planner_cfg.model,
        "coder_model": coder_cfg.model,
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
            "overlap": sum(r["prism_counts"]["overlap"] for r in results),
            "out_of_bounds": sum(r["prism_counts"]["out_of_bounds"] for r in results),
            "leakage": sum(r["prism_counts"]["leakage"] for r in results),
        },
        "results": results,
    }
    return summary


def run_rag_retrieval_benchmark(
    queries: list[dict[str, str]] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Evaluate Grade 9-12 hybrid RAG retrieval (Hit@1, Recall@k, MRR) without rendering."""
    eval_queries = queries or CURRICULUM_RETRIEVAL_QUERIES
    results: list[dict[str, Any]] = []
    by_grade: dict[str, list[dict[str, Any]]] = {}
    by_subject: dict[str, list[dict[str, Any]]] = {}

    for item in eval_queries:
        query = item["query"]
        subject = item["subject"]
        grade = item["grade"]
        expected = item["expected_section"]

        vec = embed_text(query)
        chunks = db.search_curriculum(query, vec, subject=subject, grade=grade, top_k=top_k)

        headings = [c.section_heading for c in chunks]
        rank: int | None = None
        for idx, heading in enumerate(headings, start=1):
            if heading.strip().lower() == expected.strip().lower():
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
            "rank": rank,
            "hit_at_1": hit_at_1,
            "recall_at_k": recall_at_k,
            "reciprocal_rank": rr,
            "retrieved_chunks": [
                {
                    "id": c.id,
                    "source_title": c.source_title,
                    "section_heading": c.section_heading,
                    "subject": c.subject,
                    "grade": c.grade,
                    "score": round(c.score, 4),
                }
                for c in chunks
            ],
        }
        results.append(row)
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

    overall = _agg(results)
    return {
        "top_k": top_k,
        **overall,
        "by_grade": {g: _agg(by_grade[g]) for g in sorted(by_grade)},
        "by_subject": {s: _agg(by_subject[s]) for s in sorted(by_subject)},
        "results": results,
    }


def _evaluate_ablation_arm(
    *,
    uid: str,
    topic_cfg: dict[str, Any],
    use_rag: bool,
    reference_excerpt: str,
    planner: ManimAgent,
    coder: ManimAgent,
    out_dir: Path,
    max_attempts: int,
    enable_tts: bool,
) -> dict[str, Any]:
    topic = str(topic_cfg["topic"])
    subject = str(topic_cfg["subject"])
    grade = str(topic_cfg["grade"])
    description = str(topic_cfg["description"])
    expected_concepts = [str(x) for x in topic_cfg["expected_concepts"]]

    curriculum_ctx, template_ctx, retrieved_chunks = _retrieve_curriculum_safe(
        f"{topic} {description}",
        subject=subject,
        grade=grade,
        use_rag=use_rag,
    )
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
        template_ctx=template_ctx,
        max_attempts=max_attempts,
        enable_tts=enable_tts,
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


def run_rag_ablation(
    topics: list[dict[str, Any]] | None = None,
    provider: str = "gemini",
    planner_model: str | None = None,
    coder_model: str | None = None,
    limit: int = 3,
    max_attempts: int = 3,
    enable_tts: bool = False,
) -> dict[str, Any]:
    """Compare Grade 9-12 curriculum lessons rendered with RAG-ON vs RAG-OFF."""
    selected = (topics or RAG_ABLATION_TOPICS)[:limit]
    planner_cfg = resolve_llm_config(
        provider=provider,
        model=planner_model or os.getenv("PLANNER_MODEL") or None,
    )
    coder_cfg = resolve_llm_config(
        provider=provider,
        model=coder_model or os.getenv("CODER_MODEL") or None,
    )
    planner = ManimAgent(planner_cfg)
    coder = ManimAgent(coder_cfg)

    out_dir = OUTPUT_DIR / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs: list[dict[str, Any]] = []
    for item in selected:
        uid = _safe_slug(str(item["uid"]))
        topic = str(item["topic"])
        subject = str(item["subject"])
        grade = str(item["grade"])
        description = str(item["description"])

        # Ground-truth excerpt for the Vision judge rubric only (never leaked to RAG-OFF).
        ref_excerpt = description
        try:
            vec = embed_text(f"{topic} {description}")
            ref_chunks = db.search_curriculum(topic, vec, subject=subject, grade=grade, top_k=1)
            if ref_chunks:
                ref_excerpt = f"{ref_chunks[0].section_heading}: {ref_chunks[0].content}"
        except Exception:  # noqa: BLE001
            pass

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
        )

        pairs.append(
            {
                "uid": uid,
                "topic": topic,
                "subject": subject,
                "grade": grade,
                "rag_on": rag_on,
                "rag_off": rag_off,
                "delta": {
                    "curriculum_overall": round(
                        rag_on["curriculum_scores"]["overall"]
                        - rag_off["curriculum_scores"]["overall"],
                        2,
                    ),
                    "curriculum_alignment": round(
                        rag_on["curriculum_scores"]["curriculum_alignment"]
                        - rag_off["curriculum_scores"]["curriculum_alignment"],
                        2,
                    ),
                    "grade_appropriateness": round(
                        rag_on["curriculum_scores"]["grade_appropriateness"]
                        - rag_off["curriculum_scores"]["grade_appropriateness"],
                        2,
                    ),
                    "visual_pedagogy": round(
                        rag_on["curriculum_scores"]["visual_pedagogy"]
                        - rag_off["curriculum_scores"]["visual_pedagogy"],
                        2,
                    ),
                    "teb_overall": round(
                        rag_on["teb_scores"]["teb_overall"]
                        - rag_off["teb_scores"]["teb_overall"],
                        2,
                    ),
                },
            }
        )

    def _avg_arm(key: str) -> dict[str, float]:
        curr_rows = [p[key] for p in pairs if not p[key].get("curr_judge_failed")]
        teb_rows = [p[key] for p in pairs if not p[key].get("teb_judge_failed")]
        cn = max(len(curr_rows), 1)
        tn = max(len(teb_rows), 1)
        return {
            "curriculum_overall": round(
                sum(arm["curriculum_scores"]["overall"] for arm in curr_rows) / cn, 2
            ),
            "curriculum_alignment": round(
                sum(arm["curriculum_scores"]["curriculum_alignment"] for arm in curr_rows) / cn, 2
            ),
            "grade_appropriateness": round(
                sum(arm["curriculum_scores"]["grade_appropriateness"] for arm in curr_rows) / cn, 2
            ),
            "visual_pedagogy": round(
                sum(arm["curriculum_scores"]["visual_pedagogy"] for arm in curr_rows) / cn, 2
            ),
            "teb_overall": round(
                sum(arm["teb_scores"]["teb_overall"] for arm in teb_rows) / tn, 2
            ),
        }

    on_avg = _avg_arm("rag_on")
    off_avg = _avg_arm("rag_off")
    return {
        "count": len(pairs),
        "provider": planner_cfg.provider,
        "planner_model": planner_cfg.model,
        "coder_model": coder_cfg.model,
        "rag_on_avg": on_avg,
        "rag_off_avg": off_avg,
        "avg_delta": {k: round(on_avg[k] - off_avg[k], 2) for k in on_avg},
        "results": pairs,
    }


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
        pt = manibench_summary["prism_totals"]
        lines.extend(
            [
                "## 1. ManiBench & PRISM Code/Layout Evaluation",
                "",
                f"- **Samples:** {manibench_summary['count']} | **Provider/Model:** "
                f"`{manibench_summary['provider']}/{manibench_summary['coder_model']}`",
                f"- **Pass@1 Executability:** {manibench_summary['pass_at_1_rate'] * 100:.1f}%",
                f"- **Self-Healed Exec Success Rate:** {manibench_summary['exec_success_rate'] * 100:.1f}%",
                f"- **Version-Conflict Error Rate (ManimGL hallucinations):** "
                f"{manibench_summary['version_conflict_rate'] * 100:.1f}%",
                f"- **Average Coverage Score (0-1):** {manibench_summary['avg_coverage_score']:.2f}",
                f"- **Average Visual Alignment Score (0-5):** {manibench_summary['avg_alignment_score']:.2f}",
                f"- **PRISM Violations Triggered During Render:** Overlap=`{pt['overlap']}`, "
                f"Out-of-Bounds=`{pt['out_of_bounds']}`, Layout Leakage=`{pt['leakage']}`",
                "",
                "| ID | Title | Difficulty | Pass@1 | Final Pass | Version Conflicts | Coverage | Alignment (/5) | PRISM (O/B/L) | Remaining Layout Issues |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in manibench_summary["results"]:
            pc = r["prism_counts"]
            fb = " [fallback]" if r.get("used_fallback") else ""
            lines.append(
                f"| `{r['id']}` | {r['title']} | {r['difficulty']} | "
                f"{'Yes' if r['pass_at_1'] else 'No'} | "
                f"{'Yes' if r['success'] else 'No'} ({r['attempts']} att){fb} | "
                f"{len(r['version_conflicts'])} | {r['coverage']['coverage_score']:.2f} | "
                f"{r['alignment']['alignment_score']:.2f} | "
                f"{pc['overlap']}/{pc['out_of_bounds']}/{pc['leakage']} | "
                f"{r['layout_issues_remaining']} |"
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
                f"- **Theorems Evaluated:** {teb_summary['count']} (Judged: {judged}/{teb_summary['count']}) | "
                f"**Planner:** `{teb_summary['planner_model']}` | **Coder:** `{teb_summary['coder_model']}`",
                f"- **End-to-End Lesson Success Rate:** {teb_summary['lesson_success_rate'] * 100:.1f}%",
                f"- **TEB Overall Score (1-5):** **{teb_summary['avg_teb_overall']:.2f} / 5.00**",
                f"- **EduVisBench Overall Score (1-5):** **{teb_summary['avg_eduvis_overall']:.2f} / 5.00**",
                f"- **TEB Dimension Averages:** Accuracy={axes['accuracy']:.2f}, Depth={axes['depth']:.2f}, "
                f"Logical Flow={axes['logical_flow']:.2f}, Visual Relevance={axes['visual_relevance']:.2f}, "
                f"Element Layout={axes['element_layout']:.2f}",
                f"- **EduVisBench Averages:** Clarity={axes['eduvis_clarity']:.2f}, "
                f"Scaffolding={axes['eduvis_scaffolding']:.2f}",
                f"- **PRISM Pre-Heal Detections Across Scenes:** Overlap=`{pt['overlap']}`, "
                f"Out-of-Bounds=`{pt['out_of_bounds']}`, Layout Leakage=`{pt['leakage']}`",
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
                f"- **Queries Evaluated:** {rag_retrieval_summary['count']} (across all 12 OpenStax Grade 9–12 chapters)",
                f"- **Hit@1:** **{rag_retrieval_summary['hit_at_1'] * 100:.1f}%**",
                f"- **Recall@{top_k}:** **{rag_retrieval_summary[recall_key] * 100:.1f}%**",
                f"- **MRR:** **{rag_retrieval_summary['mrr']:.3f}**",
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
                "",
                "| Topic | Grade | Subject | RAG-ON Curr (/5) | RAG-OFF Curr (/5) | Δ Curr | RAG-ON TEB | RAG-OFF TEB | Chunk IDs Used |",
                "|---|---|---|---|---|---|---|---|---|",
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


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run Kindus STEM animation benchmarks.")
    parser.add_argument(
        "--suite",
        choices=("manibench", "teb", "rag_retrieval", "rag_ablation", "all"),
        default="all",
        help="Which benchmark suite to execute.",
    )
    parser.add_argument("--provider", default="gemini", help="LLM provider ('gemini' or 'groq').")
    parser.add_argument("--planner-model", default=None, help="Override Stage A planner model.")
    parser.add_argument("--coder-model", default=None, help="Override Stage B coder model.")
    parser.add_argument("--manibench-limit", type=int, default=5, help="Max ManiBench problems.")
    parser.add_argument("--teb-limit", type=int, default=4, help="Max TEB theorems.")
    parser.add_argument("--ablation-limit", type=int, default=3, help="Max RAG ablation topics.")
    parser.add_argument("--use-rag", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tts", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manibench_summary: dict[str, Any] | None = None
    teb_summary: dict[str, Any] | None = None
    rag_retrieval_summary: dict[str, Any] | None = None
    rag_ablation_summary: dict[str, Any] | None = None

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
        )
        (OUTPUT_DIR / "teb_report.json").write_text(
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
        )
        (OUTPUT_DIR / "rag_ablation_report.json").write_text(
            json.dumps(rag_ablation_summary, indent=2), encoding="utf-8"
        )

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
