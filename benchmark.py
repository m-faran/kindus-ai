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
    ManiBenchAlignmentScore,
    TEBScore,
    compute_manibench_coverage,
    detect_version_conflicts,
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


def _retrieve_curriculum_safe(query: str, subject: str, use_rag: bool) -> tuple[str | None, str | None]:
    if not use_rag:
        return None, None
    try:
        vec = embed_text(query)
        subj_key = subject.lower().strip()
        chunks = db.search_curriculum(query, vec, subject=subj_key, top_k=3)
        if not chunks:
            chunks = db.search_curriculum(query, vec, subject=None, top_k=3)
        templates = db.search_templates(query, vec, top_k=2)
        return (
            format_curriculum_context(chunks) or None,
            format_template_context(templates) or None,
        )
    except Exception:  # noqa: BLE001
        return None, None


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

        if render_res.success and render_res.mp4_path:
            try:
                alignment = evaluate_manibench_alignment(
                    Path(render_res.mp4_path),
                    title=title,
                    full_prompt=prompt,
                    required_events=required_events,
                )
            except Exception as exc:  # noqa: BLE001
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
                "alignment": alignment.model_dump(),
                "errors": render_res.errors[-2:],
            }
        )

    n = max(len(results), 1)
    summary = {
        "count": len(results),
        "provider": cfg.provider,
        "coder_model": cfg.model,
        "pass_at_1_rate": round(sum(1 for r in results if r["pass_at_1"]) / n, 3),
        "exec_success_rate": round(sum(1 for r in results if r["success"]) / n, 3),
        "version_conflict_rate": round(sum(1 for r in results if r["has_version_conflict"]) / n, 3),
        "avg_coverage_score": round(sum(r["coverage"]["coverage_score"] for r in results) / n, 3),
        "avg_alignment_score": round(sum(r["alignment"]["alignment_score"] for r in results) / n, 3),
        "prism_totals": {
            "overlap": sum(r["prism_counts"]["overlap"] for r in results),
            "out_of_bounds": sum(r["prism_counts"]["out_of_bounds"] for r in results),
            "leakage": sum(r["prism_counts"]["leakage"] for r in results),
        },
        "results": results,
    }
    return summary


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

        curriculum_ctx, template_ctx = _retrieve_curriculum_safe(
            f"{theorem} {description}", subject=subject, use_rag=use_rag
        )

        lesson_dir = out_dir / uid
        lesson_dir.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()

        try:
            plan = planner.plan_lesson(
                topic=f"{theorem}: {description}",
                subject=subject,
                grade="11",
                extra_context=curriculum_ctx,
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                {
                    "uid": uid,
                    "theorem": theorem,
                    "subject": subject,
                    "difficulty": difficulty,
                    "success": False,
                    "mp4_path": None,
                    "scenes_total": 0,
                    "scenes_passed": 0,
                    "duration_seconds": round(time.monotonic() - start, 2),
                    "prism_counts": {"overlap": 0, "out_of_bounds": 0, "leakage": 0},
                    "scores": TEBScore().model_dump(),
                    "error": f"Stage A planning failed: {exc}",
                }
            )
            continue

        scene_mp4s: list[Path] = []
        prism_totals = {"overlap": 0, "out_of_bounds": 0, "leakage": 0}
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
            try:
                scores = evaluate_teb_video(
                    final_mp4,
                    theorem=theorem,
                    subject=subject,
                    description=description,
                )
            except Exception as exc:  # noqa: BLE001
                scores = TEBScore(weaknesses=[f"Judge error: {exc}"])
            success = True
        else:
            final_mp4 = None
            scores = TEBScore(weaknesses=["All scenes failed to render."])
            success = False

        results.append(
            {
                "uid": uid,
                "theorem": theorem,
                "subject": subject,
                "difficulty": difficulty,
                "success": success,
                "mp4_path": str(final_mp4) if final_mp4 else None,
                "video_duration_seconds": video_duration,
                "scenes_total": len(plan.scenes),
                "scenes_passed": len(scene_mp4s),
                "duration_seconds": round(time.monotonic() - start, 2),
                "prism_counts": prism_totals,
                "scores": scores.model_dump(),
            }
        )

    passed_scores = [r["scores"] for r in results if r["success"]]
    sn = max(len(passed_scores), 1)
    summary = {
        "count": len(results),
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


def write_benchmark_markdown(
    manibench_summary: dict[str, Any] | None,
    teb_summary: dict[str, Any] | None,
    report_path: Path = REPORT_MD_PATH,
) -> Path:
    """Write a comprehensive human-readable BENCHMARK_REPORT.md summarizing all 4 benchmarks."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        "# Kindus STEM Video Agent — Benchmark Report",
        "",
        f"Generated: **{ts}**",
        "",
        "Benchmarks evaluated: **ManiBench**, **PRISM (Spatial-Temporal Layout)**, "
        "**TheoremExplainBench (TEB)**, and **EduVisBench**.",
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
            lines.append(
                f"| `{r['id']}` | {r['title']} | {r['difficulty']} | "
                f"{'Yes' if r['pass_at_1'] else 'No'} | "
                f"{'Yes' if r['success'] else 'No'} ({r['attempts']} att) | "
                f"{len(r['version_conflicts'])} | {r['coverage']['coverage_score']:.2f} | "
                f"{r['alignment']['alignment_score']:.2f} | "
                f"{pc['overlap']}/{pc['out_of_bounds']}/{pc['leakage']} | "
                f"{r['layout_issues_remaining']} |"
            )
        lines.append("")

    if teb_summary is not None:
        axes = teb_summary["avg_axes"]
        pt = teb_summary["prism_totals"]
        lines.extend(
            [
                "## 2. TheoremExplainBench (TEB) & EduVisBench End-to-End Evaluation",
                "",
                f"- **Theorems Evaluated:** {teb_summary['count']} | **Planner:** `{teb_summary['planner_model']}` | **Coder:** `{teb_summary['coder_model']}`",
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
                "| UID | Subject | Theorem | Scenes | Duration | TEB (/5) | EduVis (/5) | Acc / Depth / Flow / Vis / Layout | Video |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in teb_summary["results"]:
            s = r["scores"]
            vid_cell = f"`{r['mp4_path']}`" if r.get("mp4_path") else "FAILED"
            lines.append(
                f"| `{r['uid']}` | {r['subject']} | {r['theorem']} | "
                f"{r['scenes_passed']}/{r['scenes_total']} | {r.get('video_duration_seconds', 0)}s | "
                f"{s['teb_overall']:.2f} | {s['eduvis_overall']:.2f} | "
                f"{s['accuracy']:.1f}/{s['depth']:.1f}/{s['logical_flow']:.1f}/{s['visual_relevance']:.1f}/{s['element_layout']:.1f} | "
                f"{vid_cell} |"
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

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run Kindus STEM animation benchmarks.")
    parser.add_argument(
        "--suite",
        choices=("manibench", "teb", "all"),
        default="all",
        help="Which benchmark suite to execute.",
    )
    parser.add_argument("--provider", default="gemini", help="LLM provider ('gemini' or 'groq').")
    parser.add_argument("--planner-model", default=None, help="Override Stage A planner model.")
    parser.add_argument("--coder-model", default=None, help="Override Stage B coder model.")
    parser.add_argument("--manibench-limit", type=int, default=5, help="Max ManiBench problems.")
    parser.add_argument("--teb-limit", type=int, default=4, help="Max TEB theorems.")
    parser.add_argument("--use-rag", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tts", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manibench_summary: dict[str, Any] | None = None
    teb_summary: dict[str, Any] | None = None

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

    if manibench_summary is None and (OUTPUT_DIR / "manibench_report.json").exists():
        manibench_summary = json.loads(
            (OUTPUT_DIR / "manibench_report.json").read_text(encoding="utf-8")
        )
    if teb_summary is None and (OUTPUT_DIR / "teb_report.json").exists():
        teb_summary = json.loads(
            (OUTPUT_DIR / "teb_report.json").read_text(encoding="utf-8")
        )

    md_path = write_benchmark_markdown(manibench_summary, teb_summary)
    print(f"Benchmark report written to {md_path.resolve()}")


if __name__ == "__main__":
    main()
