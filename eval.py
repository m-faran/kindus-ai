"""Phase 2: 5-prompt benchmark harness for comparing LLM providers and retry rates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

from agent import ManimAgent, resolve_llm_config
from renderer import probe_mp4, render_with_self_healing
from templates.layout_skeletons import format_skeleton_context

BENCHMARK_PROMPTS: list[tuple[str, str]] = [
    (
        "pythagorean_theorem",
        "Visualize the Pythagorean theorem a² + b² = c² with a right triangle labeled "
        "a, b, and c and colored squares attached to each side showing that the areas "
        "of the two smaller squares equal the largest square.",
    ),
    (
        "newtons_laws",
        "Visualize Newton's Second Law of Motion (F = ma) by comparing a light box and "
        "a heavy box pushed by equal horizontal force arrows, showing the light box "
        "accelerating faster across the screen while displaying F = ma and clear bottom "
        "captions.",
    ),
    (
        "special_relativity",
        "Visualize Einstein's Theory of Special Relativity (time dilation) using a "
        "stationary light clock with a photon bouncing vertically between two mirrors "
        "next to a moving light clock where the photon travels a longer diagonal path, "
        "explaining why moving clocks tick slower.",
    ),
    (
        "alternating_current",
        "Visualize what Alternating Current (AC) is by showing electrons oscillating "
        "back and forth inside a wire loop above a synchronized sinusoidal "
        "current-vs-time graph alternating between +I and −I, with clear bottom captions.",
    ),
    (
        "direct_current",
        "Visualize what Direct Current (DC) is by showing electrons flowing steadily in "
        "one direction around a simple battery-and-resistor circuit above a synchronized "
        "flat constant current-vs-time graph, with clear bottom captions.",
    ),
]


class PromptEvalRecord(BaseModel):
    slug: str
    success: bool
    attempts: int
    duration_seconds: float
    mp4_duration_seconds: float | None = None
    mp4_path: str | None = None
    error_summary: str | None = None


class ProviderEvalSummary(BaseModel):
    provider: str
    model: str
    total_prompts: int
    pass_at_1: float
    pass_at_max: float
    passed_count: int
    avg_attempts: float
    total_seconds: float
    avg_seconds: float
    records: list[PromptEvalRecord]


def run_provider_eval(
    provider: str,
    model: str | None,
    max_attempts: int,
    output_dir: Path,
    use_rag: bool = False,
) -> ProviderEvalSummary:
    """Run all benchmark prompts for a single provider and return aggregate metrics."""
    config = resolve_llm_config(provider=provider, model=model)
    agent = ManimAgent(config)
    provider_dir = output_dir / config.provider
    provider_dir.mkdir(parents=True, exist_ok=True)

    records: list[PromptEvalRecord] = []
    mode_label = "with layout skeleton" if use_rag else "no skeleton"
    print(f"\n=== Evaluating {config.provider} ({config.model}, {mode_label}) ===")

    slug_archetypes = {
        "pythagorean_theorem": "geometric_diagram",
        "newtons_laws": "two_panel_comparison",
        "special_relativity": "two_panel_comparison",
        "alternating_current": "axes_plot",
        "direct_current": "process_flow",
    }

    for slug, prompt in BENCHMARK_PROMPTS:
        print(f"  -> Running '{slug}'...", flush=True)
        extra_ctx: str | None = (
            format_skeleton_context(slug_archetypes.get(slug, "process_flow"))
            if use_rag
            else None
        )

        result = render_with_self_healing(
            topic=prompt,
            agent=agent,
            output_dir=provider_dir,
            output_name=slug,
            max_attempts=max_attempts,
            extra_context=extra_ctx,
        )

        mp4_dur: float | None = None
        success = result.success
        err_summary = result.errors[-1].splitlines()[0] if result.errors else None

        if success and result.mp4_path:
            try:
                info = probe_mp4(Path(result.mp4_path))
                mp4_dur = round(float(info["duration"]), 2)
            except Exception as exc:  # noqa: BLE001
                success = False
                err_summary = f"ffprobe error: {exc}"

        records.append(
            PromptEvalRecord(
                slug=slug,
                success=success,
                attempts=result.attempts,
                duration_seconds=result.duration_seconds,
                mp4_duration_seconds=mp4_dur,
                mp4_path=result.mp4_path if success else None,
                error_summary=None if success else err_summary,
            )
        )
        status = "PASS" if success else "FAIL"
        print(
            f"     [{status}] attempts={result.attempts} time={result.duration_seconds}s"
            + (f" clip={mp4_dur}s" if mp4_dur is not None else f" err={err_summary}")
        )

    total = len(records)
    passed = sum(1 for r in records if r.success)
    pass_1 = sum(1 for r in records if r.success and r.attempts == 1)
    total_secs = round(sum(r.duration_seconds for r in records), 2)
    avg_attempts = round(sum(r.attempts for r in records) / total, 2)

    summary = ProviderEvalSummary(
        provider=config.provider,
        model=config.model,
        total_prompts=total,
        pass_at_1=round(pass_1 / total, 2),
        pass_at_max=round(passed / total, 2),
        passed_count=passed,
        avg_attempts=avg_attempts,
        total_seconds=total_secs,
        avg_seconds=round(total_secs / total, 2),
        records=records,
    )

    out_json = output_dir / f"eval_{config.provider}.json"
    out_json.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return summary


def print_summary_table(summaries: list[ProviderEvalSummary]) -> None:
    print("\n=== Benchmark Summary ===")
    header = (
        f"{'Provider':<10} {'Model':<24} {'Pass@1':<8} "
        f"{'Pass@3':<8} {'AvgTries':<9} {'Total(s)':<9} {'Avg(s)':<8}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s.provider:<10} {s.model:<24} {s.pass_at_1*100:>5.0f}%   "
            f"{s.pass_at_max*100:>5.0f}%   {s.avg_attempts:<9.2f} "
            f"{s.total_seconds:<9.2f} {s.avg_seconds:<8.2f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the 5-prompt Manim render benchmark across Groq and/or Gemini."
    )
    parser.add_argument(
        "--provider",
        choices=["groq", "gemini", "both"],
        default="groq",
        help="Provider to benchmark ('groq', 'gemini', or 'both').",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model override (applies when benchmarking a single provider).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Max self-healing attempts per prompt (default: 3).",
    )
    parser.add_argument(
        "--output-dir",
        default="output/eval",
        help="Directory for rendered eval clips and JSON reports (default: output/eval).",
    )
    parser.add_argument(
        "--use-rag",
        action="store_true",
        help="Inject matching deterministic Python layout skeleton into each prompt.",
    )
    return parser


def main() -> None:
    load_dotenv()
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    providers = ["groq", "gemini"] if args.provider == "both" else [args.provider]

    summaries: list[ProviderEvalSummary] = []
    for prov in providers:
        model_override = args.model if len(providers) == 1 else None
        summaries.append(
            run_provider_eval(
                provider=prov,
                model=model_override,
                max_attempts=args.max_attempts,
                output_dir=output_dir,
                use_rag=args.use_rag,
            )
        )

    print_summary_table(summaries)
    if any(s.passed_count < s.total_prompts for s in summaries):
        sys.exit(1)


if __name__ == "__main__":
    main()
