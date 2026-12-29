"""Standalone CLI for running the Kindus Autonomous AI Agent Lead Orchestrator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv

from agent import resolve_llm_config
from kindus_agent.llm_client import AgentLLMClient
from kindus_agent.memory.episodic import EpisodicMemory
from kindus_agent.orchestrator import LessonOrchestrator
from kindus_agent.runs_db import AgentRunsDB
from tts import is_tts_available


def _bounded_concurrency(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("max-concurrency must be an integer (1 or 2).") from exc
    if value < 1 or value > 2:
        raise argparse.ArgumentTypeError("max-concurrency must be between 1 and 2.")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Kindus Autonomous AI Agent Lead Orchestrator."
    )
    parser.add_argument("--topic", required=True, help="STEM topic to explain.")
    parser.add_argument("--subject", default="physics", help="Curriculum subject (default: physics).")
    parser.add_argument("--grade", default=None, help="Target grade level (optional).")
    parser.add_argument(
        "--provider",
        choices=["gemini", "groq"],
        default=None,
        help="LLM provider override (gemini or groq).",
    )
    parser.add_argument("--model", default=None, help="Primary LLM model override.")

    tts_group = parser.add_mutually_exclusive_group()
    tts_group.add_argument(
        "--enable-tts",
        dest="enable_tts",
        action="store_true",
        default=None,
        help="Enable Kokoro ONNX voiceover synthesis.",
    )
    tts_group.add_argument(
        "--no-tts",
        dest="enable_tts",
        action="store_false",
        help="Disable Kokoro ONNX voiceover synthesis.",
    )

    parser.add_argument("--voice", default=None, help="Optional Kokoro voice ID.")

    vqa_group = parser.add_mutually_exclusive_group()
    vqa_group.add_argument(
        "--enable-vqa",
        dest="enable_vqa",
        action="store_true",
        default=True,
        help="Enable multimodal Visual QA inside Scene Workers (default).",
    )
    vqa_group.add_argument(
        "--no-vqa",
        dest="enable_vqa",
        action="store_false",
        help="Disable multimodal Visual QA inside Scene Workers.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=_bounded_concurrency,
        default=2,
        help="Max concurrent Scene Workers (1..2, default: 2).",
    )
    parser.add_argument(
        "--runs-dir",
        default="output/agent_runs",
        help="Sandbox root directory for agent runs.",
    )
    parser.add_argument(
        "--videos-dir",
        default="output/agent_videos",
        help="Output directory for stitched final lesson MP4s.",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        default=False,
        help="Skip persisting the run to PostgreSQL agent_runs.",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="Print machine-readable JSON output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)

    config = resolve_llm_config(provider=args.provider, model=args.model)
    enable_tts = args.enable_tts if args.enable_tts is not None else is_tts_available()

    runs_db: AgentRunsDB | None = None
    episodic_memory: EpisodicMemory | None = None
    if not args.no_db:
        runs_db = AgentRunsDB()
        runs_db.init_schema()
        episodic_memory = EpisodicMemory()
        episodic_memory.init_schema()

    orchestrator = LessonOrchestrator(
        llm_client=AgentLLMClient(config),
        episodic_memory=episodic_memory,
        runs_base_dir=Path(args.runs_dir),
        videos_dir=Path(args.videos_dir),
        max_concurrency=args.max_concurrency,
        enable_tts=enable_tts,
        enable_vqa=args.enable_vqa,
        voice=args.voice,
    )
    result = orchestrator.run(
        args.topic,
        subject=args.subject,
        grade=args.grade,
    )

    if runs_db is not None:
        runs_db.save_run(
            result.response,
            video_path=result.video_path,
            trace=result.trace,
        )

    telemetry = result.response.telemetry
    if args.as_json:
        payload = {
            "run": result.response.model_dump(mode="json"),
            "video_path": result.video_path,
            "trace": result.trace,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    else:
        print(
            f"run_id={result.response.run_id} "
            f"status={result.response.status} "
            f"video_path={result.video_path or 'none'} "
            f"rag_queries_count={telemetry.get('rag_queries_count', 0)} "
            f"prism_total={telemetry.get('prism_total', 0)} "
            f"kv_cache_hit_ratio={telemetry.get('kv_cache_hit_ratio', 0.0)} "
            f"wall_seconds={telemetry.get('wall_seconds', 0.0)}"
        )
        if result.response.error:
            print(f"error={result.response.error}", file=sys.stderr)

    return 0 if result.response.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
