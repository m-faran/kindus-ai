"""Offline unit tests for renderer self-healing, stderr extraction, and candidate ranking."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import LLMConfig
from renderer import extract_stderr_tail, render_with_self_healing
from visual_qa import (
    VisualQAResult,
    _build_time_windows,
    _sample_hold_timestamps,
    inspect_video_keyframes,
)

pytestmark = pytest.mark.unit

VALID_SCENE_A = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        self.add(Text("Attempt A"))
        self.wait(1)
"""

VALID_SCENE_B = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        self.add(Text("Attempt B"))
        self.wait(1)
"""


def _write_fake_mp4_in_media(cmd: list[str], report_payload: dict | None = None) -> subprocess.CompletedProcess[str]:
    media_dir = Path(cmd[cmd.index("--media_dir") + 1])
    target_script = Path(cmd[-2])
    target_scene = cmd[-1]
    out_mp4 = media_dir / "videos" / target_script.stem / "480p15" / f"{target_scene}.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_mp4.write_bytes(f"mp4:{target_scene}".encode("utf-8"))
    if report_payload is not None and (target_script.parent / "layout_report.json") is not None:
        (target_script.parent / "layout_report.json").write_text(json.dumps(report_payload), encoding="utf-8")
    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


class _StubAgent:
    def __init__(self, initial: str, repairs: list[str]) -> None:
        self.config = LLMConfig(provider="gemini", base_url="https://example.invalid", api_key="k", model="coder-m")
        self.initial = initial
        self.repairs = list(repairs)
        self.repair_errors: list[str] = []

    def generate_scene_code(self, topic: str, extra_context: str | None = None) -> str:
        return self.initial

    def repair_scene_code(self, topic: str, broken_code: str, error_feedback: str) -> str:
        self.repair_errors.append(error_feedback)
        return self.repairs.pop(0) if self.repairs else VALID_SCENE_B


def test_extract_stderr_tail_caps_to_last_25_lines() -> None:
    lines = [f"line-{i}" for i in range(40)]
    tail = extract_stderr_tail("\n".join(lines), max_lines=25).splitlines()
    assert len(tail) == 25
    assert tail[0] == "line-15"
    assert tail[-1] == "line-39"


def test_ast_rejection_skips_manim_then_succeeds_on_repair(tmp_path: Path) -> None:
    bad_ast = "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self): MathTex('x')\n"
    agent = _StubAgent(bad_ast, [VALID_SCENE_A])

    def _fake_run(cmd, **kwargs):
        return _write_fake_mp4_in_media(cmd, {"checkpoints": 1, "violations": [], "prism_counts": {}})

    with patch("renderer.subprocess.run", side_effect=_fake_run) as mock_run:
        res = render_with_self_healing(
            topic="AST test",
            agent=agent,
            output_dir=tmp_path,
            enable_layout_guard=True,
            enable_visual_qa=False,
        )

    assert res.success is True
    assert res.attempts == 2
    assert mock_run.call_count == 1
    assert "AST validation failed" in agent.repair_errors[0]


def test_runtime_failure_passes_stderr_tail_to_repair(tmp_path: Path) -> None:
    agent = _StubAgent(VALID_SCENE_A, [VALID_SCENE_B])
    calls = 0

    def _fake_run(cmd, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            stderr = "\n".join(f"err-{i}" for i in range(40))
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=stderr)
        return _write_fake_mp4_in_media(cmd, {"checkpoints": 1, "violations": [], "prism_counts": {}})

    with patch("renderer.subprocess.run", side_effect=_fake_run):
        res = render_with_self_healing(
            topic="Runtime fail test",
            agent=agent,
            output_dir=tmp_path,
            enable_layout_guard=True,
            enable_visual_qa=False,
        )

    assert res.success is True
    assert res.attempts == 2
    assert "err-39" in agent.repair_errors[0]
    assert "err-0\n" not in agent.repair_errors[0]


def test_candidate_ranking_keeps_cleaner_earlier_attempt_when_final_has_layout_error(tmp_path: Path) -> None:
    agent = _StubAgent(VALID_SCENE_A, [VALID_SCENE_B])
    reports = [
        {
            "checkpoints": 1,
            "violations": [],
            "prism_counts": {"overlap": 0, "out_of_bounds": 0, "leakage": 0, "occlusion": 0, "shape_overlap": 0},
        },
        {
            "checkpoints": 1,
            "violations": ["Overlapping Text 'X'"],
            "prism_counts": {"overlap": 1, "out_of_bounds": 0, "leakage": 0, "occlusion": 0, "shape_overlap": 0},
        },
    ]
    vqa_results = [
        VisualQAResult(passed=False, issues=["Minor contrast issue"], suggested_fix="Brighten"),
        VisualQAResult(passed=True, issues=[], suggested_fix=""),
    ]

    def _fake_run(cmd, **kwargs):
        return _write_fake_mp4_in_media(cmd, reports.pop(0))

    with (
        patch("renderer.subprocess.run", side_effect=_fake_run),
        patch("renderer.inspect_video_keyframes", side_effect=vqa_results),
    ):
        res = render_with_self_healing(
            topic="Rank inversion check",
            agent=agent,
            output_dir=tmp_path,
            max_attempts=2,
            enable_layout_guard=True,
            enable_visual_qa=True,
        )

    assert res.success is True
    assert res.used_fallback is True
    assert res.layout_issues == []
    assert "Attempt A" in res.final_code


def test_used_fallback_true_when_final_attempt_keeps_vqa_failure(tmp_path: Path) -> None:
    agent = _StubAgent(VALID_SCENE_A, ["def broken(:"])

    def _fake_run(cmd, **kwargs):
        return _write_fake_mp4_in_media(cmd, {"checkpoints": 1, "violations": [], "prism_counts": {}})

    with (
        patch("renderer.subprocess.run", side_effect=_fake_run),
        patch(
            "renderer.inspect_video_keyframes",
            return_value=VisualQAResult(passed=False, issues=["Minor margin note"], suggested_fix="Shift"),
        ),
    ):
        res = render_with_self_healing(
            topic="VQA fallback",
            agent=agent,
            output_dir=tmp_path,
            max_attempts=2,
            enable_layout_guard=True,
            enable_visual_qa=True,
        )

    assert res.success is True
    assert res.used_fallback is True
    assert res.visual_qa_passed is False


def test_initial_code_bypasses_llm_generation_on_first_attempt(tmp_path: Path) -> None:
    class _ForbiddenAgent:
        config = LLMConfig(provider="gemini", base_url="https://example.invalid", api_key="k", model="coder-m")

        def generate_scene_code(self, topic: str, extra_context: str | None = None) -> str:
            raise AssertionError("generate_scene_code should not be called when initial_code is supplied")

        def repair_scene_code(self, topic: str, broken_code: str, error_feedback: str) -> str:
            raise AssertionError("repair_scene_code should not be called when compiled code passes")

    def _fake_run(cmd, **kwargs):
        return _write_fake_mp4_in_media(cmd, {"checkpoints": 1, "violations": [], "prism_counts": {}})

    with patch("renderer.subprocess.run", side_effect=_fake_run):
        res = render_with_self_healing(
            topic="Compiled axes scene",
            agent=_ForbiddenAgent(),
            output_dir=tmp_path,
            enable_layout_guard=True,
            enable_visual_qa=False,
            initial_code=VALID_SCENE_A,
        )

    assert res.success is True
    assert res.attempts == 1
    assert "Attempt A" in res.final_code


def test_compute_rank_evaluated_attempt3_beats_skipped_earlier_attempt(tmp_path: Path) -> None:
    scene_c = VALID_SCENE_B.replace("Attempt B", "Attempt C")
    agent = _StubAgent(VALID_SCENE_A, [VALID_SCENE_B, scene_c])
    reports = [
        {
            "checkpoints": 1,
            "violations": ["v1", "v2", "v3", "v4", "v5"],
            "prism_counts": {"overlap": 5, "out_of_bounds": 0, "leakage": 0, "occlusion": 0, "shape_overlap": 0},
        },
        {
            "checkpoints": 1,
            "violations": ["v1", "v2", "v3"],
            "prism_counts": {"overlap": 3, "out_of_bounds": 0, "leakage": 0, "occlusion": 0, "shape_overlap": 0},
        },
        {
            "checkpoints": 1,
            "violations": ["v1"],
            "prism_counts": {"overlap": 1, "out_of_bounds": 0, "leakage": 0, "occlusion": 0, "shape_overlap": 0},
        },
    ]

    def _fake_run(cmd, **kwargs):
        return _write_fake_mp4_in_media(cmd, reports.pop(0))

    with (
        patch("renderer.subprocess.run", side_effect=_fake_run),
        patch(
            "renderer.inspect_video_keyframes",
            return_value=VisualQAResult(passed=False, issues=["Minor spacing issue"], suggested_fix="Nudge"),
        ),
    ):
        res = render_with_self_healing(
            topic="Rank inversion fix",
            agent=agent,
            output_dir=tmp_path,
            max_attempts=3,
            enable_layout_guard=True,
            enable_visual_qa=True,
        )

    assert res.success is True
    assert res.attempts == 3
    assert "Attempt C" in res.final_code
    assert len(res.layout_issues) == 1
    assert res.visual_qa_passed is False
    assert res.used_fallback is True


def test_vqa_transport_error_skips_repair_and_returns_none(tmp_path: Path) -> None:
    agent = _StubAgent(VALID_SCENE_A, [VALID_SCENE_B])

    def _fake_run(cmd, **kwargs):
        return _write_fake_mp4_in_media(
            cmd,
            {
                "checkpoints": 1,
                "violations": [],
                "prism_counts": {},
                "hold_intervals": [[5.3, 6.9], [7.6, 9.6]],
            },
        )

    with (
        patch("renderer.subprocess.run", side_effect=_fake_run),
        patch(
            "renderer.inspect_video_keyframes",
            return_value=VisualQAResult(
                passed=None,
                issues=[],
                skipped_reason="Visual QA transport error: 503 Service Unavailable",
            ),
        ) as mock_vqa,
    ):
        res = render_with_self_healing(
            topic="VQA 503 transport error",
            agent=agent,
            output_dir=tmp_path,
            max_attempts=3,
            enable_layout_guard=True,
            enable_visual_qa=True,
        )

    assert res.success is True
    assert res.attempts == 1
    assert res.visual_qa_passed is None
    assert res.used_fallback is False
    assert agent.repair_errors == []
    assert any("503 Service Unavailable" in err for err in res.errors)
    assert mock_vqa.call_args.kwargs["single_scene"] is True
    assert mock_vqa.call_args.kwargs["hold_intervals"] == [(5.3, 6.9), (7.6, 9.6)]


def test_single_scene_windows_and_hold_intervals_sampling() -> None:
    windows = _build_time_windows(10.0, single_scene=True)
    assert len(windows) == 4
    assert windows[0][0] >= 6.5
    assert all(lo < hi for lo, hi in windows)

    stamps = _sample_hold_timestamps([(5.3, 6.9), (7.6, 9.6)], 9.6)
    assert stamps is not None
    assert len(stamps) == 4
    assert all((5.3 <= t <= 6.9) or (7.6 <= t <= 9.6) for t in stamps)
    assert stamps == sorted(stamps)


def test_visual_qa_transport_exceptions_return_none_and_prompt_uses_real_timestamps(
    tmp_path: Path,
) -> None:
    import httpx
    from openai import InternalServerError

    fake_mp4 = tmp_path / "scene.mp4"
    fake_mp4.write_bytes(b"fake")
    captured_prompts: list[str] = []

    def _fake_sheet(mp4_path, out_png, **kwargs):
        out_png.write_bytes(b"png")
        return out_png

    class _OkCompletions:
        def create(self, **kwargs):
            captured_prompts.append(kwargs["messages"][1]["content"][0]["text"])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"passed": true, "issues": [], "suggested_fix": ""}'))]
            )

    class _503Completions:
        def create(self, **kwargs):
            req = httpx.Request("POST", "https://example.invalid/chat/completions")
            resp = httpx.Response(503, request=req)
            raise InternalServerError("Service Unavailable", response=resp, body=None)

    class _TimeoutCompletions:
        def create(self, **kwargs):
            raise TimeoutError("vision request timed out")

    with (
        patch("visual_qa._get_video_duration", return_value=9.6),
        patch("visual_qa.extract_contact_sheet", side_effect=_fake_sheet),
    ):
        ok_res = inspect_video_keyframes(
            fake_mp4,
            topic="Factoring quadratics",
            client=SimpleNamespace(chat=SimpleNamespace(completions=_OkCompletions())),
            single_scene=True,
            hold_intervals=[(5.3, 6.9), (7.6, 9.6)],
        )
        err_503 = inspect_video_keyframes(
            fake_mp4,
            topic="Factoring quadratics",
            client=SimpleNamespace(chat=SimpleNamespace(completions=_503Completions())),
            single_scene=True,
            hold_intervals=[(5.3, 6.9), (7.6, 9.6)],
        )
        err_timeout = inspect_video_keyframes(
            fake_mp4,
            topic="Factoring quadratics",
            client=SimpleNamespace(chat=SimpleNamespace(completions=_TimeoutCompletions())),
            single_scene=True,
            hold_intervals=[(5.3, 6.9), (7.6, 9.6)],
        )

    assert ok_res.passed is True
    assert "20%, 45%, 70%, 90%" not in captured_prompts[0]
    assert "5.9s" in captured_prompts[0]
    assert "9.2s" in captured_prompts[0]
    assert err_503.passed is None
    assert err_503.issues == []
    assert err_503.skipped_reason is not None
    assert err_timeout.passed is None
    assert err_timeout.issues == []
    assert err_timeout.skipped_reason is not None


def test_visual_qa_uses_static_system_prompt_and_renderer_passes_vqa_topic(
    tmp_path: Path,
) -> None:
    fake_mp4 = tmp_path / "scene.mp4"
    fake_mp4.write_bytes(b"fake")
    captured_messages: list[list[dict]] = []

    def _fake_sheet(mp4_path, out_png, **kwargs):
        out_png.write_bytes(b"png")
        return out_png

    class _OkCompletions:
        def create(self, **kwargs):
            captured_messages.append(kwargs["messages"])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"passed": true, "issues": [], "suggested_fix": ""}'))]
            )

    with (
        patch("visual_qa._get_video_duration", return_value=9.6),
        patch("visual_qa.extract_contact_sheet", side_effect=_fake_sheet),
    ):
        res = inspect_video_keyframes(
            fake_mp4,
            topic="Quadratic Graphs | Scene 1: Parabola Vertex",
            client=SimpleNamespace(chat=SimpleNamespace(completions=_OkCompletions())),
            single_scene=True,
            hold_intervals=[(5.3, 6.9), (7.6, 9.6)],
        )

    assert res.passed is True
    msgs = captured_messages[0]
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "Check ONLY for real visual defects" in msgs[0]["content"]
    assert "5.9s" not in msgs[0]["content"]
    assert "Quadratic Graphs" not in msgs[0]["content"]
    assert msgs[1]["role"] == "user"
    user_text = msgs[1]["content"][0]["text"]
    assert "Quadratic Graphs | Scene 1: Parabola Vertex" in user_text
    assert "5.9s" in user_text
    assert "Check ONLY for real visual defects" not in user_text

    seen_vqa_topics: list[str] = []

    def _capture_vqa(mp4_path, topic, **kwargs):
        seen_vqa_topics.append(topic)
        return VisualQAResult(passed=True)

    with (
        patch("renderer.subprocess.run", side_effect=lambda cmd, **kw: _write_fake_mp4_in_media(cmd)),
        patch("renderer.inspect_video_keyframes", side_effect=_capture_vqa),
    ):
        rres = render_with_self_healing(
            topic="LONG CODE PROMPT with self.wait() and FadeOut(*self.mobjects)",
            vqa_topic="Short VQA Topic",
            agent=_StubAgent(VALID_SCENE_A, []),
            output_dir=tmp_path,
            max_attempts=1,
            enable_layout_guard=False,
            enable_visual_qa=True,
        )

    assert rres.success is True
    assert seen_vqa_topics == ["Short VQA Topic"]


def test_renderer_does_not_duplicate_latest_error_in_failure_history(
    tmp_path: Path,
) -> None:
    bad_ast = "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self): MathTex('x')\n"
    repair_calls: list[dict] = []

    class _RecordingAgent:
        config = SimpleNamespace(provider="gemini", model="gemini-3.5-flash-lite")

        def generate_scene_code(self, topic: str, extra_context: str | None = None) -> str:
            return bad_ast

        def repair_scene_code(
            self,
            topic: str,
            broken_code: str,
            error_feedback: str,
            *,
            attempt: int = 2,
            failure_history: list[str] | None = None,
            skeleton_ctx: str | None = None,
        ) -> str:
            repair_calls.append(
                {
                    "attempt": attempt,
                    "error_feedback": error_feedback,
                    "failure_history": list(failure_history or []),
                    "skeleton_ctx": skeleton_ctx,
                }
            )
            return VALID_SCENE_A

    vqa_seq = [
        VisualQAResult(passed=False, issues=["Label clipped on right edge"], suggested_fix="Shift left"),
        VisualQAResult(passed=True),
    ]

    with (
        patch("renderer.subprocess.run", side_effect=lambda cmd, **kw: _write_fake_mp4_in_media(cmd)),
        patch("renderer.inspect_video_keyframes", side_effect=vqa_seq),
    ):
        res = render_with_self_healing(
            topic="Torque",
            agent=_RecordingAgent(),
            output_dir=tmp_path,
            extra_context="Skeleton geometric_diagram",
            max_attempts=3,
            enable_layout_guard=False,
            enable_visual_qa=True,
        )

    assert res.success is True
    assert res.attempts == 3
    assert [c["attempt"] for c in repair_calls] == [2, 3]
    assert "AST validation failed" in repair_calls[0]["error_feedback"]
    assert repair_calls[0]["failure_history"] == []
    assert repair_calls[0]["skeleton_ctx"] == "Skeleton geometric_diagram"
    assert "Multimodal Visual QA rejected keyframes" in repair_calls[1]["error_feedback"]
    assert len(repair_calls[1]["failure_history"]) == 1
    assert "Attempt 1: AST validation failed" in repair_calls[1]["failure_history"][0]
    assert repair_calls[1]["skeleton_ctx"] == "Skeleton geometric_diagram"
