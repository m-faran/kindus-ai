"""Offline unit tests for Phase 2 validator, agent helpers, and self-healing renderer."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import LLMConfig, resolve_llm_config, strip_code_fences
from renderer import extract_stderr_tail, render_with_self_healing
from validator import validate_manim_code

VALID_SCENE = """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        axes = Axes(
            x_range=[-3, 3, 1],
            y_range=[-2, 5, 1],
            x_length=6.0,
            y_length=3.6,
            axis_config={"include_numbers": False},
        )
        labels = axes.get_axis_labels(
            x_label=Text("x", font_size=22),
            y_label=Text("y", font_size=22),
        )
        curve = axes.plot(lambda x: x**2, color=BLUE)
        caption = Text("Parabola y = x²", font_size=22).to_edge(DOWN, buff=0.3)
        self.play(Create(axes), Write(labels))
        self.play(Create(curve), FadeIn(caption))
        self.wait(2)
"""


class FakeAgent:
    """Deterministic fake agent for testing the self-healing loop without LLM calls."""

    def __init__(self, responses: list[str]) -> None:
        self.config = LLMConfig(
            provider="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key="test-key",
            model="openai/gpt-oss-120b",
        )
        self.responses = list(responses)
        self.repair_calls: list[tuple[str, str, str]] = []

    def generate_scene_code(self, topic: str, extra_context: str | None = None) -> str:
        return self.responses.pop(0)

    def repair_scene_code(self, topic: str, broken_code: str, error_feedback: str) -> str:
        self.repair_calls.append((topic, broken_code, error_feedback))
        return self.responses.pop(0)


class TestValidator(unittest.TestCase):
    def test_valid_scene_passes(self) -> None:
        res = validate_manim_code(VALID_SCENE)
        self.assertTrue(res.valid, msg=f"Unexpected errors: {res.errors}")
        self.assertEqual(res.errors, [])

    def test_syntax_error_rejected(self) -> None:
        res = validate_manim_code("class GeneratedScene(Scene):\n    def construct(self:\n")
        self.assertFalse(res.valid)
        self.assertIn("SyntaxError", res.errors[0])

    def test_missing_scene_class_and_construct(self) -> None:
        res = validate_manim_code("from manim import *\nclass Other(Scene):\n    pass\n")
        self.assertFalse(res.valid)
        self.assertTrue(any("GeneratedScene" in e for e in res.errors))

        res_no_construct = validate_manim_code(
            "from manim import *\nclass GeneratedScene(Scene):\n    pass\n"
        )
        self.assertFalse(res_no_construct.valid)
        self.assertTrue(any("construct" in e for e in res_no_construct.errors))

    def test_banned_latex_identifiers_rejected(self) -> None:
        for banned in ("MathTex('x')", "Tex('x')", "Title('x')", "DecimalNumber(1.5)"):
            code = f"from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        obj = {banned}\n"
            res = validate_manim_code(code)
            self.assertFalse(res.valid, msg=f"Expected failure for {banned}")

    def test_banned_method_calls_and_include_numbers(self) -> None:
        bad_snippets = [
            "axes.add_coordinates()",
            "axes.get_graph_label(curve, 'f')",
            "Axes(include_numbers=True)",
            "Axes(axis_config={'include_numbers': True})",
            "axes.get_axis_labels('x', 'y')",
            "axes.get_axis_labels(x_label='x', y_label=Text('y'))",
        ]
        for snippet in bad_snippets:
            code = f"from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        {snippet}\n"
            res = validate_manim_code(code)
            self.assertFalse(res.valid, msg=f"Expected failure for: {snippet}")

    def test_disallowed_imports_rejected(self) -> None:
        for imp in ("import os", "import subprocess", "from pathlib import Path"):
            code = f"{imp}\n{VALID_SCENE}"
            res = validate_manim_code(code)
            self.assertFalse(res.valid, msg=f"Expected rejection for: {imp}")


class TestAgentHelpers(unittest.TestCase):
    def test_strip_code_fences_and_think_tags(self) -> None:
        raw = "<think>reasoning here</think>\n```python\nfrom manim import *\n```\n"
        self.assertEqual(strip_code_fences(raw), "from manim import *\n")

    def test_resolve_llm_config_presets_and_explicit_override(self) -> None:
        env = {
            "GROQ_API_KEY": "gsk_test",
            "GEMINI_API_KEY": "gem_test",
            "LLM_PROVIDER": "groq",
        }
        with patch.dict(os.environ, env, clear=True):
            groq_cfg = resolve_llm_config()
            self.assertEqual(groq_cfg.provider, "groq")
            self.assertEqual(groq_cfg.api_key, "gsk_test")
            self.assertEqual(groq_cfg.model, "openai/gpt-oss-120b")

            gem_cfg = resolve_llm_config(provider="gemini")
            self.assertEqual(gem_cfg.provider, "gemini")
            self.assertEqual(gem_cfg.api_key, "gem_test")
            self.assertEqual(gem_cfg.model, "gemini-3.5-flash-lite")

        custom_env = {
            "OPENAI_BASE_URL": "https://example.invalid/v1",
            "OPENAI_API_KEY": "custom_key",
            "LLM_MODEL": "custom-model",
        }
        with patch.dict(os.environ, custom_env, clear=True):
            custom_cfg = resolve_llm_config()
            self.assertEqual(custom_cfg.provider, "custom")
            self.assertEqual(custom_cfg.model, "custom-model")


class TestSelfHealingRenderer(unittest.TestCase):
    def test_ast_rejection_repairs_without_invoking_manim_then_succeeds(self) -> None:
        bad_ast = VALID_SCENE.replace('Text("x", font_size=22)', '"x"').replace(
            'Text("y", font_size=22)', '"y"'
        )
        agent = FakeAgent([bad_ast, VALID_SCENE])

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"

            def fake_run(cmd, capture_output, text, timeout, check):
                media_idx = cmd.index("--media_dir") + 1
                media_dir = Path(cmd[media_idx])
                mp4 = media_dir / "videos" / "scene" / "480p15" / "GeneratedScene.mp4"
                mp4.parent.mkdir(parents=True, exist_ok=True)
                mp4.write_bytes(b"fake-mp4-data")
                return type("Proc", (), {"returncode": 0, "stderr": "", "stdout": ""})()

            with patch("renderer.subprocess.run", side_effect=fake_run) as mock_run:
                res = render_with_self_healing(
                    topic="Parabola test",
                    agent=agent,
                    output_dir=out_dir,
                    max_attempts=3,
                    enable_layout_guard=False,
                    enable_visual_qa=False,
                )

            self.assertTrue(res.success)
            self.assertEqual(res.attempts, 2)
            self.assertEqual(mock_run.call_count, 1)
            self.assertEqual(len(agent.repair_calls), 1)
            self.assertIn("AST validation failed", agent.repair_calls[0][2])
            self.assertTrue(Path(res.mp4_path).exists())

    def test_runtime_failure_passes_last_25_stderr_lines_to_repair(self) -> None:
        agent = FakeAgent([VALID_SCENE, VALID_SCENE])
        long_stderr = "\n".join(f"stderr line {i}" for i in range(1, 41))
        call_state = {"count": 0}

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"

            def fake_run(cmd, capture_output, text, timeout, check):
                call_state["count"] += 1
                if call_state["count"] == 1:
                    return type(
                        "Proc", (), {"returncode": 1, "stderr": long_stderr, "stdout": ""}
                    )()
                media_idx = cmd.index("--media_dir") + 1
                media_dir = Path(cmd[media_idx])
                mp4 = media_dir / "videos" / "scene" / "480p15" / "GeneratedScene.mp4"
                mp4.parent.mkdir(parents=True, exist_ok=True)
                mp4.write_bytes(b"fake-mp4-data")
                return type("Proc", (), {"returncode": 0, "stderr": "", "stdout": ""})()

            with patch("renderer.subprocess.run", side_effect=fake_run):
                res = render_with_self_healing(
                    topic="Runtime repair test",
                    agent=agent,
                    output_dir=out_dir,
                    max_attempts=3,
                    enable_layout_guard=False,
                    enable_visual_qa=False,
                )

            self.assertTrue(res.success)
            self.assertEqual(res.attempts, 2)
            feedback = agent.repair_calls[0][2]
            self.assertNotIn("stderr line 15\n", feedback)
            self.assertIn("stderr line 16", feedback)
            self.assertIn("stderr line 40", feedback)

    def test_extract_stderr_tail(self) -> None:
        text = "\n".join(f"L{i}" for i in range(30))
        tail = extract_stderr_tail(text, max_lines=25).splitlines()
        self.assertEqual(len(tail), 25)
        self.assertEqual(tail[0], "L5")
        self.assertEqual(tail[-1], "L29")


if __name__ == "__main__":
    unittest.main()
