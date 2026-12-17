"""Unit tests for Stage A storyboarding, JSON recovery, planner fallback, and prompt builders."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError, APITimeoutError, RateLimitError
from pydantic import ValidationError

from agent import (
    LLMConfig,
    ManimAgent,
    build_scene_prompt,
    parse_first_json_object,
    resolve_llm_config,
    strip_code_fences,
)
from schemas import LessonPlan, SceneSpec, SharedContinuity

pytestmark = pytest.mark.unit


def _sample_scene(idx: int, archetype: str = "process_flow") -> dict:
    return {
        "scene_number": idx,
        "scene_title": f"Scene {idx}",
        "visual_archetype": archetype,
        "visual_instructions": "Draw diagram elements inside center zone with labels.",
        "caption_summary": f"Step {idx} key takeaway.",
        "narration_script": f"Step {idx} narration explains the physical idea.",
    }


def test_strip_code_fences_and_parse_first_json() -> None:
    raw = "<think>scratch</think>\n```python\nfrom manim import *\n```"
    assert strip_code_fences(raw) == "from manim import *\n"

    parsed = parse_first_json_object('{"score": 5} trailing prose {"ignored": 1}')
    assert parsed == {"score": 5}


def test_resolve_llm_config_presets_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    cfg = resolve_llm_config(provider="gemini")
    assert cfg.provider == "gemini"
    assert cfg.api_key == "test-gem-key"
    assert cfg.planner_model is not None

    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "custom-key")
    custom = resolve_llm_config(provider=None, model="custom-coder")
    assert custom.provider == "custom"
    assert custom.model == "custom-coder"


def test_lesson_plan_bounds_and_visual_archetype_validation() -> None:
    valid = LessonPlan(
        topic="Gamma Decay",
        scenes=[_sample_scene(1, "energy_stack"), _sample_scene(2, "particle_motion"), _sample_scene(3, "axes_plot")],
    )
    assert len(valid.scenes) == 3
    assert valid.scenes[0].visual_archetype == "energy_stack"

    with pytest.raises(ValidationError):
        LessonPlan(topic="Too Few", scenes=[_sample_scene(1), _sample_scene(2)])


def test_plan_lesson_recovers_from_invalid_first_json() -> None:
    good_json = json.dumps(
        {
            "topic": "Newton Second Law",
            "target_grade": "10",
            "scenes": [
                _sample_scene(1, "two_panel_comparison"),
                _sample_scene(2, "axes_plot"),
                _sample_scene(3, "process_flow"),
            ],
        }
    )
    calls: list[dict] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            content = "{broken json" if len(calls) == 1 else good_json
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(provider="gemini", base_url="https://example.invalid", api_key="k", model="coder-m")
    plan = ManimAgent(cfg, client=fake_client).plan_lesson("Newton Second Law", subject="physics", grade=None)
    assert len(calls) == 2
    assert len(plan.scenes) == 3
    assert "high school" in calls[0]["messages"][1]["content"]


def test_planner_falls_back_to_coder_on_rate_limit() -> None:
    good_json = json.dumps(
        {
            "topic": "Energy Levels",
            "target_grade": "11",
            "scenes": [_sample_scene(i, "energy_stack") for i in range(1, 4)],
        }
    )
    models_seen: list[str] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            models_seen.append(kwargs["model"])
            if kwargs["model"] == "planner-big":
                req = httpx.Request("POST", "https://example.invalid/chat/completions")
                resp = httpx.Response(429, request=req)
                raise RateLimitError("rate limited", response=resp, body=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=good_json))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid",
        api_key="k",
        model="coder-small",
        planner_model="planner-big",
    )
    plan = ManimAgent(cfg, client=fake_client).plan_lesson("Energy Levels")
    assert "planner-big" in models_seen
    assert models_seen[-1] == "coder-small"
    assert len(plan.scenes) == 3


def test_build_scene_prompt_includes_archetype_and_duration() -> None:
    scene = SceneSpec(**_sample_scene(1, "energy_stack"))
    prompt = build_scene_prompt("Gamma Rays", scene, 3, target_duration_seconds=8.4)
    assert "energy_stack" in prompt
    assert "8.4 seconds" in prompt
    assert "FadeOut(*self.mobjects)" in prompt


def test_gemini_preset_tiered_routing_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    for env_key in ("LLM_MODEL", "CODER_MODEL", "PLANNER_MODEL", "PLANNER_FALLBACK_MODEL", "REPAIR_MODEL"):
        monkeypatch.delenv(env_key, raising=False)

    cfg = resolve_llm_config(provider="gemini")
    assert cfg.model == "gemini-3.5-flash-lite"
    assert cfg.planner_model == "gemini-4-hydrogen"
    assert cfg.planner_fallback_model == "gemini-3.8-flash"
    assert cfg.repair_model == "gemini-3.8-flash"

    pinned = resolve_llm_config(provider="gemini", model="gemini-3.5-flash-lite")
    assert pinned.model == "gemini-3.5-flash-lite"
    assert pinned.planner_model == "gemini-3.5-flash-lite"
    assert pinned.planner_fallback_model is None
    assert pinned.repair_model == "gemini-3.5-flash-lite"


def test_planner_three_tier_fallback_and_repair_escalation() -> None:
    good_json = json.dumps(
        {
            "topic": "Alkenes vs Alkanes",
            "target_grade": "10",
            "shared_continuity": {
                "canonical_equations": ["C2H4 + Br2 -> C2H4Br2"],
                "key_values": {"bond_enthalpy_pi": "264 kJ/mol"},
                "axes_range": "x:[-3,3], y:[0,5]",
                "entity_roles": {"alkene": "BLUE"},
            },
            "scenes": [_sample_scene(i, "two_panel_comparison") for i in range(1, 4)],
        }
    )
    models_seen: list[str] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            m = kwargs["model"]
            models_seen.append(m)
            req = httpx.Request("POST", "https://example.invalid/chat/completions")
            if m == "gemini-4-hydrogen":
                raise APITimeoutError(request=req)
            if m == "gemini-3.8-flash":
                resp = httpx.Response(503, request=req)
                raise APIStatusError("unavailable", response=resp, body=None)
            if "Fix ONLY the reported error" in kwargs["messages"][1]["content"]:
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="from manim import *\nclass GeneratedScene(Scene):\n    def construct(self): pass\n"))]
                )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=good_json))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid",
        api_key="k",
        model="gemini-3.5-flash-lite",
        planner_model="gemini-4-hydrogen",
        planner_fallback_model="gemini-3.8-flash",
        repair_model="gemini-3.8-flash",
    )
    agent = ManimAgent(cfg, client=fake_client)
    plan = agent.plan_lesson("Alkenes vs Alkanes")
    assert models_seen[:3] == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert plan.shared_continuity.canonical_equations == ["C2H4 + Br2 -> C2H4Br2"]

    models_seen.clear()
    fixed = agent.repair_scene_code("Alkenes", "bad code", "error msg")
    assert models_seen == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert "GeneratedScene" in fixed


def test_build_scene_prompt_includes_shared_continuity_and_ledger() -> None:
    scene = SceneSpec(**_sample_scene(3, "axes_plot"))
    sc = SharedContinuity(
        canonical_equations=["y = -x + 3", "y = 2x - 3"],
        key_values={"intersection": "(2, 1)"},
        axes_range="x:[-1,5], y:[-2,5]",
        entity_roles={"line_a": "BLUE", "line_b": "YELLOW"},
    )
    prompt = build_scene_prompt(
        "Linear Systems",
        scene,
        3,
        shared_continuity=sc,
        previous_summaries=["Scene 1: Plotted y = -x + 3", "Scene 2: Plotted y = 2x - 3"],
    )
    assert "Shared Continuity Contract" in prompt
    assert "y = -x + 3" in prompt
    assert "Prior Scenes Ledger" in prompt
    assert "Scene 1: Plotted y = -x + 3" in prompt
