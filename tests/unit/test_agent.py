"""Unit tests for Stage A storyboarding, JSON recovery, planner fallback, and prompt builders."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError, APITimeoutError, RateLimitError
from pydantic import ValidationError

from agent import (
    DEFAULT_MODEL_COOLDOWN_SECONDS,
    LLMConfig,
    ManimAgent,
    build_scene_prompt,
    parse_first_json_object,
    reset_model_cooldowns,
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
    for env_key in (
        "LLM_MODEL",
        "CODER_MODEL",
        "PLANNER_MODEL",
        "PLANNER_FALLBACK_MODEL",
        "PLANNER_TERTIARY_MODEL",
        "REPAIR_MODEL",
        "REPAIR_ESCALATION_MODEL",
        "REPAIR_ESCALATION_FALLBACK_MODEL",
    ):
        monkeypatch.delenv(env_key, raising=False)

    assert DEFAULT_MODEL_COOLDOWN_SECONDS == 60.0

    cfg = resolve_llm_config(provider="gemini")
    assert cfg.model == "gemini-3.5-flash-lite"
    assert cfg.planner_model == "gemini-helium"
    assert cfg.planner_fallback_model == "gemini-4-hydrogen"
    assert cfg.planner_tertiary_model == "gemini-3.8-flash"
    assert cfg.repair_model == "gemini-3.5-flash-lite"
    assert cfg.repair_escalation_model == "gemini-helium"
    assert cfg.repair_escalation_fallback_model == "gemini-4-hydrogen"

    pinned = resolve_llm_config(provider="gemini", model="gemini-3.5-flash-lite")
    assert pinned.model == "gemini-3.5-flash-lite"
    assert pinned.planner_model == "gemini-3.5-flash-lite"
    assert pinned.planner_fallback_model is None
    assert pinned.planner_tertiary_model is None
    assert pinned.repair_model == "gemini-3.5-flash-lite"
    assert pinned.repair_escalation_model is None
    assert pinned.repair_escalation_fallback_model is None

    monkeypatch.setenv("REPAIR_ESCALATION_FALLBACK_MODEL", "custom-repair-fallback")
    overridden = resolve_llm_config(provider="gemini")
    assert overridden.repair_escalation_fallback_model == "custom-repair-fallback"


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
            if m in ("gemini-helium", "gemini-3.8-flash"):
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
        planner_fallback_model="gemini-helium",
        planner_tertiary_model="gemini-3.8-flash",
        repair_model="gemini-3.8-flash",
    )
    agent = ManimAgent(cfg, client=fake_client)
    plan = agent.plan_lesson("Alkenes vs Alkanes")
    assert models_seen[:4] == [
        "gemini-4-hydrogen",
        "gemini-helium",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]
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


def test_manim_agent_sets_sdk_max_retries_zero() -> None:
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid/v1",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
    )
    agent = ManimAgent(cfg)
    assert agent.client.max_retries == 0


def test_planner_tier_timeouts_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    good_json = json.dumps(
        {
            "topic": "Hooks Law",
            "target_grade": "10",
            "scenes": [_sample_scene(i, "process_flow") for i in range(1, 4)],
        }
    )
    observed_calls: list[dict] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            observed_calls.append(kwargs)
            m = kwargs["model"]
            req = httpx.Request("POST", "https://example.invalid/chat/completions")
            if m in ("gemini-4-hydrogen", "gemini-helium", "gemini-3.8-flash"):
                raise APITimeoutError(request=req)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=good_json))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid",
        api_key="k",
        model="gemini-3.5-flash-lite",
        planner_model="gemini-4-hydrogen",
        planner_fallback_model="gemini-helium",
        planner_tertiary_model="gemini-3.8-flash",
        repair_model="gemini-3.5-flash-lite",
    )
    agent = ManimAgent(cfg, client=fake_client)
    agent.plan_lesson("Hooke's Law")
    assert [(c["model"], c["timeout"]) for c in observed_calls] == [
        ("gemini-4-hydrogen", 600.0),
        ("gemini-helium", 600.0),
        ("gemini-3.8-flash", 600.0),
        ("gemini-3.5-flash-lite", 45.0),
    ]
    assert all("reasoning_effort" not in c for c in observed_calls)

    from agent import reset_model_cooldowns

    reset_model_cooldowns()
    observed_calls.clear()
    monkeypatch.setenv("PLANNER_PRIMARY_TIMEOUT", "420")
    monkeypatch.setenv("PLANNER_FALLBACK_TIMEOUT", "360")
    monkeypatch.setenv("CODER_TIMEOUT", "42")
    agent.plan_lesson("Hooke's Law")
    assert [(c["model"], c["timeout"]) for c in observed_calls] == [
        ("gemini-4-hydrogen", 420.0),
        ("gemini-helium", 360.0),
        ("gemini-3.8-flash", 360.0),
        ("gemini-3.5-flash-lite", 42.0),
    ]
    assert all("reasoning_effort" not in c for c in observed_calls)


def test_circuit_breaker_skips_429_immediately_and_503_after_two_strikes() -> None:
    good_json = json.dumps(
        {
            "topic": "Wave Interference",
            "target_grade": "11",
            "scenes": [_sample_scene(i, "process_flow") for i in range(1, 4)],
        }
    )
    models_seen: list[str] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            m = kwargs["model"]
            models_seen.append(m)
            req = httpx.Request("POST", "https://example.invalid/chat/completions")
            if m == "gemini-4-hydrogen":
                raise RateLimitError("quota", response=httpx.Response(429, request=req), body=None)
            if m == "gemini-3.8-flash":
                raise APIStatusError("unavailable", response=httpx.Response(503, request=req), body=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=good_json))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid",
        api_key="k",
        model="gemini-3.5-flash-lite",
        planner_model="gemini-4-hydrogen",
        planner_fallback_model="gemini-3.8-flash",
        repair_model="gemini-3.5-flash-lite",
    )
    agent = ManimAgent(cfg, client=fake_client)

    # Call 1: 429 trips Hydrogen immediately; 503 gives 3.8-flash strike 1.
    agent.plan_lesson("Wave Interference")
    assert models_seen == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]

    # Call 2: Hydrogen is skipped in 0ms; 3.8-flash gets strike 2 (trips cooldown).
    models_seen.clear()
    agent.plan_lesson("Wave Interference")
    assert models_seen == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

    # Call 3: both Hydrogen and 3.8-flash are skipped immediately.
    models_seen.clear()
    agent.plan_lesson("Wave Interference")
    assert models_seen == ["gemini-3.5-flash-lite"]


def test_storyboard_prompt_guardrails_and_compact_rag_fact_block() -> None:
    from agent import (
        AXES_PLOT_SPEC_SYSTEM_PROMPT,
        REPAIR_SYSTEM_PROMPT,
        STORYBOARD_SYSTEM_PROMPT,
        SYSTEM_PROMPT,
        format_curriculum_context,
    )
    from repair_context import format_helper_signatures

    assert "Default to 3 scenes" in STORYBOARD_SYSTEM_PROMPT
    assert "4 labeled visual elements" in STORYBOARD_SYSTEM_PROMPT
    assert "clean small integer worked examples" in STORYBOARD_SYSTEM_PROMPT
    assert "make_card" in REPAIR_SYSTEM_PROMPT
    assert "make_equation_box" in REPAIR_SYSTEM_PROMPT
    assert "NEVER use `TRANSPARENT`" in SYSTEM_PROMPT
    assert "fill_opacity=0" in SYSTEM_PROMPT
    assert "y_min < y_max" in AXES_PLOT_SPEC_SYSTEM_PROMPT
    assert "constant `curves`" in AXES_PLOT_SPEC_SYSTEM_PROMPT
    helper_sigs = format_helper_signatures()
    assert helper_sigs
    assert helper_sigs in SYSTEM_PROMPT
    assert "- make_math(" in SYSTEM_PROMPT
    assert "- make_math(" in REPAIR_SYSTEM_PROMPT

    long_prose = " ".join(f"word{i}" for i in range(850))
    trailing_eq = "E = h*f = h*c/λ = 1.986e-25 / λ"
    chunk = SimpleNamespace(
        source_title="OpenStax University Physics Vol 3",
        section_heading="Photon Energy",
        subject="physics",
        grade="12",
        content=(
            f"{long_prose}\n\n"
            "**Photon energy** is defined as the energy carried by a single quantum of light. "
            "At pH 8.2, energy shifts by 2.5 eV.\n"
            f"Key equation: {trailing_eq}"
        ),
    )
    formatted = format_curriculum_context([chunk])
    assert "OpenStax Curriculum Fact Block" in formatted
    assert "narration_script" in formatted
    assert "3 to 4 clean labeled elements" in formatted
    assert "Canonical equations:" in formatted
    assert trailing_eq in formatted
    assert "Key grade terms:" in formatted
    assert "Photon energy" in formatted
    assert "Worked-example constants:" in formatted
    assert "pH 8.2" in formatted
    assert "2.5 eV" in formatted
    assert "word849" not in formatted
    assert len(formatted) < 1100


def test_repair_memory_signatures_and_attempt3_helium_escalation(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent import format_failure_ledger
    from repair_context import format_helper_signatures

    calls: list[dict] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="from manim import *\nclass GeneratedScene(Scene):\n    def construct(self): pass\n"
                        )
                    )
                ]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid",
        api_key="k",
        model="gemini-3.5-flash-lite",
        repair_model="gemini-3.5-flash-lite",
        repair_escalation_model="gemini-helium",
    )
    agent = ManimAgent(cfg, client=fake_client)

    history = [
        "Attempt 1: AST validation failed:\n- Unknown kwarg 'bad_arg' on make_card",
        "Attempt 2: Visual QA skipped: HTTP 503",
        "Attempt 2: Programmatic layout check failed:\n- Text overlap between label and axis",
    ]
    ledger = format_failure_ledger(history)
    assert "Attempt 1:" in ledger
    assert "Attempt 2: Programmatic layout check failed" in ledger
    assert "Visual QA skipped" not in ledger
    tb_ledger = format_failure_ledger(
        ["Attempt 1: Manim failed (exit 1):\nTraceback\nframe1\nframe2\nframe3\nframe4\nTypeError: bad kwarg"]
    )
    assert "Manim failed (exit 1):" in tb_ledger
    assert "TypeError: bad kwarg" in tb_ledger

    # Attempt 2 stays on gemini-3.5-flash-lite.
    agent.repair_scene_code(
        "Parabola",
        "bad code",
        "overlap error",
        attempt=2,
        failure_history=history[:1],
        skeleton_ctx="Skeleton axes_plot",
    )
    assert calls[-1]["model"] == "gemini-3.5-flash-lite"
    assert "reasoning_effort" not in calls[-1]
    prompt_2 = calls[-1]["messages"][1]["content"]
    assert "Prior Attempts Failure Ledger" in prompt_2
    assert "Attempt 1:" in prompt_2
    assert "Skeleton axes_plot" in prompt_2
    assert format_helper_signatures() in calls[-1]["messages"][0]["content"]
    assert format_helper_signatures() not in prompt_2

    # Attempt 3 escalates to gemini-helium.
    agent.repair_scene_code(
        "Parabola",
        "bad code",
        "still overlapping",
        attempt=3,
        failure_history=history,
        skeleton_ctx="Skeleton axes_plot",
    )
    assert calls[-1]["model"] == "gemini-helium"
    assert "reasoning_effort" not in calls[-1]
    prompt_3 = calls[-1]["messages"][1]["content"]
    assert "Attempt 1:" in prompt_3
    assert "Attempt 2: Programmatic layout check failed" in prompt_3
    assert "Visual QA skipped" not in prompt_3


def test_complete_503_retry_uses_5_attempts_and_capped_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    attempts_seen = 0

    class _FakeCompletions:
        def create(self, **kwargs):
            nonlocal attempts_seen
            attempts_seen += 1
            req = httpx.Request("POST", "https://example.invalid/chat/completions")
            raise APIStatusError("unavailable", response=httpx.Response(503, request=req), body=None)

    monkeypatch.setattr("agent.time.sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr("agent.random.uniform", lambda a, b: 1.0)

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid",
        api_key="k",
        model="gemini-3.5-flash-lite",
        repair_model="gemini-3.5-flash-lite",
        repair_escalation_model="gemini-helium",
    )
    agent = ManimAgent(cfg, client=fake_client)
    with pytest.raises(APIStatusError):
        agent._complete_with_fallback(
            [cfg.repair_model, cfg.model],
            [{"role": "user", "content": "hi"}],
            role_label="Repair",
            temperature=0.1,
        )

    assert attempts_seen == 5
    # (2**attempt) * 1.5 + 1.0 for attempt in 0..3 -> 2.5, 4.0, 7.0, 13.0
    assert sleeps == [2.5, 4.0, 7.0, 13.0]


def test_replan_scene_calls_helium_and_preserves_scene_number() -> None:
    seen_models: list[str] = []
    replanned_json = json.dumps(
        {
            "scene_number": 99,
            "scene_title": "Simplified Torque",
            "visual_archetype": "two_panel_comparison",
            "visual_instructions": "Compare balanced left and right torque cards clearly.",
            "caption_summary": "Balanced torque means zero rotation.",
            "narration_script": "When clockwise and counterclockwise torques match, the beam balances.",
        }
    )

    class _FakeCompletions:
        def create(self, **kwargs):
            seen_models.append(kwargs["model"])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=replanned_json))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid",
        api_key="k",
        model="gemini-3.5-flash-lite",
        planner_fallback_model="gemini-helium",
        repair_escalation_model="gemini-helium",
    )
    agent = ManimAgent(cfg, client=fake_client)
    original = SceneSpec(**_sample_scene(2, "geometric_diagram"))
    out = agent.replan_scene(
        lesson_topic="Statics and torque equilibrium",
        scene=original,
        failure_summary="Attempt 1: overlap | Attempt 2: overlap | Attempt 3: overlap",
    )
    assert seen_models == ["gemini-helium"]
    assert out.scene_number == 2
    assert out.visual_archetype == "two_panel_comparison"
    assert agent.last_model_used == "gemini-helium"


def test_generate_axes_plot_spec_uses_coder_model_and_recovers_on_retry() -> None:
    bad_spec = '{"title": "Bad", "x_range": [2, 2, 1], "y_range": [0, 5, 1], "curves": [{"expr": "x"}], "captions": ["c"]}'
    good_spec = json.dumps(
        {
            "title": "Linear Plot",
            "x_range": [-2, 4, 1],
            "y_range": [-1, 5, 1],
            "x_ticks": [0, 2],
            "y_ticks": [1, 3],
            "curves": [{"expr": "x + 1", "label": "y = x + 1", "color": "YELLOW"}],
            "points": [{"x": 2, "y": 3, "label": "(2, 3)", "color": "ORANGE"}],
            "captions": ["Linear slope stays constant."],
        }
    )
    models_seen: list[str] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            models_seen.append(kwargs["model"])
            content = bad_spec if len(models_seen) == 1 else good_spec
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid",
        api_key="k",
        model="gemini-3.5-flash-lite",
        planner_model="gemini-4-hydrogen",
    )
    spec = ManimAgent(cfg, client=fake_client).generate_axes_plot_spec("Plot y = x + 1")
    assert models_seen == ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]
    assert spec.curves[0].expr == "x + 1"


def test_repair_scene_code_escalation_timeouts_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REPAIR_ESCALATION_TIMEOUT", raising=False)
    monkeypatch.delenv("CODER_TIMEOUT", raising=False)
    observed_calls: list[tuple[str, float]] = []
    fixed_code = "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self): pass\n"

    class _FakeCompletions:
        def create(self, **kwargs):
            m = kwargs["model"]
            observed_calls.append((m, kwargs["timeout"]))
            if m in ("gemini-helium", "gemini-4-hydrogen"):
                req = httpx.Request("POST", "https://example.invalid/chat/completions")
                raise APITimeoutError(request=req)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=fixed_code))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid",
        api_key="k",
        model="gemini-3.5-flash-lite",
        repair_model="gemini-3.5-flash-lite",
        repair_escalation_model="gemini-helium",
        repair_escalation_fallback_model="gemini-4-hydrogen",
    )
    agent = ManimAgent(cfg, client=fake_client)

    agent.repair_scene_code("Parabola", "bad code", "syntax error", attempt=2)
    assert observed_calls == [("gemini-3.5-flash-lite", 45.0)]

    observed_calls.clear()
    agent.repair_scene_code("Parabola", "bad code", "overlap error", attempt=3)
    assert observed_calls == [
        ("gemini-helium", 180.0),
        ("gemini-4-hydrogen", 180.0),
        ("gemini-3.5-flash-lite", 45.0),
    ]

    reset_model_cooldowns()
    observed_calls.clear()
    monkeypatch.setenv("REPAIR_ESCALATION_TIMEOUT", "240")
    agent.repair_scene_code("Parabola", "bad code", "overlap error", attempt=3)
    assert observed_calls == [
        ("gemini-helium", 240.0),
        ("gemini-4-hydrogen", 240.0),
        ("gemini-3.5-flash-lite", 45.0),
    ]


def test_replan_scene_escalation_timeouts_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REPAIR_ESCALATION_TIMEOUT", raising=False)
    monkeypatch.delenv("CODER_TIMEOUT", raising=False)
    observed_calls: list[tuple[str, float]] = []
    replanned_json = json.dumps(
        {
            "scene_number": 2,
            "scene_title": "Simplified Torque",
            "visual_archetype": "two_panel_comparison",
            "visual_instructions": "Compare left and right torques cleanly.",
            "caption_summary": "Balanced torque means zero rotation.",
            "narration_script": "Balanced clockwise and counterclockwise torques keep the beam steady.",
        }
    )

    class _FakeCompletions:
        def create(self, **kwargs):
            m = kwargs["model"]
            observed_calls.append((m, kwargs["timeout"]))
            if m in ("gemini-helium", "gemini-4-hydrogen"):
                req = httpx.Request("POST", "https://example.invalid/chat/completions")
                raise APITimeoutError(request=req)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=replanned_json))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid",
        api_key="k",
        model="gemini-3.5-flash-lite",
        planner_fallback_model=None,
        repair_escalation_model="gemini-helium",
        repair_escalation_fallback_model="gemini-4-hydrogen",
    )
    agent = ManimAgent(cfg, client=fake_client)
    original = SceneSpec(**_sample_scene(2, "geometric_diagram"))

    out = agent.replan_scene(
        lesson_topic="Statics and torque equilibrium",
        scene=original,
        failure_summary="Attempt 1: overlap | Attempt 2: overlap | Attempt 3: overlap",
    )
    assert out.scene_number == 2
    assert observed_calls == [
        ("gemini-helium", 180.0),
        ("gemini-4-hydrogen", 180.0),
        ("gemini-3.5-flash-lite", 45.0),
    ]


def test_circuit_breaker_cooldown_is_role_isolated_and_expires_after_60s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [1000.0]
    monkeypatch.setattr("agent.time.monotonic", lambda: now[0])

    plan_json = json.dumps(
        {
            "topic": "Torque Equilibrium",
            "target_grade": "11",
            "scenes": [_sample_scene(i, "process_flow") for i in range(1, 4)],
        }
    )
    fixed_code = "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self): pass\n"
    models_seen: list[str] = []
    fail_repair_helium = True

    class _FakeCompletions:
        def create(self, **kwargs):
            m = kwargs["model"]
            models_seen.append(m)
            is_repair = "Fix ONLY the reported error" in kwargs["messages"][1]["content"]
            if is_repair and m == "gemini-helium" and fail_repair_helium:
                req = httpx.Request("POST", "https://example.invalid/chat/completions")
                raise APITimeoutError(request=req)
            content = fixed_code if is_repair else plan_json
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid",
        api_key="k",
        model="gemini-3.5-flash-lite",
        planner_model="gemini-helium",
        planner_fallback_model="gemini-4-hydrogen",
        repair_model="gemini-3.5-flash-lite",
        repair_escalation_model="gemini-helium",
    )
    agent = ManimAgent(cfg, client=fake_client)

    agent.repair_scene_code("Torque", "bad code", "overlap", attempt=3)
    assert models_seen == ["gemini-helium", "gemini-3.5-flash-lite"]

    models_seen.clear()
    agent.repair_scene_code("Torque", "bad code", "overlap", attempt=3)
    assert models_seen == ["gemini-helium", "gemini-3.5-flash-lite"]

    now[0] = 1059.0
    models_seen.clear()
    agent.repair_scene_code("Torque", "bad code", "overlap", attempt=3)
    assert models_seen == ["gemini-3.5-flash-lite"]

    models_seen.clear()
    agent.plan_lesson("Torque Equilibrium")
    assert models_seen == ["gemini-helium"]

    now[0] = 1061.0
    fail_repair_helium = False
    models_seen.clear()
    agent.repair_scene_code("Torque", "bad code", "overlap", attempt=3)
    assert models_seen == ["gemini-helium"]


def test_build_scene_prompt_omits_code_hints_when_disabled() -> None:
    scene = SceneSpec(
        scene_number=1,
        scene_title="Action Potential Graph",
        visual_archetype="axes_plot",
        visual_instructions="Plot membrane potential versus time with threshold at -55 mV.",
        caption_summary="Voltage rises sharply above -55 mV.",
        recommended_primitives=["Axes", "Dot"],
    )
    prompt = build_scene_prompt(
        "Neuron Action Potential",
        scene,
        3,
        target_duration_seconds=8.4,
        shared_continuity=SharedContinuity(canonical_equations=["V_rest = -70 mV"]),
        include_code_hints=False,
    )
    assert "Action Potential Graph" in prompt
    assert "Plot membrane potential versus time" in prompt
    assert "V_rest = -70 mV" in prompt
    assert "8.4 seconds" in prompt
    assert "self.wait()" not in prompt
    assert "FadeOut(*self.mobjects)" not in prompt
    assert "manim_layout" not in prompt
    assert "Recommended Manim primitives" not in prompt


def test_repair_scene_code_puts_helper_sigs_in_system_skeleton_first_and_dedups_get_area() -> None:
    from repair_context import format_helper_signatures

    calls: list[dict] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="from manim import *\nclass GeneratedScene(Scene):\n    def construct(self): pass\n"
                        )
                    )
                ]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        provider="gemini",
        base_url="https://example.invalid",
        api_key="k",
        model="gemini-3.5-flash-lite",
        repair_model="gemini-3.5-flash-lite",
    )
    agent = ManimAgent(cfg, client=fake_client)
    broken = "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        axes.get_area(c1, bottom_curve=c2)\n"
    agent.repair_scene_code(
        "Area Between Curves",
        broken,
        "TypeError: Axes.get_area() got an unexpected keyword argument 'bottom_curve'",
        attempt=3,
        failure_history=["Attempt 1: AST validation failed:\n- Bad kwarg"],
        skeleton_ctx="Skeleton axes_plot",
    )
    sys_msg = calls[-1]["messages"][0]["content"]
    user_msg = calls[-1]["messages"][1]["content"]
    helper_sigs = format_helper_signatures()
    assert helper_sigs in sys_msg
    assert helper_sigs not in user_msg
    assert user_msg.index("Skeleton axes_plot") < user_msg.index("Topic: Area Between Curves")
    assert user_msg.index("Topic: Area Between Curves") < user_msg.index("Prior Attempts Failure Ledger")
    assert "- Axes.get_area(" not in user_msg


def test_format_curriculum_context_delimits_facts_and_handles_prose_fallback() -> None:
    from agent import format_curriculum_context

    bio_prose = (
        "Mitochondria harvest chemical energy from glucose across several coordinated metabolic pathways inside eukaryotic cells. "
        "During glycolysis in the cytoplasm, enzymes split six-carbon sugars into pyruvate molecules while releasing modest energy carriers. "
        "Inside the mitochondrial matrix, the citric acid cycle extracts high-energy electrons that feed the inner membrane transport chain. "
        "Chemiosmosis then channels protons through synthase complexes to power steady cellular synthesis. "
        "This final overflow sentence should be omitted cleanly instead of truncated mid-word."
    )
    bio_chunk = SimpleNamespace(
        source_title="OpenStax Biology 2e",
        section_heading="Cellular Respiration",
        subject="biology",
        grade="11",
        content=bio_prose,
    )
    formatted = format_curriculum_context([bio_chunk])
    open_idx = formatted.index("<curriculum_facts>")
    close_idx = formatted.index("</curriculum_facts>")
    assert formatted.index("OpenStax Curriculum Fact Block") < open_idx
    assert formatted.index("Narration vs. Visual Stage Rule") < open_idx
    inner = formatted[open_idx + len("<curriculum_facts>") : close_idx].strip()
    assert inner.startswith("[1] OpenStax Biology 2e — Cellular Respiration")
    summary_line = [ln for ln in inner.splitlines() if ln.startswith("- Summary: ")][0]
    assert 220 < len(summary_line) <= 550
    assert summary_line.endswith(".")
    assert not summary_line.endswith("...")
    assert "final overflow sentence" not in summary_line

    huge_sentence = " ".join(f"molecule{i}" for i in range(100)) + "."
    huge_chunk = SimpleNamespace(
        source_title="OpenStax Biology 2e",
        section_heading="Macromolecules",
        subject="biology",
        grade="11",
        content=huge_sentence,
    )
    formatted_huge = format_curriculum_context([huge_chunk])
    huge_summary = [ln for ln in formatted_huge.splitlines() if ln.startswith("- Summary: ")][0]
    assert len(huge_summary) <= 550
    assert huge_summary.endswith("...")
    assert not huge_summary.endswith(" ...")


def test_plan_lesson_schema_repair_retry_retains_extra_context() -> None:
    good_json = json.dumps(
        {
            "topic": "Cellular Respiration",
            "target_grade": "11",
            "scenes": [
                _sample_scene(1, "process_flow"),
                _sample_scene(2, "energy_stack"),
                _sample_scene(3, "two_panel_comparison"),
            ],
        }
    )
    calls: list[dict] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            content = "{broken json" if len(calls) % 2 == 1 else good_json
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(provider="gemini", base_url="https://example.invalid", api_key="k", model="coder-m")
    agent = ManimAgent(cfg, client=fake_client)

    fact_block = "<curriculum_facts>\n[1] OpenStax Biology 2e — Cellular Respiration\n</curriculum_facts>"
    plan = agent.plan_lesson(
        "Cellular Respiration",
        subject="biology",
        grade="11",
        extra_context=fact_block,
    )
    assert len(plan.scenes) == 3
    assert len(calls) == 2
    assert fact_block in calls[0]["messages"][1]["content"]
    retry_user = calls[1]["messages"][1]["content"]
    assert retry_user.startswith(fact_block)
    assert "Fix this JSON" in retry_user

    calls.clear()
    agent.plan_lesson("Cellular Respiration", subject="biology", grade="11", extra_context=None)
    assert len(calls) == 2
    assert calls[1]["messages"][1]["content"].startswith("Fix this JSON")
