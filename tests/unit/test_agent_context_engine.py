"""Unit tests for kindus_agent types and append-only KV-cache-safe ContextLedger."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

import schemas
from kindus_agent import (
    AgentBudget,
    ArtifactRef,
    COMPACTION_PINNED_FIELDS,
    CompactionCheckpoint,
    ContextLedger,
    LessonPlan,
    ReflexionNote,
    SharedContinuity,
    StyleGuide,
    ToolCallRequest,
    ToolObservation,
    canonicalize_tools,
    estimate_tokens,
)

pytestmark = pytest.mark.unit


def _sample_tools_order_a() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "render_scene_guarded",
                "description": "Render Manim scene with PRISM layout guard.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "scene_path": {"type": "string"},
                        "quality": {"type": "string"},
                    },
                    "required": ["scene_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_curriculum",
                "description": "Search OpenStax Hybrid RAG.",
                "parameters": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "subject": {"type": "string"},
                        "query": {"type": "string"},
                    },
                },
            },
        },
    ]


def _sample_tools_order_b() -> list[dict]:
    return [
        {
            "function": {
                "parameters": {
                    "properties": {
                        "query": {"type": "string"},
                        "subject": {"type": "string"},
                    },
                    "required": ["query"],
                    "type": "object",
                },
                "description": "Search OpenStax Hybrid RAG.",
                "name": "search_curriculum",
            },
            "type": "function",
        },
        {
            "function": {
                "description": "Render Manim scene with PRISM layout guard.",
                "name": "render_scene_guarded",
                "parameters": {
                    "required": ["scene_path"],
                    "properties": {
                        "quality": {"type": "string"},
                        "scene_path": {"type": "string"},
                    },
                    "type": "object",
                },
            },
            "type": "function",
        },
    ]


def _sample_artifact(artifact_id: str = "art_01", kind: str = "manim_source") -> ArtifactRef:
    return ArtifactRef(
        artifact_id=artifact_id,
        kind=kind,
        path=f"output/agent_runs/run_1/artifacts/{artifact_id}.py",
        sha256="a" * 64,
        summary="Draft scene script",
        byte_size=12_400,
    )


def _sample_checkpoint(epoch: int = 1) -> CompactionCheckpoint:
    return CompactionCheckpoint(
        goal_and_constraints={
            "topic": "Hooke's Law",
            "subject": "physics",
            "grade": "10",
            "remaining_steps": 9,
        },
        shared_continuity={
            "canonical_equations": ["F = -k x"],
            "axes_range": "x in [-4, 4]",
            "entity_roles": {"spring": "BLUE", "mass": "ORANGE"},
        },
        verified_artifacts=[_sample_artifact("scene1_mp4", kind="video_mp4")],
        open_work=["Render scene 2 and inspect contact sheet"],
        active_reflexions=[
            ReflexionNote(
                failure_kind="prism_overlap",
                root_cause="Spring label overlapped axis tick.",
                do_not_repeat="Do not place Force label below y=-1.5.",
                next_action="Anchor Force label above the block with buff=0.35.",
                step_index=3,
            )
        ],
        curriculum_facts=["OpenStax Physics Ch.16: Restoring force F = -kx."],
        epoch=epoch,
        compacted_turn_count=6,
    )


def test_derived_schemas_and_strict_type_contracts() -> None:
    assert StyleGuide is schemas.StyleGuide
    assert SharedContinuity is schemas.SharedContinuity
    assert LessonPlan is schemas.LessonPlan

    with pytest.raises(ValidationError):
        AgentBudget(max_steps=0)

    with pytest.raises(ValidationError):
        AgentBudget(working_context_tokens=-100)

    with pytest.raises(ValidationError):
        CompactionCheckpoint(
            goal_and_constraints={},
            shared_continuity={},
            verified_artifacts=[],
            open_work=[],
            active_reflexions=[],
            epoch=1,
            compacted_turn_count=0,
        )

    obs = ToolObservation(
        call_id="c1",
        tool_name="validate_scene_code",
        ok=True,
        summary="AST valid",
    )
    serialized = json.loads(obs.to_tool_message_content())
    assert serialized["call_id"] == "c1"
    assert "error_code" not in serialized


def test_deterministic_tool_schema_sorting_and_slot0_immutability() -> None:
    ledger_a = ContextLedger("You are Kindus.", _sample_tools_order_a())
    ledger_b = ContextLedger("You are Kindus.", _sample_tools_order_b())

    assert ledger_a.slot0_sha256 == ledger_b.slot0_sha256
    assert [t["function"]["name"] for t in ledger_a.tools] == [
        "render_scene_guarded",
        "search_curriculum",
    ]
    assert canonicalize_tools(_sample_tools_order_a()) == canonicalize_tools(_sample_tools_order_b())

    mutated = ledger_a.tools
    mutated.append({"type": "function", "function": {"name": "rogue"}})
    mutated[0]["function"]["name"] = "tampered"
    assert len(ledger_a.tools) == 2
    assert ledger_a.tools[0]["function"]["name"] == "render_scene_guarded"


def test_prefix_sha256_invariance_across_ten_appended_turns() -> None:
    ledger = ContextLedger("Static system prompt.", _sample_tools_order_a())
    ledger.set_bootstrap("Goal: Build scene 1 on Hooke's Law.")
    slot0_initial = ledger.slot0_sha256

    snapshots: list[tuple[int, str]] = []
    for turn in range(1, 11):
        msg_count_before = len(ledger.build_messages())
        snapshots.append((msg_count_before, ledger.prefix_sha256(msg_count_before)))

        call_id = f"call_{turn}"
        ledger.append_assistant_message(
            f"Step {turn}: calling tool.",
            tool_calls=[
                ToolCallRequest(
                    call_id=call_id,
                    name="search_curriculum",
                    arguments_json=json.dumps({"query": f"hooke law part {turn}"}),
                )
            ],
        )
        ledger.append_tool_observation(
            ToolObservation(
                call_id=call_id,
                tool_name="search_curriculum",
                ok=True,
                summary=f"Retrieved fact {turn}.",
                payload={"chunks": [f"Fact {turn}"]},
            )
        )

    assert ledger.slot0_sha256 == slot0_initial
    for count, expected_hash in snapshots:
        assert ledger.prefix_sha256(count) == expected_hash


def test_slot1_append_once_and_bootstrap_token_cap() -> None:
    ledger = ContextLedger(
        "Static system prompt.",
        _sample_tools_order_a(),
        bootstrap_max_tokens=120,
    )
    oversized_bootstrap = "Hooke's law restoring force F = -kx. " * 200
    assert estimate_tokens(oversized_bootstrap) > 120

    ledger.set_bootstrap(oversized_bootstrap)
    messages = ledger.build_messages()
    assert len(messages) == 2
    assert messages[1]["role"] == "user"
    assert estimate_tokens(messages[1]["content"]) <= 120
    assert "[truncated to bootstrap budget]" in messages[1]["content"]

    with pytest.raises(RuntimeError):
        ledger.set_bootstrap("Second bootstrap should fail.")


def test_slot4_budget_warning_appends_once_without_mutating_slot0() -> None:
    ledger = ContextLedger("Static system prompt.", _sample_tools_order_a())
    ledger.set_bootstrap("Goal: Explain projectile motion.")
    slot0_before = ledger.slot0_sha256
    prefix_len_before = len(ledger.build_messages())
    prefix_hash_before = ledger.prefix_sha256(prefix_len_before)

    assert ledger.maybe_append_budget_warning(0.74, "steps") is False
    assert len(ledger.build_messages()) == prefix_len_before

    assert ledger.maybe_append_budget_warning(0.75, "steps") is True
    assert ledger.maybe_append_budget_warning(0.90, "tokens") is False

    messages = ledger.build_messages()
    assert len(messages) == prefix_len_before + 1
    assert "75%" in messages[-1]["content"]
    assert ledger.slot0_sha256 == slot0_before
    assert ledger.prefix_sha256(prefix_len_before) == prefix_hash_before


def test_tier1_externalization_compacts_bulky_payloads_fast_with_artifact_refs() -> None:
    ledger = ContextLedger(
        "Static system prompt.",
        _sample_tools_order_a(),
        working_context_tokens=10_000,
        high_water_ratio=0.70,
        low_water_ratio=0.35,
        keep_recent_turns=2,
    )
    ledger.set_bootstrap("Goal: Build scene 1.")

    for turn in range(1, 5):
        call_id = f"bulky_{turn}"
        art = _sample_artifact(f"render_log_{turn}", kind="traceback")
        ledger.append_assistant_message(
            f"Rendering draft {turn}",
            tool_calls=[
                ToolCallRequest(
                    call_id=call_id,
                    name="render_scene_guarded",
                    arguments_json=json.dumps({"scene_path": f"scene_{turn}.py"}),
                )
            ],
        )
        ledger.append_tool_observation(
            ToolObservation(
                call_id=call_id,
                tool_name="render_scene_guarded",
                ok=False,
                summary=f"PRISM violation on draft {turn}.",
                error_code="prism_overlap",
                payload={"raw_log": "X" * 11_000},
                artifacts=[art],
            )
        )

    for turn in range(5, 7):
        call_id = f"recent_{turn}"
        ledger.append_assistant_message(
            f"Verifying draft {turn}",
            tool_calls=[
                ToolCallRequest(
                    call_id=call_id,
                    name="render_scene_guarded",
                    arguments_json=json.dumps({"scene_path": f"scene_{turn}.py"}),
                )
            ],
        )
        ledger.append_tool_observation(
            ToolObservation(
                call_id=call_id,
                tool_name="render_scene_guarded",
                ok=True,
                summary=f"Clean render {turn}.",
                payload={"prism_total": 0},
            )
        )

    assert ledger.needs_compaction() is True
    result = ledger.compact(_sample_checkpoint())

    assert result.tier_used == "tier1"
    assert result.elapsed_ms < 50.0
    assert result.externalized_count == 4
    assert result.tokens_after <= int(10_000 * 0.35)
    assert ledger.needs_compaction() is False

    messages = ledger.build_messages()
    tool_messages = [m for m in messages if m["role"] == "tool"]
    assert len(tool_messages) == 6
    first_externalized = json.loads(tool_messages[0]["content"])
    assert first_externalized["externalized"] is True
    assert "payload" not in first_externalized
    assert first_externalized["artifacts"][0]["artifact_id"] == "render_log_1"
    assert first_externalized["artifacts"][0]["path"].endswith("render_log_1.py")

    recent_obs = json.loads(tool_messages[-1]["content"])
    assert recent_obs["payload"] == {"prism_total": 0}


def test_hysteresis_prevents_consecutive_compactions() -> None:
    ledger = ContextLedger(
        "Static system prompt.",
        _sample_tools_order_a(),
        working_context_tokens=4_000,
        high_water_ratio=0.70,
        low_water_ratio=0.35,
        keep_recent_turns=2,
    )
    ledger.set_bootstrap("Goal: Explain Boyle's Law.")

    assert ledger.needs_compaction() is False
    noop = ledger.compact(_sample_checkpoint())
    assert noop.tier_used == "none"

    for turn in range(1, 14):
        call_id = f"c_{turn}"
        ledger.append_assistant_message(
            f"Reasoning step {turn}: " + ("analysis " * 45),
            tool_calls=[
                ToolCallRequest(
                    call_id=call_id,
                    name="search_curriculum",
                    arguments_json=json.dumps({"query": f"boyle law {turn}"}),
                )
            ],
        )
        ledger.append_tool_observation(
            ToolObservation(
                call_id=call_id,
                tool_name="search_curriculum",
                ok=True,
                summary=f"Summary {turn}: " + ("pressure volume inverse " * 25),
            )
        )

    assert ledger.needs_compaction() is True
    res = ledger.compact(_sample_checkpoint())
    assert res.tier_used == "tier2"
    assert res.tokens_after <= int(4_000 * 0.35)
    assert ledger.needs_compaction() is False

    second = ledger.compact(_sample_checkpoint(epoch=2))
    assert second.tier_used == "none"


def test_forced_tier2_preserves_all_six_pinned_fields_and_recent_turns() -> None:
    ledger = ContextLedger(
        "Static system prompt.",
        _sample_tools_order_a(),
        working_context_tokens=8_000,
        keep_recent_turns=2,
    )
    ledger.set_bootstrap("Initial bootstrap message.")
    slot0_before = ledger.slot0_sha256

    for turn in range(1, 6):
        call_id = f"turn_{turn}"
        ledger.append_assistant_message(
            f"Assistant turn {turn}",
            tool_calls=[
                ToolCallRequest(
                    call_id=call_id,
                    name="search_curriculum",
                    arguments_json=json.dumps({"query": f"q{turn}"}),
                )
            ],
        )
        ledger.append_tool_observation(
            ToolObservation(
                call_id=call_id,
                tool_name="search_curriculum",
                ok=True,
                summary=f"Result {turn}",
            )
        )

    assert ledger.maybe_append_budget_warning(0.80, "steps") is True

    checkpoint = _sample_checkpoint(epoch=1)
    result = ledger.compact(checkpoint, force_epoch=True)

    assert result.tier_used == "tier2"
    assert result.epoch == 1
    assert result.dropped_pinned_fields == []
    assert ledger.slot0_sha256 == slot0_before
    assert ledger.epoch == 1

    messages = ledger.build_messages()
    assert messages[0] == {"role": "system", "content": "Static system prompt."}
    assert messages[1]["role"] == "user"
    header, json_body = messages[1]["content"].split("\n", 1)
    assert "[COMPACTION_CHECKPOINT epoch=1]" in header
    parsed_cp = json.loads(json_body)
    for pinned_field in COMPACTION_PINNED_FIELDS:
        assert pinned_field in parsed_cp
    assert parsed_cp["shared_continuity"]["canonical_equations"] == ["F = -k x"]
    assert parsed_cp["active_reflexions"][0]["do_not_repeat"] == (
        "Do not place Force label below y=-1.5."
    )
    assert parsed_cp["curriculum_facts"] == ["OpenStax Physics Ch.16: Restoring force F = -kx."]

    kept_assistant_msgs = [m["content"] for m in messages[2:] if m["role"] == "assistant"]
    assert kept_assistant_msgs == ["Assistant turn 4", "Assistant turn 5"]

    assert ledger.maybe_append_budget_warning(0.82, "tokens") is True


def test_ephemeral_images_retire_cleanly_without_breaking_prefix_hash() -> None:
    ledger = ContextLedger("Static system prompt.", _sample_tools_order_a())
    ledger.set_bootstrap("Goal: Inspect keyframes.")
    ledger.append_assistant_message(
        "Extracting contact sheet.",
        tool_calls=[
            ToolCallRequest(
                call_id="cs_1",
                name="extract_contact_sheet",
                arguments_json="{}",
            )
        ],
    )
    sheet_art = _sample_artifact("contact_sheet_1", kind="contact_sheet_png")
    fake_data_url = "data:image/png;base64," + ("A" * 4_000)

    ledger.append_tool_observation(
        ToolObservation(
            call_id="cs_1",
            tool_name="extract_contact_sheet",
            ok=True,
            summary="Extracted 6 keyframes.",
            artifacts=[sheet_art],
        ),
        image_data_url=fake_data_url,
    )

    with_image = ledger.build_messages()
    assert any(fake_data_url in json.dumps(m) for m in with_image)
    non_ephemeral_count = len(with_image) - 1
    prefix_before_retire = ledger.prefix_sha256(non_ephemeral_count)

    retired = ledger.retire_ephemeral_images()
    assert [a.artifact_id for a in retired] == ["contact_sheet_1"]

    after_retire = ledger.build_messages()
    assert len(after_retire) == non_ephemeral_count
    assert not any(fake_data_url in json.dumps(m) for m in after_retire)
    assert ledger.prefix_sha256(non_ephemeral_count) == prefix_before_retire

    ledger.attach_ephemeral_image(sheet_art, fake_data_url)
    assert any(fake_data_url in json.dumps(m) for m in ledger.build_messages())
    ledger.compact(_sample_checkpoint(), force_epoch=True)
    assert not any(fake_data_url in json.dumps(m) for m in ledger.build_messages())
