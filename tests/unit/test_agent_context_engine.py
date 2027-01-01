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


def test_tier2_caps_oversized_checkpoint_slot1_within_low_water() -> None:
    working_context = 16_000
    low_water = int(working_context * 0.35)
    bootstrap_max = 2_000
    slot1_budget = min(bootstrap_max, max(256, low_water // 2))

    ledger = ContextLedger(
        "Static system prompt.",
        _sample_tools_order_a(),
        working_context_tokens=working_context,
        high_water_ratio=0.70,
        low_water_ratio=0.35,
        keep_recent_turns=2,
        bootstrap_max_tokens=bootstrap_max,
    )
    ledger.set_bootstrap("Initial bootstrap.")

    for turn in range(1, 5):
        call_id = f"c_{turn}"
        ledger.append_assistant_message(
            f"Step {turn}",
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
                summary=f"Retrieved {turn}",
            )
        )

    beats = [
        {
            "beat_index": idx,
            "duration_seconds": dur,
            "narration_segment": f"Beat {idx} narration explaining Hooke's law spring force. " * 12,
            "visual_action": f"Beat {idx} animates spring compression and force vector. " * 12,
        }
        for idx, dur in enumerate([6.0, 6.5, 5.5, 6.5], start=1)
    ]

    oversized_checkpoint = CompactionCheckpoint(
        goal_and_constraints={
            "topic": "Hooke's Law",
            "subject": "physics",
            "target_duration_seconds": 24.5,
            "beats": beats,
            "visual_instructions": ("Draw a spring-mass oscillator with labeled restoring force. " * 60),
            "narration_script": ("When a spring is stretched by displacement x, F equals -kx. " * 60),
            "caption_summary": ("Hooke's law linear restoring force summary. " * 40),
        },
        shared_continuity={
            "canonical_equations": ["F = -k x", "U = 1/2 k x^2"],
            "axes_range": "x in [-4, 4]",
            "color_notes": ("Keep spring BLUE and force vector RED across all scenes. " * 40),
        },
        verified_artifacts=[
            ArtifactRef(
                artifact_id=f"art_{i:02d}",
                kind="manim_source",
                path=f"output/agent_runs/run_1/artifacts/art_{i:02d}.py",
                sha256="b" * 64,
                summary=f"Artifact {i} detailed build report: " + ("layout verified cleanly " * 25),
                byte_size=14_000 + i,
            )
            for i in range(12)
        ],
        open_work=[f"Verify beat {i} timing and PRISM bounding boxes" for i in range(1, 5)],
        active_reflexions=[
            ReflexionNote(
                failure_kind=f"prism_overlap_{i}",
                root_cause=f"Attempt {i} label collided with spring coil. " * 10,
                do_not_repeat=f"Do not place label at y=-1.{i} near tick marks. " * 10,
                next_action=f"Shift label above mass block with buff=0.35 on try {i}. " * 10,
                step_index=i,
            )
            for i in range(10)
        ],
        curriculum_facts=[
            f"OpenStax Ch.16 Fact {i}: " + ("The restoring force of an ideal spring is F = -kx. " * 25)
            for i in range(12)
        ],
        epoch=1,
        compacted_turn_count=4,
    )

    res = ledger.compact(oversized_checkpoint, force_epoch=True)

    assert res.tier_used == "tier2"
    assert res.dropped_pinned_fields == []
    assert res.tokens_after <= low_water
    assert ledger.needs_compaction() is False
    assert res.elapsed_ms < 50.0

    messages = ledger.build_messages()
    header, json_body = messages[1]["content"].split("\n", 1)
    assert header == "[COMPACTION_CHECKPOINT epoch=1]"
    assert estimate_tokens(messages[1]["content"]) <= slot1_budget

    parsed = json.loads(json_body)
    for pinned_field in COMPACTION_PINNED_FIELDS:
        assert pinned_field in parsed
    assert parsed["goal_and_constraints"]["target_duration_seconds"] == 24.5
    assert [b["duration_seconds"] for b in parsed["goal_and_constraints"]["beats"]] == [
        6.0,
        6.5,
        5.5,
        6.5,
    ]


def test_fit_checkpoint_payload_respects_priority_and_tight_budget() -> None:
    from kindus_agent.context_engine import _canonical_json, _fit_checkpoint_payload

    cp = _sample_checkpoint(epoch=1).model_dump(mode="json")
    cp["curriculum_facts"] = [f"Fact {i}: " + ("restoring force " * 80) for i in range(6)]
    snapshot = json.dumps(cp, sort_keys=True)

    fitted = _fit_checkpoint_payload(cp, max_tokens=400)
    assert json.dumps(cp, sort_keys=True) == snapshot
    assert estimate_tokens(_canonical_json(fitted)) <= 400
    for pinned_field in COMPACTION_PINNED_FIELDS:
        assert pinned_field in fitted
    assert fitted["verified_artifacts"] == cp["verified_artifacts"]
    assert fitted["active_reflexions"] == cp["active_reflexions"]
    assert fitted["goal_and_constraints"] == cp["goal_and_constraints"]

    tight_cp = _sample_checkpoint(epoch=2).model_dump(mode="json")
    tight_cp["goal_and_constraints"]["extra_notes"] = "Z" * 10_000
    tight_cp["shared_continuity"]["verbose_log"] = "Y" * 10_000
    tight_fitted = _fit_checkpoint_payload(tight_cp, max_tokens=256)
    assert estimate_tokens(_canonical_json(tight_fitted)) <= 256
    for pinned_field in COMPACTION_PINNED_FIELDS:
        assert pinned_field in tight_fitted


def test_tier2_preserves_long_paths_and_ids_while_pruning_non_protected_and_continuity_first() -> None:
    long_video_1 = "artifacts/workers/scene_01/artifacts/scene_01_isothermal_muxed_final.mp4"
    long_video_2 = "artifacts/workers/scene_02/artifacts/scene_02_hyperbola_muxed_final.mp4"
    long_stitched = "artifacts/lessons/run_2027_boyles_law/lesson_stitched_h264_final.mp4"
    long_run_id = "run_2027_boyles_law_experiment_0123456789"
    long_scene_label = "scene_02_isothermal_pressure_volume_curve"
    assert len(long_video_1) > 32
    assert len(long_video_2) > 32
    assert len(long_stitched) > 32
    assert len(long_run_id) > 32
    assert len(long_scene_label) > 32

    ledger = ContextLedger(
        "Static system prompt.",
        _sample_tools_order_a(),
        working_context_tokens=1_600,
        high_water_ratio=0.70,
        low_water_ratio=0.35,
        keep_recent_turns=1,
        bootstrap_max_tokens=300,
    )
    ledger.set_bootstrap("Initial bootstrap.")

    checkpoint = CompactionCheckpoint(
        goal_and_constraints={
            "run_id": long_run_id,
            "topic": "Boyle's Law",
            "subject": "chemistry",
            "scene_label": long_scene_label,
            "planned_scene_numbers": [1, 2],
            "latest_stitched_path": long_stitched,
            "completed_scenes": [
                {
                    "scene_number": 1,
                    "status": "completed",
                    "video_path": long_video_1,
                    "summary": "Rendered gas cylinder compression with zero PRISM issues.",
                },
                {
                    "scene_number": 2,
                    "status": "completed",
                    "video_path": long_video_2,
                    "summary": "Rendered isothermal hyperbola with synchronized beat narration.",
                },
            ],
            "planned_specs": [
                {"scene_number": i, "notes": "Verbose non-protected spec detail. " * 20}
                for i in range(1, 5)
            ],
            "extra_scratchpad": "N" * 4_000,
        },
        shared_continuity={
            "canonical_equations": ["P_1 V_1 = P_2 V_2"],
            "verbose_continuity_notes": "C" * 4_000,
        },
        verified_artifacts=[],
        open_work=["Call finish_lesson with stitched video_path"],
        active_reflexions=[],
        curriculum_facts=[],
        epoch=1,
        compacted_turn_count=3,
    )

    res = ledger.compact(checkpoint, force_epoch=True)
    assert res.tier_used == "tier2"
    assert res.dropped_pinned_fields == []

    slot1 = ledger.build_messages()[1]["content"]
    _, json_body = slot1.split("\n", 1)
    parsed = json.loads(json_body)
    gac = parsed["goal_and_constraints"]

    assert gac["run_id"] == long_run_id
    assert gac["scene_label"] == long_scene_label
    assert gac["latest_stitched_path"] == long_stitched
    assert [s["video_path"] for s in gac["completed_scenes"]] == [long_video_1, long_video_2]
    assert "extra_scratchpad" not in gac
    assert "planned_specs" not in gac
    assert "verbose_continuity_notes" not in parsed["shared_continuity"]

