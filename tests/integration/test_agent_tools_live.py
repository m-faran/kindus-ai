"""Live integration test exercising the full sandboxed PR-02 tool chain end-to-end."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import video_stitcher
from kindus_agent.tools import RunSandbox, build_default_tool_registry
from kindus_agent.types import ToolCallRequest, ToolObservation

pytestmark = [pytest.mark.manim, pytest.mark.ffmpeg, pytest.mark.tts]


def _dispatch(
    registry,
    name: str,
    args: dict,
    call_id: str,
    observations: list[ToolObservation],
) -> ToolObservation:
    obs = registry.dispatch(
        ToolCallRequest(
            call_id=call_id,
            name=name,
            arguments_json=json.dumps(args),
        )
    )
    observations.append(obs)
    return obs


def test_live_sandboxed_tool_chain_end_to_end(tmp_path: Path) -> None:
    run_id = "pr02_live_chain"
    sandbox = RunSandbox(run_id, base_dir=tmp_path)
    registry = build_default_tool_registry(sandbox)
    observations: list[ToolObservation] = []

    compile_obs = _dispatch(
        registry,
        "compile_axes_plot",
        {
            "spec": {
                "title": "Quadratic Vertex Form",
                "x_range": [-1, 5, 1],
                "y_range": [0, 10, 2],
                "x_label": "x",
                "y_label": "f(x)",
                "x_ticks": [0, 2, 4],
                "y_ticks": [2, 4, 8],
                "curves": [
                    {
                        "expr": "(x - 2)**2 + 1",
                        "label": "f(x)",
                        "color": "YELLOW",
                    }
                ],
                "points_on_curve": [
                    {
                        "curve_index": 0,
                        "x": 2.0,
                        "label": "Vertex (2, 1)",
                        "color": "ORANGE",
                    }
                ],
                "equation_box": "f(x) = (x - 2)^2 + 1",
                "captions": [
                    "The vertex at (2, 1) marks the minimum of the parabola."
                ],
            },
            "target_duration_seconds": 5.0,
            "output_name": "quadratic_vertex.py",
        },
        call_id="step_1_compile",
        observations=observations,
    )
    assert compile_obs.ok is True, compile_obs.summary
    script_path = compile_obs.payload["artifact_path"]

    validate_obs = _dispatch(
        registry,
        "validate_scene_code",
        {"artifact_path": script_path},
        call_id="step_2_validate",
        observations=observations,
    )
    assert validate_obs.ok is True, validate_obs.summary
    assert validate_obs.payload["valid"] is True
    assert validate_obs.payload["errors"] == []

    render_obs = _dispatch(
        registry,
        "render_scene_guarded",
        {
            "artifact_path": script_path,
            "scene_label": "quadratic_vertex",
            "background_color": "#0F172A",
            "font_family": "DejaVu Sans",
            "scene_badge": "1 / 1",
            "timeout_seconds": 120,
        },
        call_id="step_3_render",
        observations=observations,
    )
    assert render_obs.ok is True, render_obs.summary
    assert render_obs.payload["exit_code"] == 0
    assert render_obs.payload["violations"] == []
    assert render_obs.payload["prism_counts"]["total"] == 0
    rendered_video_path = render_obs.payload["video_path"]
    hold_intervals = render_obs.payload["hold_intervals"]

    sheet_obs = _dispatch(
        registry,
        "extract_contact_sheet",
        {
            "video_path": rendered_video_path,
            "output_name": "quadratic_vertex_sheet.png",
            "single_scene": True,
            "hold_intervals": hold_intervals,
        },
        call_id="step_4_contact_sheet",
        observations=observations,
    )
    assert sheet_obs.ok is True, sheet_obs.summary
    sheet_file = sandbox.resolve_path(sheet_obs.payload["contact_sheet_path"])
    assert sheet_file.exists() and sheet_file.stat().st_size > 1_000

    audio_obs = _dispatch(
        registry,
        "synthesize_audio",
        {
            "narration_text": (
                "The parabola f of x equals x minus two squared plus one reaches its "
                "minimum value at the vertex two comma one."
            ),
            "output_name": "quadratic_vertex.wav",
        },
        call_id="step_5_tts",
        observations=observations,
    )
    assert audio_obs.ok is True, audio_obs.summary
    assert audio_obs.payload["duration_seconds"] > 0.5
    audio_path = audio_obs.payload["audio_path"]

    mux_obs = _dispatch(
        registry,
        "mux_scene_audio",
        {
            "video_path": rendered_video_path,
            "audio_path": audio_path,
            "output_name": "quadratic_vertex_muxed.mp4",
        },
        call_id="step_6_mux",
        observations=observations,
    )
    assert mux_obs.ok is True, mux_obs.summary
    muxed_video_path = mux_obs.payload["video_path"]

    stitch_obs = _dispatch(
        registry,
        "stitch_lesson",
        {
            "scene_paths": [muxed_video_path],
            "output_name": "quadratic_vertex_lesson.mp4",
            "has_audio": True,
        },
        call_id="step_7_stitch",
        observations=observations,
    )
    assert stitch_obs.ok is True, stitch_obs.summary

    stitched_file = sandbox.resolve_path(stitch_obs.payload["video_path"])
    assert stitched_file.exists() and stitched_file.stat().st_size > 10_000

    streams = video_stitcher.probe_media_streams(stitched_file)
    assert streams["video"] is not None
    assert streams["audio"] is not None
    assert streams["video"]["codec_name"] == "h264"
    assert streams["video"]["pix_fmt"] == "yuv420p"
    assert int(streams["video"]["width"]) == 854
    assert int(streams["video"]["height"]) == 480
    assert streams["audio"]["codec_name"] == "aac"
    assert int(streams["audio"]["sample_rate"]) == 24000
    assert int(streams["audio"]["channels"]) == 1

    for obs in observations:
        serialized = obs.to_tool_message_content()
        assert len(serialized) < 2_500, f"{obs.tool_name} exceeded 2500 chars: {len(serialized)}"
        assert len(serialized.encode("utf-8")) < 4_096, (
            f"{obs.tool_name} exceeded 4096 bytes: {len(serialized.encode('utf-8'))}"
        )

    assert not (Path("output") / "agent_runs" / run_id).exists()
