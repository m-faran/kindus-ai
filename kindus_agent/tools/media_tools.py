"""Sandboxed media tools wrapping contact sheets, Visual QA, Kokoro TTS, and FFmpeg."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

import tts
import video_stitcher
import visual_qa
from kindus_agent.tools.registry import RunSandbox, ToolRegistry
from kindus_agent.types import ArtifactRef, ToolObservation


class ExtractContactSheetArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_path: str
    output_name: str = "contact_sheet.png"
    single_scene: bool = True
    hold_intervals: list[list[float]] | None = None
    scene_durations: list[float] | None = None


class InspectKeyframesVqaArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_path: str
    topic: str
    contact_sheet_path: str | None = None
    single_scene: bool = True
    hold_intervals: list[list[float]] | None = None
    scene_durations: list[float] | None = None
    model: str | None = None


class SynthesizeAudioArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    narration_text: str = Field(min_length=1)
    output_name: str = "scene_audio.wav"
    voice: str | None = None
    speed: float | None = Field(default=None, gt=0.25, le=2.5)


class MuxSceneAudioArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_path: str
    audio_path: str
    output_name: str = "scene_muxed.mp4"
    tail_pad_seconds: float = Field(default=0.35, ge=0.0, le=5.0)


class StitchLessonArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_paths: list[str] = Field(min_length=1)
    output_name: str = "lesson.mp4"
    has_audio: bool = False


def _to_hold_tuples(
    hold_intervals: list[list[float]] | None,
) -> list[tuple[float, float]] | None:
    if hold_intervals is None:
        return None
    tuples: list[tuple[float, float]] = []
    for pair in hold_intervals:
        if len(pair) != 2:
            raise ValueError(f"Each hold interval must have exactly 2 floats, got: {pair!r}")
        lo, hi = float(pair[0]), float(pair[1])
        if hi > lo:
            tuples.append((lo, hi))
    return tuples


def _compact_video_stream(stream: dict[str, Any] | None) -> dict[str, Any] | None:
    if not stream:
        return None
    return {
        "codec_name": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": stream.get("width"),
        "height": stream.get("height"),
        "duration": stream.get("duration"),
        "r_frame_rate": stream.get("r_frame_rate"),
    }


def _compact_audio_stream(stream: dict[str, Any] | None) -> dict[str, Any] | None:
    if not stream:
        return None
    return {
        "codec_name": stream.get("codec_name"),
        "sample_rate": stream.get("sample_rate"),
        "channels": stream.get("channels"),
        "duration": stream.get("duration"),
    }


def _handle_extract_contact_sheet(
    args: ExtractContactSheetArgs,
    sandbox: RunSandbox,
) -> ToolObservation:
    video = sandbox.resolve_path(args.video_path)
    if not video.exists() or not video.is_file():
        return ToolObservation(
            call_id="",
            tool_name="extract_contact_sheet",
            ok=False,
            error_code="file_not_found",
            summary=f"Video file not found: {args.video_path}",
        )

    out_png = sandbox.resolve_artifact_path(args.output_name)
    holds = _to_hold_tuples(args.hold_intervals)
    visual_qa.extract_contact_sheet(
        video,
        out_png,
        scene_durations=args.scene_durations,
        single_scene=args.single_scene,
        hold_intervals=holds,
    )
    artifact = sandbox.register_existing_artifact(
        "contact_sheet_png",
        out_png,
        summary=f"2x2 keyframe contact sheet for {video.name}",
    )
    return ToolObservation(
        call_id="",
        tool_name="extract_contact_sheet",
        ok=True,
        summary=f"Extracted contact sheet to {artifact.path}.",
        payload={
            "contact_sheet_path": artifact.path,
            "video_path": sandbox.relative_path(video),
            "single_scene": args.single_scene,
        },
        artifacts=[artifact],
    )


def run_keyframe_vqa(
    video: Path,
    sandbox: RunSandbox,
    *,
    topic: str,
    vqa_client: Any | None = None,
    contact_sheet_path: Path | None = None,
    scene_durations: list[float] | None = None,
    single_scene: bool = True,
    hold_intervals: list[tuple[float, float]] | None = None,
    model: str | None = None,
) -> tuple[dict[str, Any], list[ArtifactRef], str]:
    artifacts: list[ArtifactRef] = []
    rel_sheet: str | None = None
    try:
        result = visual_qa.inspect_video_keyframes(
            video,
            topic=topic,
            model=model,
            client=vqa_client,
            contact_sheet_path=contact_sheet_path,
            scene_durations=scene_durations,
            single_scene=single_scene,
            hold_intervals=hold_intervals,
        )
    except (RuntimeError, OSError, TimeoutError, ValueError) as exc:
        if contact_sheet_path is not None and contact_sheet_path.exists():
            sheet_ref = sandbox.register_existing_artifact(
                "contact_sheet_png",
                contact_sheet_path,
                summary=f"Visual QA contact sheet for {video.name}",
            )
            artifacts.append(sheet_ref)
            rel_sheet = sheet_ref.path
        payload = {
            "passed": None,
            "error": str(exc),
            "issues": [],
            "suggested_fix": "",
            "contact_sheet_path": rel_sheet,
            "skipped_reason": f"Visual QA error: {exc}",
        }
        summary = f"Visual QA skipped for '{video.name}': {exc}"
        return payload, artifacts, summary

    if contact_sheet_path is not None and contact_sheet_path.exists():
        sheet_ref = sandbox.register_existing_artifact(
            "contact_sheet_png",
            contact_sheet_path,
            summary=f"Visual QA contact sheet for {video.name}",
        )
        artifacts.append(sheet_ref)
        rel_sheet = sheet_ref.path

    payload = {
        "passed": result.passed,
        "issues": list(result.issues)[:10],
        "suggested_fix": result.suggested_fix,
        "contact_sheet_path": rel_sheet,
        "skipped_reason": result.skipped_reason,
    }
    if result.passed is True:
        summary = f"Visual QA passed for '{video.name}'."
    elif result.passed is False:
        first_issue = result.issues[0] if result.issues else "layout defect detected"
        summary = f"Visual QA failed for '{video.name}': {first_issue}"
    else:
        summary = f"Visual QA skipped for '{video.name}': {result.skipped_reason or 'unavailable'}"
    return payload, artifacts, summary


def _make_inspect_keyframes_handler(vqa_client: Any | None):
    def _handle_inspect_keyframes_vqa(
        args: InspectKeyframesVqaArgs,
        sandbox: RunSandbox,
    ) -> ToolObservation:
        video = sandbox.resolve_path(args.video_path)
        if not video.exists() or not video.is_file():
            return ToolObservation(
                call_id="",
                tool_name="inspect_keyframes_vqa",
                ok=False,
                error_code="file_not_found",
                summary=f"Video file not found: {args.video_path}",
            )

        sheet_path: Path | None = None
        if args.contact_sheet_path is not None:
            sheet_path = sandbox.resolve_path(args.contact_sheet_path)

        holds = _to_hold_tuples(args.hold_intervals)
        payload, artifacts, summary = run_keyframe_vqa(
            video,
            sandbox,
            topic=args.topic,
            vqa_client=vqa_client,
            contact_sheet_path=sheet_path,
            scene_durations=args.scene_durations,
            single_scene=args.single_scene,
            hold_intervals=holds,
            model=args.model,
        )

        return ToolObservation(
            call_id="",
            tool_name="inspect_keyframes_vqa",
            ok=True,
            summary=summary,
            payload=payload,
            artifacts=artifacts,
        )

    return _handle_inspect_keyframes_vqa


def _handle_synthesize_audio(
    args: SynthesizeAudioArgs,
    sandbox: RunSandbox,
) -> ToolObservation:
    out_wav = sandbox.resolve_artifact_path(args.output_name)
    duration = tts.synthesize_scene_audio(
        args.narration_text,
        out_wav,
        voice=args.voice,
        speed=args.speed,
    )
    artifact = sandbox.register_existing_artifact(
        "audio_wav",
        out_wav,
        summary=f"Kokoro TTS narration WAV ({duration:.2f}s)",
    )
    return ToolObservation(
        call_id="",
        tool_name="synthesize_audio",
        ok=True,
        summary=f"Synthesized {duration:.2f}s WAV audio at {artifact.path}.",
        payload={
            "audio_path": artifact.path,
            "duration_seconds": duration,
            "voice": args.voice,
        },
        artifacts=[artifact],
    )


def _handle_mux_scene_audio(
    args: MuxSceneAudioArgs,
    sandbox: RunSandbox,
) -> ToolObservation:
    video = sandbox.resolve_path(args.video_path)
    audio = sandbox.resolve_path(args.audio_path)
    if not video.exists() or not video.is_file():
        return ToolObservation(
            call_id="",
            tool_name="mux_scene_audio",
            ok=False,
            error_code="file_not_found",
            summary=f"Video file not found: {args.video_path}",
        )
    if not audio.exists() or not audio.is_file():
        return ToolObservation(
            call_id="",
            tool_name="mux_scene_audio",
            ok=False,
            error_code="file_not_found",
            summary=f"Audio file not found: {args.audio_path}",
        )

    out_mp4 = sandbox.resolve_artifact_path(args.output_name)
    streams = video_stitcher.mux_scene_audio(
        video,
        audio,
        out_mp4,
        tail_pad_seconds=args.tail_pad_seconds,
    )
    compact_v = _compact_video_stream(streams.get("video"))
    compact_a = _compact_audio_stream(streams.get("audio"))
    dur = compact_v.get("duration") if compact_v else None
    artifact = sandbox.register_existing_artifact(
        "video_mp4",
        out_mp4,
        summary=f"Muxed scene MP4 ({dur}s)" if dur else "Muxed scene MP4",
    )
    return ToolObservation(
        call_id="",
        tool_name="mux_scene_audio",
        ok=True,
        summary=f"Muxed video and audio into {artifact.path}.",
        payload={
            "video_path": artifact.path,
            "video": compact_v,
            "audio": compact_a,
        },
        artifacts=[artifact],
    )


def _handle_stitch_lesson(
    args: StitchLessonArgs,
    sandbox: RunSandbox,
) -> ToolObservation:
    resolved_scenes: list[Path] = []
    for raw_scene in args.scene_paths:
        scene_path = sandbox.resolve_path(raw_scene)
        if not scene_path.exists() or not scene_path.is_file():
            return ToolObservation(
                call_id="",
                tool_name="stitch_lesson",
                ok=False,
                error_code="file_not_found",
                summary=f"Scene MP4 not found: {raw_scene}",
            )
        resolved_scenes.append(scene_path)

    out_mp4 = sandbox.resolve_artifact_path(args.output_name)
    stitch_info = video_stitcher.stitch_videos(
        resolved_scenes,
        out_mp4,
        has_audio=args.has_audio,
    )
    streams = video_stitcher.probe_media_streams(out_mp4)
    compact_v = _compact_video_stream(streams.get("video"))
    compact_a = _compact_audio_stream(streams.get("audio"))
    artifact = sandbox.register_existing_artifact(
        "video_mp4",
        out_mp4,
        summary=f"Stitched lesson MP4 ({len(resolved_scenes)} scene(s))",
    )
    return ToolObservation(
        call_id="",
        tool_name="stitch_lesson",
        ok=True,
        summary=f"Stitched {len(resolved_scenes)} scene(s) into {artifact.path}.",
        payload={
            "video_path": artifact.path,
            "scene_count": len(resolved_scenes),
            "has_audio": args.has_audio,
            "probe": stitch_info,
            "video": compact_v,
            "audio": compact_a,
        },
        artifacts=[artifact],
    )


def register_media_tools(
    registry: ToolRegistry,
    *,
    vqa_client: Any | None = None,
) -> None:
    registry.register(
        name="extract_contact_sheet",
        description="Extract a 2x2 steady-hold keyframe contact sheet PNG from a sandbox MP4.",
        args_model=ExtractContactSheetArgs,
        handler=_handle_extract_contact_sheet,
    )
    registry.register(
        name="inspect_keyframes_vqa",
        description="Run multimodal Visual QA on 4 steady keyframes of a sandbox MP4.",
        args_model=InspectKeyframesVqaArgs,
        handler=_make_inspect_keyframes_handler(vqa_client),
    )
    registry.register(
        name="synthesize_audio",
        description="Synthesize English narration WAV audio with local Kokoro ONNX inside the sandbox.",
        args_model=SynthesizeAudioArgs,
        handler=_handle_synthesize_audio,
    )
    registry.register(
        name="mux_scene_audio",
        description="Mux a sandbox scene MP4 with its WAV narration without audio drift.",
        args_model=MuxSceneAudioArgs,
        handler=_handle_mux_scene_audio,
    )
    registry.register(
        name="stitch_lesson",
        description="Concatenate sandbox scene MP4 clips into a single H.264/yuv420p lesson MP4.",
        args_model=StitchLessonArgs,
        handler=_handle_stitch_lesson,
    )


__all__ = [
    "ExtractContactSheetArgs",
    "InspectKeyframesVqaArgs",
    "MuxSceneAudioArgs",
    "StitchLessonArgs",
    "SynthesizeAudioArgs",
    "register_media_tools",
    "run_keyframe_vqa",
]
