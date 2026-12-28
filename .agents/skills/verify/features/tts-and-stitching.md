# Voiceover TTS & Audio-Video Stitching

Voiceover TTS & Audio-Video Stitching converts math, trig, and chemistry narration scripts into spoken English, synthesizes 24 kHz WAV clips offline via local Kokoro ONNX, pads video/audio streams with FFmpeg `tpad`/`apad` for zero-drift alignment, and concatenates scenes into a single browser-ready `yuv420p` + `aac` MP4.

## Sub-features

- `tts-speech-clean` expands trig powers (`sin²(`, `cos²(`, `tan²(`), chemical ions/electrons (`Ca²⁺`, `Cl⁻`, `e⁻`), subscripts (`CaCl₂`), contextual reaction arrows (`→` as `"yields"` vs `"approaches"`), and math symbols into clean English without stray spaces inside parentheses.
- `tts-synthesize` generates a valid non-empty 24 kHz WAV clip using local Kokoro ONNX models with zero API rate limits.
- `stitch-beat-audio` assembles per-beat WAV clips at Manim-recorded beat timestamps via `video_stitcher.assemble_beat_audio` using FFmpeg `adelay`, `amix`, and `apad` with `tail_pad_seconds=0.30` for the agentic `LessonOrchestrator` beat-sync path.
- `stitch-zero-drift-mux` aligns video duration to audio duration (`tpad=stop_mode=clone` and `apad=whole_dur=...`) so narration never clips. In the agentic `LessonOrchestrator` beat-sync path, `mux_scene_audio` receives `tail_pad_seconds=0.0` after `assemble_beat_audio` adds tail padding.
- `stitch-concat` concatenates multiple muxed scene clips into one `+faststart` H.264/AAC MP4 and records post-mux `scene_durations` in `lesson_runner.py` (`_probe_clip_duration`).
- `qa-scene-aware-sheet` extracts 4 steady keyframes into a 1280x720 2x2 contact sheet via `visual_qa.extract_contact_sheet(..., scene_durations=..., expected_scenes=..., single_scene=..., hold_intervals=..., timestamps=...)`. `_pick_steady_timestamps` prioritizes recorded `wait()` `hold_intervals` (`_sample_hold_timestamps`, fractions `0.15/0.40/0.65/0.90`), then `scene_durations` (or equal splits from `expected_scenes` when `scene_durations` is `None`: 2-scene `55-72%` and `78-95%`; 3-scene `78-95%` of s0 and s1 plus `55-72%` and `82-96%` of s2; 4-scene `78-95%` per scene; `n_scenes > 4` samples scenes `[0, 1, n_scenes-2, n_scenes-1]` at `78-95%`), then `single_scene=True` post-animation windows (`0.65-0.73, 0.73-0.81, 0.81-0.89, 0.89-0.97`), and finally quartile fallback (`0.15-0.30, 0.40-0.55, 0.65-0.80, 0.85-0.96`).

## How to get to it (user POV)

- Leave TTS enabled by default (`ENABLE_TTS=true` or `"enable_tts": true` in `POST /lessons` or `POST /agent/lessons`) when generating a multi-scene lesson through `lesson_runner.execute_lesson_scenes` or the agentic `LessonOrchestrator` beat-sync path (`assemble_beat_audio` plus `mux_scene_audio(..., tail_pad_seconds=0.0)`).
- Call `control-kindus tts-stitch` to verify local TTS synthesis and FFmpeg muxing/stitching directly without LLM calls.

## Driving it with control-kindus

Preconditions:

- An isolated instance is running via `".agents/skills/verify/scripts/control-kindus" launch`.
- `".agents/skills/verify/scripts/control-kindus" doctor` reports `"tts_available": true` and `"ffmpeg"` / `"ffprobe"` paths present.

- **Synthesize math and chemistry narration and stitch two clips.** Run Kokoro speech cleaning, WAV synthesis, `mux_scene_audio`, and `stitch_videos` against two synthetic 854x480 clips. Run `".agents/skills/verify/scripts/control-kindus" tts-stitch --text "Notice that sin(2θ) = 2 sin(θ) cos(θ), while Ca²⁺ + 2Cl⁻ → CaCl₂." --save-evidence tts-stitch`. Output JSON shows `cleaned_speech` containing `sine of (2 theta)`, `Ca two plus`, `yields`, and `CaCl 2` with positive `audio_duration_seconds`, and saves `stitched_av.mp4` + `report.json` under `/tmp/kindus-verify-evidence/<run_id>/tts-stitch/`.
- **Probe stitched media streams and scene-aware contact sheet logic.** Verify the final stitched MP4 has valid H.264 video and 24 kHz AAC mono audio, then run the media/QA integration tests. Run `".agents/skills/verify/scripts/control-kindus" probe-media /tmp/kindus-verify-evidence/<run_id>/tts-stitch/stitched_av.mp4 --save-evidence tts-stitch-probe` and `.venv/bin/pytest tests/integration/test_media_stitch_tts.py -v`. `ffprobe` confirms two streams: `video` (`h264`, `yuv420p`, `854x480`) and `audio` (`aac`, `sample_rate: "24000"`, `channels: 1`), longer than the 1.5s raw clip due to `tpad` alignment, and pytest verifies scene-aware and fallback quartile timestamp selection.

## Gotchas

- `tts.is_tts_available()` returns `False` (and `lesson_runner.py` swallows import and availability errors and skips narration) if `kokoro_onnx` or `soundfile` is missing, or if `KOKORO_MODEL_PATH` (`kokoro-v1.0.onnx`) or `KOKORO_VOICES_PATH` (`voices-v1.0.bin`) does not exist on disk. Always check `tts_available` in `doctor` before claiming voiceover proof.
- Synthesis errors fail the job by default (`fail_on_tts_error=True` in `main.py`; `False` in `benchmark.py`), and `mux_scene_audio` failures or timeouts always raise.
- `mux_scene_audio` clamps `target_dur = max(video_dur, audio_dur + tail_pad_seconds)` (default `tail_pad_seconds=0.35`, while scene prompts target `audio_dur + 0.4`). In the agentic `LessonOrchestrator` beat-sync path, `assemble_beat_audio` adds `tail_pad_seconds=0.30` and passes `tail_pad_seconds=0.0` to `mux_scene_audio`. If a test clip is shorter than the spoken narration, `tpad` freezes the last frame to match audio length.
- `control-kindus tts-stitch` does not record `scene_durations` or call `extract_contact_sheet`; verify scene-aware contact sheets via `tests/integration/test_media_stitch_tts.py`.
