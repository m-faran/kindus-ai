# Voiceover TTS & Audio-Video Stitching

Voiceover TTS & Audio-Video Stitching converts math, trig, and chemistry narration scripts into spoken English, synthesizes 24 kHz WAV clips offline via local Kokoro ONNX, pads video/audio streams with FFmpeg `tpad`/`apad` for zero-drift alignment, and concatenates scenes into a single browser-ready `yuv420p` + `aac` MP4.

## Sub-features

- `tts-speech-clean` expands trig powers (`sin²(`, `cos²(`, `tan²(`), chemical ions/electrons (`Ca²⁺`, `Cl⁻`, `e⁻`), subscripts (`CaCl₂`), contextual reaction arrows (`→` as `"yields"` vs `"approaches"`), and math symbols into clean English without stray spaces inside parentheses.
- `tts-synthesize` generates a valid non-empty 24 kHz WAV clip using local Kokoro ONNX models with zero API rate limits.
- `stitch-zero-drift-mux` aligns video duration to audio duration (`tpad=stop_mode=clone` + `apad=whole_dur=...`) so narration never clips.
- `stitch-concat` concatenates multiple muxed scene clips into one `+faststart` H.264/AAC MP4.

## How to get to it (user POV)

- Leave TTS enabled by default (`ENABLE_TTS=true` or `"enable_tts": true` in `POST /lessons`) when generating a multi-scene lesson through `lesson_runner.execute_lesson_scenes`.
- Call `control-kindus tts-stitch` to verify local TTS synthesis and FFmpeg muxing/stitching directly without LLM calls.

## Driving it with control-kindus

Preconditions:

- An isolated instance is running via `".agents/skills/verify/scripts/control-kindus" launch`.
- `".agents/skills/verify/scripts/control-kindus" doctor` reports `"tts_available": true` and `"ffmpeg"` / `"ffprobe"` paths present.

- **Synthesize math and chemistry narration and stitch two clips.** Run Kokoro speech cleaning, WAV synthesis, `mux_scene_audio`, and `stitch_videos` against two synthetic 854x480 clips. Run `".agents/skills/verify/scripts/control-kindus" tts-stitch --text "Notice that sin(2θ) = 2 sin(θ) cos(θ), while Ca²⁺ + 2Cl⁻ → CaCl₂." --save-evidence tts-stitch`. Output JSON shows `cleaned_speech` containing `sine of (2 theta)`, `Ca two plus`, `yields`, and `CaCl 2` with positive `audio_duration_seconds`, and saves `stitched_av.mp4` + `report.json` under `/tmp/kindus-verify-evidence/<run_id>/tts-stitch/`.
- **Probe stitched media streams.** Verify the final stitched MP4 has valid H.264 video and 24 kHz AAC mono audio. Run `".agents/skills/verify/scripts/control-kindus" probe-media /tmp/kindus-verify-evidence/<run_id>/tts-stitch/stitched_av.mp4 --save-evidence tts-stitch-probe`. `ffprobe` confirms two streams: `video` (`h264`, `yuv420p`, `854x480`) and `audio` (`aac`, `sample_rate: "24000"`, `channels: 1`), with `video` and `audio` durations longer than the 1.5s raw clip due to `tpad` alignment.

## Gotchas

- `tts.is_tts_available()` returns `False` and `lesson_runner.py` / `main.py` silently skip narration if `KOKORO_MODEL_PATH` (`kokoro-v1.0.onnx`) or `KOKORO_VOICES_PATH` (`voices-v1.0.bin`) does not exist on disk. Always check `tts_available` in `doctor` before claiming voiceover proof.
- `mux_scene_audio` clamps `target_dur = max(video_dur, audio_dur + 0.35)`. If a test clip is shorter than the spoken narration, `tpad` freezes the last frame to match audio length; verify final duration exceeds `audio_duration_seconds`.
