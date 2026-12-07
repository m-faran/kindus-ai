"""Phase 4.6 tests: global theme guard, Kokoro TTS, AV muxing, and Double-Angle Trig RAG."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dotenv import load_dotenv

import db
from embeddings import embed_text
from layout_guard import build_instrumented_runner, load_layout_violations
from templates.seed_templates import MANIM_TEMPLATES
from tts import clean_narration_for_speech, is_tts_available, synthesize_scene_audio
from validator import validate_manim_code
from video_stitcher import mux_scene_audio, probe_media_streams, stitch_videos

load_dotenv()

CLEAN_THEME_SCENE = """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Themed Trig Scene", font_size=32).to_edge(UP, buff=0.3)
        caption = Text("sin²(θ) + cos²(θ) = 1", font_size=22).to_edge(DOWN, buff=0.3)
        self.add(title, caption)
        self.wait(0.2)
"""


def _make_synthetic_video(path: Path, duration: float, color: str = "blue") -> None:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=854x480:r=15:d={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)


class TestPhase46ThemeAndTemplates(unittest.TestCase):
    def test_all_25_templates_ast_valid(self) -> None:
        self.assertEqual(len(MANIM_TEMPLATES), 25)
        for tpl in MANIM_TEMPLATES:
            res = validate_manim_code(tpl["code"])
            self.assertTrue(res.valid, msg=f"{tpl['name']}: {res.errors}")

    def test_harness_global_theme_and_scene_badge_no_false_overlap(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kindus_theme_test_") as tmp:
            tmp_path = Path(tmp)
            scene_file = tmp_path / "scene.py"
            report_file = tmp_path / "layout_report.json"
            runner_file = tmp_path / "_runner_scene.py"
            media_dir = tmp_path / "media"

            scene_file.write_text(CLEAN_THEME_SCENE, encoding="utf-8")
            runner_file.write_text(
                build_instrumented_runner(
                    scene_file,
                    report_file,
                    background_color="#0F172A",
                    font_family="Liberation Sans",
                    scene_badge="1 / 4",
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "manim",
                    "-ql",
                    "--fps",
                    "15",
                    "-r",
                    "854,480",
                    "--media_dir",
                    str(media_dir),
                    str(runner_file),
                    "GuardedGeneratedScene",
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(load_layout_violations(report_file), [])


class TestPhase46KokoroTTSAndAudioMux(unittest.TestCase):
    def test_clean_narration_for_speech(self) -> None:
        spoken = clean_narration_for_speech("sin(2θ) = 2 sin(θ) cos(θ) and cos²(θ) − sin²(θ)")
        self.assertIn("sine of (2 theta )", spoken)
        self.assertIn("squared", spoken)
        self.assertIn("minus", spoken)

    def test_kokoro_synthesis_and_zero_drift_mux_and_stitch(self) -> None:
        self.assertTrue(is_tts_available(), "Local Kokoro ONNX files must be present")
        with tempfile.TemporaryDirectory(prefix="kindus_tts_test_") as tmp:
            tmp_path = Path(tmp)
            wav1 = tmp_path / "s1.wav"
            wav2 = tmp_path / "s2.wav"
            dur1 = synthesize_scene_audio(
                "Sine of two theta equals two sine theta cosine theta.", wav1
            )
            dur2 = synthesize_scene_audio("Short clip.", wav2)
            self.assertGreater(dur1, 1.0)
            self.assertGreater(dur2, 0.5)

            # Case 1: video shorter than audio -> tpad stretches video cleanly
            vid_short = tmp_path / "short.mp4"
            _make_synthetic_video(vid_short, duration=1.0, color="navy")
            mux1 = tmp_path / "mux1.mp4"
            m1 = mux_scene_audio(vid_short, wav1, mux1)
            self.assertEqual(m1["video"]["codec_name"], "h264")
            self.assertEqual(m1["audio"]["codec_name"], "aac")
            self.assertGreaterEqual(float(m1["video"]["duration"]), dur1 + 0.25)

            # Case 2: video longer than audio -> apad keeps audio aligned
            vid_long = tmp_path / "long.mp4"
            _make_synthetic_video(vid_long, duration=3.0, color="teal")
            mux2 = tmp_path / "mux2.mp4"
            m2 = mux_scene_audio(vid_long, wav2, mux2)
            self.assertGreaterEqual(float(m2["audio"]["duration"]), 2.8)

            final_av = tmp_path / "final_av.mp4"
            stitched = stitch_videos([mux1, mux2], final_av, has_audio=True)
            self.assertEqual(stitched["codec_name"], "h264")
            self.assertEqual(stitched["pix_fmt"], "yuv420p")
            self.assertEqual(stitched["audio_codec"], "aac")
            streams = probe_media_streams(final_av)
            self.assertGreater(float(streams["video"]["duration"]), 4.0)
            self.assertGreater(float(streams["audio"]["duration"]), 4.0)


class TestPhase46DoubleAngleTrigRAG(unittest.TestCase):
    def test_double_angle_trig_retrieval(self) -> None:
        query = "Double angle trigonometric identities sin(2θ) and cos(2θ)"
        vec = embed_text(query)
        chunks = db.search_curriculum(query, vec, subject="math", grade="11", top_k=3)
        self.assertTrue(chunks)
        self.assertTrue(
            any("double-angle" in c.section_heading.lower() for c in chunks),
            msg=f"Got headings: {[c.section_heading for c in chunks]}",
        )
        templates = db.search_templates(query, vec, top_k=2)
        self.assertIn("double_angle_trig_unit_circle", [t.name for t in templates])


if __name__ == "__main__":
    unittest.main()
