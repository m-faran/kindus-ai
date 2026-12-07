"""Offline unit and FastAPI integration tests for Phase 3."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

import main as app_main
from agent import LLMConfig, ManimAgent
from renderer import RenderResult
from schemas import LessonPlan, SceneSpec
from video_stitcher import stitch_videos


def _make_fake_completion(text: str) -> object:
    msg = type("Msg", (), {"content": text})()
    choice = type("Choice", (), {"message": msg})()
    return type("Resp", (), {"choices": [choice]})()


class _FakeCompletionsAPI:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def create(self, **kwargs: object) -> object:
        return _make_fake_completion(self._responses.pop(0))


class _FakeOpenAIClient:
    def __init__(self, responses: list[str]) -> None:
        self.chat = type("Chat", (), {"completions": _FakeCompletionsAPI(responses)})()


def _sample_plan_dict(num_scenes: int = 3) -> dict:
    scenes = [
        {
            "scene_number": i,
            "scene_title": f"Scene {i}",
            "visual_instructions": f"Draw step {i} with clear labels and smooth animation.",
            "caption_summary": f"Step {i} summary",
            "recommended_primitives": ["Axes", "Dot", "Text"],
        }
        for i in range(1, num_scenes + 1)
    ]
    return {"topic": "Alternating Current", "target_grade": "10", "scenes": scenes}


class TestPhase3SchemasAndPlanner(unittest.TestCase):
    def test_lesson_plan_scene_count_bounds(self) -> None:
        valid_plan = LessonPlan.model_validate(_sample_plan_dict(3))
        self.assertEqual(len(valid_plan.scenes), 3)

        with self.assertRaises(ValidationError):
            LessonPlan.model_validate(_sample_plan_dict(2))

        with self.assertRaises(ValidationError):
            LessonPlan.model_validate(_sample_plan_dict(5))

    def test_plan_lesson_recovers_from_invalid_first_json(self) -> None:
        bad_json = json.dumps(_sample_plan_dict(2))
        good_json = "```json\n" + json.dumps(_sample_plan_dict(3)) + "\n```"
        cfg = LLMConfig(
            provider="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="test-key",
            model="gemini-3.5-flash-lite",
        )
        agent = ManimAgent(cfg, client=_FakeOpenAIClient([bad_json, good_json]))
        plan = agent.plan_lesson("Alternating Current", subject="physics", grade="10")
        self.assertEqual(len(plan.scenes), 3)
        self.assertIsInstance(plan.scenes[0], SceneSpec)


class TestVideoStitcher(unittest.TestCase):
    def test_stitch_two_synthetic_clips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            clip1 = tmp_path / "c1.mp4"
            clip2 = tmp_path / "c2.mp4"
            out_mp4 = tmp_path / "stitched.mp4"

            for clip, color in ((clip1, "blue"), (clip2, "red")):
                proc = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=c={color}:s=854x480:r=15:d=1",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(clip),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            info = stitch_videos([clip1, clip2], out_mp4)
            self.assertTrue(out_mp4.exists())
            self.assertEqual(info["codec_name"], "h264")
            self.assertEqual(info["pix_fmt"], "yuv420p")
            self.assertGreaterEqual(float(info["duration"]), 1.8)


class TestFastAPIEndpoints(unittest.TestCase):
    def test_post_poll_list_and_serve_video(self) -> None:
        plan = LessonPlan.model_validate(_sample_plan_dict(3))
        cfg = LLMConfig(
            provider="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="test-key",
            model="gemini-3.5-flash-lite",
        )
        fake_jobs: dict[str, object] = {}

        def fake_save_job(job: object) -> None:
            fake_jobs[job.job_id] = job.model_copy(deep=True)

        def fake_get_job(job_id: str) -> object | None:
            found = fake_jobs.get(job_id)
            return found.model_copy(deep=True) if found else None

        def fake_list_jobs(limit: int = 50) -> list[object]:
            return sorted(fake_jobs.values(), key=lambda j: j.created_at, reverse=True)[:limit]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            videos_dir = tmp_path / "videos"
            jobs_dir = tmp_path / "jobs"

            def fake_render(
                topic: str,
                agent: ManimAgent,
                output_dir: Path,
                output_name: str | None = None,
                max_attempts: int = 3,
                **kwargs: object,
            ) -> RenderResult:
                output_dir.mkdir(parents=True, exist_ok=True)
                clip = output_dir / f"{output_name}.mp4"
                clip.write_bytes(b"fake-clip")
                return RenderResult(
                    success=True,
                    topic=topic,
                    provider=agent.config.provider,
                    model=agent.config.model,
                    mp4_path=str(clip),
                    attempts=1,
                    duration_seconds=0.5,
                )

            def fake_stitch(
                scene_paths: list[Path], output_path: Path, has_audio: bool = False
            ) -> dict[str, str]:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(b"stitched-mp4-bytes")
                return {
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                    "width": "854",
                    "height": "480",
                    "duration": "3.0",
                }

            with (
                patch.object(app_main, "VIDEOS_DIR", videos_dir),
                patch.object(app_main, "JOBS_WORK_DIR", jobs_dir),
                patch.object(app_main, "init_db"),
                patch.object(app_main, "is_tts_available", return_value=False),
                patch.object(app_main, "save_job", side_effect=fake_save_job),
                patch.object(app_main, "get_job", side_effect=fake_get_job),
                patch.object(app_main, "list_jobs", side_effect=fake_list_jobs),
                patch.object(
                    app_main,
                    "retrieve_curriculum_context",
                    return_value=("Mock OpenStax context", ["OpenStax — AC (grade 10)"]),
                ),
                patch.object(
                    app_main,
                    "retrieve_template_context",
                    return_value=("Mock template context", ["ac_circuit_sine_wave"]),
                ),
                patch.object(app_main, "resolve_llm_config", return_value=cfg),
                patch.object(ManimAgent, "plan_lesson", return_value=plan),
                patch.object(app_main, "render_with_self_healing", side_effect=fake_render),
                patch.object(app_main, "stitch_videos", side_effect=fake_stitch),
            ):
                with TestClient(app_main.app) as client:

                    health = client.get("/health")
                    self.assertEqual(health.status_code, 200)
                    self.assertEqual(health.json(), {"status": "ok"})

                    post = client.post(
                        "/lessons",
                        json={"topic": "Alternating Current", "subject": "physics", "grade": "10"},
                    )
                    self.assertEqual(post.status_code, 202)
                    job_id = post.json()["job_id"]

                    status = client.get(f"/lessons/{job_id}")
                    self.assertEqual(status.status_code, 200)
                    data = status.json()
                    self.assertEqual(data["status"], "completed")
                    self.assertEqual(data["video_url"], f"/videos/{job_id}.mp4")
                    self.assertEqual(data["retrieved_sources"], ["OpenStax — AC (grade 10)"])
                    self.assertEqual(data["used_templates"], ["ac_circuit_sine_wave"])
                    self.assertEqual(len(data["scenes"]), 3)
                    self.assertTrue(all(s["status"] == "completed" for s in data["scenes"]))

                    listing = client.get("/lessons")
                    self.assertEqual(listing.status_code, 200)
                    self.assertEqual(len(listing.json()), 1)

                    video = client.get(f"/videos/{job_id}.mp4")
                    self.assertEqual(video.status_code, 200)
                    self.assertEqual(video.headers["content-type"], "video/mp4")
                    self.assertEqual(video.content, b"stitched-mp4-bytes")

                    missing = client.get("/lessons/doesnotexist")
                    self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()
