"""Unit tests for kindus_agent.tools registry, sandbox confinement, and adapters."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict

import visual_qa
from kindus_agent.tools import (
    RunSandbox,
    SandboxPathError,
    ToolRegistry,
    build_default_tool_registry,
    register_manim_tools,
    register_media_tools,
)
from kindus_agent.types import ToolCallRequest, ToolObservation

pytestmark = pytest.mark.unit

_EXPECTED_TOOLS = [
    "compile_axes_plot",
    "extract_contact_sheet",
    "get_layout_skeleton",
    "inspect_keyframes_vqa",
    "inspect_manim_api",
    "mux_scene_audio",
    "render_scene_guarded",
    "stitch_lesson",
    "synthesize_audio",
    "validate_scene_code",
]


def _quadratic_axes_args(output_name: str = "quad_scene.py") -> dict:
    return {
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
                "The vertex at (2, 1) marks the minimum value of the parabola."
            ],
        },
        "output_name": output_name,
    }


def _call(
    registry: ToolRegistry,
    name: str,
    arguments: dict | str,
    call_id: str = "call_1",
) -> ToolObservation:
    args_json = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return registry.dispatch(
        ToolCallRequest(call_id=call_id, name=name, arguments_json=args_json)
    )


def test_all_registered_tools_export_valid_deterministic_openai_schemas(tmp_path: Path) -> None:
    sandbox_a = RunSandbox("run_a", base_dir=tmp_path)
    registry_a = build_default_tool_registry(sandbox_a)

    sandbox_b = RunSandbox("run_b", base_dir=tmp_path)
    registry_b = ToolRegistry(sandbox_b)
    register_media_tools(registry_b)
    register_manim_tools(registry_b)

    assert registry_a.tool_names() == _EXPECTED_TOOLS
    assert registry_b.tool_names() == _EXPECTED_TOOLS

    tools_a = registry_a.openai_tools()
    tools_b = registry_b.openai_tools()
    assert len(tools_a) == len(_EXPECTED_TOOLS)
    assert [t["function"]["name"] for t in tools_a] == _EXPECTED_TOOLS
    assert json.dumps(tools_a, sort_keys=True) == json.dumps(tools_b, sort_keys=True)

    for tool in tools_a:
        assert tool["type"] == "function"
        fn = tool["function"]
        assert isinstance(fn["name"], str) and fn["name"]
        assert isinstance(fn["description"], str) and fn["description"]
        assert fn["parameters"]["type"] == "object"


def test_sandbox_path_confinement_rejects_traversal_absolute_and_symlink_escapes(
    tmp_path: Path,
) -> None:
    for unsafe_run_id in ("", " ", "../escape", "a/b", "a\\b", ".", ".."):
        with pytest.raises(SandboxPathError):
            RunSandbox(unsafe_run_id, base_dir=tmp_path)

    sandbox = RunSandbox("run_confined", base_dir=tmp_path)
    registry = build_default_tool_registry(sandbox)

    outside_file = tmp_path / "secret.py"
    outside_file.write_text("print('outside')", encoding="utf-8")
    escape_link = sandbox.artifacts_dir / "escape_link.py"
    escape_link.symlink_to(outside_file)

    for bad_path in (
        "../escape.py",
        "artifacts/../../escape.py",
        "/etc/passwd",
        str(outside_file),
        "escape_link.py",
        "artifacts/escape_link.py",
    ):
        obs = _call(registry, "validate_scene_code", {"artifact_path": bad_path})
        assert obs.ok is False
        assert obs.error_code == "path_violation"
        assert len(obs.to_tool_message_content()) < 2_500

    obs_write = _call(registry, "compile_axes_plot", _quadratic_axes_args(output_name="../evil.py"))
    assert obs_write.ok is False
    assert obs_write.error_code == "path_violation"

    obs_stitch = _call(
        registry,
        "stitch_lesson",
        {"scene_paths": ["../outside.mp4"], "output_name": "lesson.mp4"},
    )
    assert obs_stitch.ok is False
    assert obs_stitch.error_code == "path_violation"


def test_malformed_args_and_unknown_tool_return_structured_errors(tmp_path: Path) -> None:
    sandbox = RunSandbox("run_errors", base_dir=tmp_path)
    registry = build_default_tool_registry(sandbox)

    unknown = _call(registry, "nonexistent_tool", {"x": 1}, call_id="c_unknown")
    assert unknown.ok is False
    assert unknown.error_code == "unknown_tool"
    assert unknown.call_id == "c_unknown"

    bad_json = _call(registry, "get_layout_skeleton", "{not valid json", call_id="c_json")
    assert bad_json.ok is False
    assert bad_json.error_code == "validation_error"

    non_object = _call(registry, "get_layout_skeleton", "[1, 2, 3]", call_id="c_list")
    assert non_object.ok is False
    assert non_object.error_code == "validation_error"

    bad_enum = _call(
        registry,
        "get_layout_skeleton",
        {"archetype": "not_a_real_archetype"},
        call_id="c_enum",
    )
    assert bad_enum.ok is False
    assert bad_enum.error_code == "validation_error"

    extra_field = _call(
        registry,
        "get_layout_skeleton",
        {"archetype": "axes_plot", "unexpected": True},
        call_id="c_extra",
    )
    assert extra_field.ok is False
    assert extra_field.error_code == "validation_error"


def test_compile_axes_plot_and_validate_scene_code_roundtrip(tmp_path: Path) -> None:
    sandbox = RunSandbox("run_axes", base_dir=tmp_path)
    registry = build_default_tool_registry(sandbox)

    compiled = _call(registry, "compile_axes_plot", _quadratic_axes_args(), call_id="c_compile")
    assert compiled.ok is True
    assert compiled.error_code is None
    assert compiled.truncated is False
    assert len(compiled.artifacts) == 1
    art = compiled.artifacts[0]
    assert art.kind == "manim_source"
    assert art.byte_size > 200
    assert len(art.sha256) == 64

    disk_path = sandbox.resolve_path(art.path)
    assert disk_path.exists()
    assert "make_equation_box" in disk_path.read_text(encoding="utf-8")

    validated = _call(
        registry,
        "validate_scene_code",
        {"artifact_path": art.path},
        call_id="c_validate",
    )
    assert validated.ok is True
    assert validated.error_code is None
    assert validated.payload["valid"] is True
    assert validated.payload["errors"] == []

    skel = _call(registry, "get_layout_skeleton", {"archetype": "energy_stack"}, call_id="c_skel")
    assert skel.ok is True
    assert skel.payload["archetype"] == "energy_stack"
    assert len(skel.artifacts) == 1
    assert sandbox.resolve_path(skel.artifacts[0].path).exists()

    api_obs = _call(
        registry,
        "inspect_manim_api",
        {"code": "axes.plot(lambda x: x**2)", "include_helpers": True, "max_sigs": 3},
        call_id="c_api",
    )
    assert api_obs.ok is True
    assert len(api_obs.to_tool_message_content()) < 2_500


def test_broken_manim_code_returns_validation_failed_with_concrete_errors(
    tmp_path: Path,
) -> None:
    sandbox = RunSandbox("run_broken", base_dir=tmp_path)
    registry = build_default_tool_registry(sandbox)

    broken_code = """from manim import *

class GeneratedScene(Scene):
    def construct(self):
        eq = MathTex("x^2")
        self.play(GrowFromBottom(eq))
"""
    obs = _call(registry, "validate_scene_code", {"code": broken_code}, call_id="c_broken")
    assert obs.ok is False
    assert obs.error_code == "validation_failed"
    assert obs.payload["valid"] is False
    joined_errors = "\n".join(obs.payload["errors"])
    assert "MathTex" in joined_errors
    assert "GrowFromBottom" in joined_errors


def test_oversized_payload_projects_under_budget_with_overflow_artifact(tmp_path: Path) -> None:
    sandbox = RunSandbox("run_overflow", base_dir=tmp_path)
    registry = ToolRegistry(sandbox, max_observation_chars=2_400)

    class NoisyArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")
        size: int = 12_000

    def _noisy_handler(args: NoisyArgs, _sb: RunSandbox) -> ToolObservation:
        return ToolObservation(
            call_id="",
            tool_name="noisy_tool",
            ok=True,
            summary="Noisy output " + ("A" * 500),
            payload={
                "stdout": "L" * args.size,
                "extra_blob": "Z" * 4_000,
            },
        )

    registry.register(
        name="noisy_tool",
        description="Emit oversized payload to test deterministic projection.",
        args_model=NoisyArgs,
        handler=_noisy_handler,
    )

    obs = _call(registry, "noisy_tool", {"size": 12_500}, call_id="call_big_01")
    serialized = obs.to_tool_message_content()

    assert obs.ok is True
    assert obs.truncated is True
    assert len(serialized) < 2_500
    assert len(serialized.encode("utf-8")) < 4_096
    assert obs.payload["truncated_keys"] == ["extra_blob", "stdout"]
    assert obs.artifacts and obs.artifacts[-1].artifact_id == obs.payload["overflow_artifact_id"]

    overflow_file = sandbox.resolve_path(obs.payload["overflow_path"])
    assert overflow_file.exists()
    raw = json.loads(overflow_file.read_text(encoding="utf-8"))
    assert len(raw["payload"]["stdout"]) == 12_500
    assert len(raw["payload"]["extra_blob"]) == 4_000


def test_render_scene_guarded_failure_projects_focused_lines_without_progress_bars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = RunSandbox("run_render_fail", base_dir=tmp_path)
    registry = build_default_tool_registry(sandbox)

    fake_stdout = (
        "Animation 0:  10%|█         | 1/10 [00:00<00:01]\n"
        "Animation 0: 100%|██████████| 10/10 [00:01<00:00]\n"
    )
    fake_stderr = (
        "Rendering GuardedGeneratedScene\n"
        "Traceback (most recent call last):\n"
        '  File "scene_01.py", line 5, in construct\n'
        "    self.play(Create(missing_obj))\n"
        "NameError: name 'missing_obj' is not defined\n"
    )

    def _fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            args=["manim"],
            returncode=1,
            stdout=fake_stdout,
            stderr=fake_stderr,
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)

    source = (
        "from manim import *\n\n"
        "class GeneratedScene(Scene):\n"
        "    def construct(self):\n"
        "        dot = Dot()\n"
        "        self.play(Create(dot))\n"
    )
    obs = _call(
        registry,
        "render_scene_guarded",
        {"code": source, "scene_label": "scene_01"},
        call_id="c_render_fail",
    )
    serialized = obs.to_tool_message_content()
    assert obs.ok is False
    assert obs.error_code == "render_failed"
    assert obs.payload["exit_code"] == 1
    focused = obs.payload["focused_error_lines"]
    assert 1 <= len(focused) <= 25
    assert not any("Animation 0:" in line for line in focused)
    assert any("NameError" in line for line in focused)
    assert len(serialized) < 2_500
    assert len(serialized.encode("utf-8")) < 4_096

    log_artifact = next(a for a in obs.artifacts if a.kind == "traceback")
    log_text = sandbox.resolve_path(log_artifact.path).read_text(encoding="utf-8")
    assert "NameError" in log_text


def test_inspect_keyframes_vqa_uses_injected_client_and_registers_sheet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = RunSandbox("run_vqa", base_dir=tmp_path)
    video_file = sandbox.artifacts_dir / "scene.mp4"
    video_file.write_bytes(b"fake-mp4-bytes")

    class _FakeCompletions:
        def create(self, **_kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "passed": True,
                                    "issues": [],
                                    "suggested_fix": "",
                                }
                            )
                        )
                    )
                ]
            )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=_FakeCompletions())
    )

    def _fake_extract(_mp4: Path, out_png: Path, **_kwargs) -> Path:
        out_png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        return out_png

    monkeypatch.setattr(visual_qa, "_get_video_duration", lambda _p: 4.0)
    monkeypatch.setattr(visual_qa, "_pick_steady_timestamps", lambda *_a, **_kw: [1.0, 2.0, 3.0, 3.5])
    monkeypatch.setattr(visual_qa, "extract_contact_sheet", _fake_extract)

    registry = build_default_tool_registry(sandbox, vqa_client=fake_client)
    obs = _call(
        registry,
        "inspect_keyframes_vqa",
        {
            "video_path": "artifacts/scene.mp4",
            "topic": "Quadratic vertex form",
            "contact_sheet_path": "vqa_sheet.png",
        },
        call_id="c_vqa",
    )
    assert obs.ok is True
    assert obs.payload["passed"] is True
    assert obs.payload["issues"] == []
    assert obs.payload["contact_sheet_path"] == "artifacts/vqa_sheet.png"
    assert len(obs.artifacts) == 1
    assert obs.artifacts[0].kind == "contact_sheet_png"
    assert len(obs.to_tool_message_content()) < 2_500


def test_render_scene_guarded_strips_rich_box_drawing_borders_from_error_extracts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = RunSandbox("run_rich_fail", base_dir=tmp_path)
    registry = build_default_tool_registry(sandbox)

    fake_stderr = (
        "╭─────────────── Traceback (most recent call last) ───────────────╮\n"
        "│ scene_01.py:5 in construct                                      │\n"
        "│                                                                 │\n"
        "│   4         axes = Axes()                                       │\n"
        "│ ❱ 5         axes.bad_method()                                   │\n"
        "╰─────────────────────────────────────────────────────────────────╯\n"
        "AttributeError: 'Axes' object has no attribute 'bad_method'\n"
        "╭─────╮\n"
        "│ │\n"
        "│   │\n"
        "╰─────╯\n"
    )

    def _fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            args=["manim"],
            returncode=1,
            stdout="",
            stderr=fake_stderr,
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)

    source = (
        "from manim import *\n\n"
        "class GeneratedScene(Scene):\n"
        "    def construct(self):\n"
        "        axes = Axes()\n"
        "        self.play(Create(axes))\n"
    )
    obs = _call(
        registry,
        "render_scene_guarded",
        {"code": source, "scene_label": "scene_01"},
        call_id="c_rich_fail",
    )

    expected_err = "AttributeError: 'Axes' object has no attribute 'bad_method'"
    assert obs.ok is False
    assert obs.error_code == "render_failed"
    assert obs.payload["error_line"] == expected_err
    assert expected_err in obs.summary
    focused = obs.payload["focused_error_lines"]
    assert any(expected_err in line for line in focused)
    assert not any(line.strip() in {"╭─────╮", "│ │", "│   │", "╰─────╯"} for line in focused)
    assert not any("│ │" in line for line in focused)

    wrapped_stderr = (
        "╭─────╮\n"
        f"│ {expected_err} │\n"
        "│ │\n"
        "╰─────╯\n"
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=["manim"],
            returncode=1,
            stdout="",
            stderr=wrapped_stderr,
        ),
    )
    wrapped_obs = _call(
        registry,
        "render_scene_guarded",
        {"code": source, "scene_label": "scene_02"},
        call_id="c_rich_wrapped",
    )
    assert wrapped_obs.ok is False
    assert wrapped_obs.payload["error_line"] == expected_err
    assert expected_err in wrapped_obs.summary
    assert not any("│ │" in line for line in wrapped_obs.payload["focused_error_lines"])


def test_compile_axes_plot_unescapes_equation_box_newlines_and_render_formats_badge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kindus_agent.tools.manim_tools import CompileAxesPlotArgs

    args = _quadratic_axes_args(output_name="newline_eq.py")
    args["spec"]["equation_box"] = r"P_1 V_1 = P_2 V_2\nc = \lambda \nu\n\nabla \cdot E \neq 0"
    parsed = CompileAxesPlotArgs.model_validate(args)
    assert parsed.spec.equation_box == "P_1 V_1 = P_2 V_2\nc = \\lambda \\nu\n\\nabla \\cdot E \\neq 0"

    sandbox = RunSandbox("run_badge_fmt", base_dir=tmp_path, scene_badge="scene_01")
    registry = build_default_tool_registry(sandbox)

    render_tool_schema = next(
        t for t in registry.openai_tools() if t["function"]["name"] == "render_scene_guarded"
    )
    assert "scene_badge" not in render_tool_schema["function"]["parameters"]["properties"]

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=["manim"],
            returncode=1,
            stdout="",
            stderr="RuntimeError: stop early after writing runner\n",
        ),
    )

    source = (
        "from manim import *\n\n"
        "class GeneratedScene(Scene):\n"
        "    def construct(self):\n"
        "        self.wait(0.2)\n"
    )
    bad_badge_arg = _call(
        registry,
        "render_scene_guarded",
        {"code": source, "scene_label": "scene_01", "scene_badge": "scene_01"},
        call_id="c_badge_extra",
    )
    assert bad_badge_arg.ok is False
    assert bad_badge_arg.error_code == "validation_error"

    _call(
        registry,
        "render_scene_guarded",
        {"code": source, "scene_label": "scene_01"},
        call_id="c_badge_fmt",
    )
    runner_text = (sandbox.artifacts_dir / "_scene_01_runner.py").read_text(encoding="utf-8")
    assert "_SCENE_BADGE = 'Scene 1'" in runner_text
    assert "_SCENE_BADGE = 'scene_01'" not in runner_text


def test_double_escaped_latex_repair_and_compile_axes_plot_boundary(tmp_path: Path) -> None:
    import manim_layout

    doubled = r"P_1 V_1 = P_2 V_2 = 2.0 \\text{atm} \\cdot \\text{L}"
    sanitized = manim_layout._sanitize_latex_expression(doubled)
    assert sanitized == r"P_1 V_1 = P_2 V_2 = 2.0 \text{atm} \cdot \text{L}"

    linebreak_expr = r"x = 1 \\ y = 2"
    assert manim_layout._sanitize_latex_expression(linebreak_expr) == linebreak_expr

    control_mangled = "P = \frac{1}{V} \times 2.0 \text{atm} + \rho + \beta"
    repaired_ctrl = manim_layout._sanitize_latex_expression(control_mangled)
    assert repaired_ctrl == r"P = \frac{1}{V} \times 2.0 \text{atm} + \rho + \beta"

    sandbox = RunSandbox("run_eq_repair", base_dir=tmp_path)
    registry = build_default_tool_registry(sandbox)
    args = _quadratic_axes_args(output_name="boyle_axes.py")
    args["spec"]["equation_box"] = doubled
    obs = _call(registry, "compile_axes_plot", args, call_id="c_eq_repair")
    assert obs.ok is True
    source = sandbox.resolve_path(obs.artifacts[0].path).read_text(encoding="utf-8")
    expected_literal = repr(r"P_1 V_1 = P_2 V_2 = 2.0 \text{atm} \cdot \text{L}")
    assert expected_literal in source
    assert r"\\text{atm}" not in source.replace(expected_literal, "")


def test_compile_axes_plot_normalizes_horizontal_and_vertical_shaded_regions(tmp_path: Path) -> None:
    from pydantic import ValidationError
    from kindus_agent.tools.manim_tools import CompileAxesPlotArgs

    sandbox = RunSandbox("run_shaded_regions", base_dir=tmp_path)
    registry = build_default_tool_registry(sandbox)

    inferred_horizontal = _quadratic_axes_args(output_name="inferred_h.py")
    inferred_horizontal["spec"]["shaded_regions"] = [
        {"y_min": 1.0, "y_max": 2.0, "label": "band"}
    ]
    obs_inferred = _call(registry, "compile_axes_plot", inferred_horizontal, call_id="c_sr_1")
    assert obs_inferred.ok is True
    parsed_inferred = CompileAxesPlotArgs.model_validate(inferred_horizontal)
    region_inferred = parsed_inferred.spec.shaded_regions[0]
    assert region_inferred.orientation == "horizontal"
    assert region_inferred.y_min == 1.0
    assert region_inferred.y_max == 2.0

    explicit_horizontal = _quadratic_axes_args(output_name="explicit_h.py")
    explicit_horizontal["spec"]["shaded_regions"] = [
        {
            "orientation": "horizontal",
            "y_min": 1.0,
            "y_max": 2.5,
            "x_min": 0.0,
            "x_max": 2.0,
            "curve_index": 0,
            "other_curve_index": 0,
        }
    ]
    obs_explicit_h = _call(registry, "compile_axes_plot", explicit_horizontal, call_id="c_sr_2")
    assert obs_explicit_h.ok is True
    parsed_explicit_h = CompileAxesPlotArgs.model_validate(explicit_horizontal)
    region_explicit_h = parsed_explicit_h.spec.shaded_regions[0]
    assert region_explicit_h.orientation == "horizontal"
    assert region_explicit_h.x_min is None
    assert region_explicit_h.x_max is None
    assert region_explicit_h.curve_index is None
    assert region_explicit_h.other_curve_index is None

    vertical_with_stray_y = _quadratic_axes_args(output_name="vertical_v.py")
    vertical_with_stray_y["spec"]["shaded_regions"] = [
        {"curve_index": 0, "x_min": -1.0, "x_max": 1.0, "y_min": 0.0, "y_max": 3.0}
    ]
    obs_vertical = _call(registry, "compile_axes_plot", vertical_with_stray_y, call_id="c_sr_3")
    assert obs_vertical.ok is True
    parsed_vertical = CompileAxesPlotArgs.model_validate(vertical_with_stray_y)
    region_vertical = parsed_vertical.spec.shaded_regions[0]
    assert region_vertical.orientation == "vertical"
    assert region_vertical.y_min is None
    assert region_vertical.y_max is None

    invalid_orientation = _quadratic_axes_args(output_name="invalid_o.py")
    invalid_orientation["spec"]["shaded_regions"] = [
        {"orientation": "diagonal", "y_min": 1.0, "y_max": 2.0}
    ]
    with pytest.raises(ValidationError):
        CompileAxesPlotArgs.model_validate(invalid_orientation)


def test_render_scene_guarded_rejects_bad_ast_without_spawning_manim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = RunSandbox("run_ast_inline", base_dir=tmp_path)
    registry = ToolRegistry(sandbox)
    register_manim_tools(registry, include_validate_tool=False)
    assert "validate_scene_code" not in registry.tool_names()
    assert "render_scene_guarded" in registry.tool_names()

    spawned = False

    def _fail_if_called(*_args, **_kwargs):
        nonlocal spawned
        spawned = True
        raise AssertionError("Manim subprocess must not spawn when AST validation fails")

    monkeypatch.setattr(subprocess, "run", _fail_if_called)

    bad_source = (
        "from manim import *\n\n"
        "class GeneratedScene(Scene):\n"
        "    def construct(self):\n"
        "        eq = MathTex('x^2')\n"
        "        self.play(GrowFromBottom(eq))\n"
    )
    obs = _call(
        registry,
        "render_scene_guarded",
        {"code": bad_source, "scene_label": "scene_01"},
        call_id="c_inline_ast",
    )
    assert spawned is False
    assert obs.ok is False
    assert obs.error_code == "ast_validation"
    assert obs.payload["valid"] is False
    assert obs.payload["errors"]
    assert any("MathTex" in err for err in obs.payload["errors"])


def test_compile_axes_plot_exports_schema_descriptions_and_math_rules(tmp_path: Path) -> None:
    from schemas import AXES_PLOT_SPEC_RULES

    sandbox = RunSandbox("run_axes_schema_docs", base_dir=tmp_path)
    registry = build_default_tool_registry(sandbox)
    compile_tool = next(
        t for t in registry.openai_tools() if t["function"]["name"] == "compile_axes_plot"
    )
    fn = compile_tool["function"]
    assert AXES_PLOT_SPEC_RULES in fn["description"]
    assert "np." in fn["description"]
    assert "points_on_curve" in fn["description"]

    defs = fn["parameters"].get("$defs", {})
    for model_name, required_fields in (
        ("AxesPlotSpec", ("x_range", "y_range", "curves", "points_on_curve", "shaded_regions", "equation_box")),
        ("PlotCurveSpec", ("expr", "x_expr", "y_expr", "t_min", "t_max", "color")),
        ("PlotPointSpec", ("x", "y", "color")),
        ("PointOnCurve", ("curve_index", "x")),
        ("ShadedRegionSpec", ("orientation", "curve_index", "other_curve_index", "x_min", "y_min")),
    ):
        assert model_name in defs
        props = defs[model_name]["properties"]
        for field_name in required_fields:
            desc = props[field_name].get("description", "")
            assert isinstance(desc, str) and desc.strip(), f"{model_name}.{field_name} missing description"


def test_compile_axes_plot_validation_errors_include_actionable_hints(tmp_path: Path) -> None:
    sandbox = RunSandbox("run_axes_hints", base_dir=tmp_path)
    registry = build_default_tool_registry(sandbox)

    np_args = _quadratic_axes_args(output_name="bad_np.py")
    np_args["spec"]["curves"] = [{"expr": "np.exp(-x)", "label": "decay", "color": "YELLOW"}]
    obs_np = _call(registry, "compile_axes_plot", np_args, call_id="c_hint_np")
    assert obs_np.ok is False
    assert obs_np.error_code == "validation_error"
    assert "Hint:" in obs_np.summary
    assert "np." in obs_np.summary and "math." in obs_np.summary

    mixed_args = _quadratic_axes_args(output_name="bad_mix.py")
    mixed_args["spec"]["curves"] = [
        {
            "expr": "x**2",
            "x_expr": "cos(t)",
            "y_expr": "sin(t)",
            "t_min": 0.0,
            "t_max": 6.28,
            "color": "BLUE",
        }
    ]
    obs_mix = _call(registry, "compile_axes_plot", mixed_args, call_id="c_hint_mix")
    assert obs_mix.ok is False
    assert obs_mix.error_code == "validation_error"
    assert "Hint:" in obs_mix.summary
    assert "parametric" in obs_mix.summary.lower()

    bounds_args = _quadratic_axes_args(output_name="bad_bounds.py")
    bounds_args["spec"]["curves"] = [
        {"expr": "x**2", "x_min": 4.0, "x_max": 1.0, "color": "YELLOW"}
    ]
    obs_bounds = _call(registry, "compile_axes_plot", bounds_args, call_id="c_hint_bounds")
    assert obs_bounds.ok is False
    assert obs_bounds.error_code == "validation_error"
    assert "Hint:" in obs_bounds.summary
    assert "x_min < x_max" in obs_bounds.summary


def _mock_guarded_render_env(
    monkeypatch: pytest.MonkeyPatch,
    sandbox: RunSandbox,
    *,
    prism_counts: dict[str, int] | None = None,
    violations: list[str] | None = None,
) -> None:
    import renderer

    counts = dict(prism_counts or {"overlap": 0})
    v_list = list(violations or [])

    def _fake_run(cmd: list[str], **_kwargs):
        runner_path = Path(cmd[-2])
        mp4_path = (
            sandbox.media_dir
            / "videos"
            / runner_path.stem
            / "480p15"
            / "GuardedGeneratedScene.mp4"
        )
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        mp4_path.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")

        scene_label = runner_path.stem.removeprefix("_").removesuffix("_runner")
        report_path = sandbox.artifacts_dir / f"{scene_label}_layout_report.json"
        report_path.write_text(
            json.dumps(
                {
                    "checkpoints": 2,
                    "violations": v_list,
                    "prism_counts": counts,
                    "hold_intervals": [[1.0, 2.5], [3.0, 4.5]],
                    "beat_timings": [],
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(renderer, "probe_mp4", lambda _p: {"duration": 5.0})


def test_render_scene_guarded_auto_runs_vqa_on_zero_prism_and_handles_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = RunSandbox("run_auto_vqa", base_dir=tmp_path)
    _mock_guarded_render_env(monkeypatch, sandbox, prism_counts={"overlap": 0}, violations=[])

    responses = [
        {"passed": True, "issues": [], "suggested_fix": ""},
        {
            "passed": False,
            "issues": ["Formula overlaps card"],
            "suggested_fix": "Shift box down by 0.5 units",
        },
    ]

    class _FakeCompletions:
        def create(self, **_kwargs):
            payload = responses.pop(0)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps(payload))
                    )
                ]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

    def _fake_extract(_mp4: Path, out_png: Path, **_kwargs) -> Path:
        out_png.write_bytes(b"\x89PNG\r\n\x1a\nfake-sheet")
        return out_png

    monkeypatch.setattr(visual_qa, "_get_video_duration", lambda _p: 5.0)
    monkeypatch.setattr(visual_qa, "_pick_steady_timestamps", lambda *_a, **_kw: [1.0, 2.0, 3.0, 4.0])
    monkeypatch.setattr(visual_qa, "extract_contact_sheet", _fake_extract)

    registry = ToolRegistry(sandbox)
    register_manim_tools(registry, enable_vqa=True, vqa_client=fake_client)

    clean_source = (
        "from manim import *\n\n"
        "class GeneratedScene(Scene):\n"
        "    def construct(self):\n"
        "        self.wait(1.0)\n"
    )
    obs_pass = _call(
        registry,
        "render_scene_guarded",
        {"code": clean_source, "scene_label": "scene_01"},
        call_id="c_auto_vqa_pass",
    )
    assert obs_pass.ok is True
    assert "vqa" in obs_pass.payload
    assert obs_pass.payload["vqa"]["passed"] is True
    assert obs_pass.payload["vqa"]["issues"] == []
    assert obs_pass.payload["vqa"]["suggested_fix"] == ""
    assert obs_pass.payload["vqa"]["contact_sheet_path"] == "artifacts/scene_01_vqa_sheet.png"
    assert any(a.kind == "contact_sheet_png" for a in obs_pass.artifacts)

    obs_fail = _call(
        registry,
        "render_scene_guarded",
        {"code": clean_source, "scene_label": "scene_02"},
        call_id="c_auto_vqa_fail",
    )
    assert obs_fail.ok is True
    assert obs_fail.payload["vqa"]["passed"] is False
    assert obs_fail.payload["vqa"]["issues"] == ["Formula overlaps card"]
    assert obs_fail.payload["vqa"]["suggested_fix"] == "Shift box down by 0.5 units"

    def _boom(*_args, **_kwargs):
        raise RuntimeError("transient vision API outage")

    monkeypatch.setattr(visual_qa, "inspect_video_keyframes", _boom)
    obs_err = _call(
        registry,
        "render_scene_guarded",
        {"code": clean_source, "scene_label": "scene_03"},
        call_id="c_auto_vqa_err",
    )
    assert obs_err.ok is True
    assert obs_err.payload["vqa"]["passed"] is None
    assert "transient vision API outage" in obs_err.payload["vqa"]["error"]
    assert obs_err.payload["vqa"]["issues"] == []
    assert obs_err.payload["vqa"]["suggested_fix"] == ""


def test_render_scene_guarded_skips_vqa_when_prism_nonzero_or_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vqa_calls = 0

    def _forbid_vqa(*_args, **_kwargs):
        nonlocal vqa_calls
        vqa_calls += 1
        raise AssertionError("VQA should not be invoked")

    monkeypatch.setattr(visual_qa, "inspect_video_keyframes", _forbid_vqa)

    clean_source = (
        "from manim import *\n\n"
        "class GeneratedScene(Scene):\n"
        "    def construct(self):\n"
        "        self.wait(1.0)\n"
    )

    sandbox_prism = RunSandbox("run_vqa_prism_skip", base_dir=tmp_path)
    _mock_guarded_render_env(
        monkeypatch,
        sandbox_prism,
        prism_counts={"overlap": 2},
        violations=["Overlap between labels"],
    )
    reg_vqa = ToolRegistry(sandbox_prism)
    register_manim_tools(reg_vqa, enable_vqa=True, vqa_client=object())
    obs_prism = _call(
        reg_vqa,
        "render_scene_guarded",
        {"code": clean_source, "scene_label": "scene_01"},
        call_id="c_skip_prism",
    )
    assert obs_prism.ok is True
    assert "vqa" not in obs_prism.payload
    assert vqa_calls == 0

    sandbox_off = RunSandbox("run_vqa_disabled", base_dir=tmp_path)
    _mock_guarded_render_env(monkeypatch, sandbox_off, prism_counts={"overlap": 0}, violations=[])
    reg_default = ToolRegistry(sandbox_off)
    register_manim_tools(reg_default)
    obs_off = _call(
        reg_default,
        "render_scene_guarded",
        {"code": clean_source, "scene_label": "scene_01"},
        call_id="c_skip_off",
    )
    assert obs_off.ok is True
    assert "vqa" not in obs_off.payload
    assert vqa_calls == 0




