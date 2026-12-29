"""Unit tests for deterministic layout skeletons and VisualArchetype coverage."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

from manim import Axes, BLUE, Dot, Line, MathTex, RIGHT, Scene, Text, UP, VGroup, YELLOW, tempconfig
import numpy as np
import pytest

from manim_layout import (
    CaptionManager,
    STAGE_TOP,
    _expand_latex_wrappers,
    _normalize_inline_latex_to_unicode,
    _sample_curve_points,
    _sanitize_latex_expression,
    _should_render_equation_as_latex,
    _split_equation_lines_tagged,
    layout_energy_stack,
    layout_flow_row,
    make_card,
    make_equation_box,
    make_labeled_axes,
    make_math,
    make_title,
    place_label_with_clearance,
)
from schemas import VisualArchetype
from templates.layout_skeletons import LAYOUT_SKELETONS, format_skeleton_context
from validator import validate_manim_code

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _isolate_manim_media_dir(tmp_path: Path):
    with tempconfig({"media_dir": str(tmp_path)}):
        yield


def test_every_visual_archetype_has_valid_ast_skeleton() -> None:
    archetypes = set(get_args(VisualArchetype))
    assert set(LAYOUT_SKELETONS.keys()) == archetypes

    for arch, skel in LAYOUT_SKELETONS.items():
        res = validate_manim_code(skel.code)
        assert res.valid, f"Skeleton {arch} failed AST validation: {res.errors}"
        ctx = format_skeleton_context(arch)
        assert "manim_layout" in ctx
        assert arch in ctx


def test_layout_clearance_avoids_curve_and_preserves_box_padding() -> None:
    assert STAGE_TOP == pytest.approx(2.30)

    axes = Axes(x_range=[0, 3, 1], y_range=[0, 6, 1], x_length=4.5, y_length=3.0)
    curve = axes.plot(lambda x: 2 ** x, x_range=[0, 2.3])
    dot = Dot(axes.c2p(1, 2))
    lbl = Text("(1, 2)", font_size=20)
    place_label_with_clearance(lbl, dot, direction=UP, obstacles=[axes, curve, dot])

    pts = _sample_curve_points(curve, steps=17) or []
    x0 = float(lbl.get_left()[0]) - 0.08
    y0 = float(lbl.get_bottom()[1]) - 0.08
    x1 = float(lbl.get_right()[0]) + 0.08
    y1 = float(lbl.get_top()[1]) + 0.08
    hits = sum(1 for px, py in pts if x0 <= px <= x1 and y0 <= py <= y1)
    assert hits == 0

    card = make_card("1. Input", "Short body", width=2.5)
    assert card[0].width >= card[1].width + 0.65 - 1e-6
    eq_box = make_equation_box("Light -> ATP")
    assert eq_box[0].width >= eq_box[1].width + 0.85 - 1e-6


def test_make_labeled_axes_places_z10_ticks_clear_of_strokes() -> None:
    axes, axis_labels, tick_labels = make_labeled_axes(
        x_range=[-2, 4, 1],
        y_range=[-2, 4, 1],
        x_ticks=[-2, -1, 0, 1, 2, 3],
        y_ticks=[-1, 0, 1, 2, 3],
    )
    assert len(axis_labels.submobjects) == 2
    assert all(mob.z_index == 10 for mob in axis_labels.submobjects)
    assert all(mob.z_index == 10 for mob in tick_labels.submobjects)

    y_axis_x = float(axes.y_axis.get_center()[0])
    x_axis_y = float(axes.x_axis.get_center()[1])
    for tick in tick_labels.submobjects:
        tx0, tx1 = float(tick.get_left()[0]), float(tick.get_right()[0])
        ty0, ty1 = float(tick.get_bottom()[1]), float(tick.get_top()[1])
        # Tick labels must not cross the axes lines
        assert not (tx0 <= y_axis_x <= tx1 and ty0 <= x_axis_y <= ty1)


def test_place_label_with_clearance_attaches_leader_only_when_shifted_past_threshold() -> None:
    dot = Dot(np.array([0.0, 0.0, 0.0]), radius=0.075)
    lbl = Text("(-1, 0)", font_size=18)

    place_label_with_clearance(lbl, dot, direction=UP, buff=0.28)
    assert getattr(lbl, "leader_line", None) is None

    place_label_with_clearance(lbl, dot, direction=UP, buff=0.80)
    leader = getattr(lbl, "leader_line", None)
    assert isinstance(leader, Line)
    assert leader.get_stroke_width() < 2.0
    assert leader.z_index == 2
    # Endpoints must remain strictly outside label bbox (clearing layout_guard's 0.04 pad).
    lx0, ly0 = float(lbl.get_left()[0]) - 0.04, float(lbl.get_bottom()[1]) - 0.04
    lx1, ly1 = float(lbl.get_right()[0]) + 0.04, float(lbl.get_top()[1]) + 0.04
    end_x, end_y = float(leader.get_end()[0]), float(leader.get_end()[1])
    assert not (lx0 <= end_x <= lx1 and ly0 <= end_y <= ly1)

    # Re-placing close to the anchor clears any stale leader line.
    place_label_with_clearance(lbl, dot, direction=UP, buff=0.25)
    assert getattr(lbl, "leader_line", None) is None

    # Coordinate-array anchors (used by geometric_diagram skeleton) also work cleanly.
    place_label_with_clearance(lbl, np.array([1.0, 0.0, 0.0]), direction=UP, buff=0.80)
    assert isinstance(getattr(lbl, "leader_line", None), Line)


def test_place_label_with_clearance_skips_leader_when_crossing_other_text() -> None:
    dot = Dot(np.array([0.0, 0.0, 0.0]), radius=0.075)
    blocker = Text("BLOCKER", font_size=22).move_to(np.array([0.0, 0.55, 0.0]))
    lbl = Text("(-1, 0)", font_size=18)

    place_label_with_clearance(lbl, dot, direction=UP, obstacles=[blocker], buff=0.95)
    # Leader must either be omitted (if blocked) or never cut through blocker text.
    leader = getattr(lbl, "leader_line", None)
    if leader is not None:
        from manim_layout import _padded_bbox, _segment_intersects_rect

        bx0, by0, bx1, by1 = _padded_bbox(blocker, pad=0.04)
        assert not _segment_intersects_rect(leader.get_start(), leader.get_end(), bx0, by0, bx1, by1)


@pytest.mark.parametrize(
    "expression",
    [
        r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}",
        r"\int_0^\pi \sin^2(x)\,dx",
        r"\ce{^{238}_{92}U -> ^{234}_{90}Th + ^{4}_{2}He}",
        "T = 2π√(L/g)",
        "Ca²⁺ + H₂O",
    ],
)
def test_make_math_compiles_stem_formulas_with_bounds_and_metadata(
    expression: str,
) -> None:
    mob = make_math(expression, color=BLUE, font_size=38, max_width=3.2)

    assert isinstance(mob, MathTex)
    assert mob.z_index == 10
    assert getattr(mob, "original_text", None) == expression
    assert mob.width <= 3.2 + 1e-6


@pytest.mark.parametrize(
    "unsafe_expr",
    [
        r"\input{/etc/hostname}",
        r"\immediate\write18{id}",
        "^^69nput{/etc/hostname}",
        r"\catcode`\@=11",
        r"\frac{a}{b",
        "",
        "x" * 401,
    ],
)
def test_make_math_security_boundary_falls_back_without_invoking_mathtex(
    monkeypatch: pytest.MonkeyPatch, unsafe_expr: str
) -> None:
    def _forbid_mathtex(*args, **kwargs):
        raise AssertionError("MathTex must not be invoked on rejected input")

    monkeypatch.setattr("manim_layout.MathTex", _forbid_mathtex)
    mob = make_math(unsafe_expr, color=YELLOW, font_size=36)

    assert isinstance(mob, Text)
    assert mob.z_index == 10
    assert getattr(mob, "original_text", None) == unsafe_expr


def test_make_math_falls_back_to_text_when_latex_binary_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_mathtex(*args, **kwargs):
        raise AssertionError("MathTex must not be invoked when latex is missing")

    monkeypatch.setattr("manim_layout.shutil.which", lambda _cmd: None)
    monkeypatch.setattr("manim_layout.MathTex", _forbid_mathtex)
    mob = make_math(r"\frac{1}{2}", color=BLUE, max_width=2.5)

    assert isinstance(mob, Text)
    assert mob.z_index == 10
    assert getattr(mob, "original_text", None) == r"\frac{1}{2}"
    assert mob.width <= 2.5 + 1e-6


def test_make_equation_box_routes_math_to_mathtex_and_prose_to_text() -> None:
    latex_box = make_equation_box(r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}", max_width=6.0)
    unicode_math_box = make_equation_box("f(x) = x²", max_width=6.0)
    prose_box = make_equation_box("Light -> ATP", max_width=6.0)
    pipe_box = make_equation_box("Direct: y = kx   |   Inverse: y = k / x", max_width=8.0)

    assert isinstance(latex_box[1], MathTex)
    assert isinstance(unicode_math_box[1], MathTex)
    assert isinstance(prose_box[1], Text)
    assert isinstance(pipe_box[1], Text)

    for box_group in (latex_box, unicode_math_box, prose_box, pipe_box):
        box, eq = box_group[0], box_group[1]
        assert box.z_index == 1
        assert eq.z_index == 10
        assert box.width >= eq.width + 0.85 - 1e-6
        assert box.height >= eq.height + 0.42 - 1e-6


def test_make_title_and_caption_normalize_inline_latex_to_unicode() -> None:
    title = make_title(r"Lowered Barrier, Unchanged $\Delta G$")
    assert isinstance(title, Text)
    assert "ΔG" in title.original_text
    assert "$" not in title.original_text
    assert r"\Delta" not in title.original_text
    assert title.original_text == "Lowered Barrier, Unchanged ΔG"

    captions = CaptionManager(Scene())
    cap = captions.build(r"Enzymes lower activation energy while keeping $\Delta G$ fixed.")
    assert isinstance(cap, Text)
    assert cap.original_text == "Enzymes lower activation energy while keeping ΔG fixed."
    assert "$" not in cap.original_text
    assert "\\" not in cap.original_text

    formula_cap = captions.build(r"$x^2 + H_2O$")
    assert formula_cap.original_text == "x² + H₂O"

    rich_cap = captions.build(
        r"$$\frac{a}{b}$$ and \(\sqrt{x^2 + y^2} \leq r\) with \[\ce{H_2O} \rightarrow \mathrm{OH}^- + \text{H}^+\]"
    )
    assert rich_cap.original_text == "a/b and √(x² + y²) ≤ r with H₂O → OH⁻ + H⁺"
    assert "$" not in rich_cap.original_text
    assert "\\" not in rich_cap.original_text


def test_make_title_and_caption_preserve_plain_strings_unchanged() -> None:
    plain_title = "Activation Energy and Reaction Rate_1"
    plain_caption = "Plain caption with spaces   and no math delimiters."

    title = make_title(plain_title)
    cap = CaptionManager(Scene()).build(plain_caption)

    assert title.original_text == plain_title
    assert cap.original_text == plain_caption


def test_make_equation_box_unescapes_newlines_and_preserves_latex_n_commands() -> None:
    multiline_box = make_equation_box(
        r"P_1 V_1 = P_2 V_2\nT \neq 0\n\nabla \cdot E = 0",
        max_width=8.0,
    )
    assert isinstance(multiline_box[1], VGroup)
    assert len(multiline_box[1].submobjects) == 3
    assert all(isinstance(mob, MathTex) for mob in multiline_box[1].submobjects)
    assert [mob.original_text for mob in multiline_box[1].submobjects] == [
        "P_1 V_1 = P_2 V_2",
        r"T \neq 0",
        r"\nabla \cdot E = 0",
    ]
    assert multiline_box[1].z_index == 10

    spring_wave_box = make_equation_box(
        r"F = -kx\nPE = \frac{1}{2}kx^2\nc = \lambda \nu",
        max_width=6.0,
    )
    assert isinstance(spring_wave_box[1], VGroup)
    assert len(spring_wave_box[1].submobjects) == 3
    assert all(isinstance(mob, MathTex) for mob in spring_wave_box[1].submobjects)
    assert [mob.original_text for mob in spring_wave_box[1].submobjects] == [
        "F = -kx",
        r"PE = \frac{1}{2}kx^2",
        r"c = \lambda \nu",
    ]

    prose_multiline = make_equation_box(
        r"Line 1: Constant Temp\nLine 2: Inverse Pressure",
        max_width=6.0,
    )
    assert isinstance(prose_multiline[1], Text)
    assert prose_multiline[1].original_text == "Line 1: Constant Temp\nLine 2: Inverse Pressure"
    assert r"\n" not in prose_multiline[1].original_text

    neq_box = make_equation_box(r"T \neq 0", max_width=6.0)
    nabla_box = make_equation_box(r"\nabla \cdot E = 0", max_width=6.0)
    assert isinstance(neq_box[1], MathTex)
    assert isinstance(nabla_box[1], MathTex)


def test_make_equation_box_wraps_long_latex_and_pipe_clauses_without_downgrading() -> None:
    long_eq = r"F_{net} = ma = -kx - c\dot{x} + F_0 \cos(\omega t)"
    wrapped_box = make_equation_box(long_eq, max_width=4.7)
    crushed_single = make_math(long_eq, font_size=int(round(24 * 1.45)), max_width=4.7 - 0.85)

    assert isinstance(wrapped_box[1], VGroup)
    assert 2 <= len(wrapped_box[1].submobjects) <= 3
    assert all(isinstance(mob, MathTex) for mob in wrapped_box[1].submobjects)
    assert wrapped_box[0].width <= 4.7 + 1e-6
    assert wrapped_box[0].width >= wrapped_box[1].width + 0.85 - 1e-6
    assert wrapped_box[0].height >= wrapped_box[1].height + 0.42 - 1e-6
    assert wrapped_box[1].z_index == 10
    assert all(mob.z_index == 10 for mob in wrapped_box[1].submobjects)
    assert max(mob.height for mob in wrapped_box[1].submobjects) > crushed_single.height

    thermo_box = make_equation_box(
        r"\Delta G^\circ = \Delta H^\circ - T\Delta S^\circ = -RT \ln K",
        max_width=4.7,
    )
    assert isinstance(thermo_box[1], VGroup)
    assert all(isinstance(mob, MathTex) for mob in thermo_box[1].submobjects)
    assert all(not mob.original_text.endswith(r"\Delta") for mob in thermo_box[1].submobjects)

    delim_box = make_equation_box(
        r"y = \left(\frac{a + b + c + d}{e + f + g}\right) + \left(\frac{x + y + z}{w}\right)",
        max_width=4.7,
    )
    assert isinstance(delim_box[1], VGroup)
    assert all(isinstance(mob, MathTex) for mob in delim_box[1].submobjects)

    poly_box = make_equation_box(r"y = ax^3 + bx^2 + cx + d + e + f", max_width=4.7)
    assert isinstance(poly_box[1], VGroup)
    assert all(isinstance(mob, MathTex) for mob in poly_box[1].submobjects)

    pipe_math_box = make_equation_box(r"F = -kx | PE = \frac{1}{2}kx^2", max_width=4.7)
    assert isinstance(pipe_math_box[1], VGroup)
    assert [mob.original_text for mob in pipe_math_box[1].submobjects] == [
        "F = -kx",
        r"PE = \frac{1}{2}kx^2",
    ]
    assert all(isinstance(mob, MathTex) for mob in pipe_math_box[1].submobjects)

    cond_prob_box = make_equation_box(r"P(A | B) = \frac{P(A \cap B)}{P(B)}", max_width=4.7)
    assert isinstance(cond_prob_box[1], VGroup)
    assert all(isinstance(mob, MathTex) for mob in cond_prob_box[1].submobjects)
    assert cond_prob_box[1].submobjects[0].original_text == "P(A | B)"

    narrow_prose_pipe = make_equation_box("Direct: y = kx   |   Inverse: y = k / x", max_width=4.7)
    assert isinstance(narrow_prose_pipe[1], Text)
    assert narrow_prose_pipe[1].original_text == "Direct: y = kx\nInverse: y = k / x"
    assert narrow_prose_pipe[0].width <= 4.7 + 1e-6

    tall_box = make_equation_box(
        r"\frac{1}{a}\n\frac{1}{b}\n\frac{1}{c}\n\frac{1}{d}\n\frac{1}{e}",
        max_width=4.7,
    )
    assert isinstance(tall_box[1], VGroup)
    assert tall_box[1].height <= 2.4 + 1e-6


def test_make_equation_box_strips_outer_math_delimiters_before_wrapping_and_keeps_inline_prose() -> None:
    base = r"F_{net} = ma = -kx - c\dot{x} + F_0 \cos(\omega t)"
    for wrapped_expr in (
        f"${base}$",
        f"$${base}$$",
        rf"\[{base}\]",
        rf"\({base}\)",
    ):
        box = make_equation_box(wrapped_expr, max_width=4.7)
        assert isinstance(box[1], VGroup)
        assert 2 <= len(box[1].submobjects) <= 3
        assert all(isinstance(mob, MathTex) for mob in box[1].submobjects)
        assert all("$" not in mob.original_text for mob in box[1].submobjects)
        assert box[0].width <= 4.7 + 1e-6

    inline_prose = make_equation_box("Force ($F = ma$) | Work ($W = Fd$)", max_width=4.7)
    assert isinstance(inline_prose[1], Text)
    assert inline_prose[1].original_text == "Force (F = ma)\nWork (W = Fd)"
    assert "$" not in inline_prose[1].original_text
    assert inline_prose[0].width <= 4.7 + 1e-6


def test_make_math_text_fallback_normalizes_inline_latex_and_newlines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []
    real_text = Text

    def _recording_text(text: str, *args, **kwargs):
        captured.append(text)
        return real_text(text, *args, **kwargs)

    monkeypatch.setattr("manim_layout.shutil.which", lambda _cmd: None)
    monkeypatch.setattr("manim_layout.Text", _recording_text)
    mob = make_math(r"\frac{1}{2} kx^2\nE_A > 0", color=BLUE, max_width=4.0)

    assert isinstance(mob, Text)
    assert captured == ["1/2 kx²\nEₐ > 0"]
    assert mob.text == "1/2kx²Eₐ>0"
    assert r"\n" not in captured[0]
    assert r"\frac" not in captured[0]


def test_bare_math_scripts_normalize_in_titles_and_labels_without_mangling_identifiers() -> None:
    title = make_title("Boyle: P_1 V_1 = P_2 V_2, E_A vs E_a, PE_s = 0.5kx^2")
    assert title.original_text == "Boyle: P₁ V₁ = P₂ V₂, Eₐ vs Eₐ, PEₛ = 0.5kx²"

    ion_title = make_title("F_s at 10^-3 M with H^+ and x^2")
    assert ion_title.original_text == "Fₛ at 10⁻³ M with H⁺ and x²"

    safe_title = make_title("scene_01 axes_plot my_variable final_value f(x)")
    assert safe_title.original_text == "scene_01 axes_plot my_variable final_value f(x)"

    _axes, axis_labels, _ticks = make_labeled_axes(
        x_range=[0, 4, 1],
        y_range=[0, 4, 1],
        x_label="V_1 (L)",
        y_label="P_1 (atm)",
    )
    assert axis_labels[0].original_text == "V₁ (L)"
    assert axis_labels[1].original_text == "P₁ (atm)"

    flow = layout_flow_row(
        [make_card("Start"), make_card("End")],
        labels=["E_a -> x^2"],
    )
    flow_texts = [mob.original_text for mob in flow.submobjects if isinstance(mob, Text)]
    assert "Eₐ -> x²" in flow_texts

    stack = layout_energy_stack(
        [("E_1 ground", BLUE), ("E_2 excited", YELLOW)],
        transition=(0, 1, "E_A = h*f", YELLOW),
    )
    stack_texts = [mob.original_text for mob in stack.submobjects if isinstance(mob, Text)]
    assert "E₁ ground" in stack_texts
    assert "E₂ excited" in stack_texts
    assert "Eₐ = h*f" in stack_texts


def test_braced_scripts_escaped_spaces_and_unknown_tex_words_normalize_cleanly() -> None:
    title = make_title(r"Force F_{app} = kx at (0.20\ m, 40\ N) with \Work = PE_el")
    assert title.original_text == "Force Fₐₚₚ = kx at (0.20 m, 40 N) with Work = PEₑₗ"
    assert "{" not in title.original_text
    assert "\\" not in title.original_text

    fallback_sub = make_title("G_{reactants} -> G_{products} and x^{2} = 4")
    assert fallback_sub.original_text == "G (reactants) -> G (products) and x² = 4"
    assert "{" not in fallback_sub.original_text

    identifiers = make_title("Keep scene_01, axes_plot, my_var, and Rate_1 intact")
    assert identifiers.original_text == "Keep scene_01, axes_plot, my_var, and Rate_1 intact"


def test_make_card_normalizes_literal_newlines_and_inline_latex() -> None:
    card = make_card(
        r"Boyle's Law ($\Delta T = 0$)",
        r"P \propto \frac{1}{V}\nP_1 V_1 = P_2 V_2\nT \neq 0",
    )
    title_mob, body_mob = card[1][0], card[1][1]
    assert title_mob.original_text == "Boyle's Law (ΔT = 0)"
    assert body_mob.original_text == "P ∝ 1/V\nP₁ V₁ = P₂ V₂\nT ≠ 0"
    assert r"\n" not in body_mob.original_text
    assert r"\propto" not in body_mob.original_text
    assert r"\frac" not in body_mob.original_text

    wave_card = make_card("Waves", r"c = \lambda \nu\n\nabla \cdot E = 0")
    assert wave_card[1][1].original_text == "c = λ ν\n∇ · E = 0"


def test_double_escaped_latex_commands_repaired_while_preserving_line_breaks() -> None:
    expr = r"f(x) = x^2 \\quad \\implies \\quad f'(1) = 2"
    sanitized = _sanitize_latex_expression(expr)
    assert sanitized == r"f(x) = x^2 \quad \implies \quad f'(1) = 2"
    assert r"\\quad" not in sanitized
    assert r"\\implies" not in sanitized

    unicode_out = _normalize_inline_latex_to_unicode(expr)
    assert unicode_out == "f(x) = x² ⇒ f'(1) = 2"
    assert "quad" not in unicode_out
    assert "implies" not in unicode_out
    assert "\\" not in unicode_out

    assert _sanitize_latex_expression(r"a \\ b") == r"a \\ b"
    assert _sanitize_latex_expression(r"a \\\\") == r"a \\\\"
    assert _sanitize_latex_expression("a \\\\\nb") == "a \\\\\nb"
    assert _sanitize_latex_expression(r"a \\[4pt] b") == r"a \\[4pt] b"
    assert _sanitize_latex_expression(r"a \\\\[4pt] b") == r"a \\\\[4pt] b"


def test_tex_to_unicode_map_covers_arrows_and_operators() -> None:
    cases = [
        (r"a \implies b", "a ⇒ b"),
        (r"a \Rightarrow b", "a ⇒ b"),
        (r"a \Leftarrow b", "a ⇐ b"),
        (r"a \iff b", "a ⇔ b"),
        (r"a \longrightarrow b", "a → b"),
        (r"a \longleftarrow b", "a ← b"),
        (r"x \mapsto x^2", "x ↦ x²"),
        (r"a \approx b", "a ≈ b"),
        (r"a \propto b", "a ∝ b"),
        (r"x \to \infty", "x → ∞"),
        (r"a \pm b", "a ± b"),
        (r"a \mp b", "a ∓ b"),
        (r"a \cdot b", "a · b"),
        (r"a \times b", "a × b"),
        (r"a \div b", "a ÷ b"),
    ]
    for raw, expected in cases:
        got = _normalize_inline_latex_to_unicode(raw)
        assert got == expected, f"{raw!r} -> {got!r} != {expected!r}"
        assert "\\" not in got


def test_backslash_unicode_greek_sanitizes_and_normalizes_cleanly() -> None:
    raw = r"\Δv / \Δt"
    assert _normalize_inline_latex_to_unicode(raw) == "Δv / Δt"
    sanitized = _sanitize_latex_expression(raw)
    assert sanitized == r"\Delta v / \Delta t"
    assert r"\\Delta" not in sanitized


def test_expand_latex_wrappers_parenthesizes_compound_fractions() -> None:
    assert _expand_latex_wrappers(r"\frac{x^2 - 1}{x - 1}") == "(x^2 - 1)/(x - 1)"
    assert _normalize_inline_latex_to_unicode(r"\frac{x^2 - 1}{x - 1}") == "(x² - 1)/(x - 1)"
    assert _expand_latex_wrappers(r"\frac{1}{2}") == "1/2"
    assert _normalize_inline_latex_to_unicode(r"\frac{1}{2}") == "1/2"
    assert _expand_latex_wrappers(r"\frac{a}{b}") == "a/b"
    assert _normalize_inline_latex_to_unicode(r"\frac{a}{b}") == "a/b"
    assert _expand_latex_wrappers(r"\frac{(x + 1)}{(x - 1)}") == "(x + 1)/(x - 1)"


def test_equation_routing_keeps_prose_contractions_and_units_out_of_mathtex() -> None:
    for prose_eq in (
        "Ohm's Law: V = I R",
        "v = 2 m/s, d = 24 m",
        "slope = 0.25 A/V",
        r"Negative logarithm: -\log_{10}[H_3O^+]",
    ):
        assert _should_render_equation_as_latex(prose_eq) is False, prose_eq
        box = make_equation_box(prose_eq, max_width=8.0)
        assert isinstance(box[1], Text), f"Expected Text for {prose_eq!r}, got {type(box[1])}"

    assert make_equation_box("Ohm's Law: V = I R", max_width=8.0)[1].original_text == "Ohm's Law: V = I R"
    assert make_equation_box("v = 2 m/s, d = 24 m", max_width=8.0)[1].original_text == "v = 2 m/s, d = 24 m"

    mixed = r"pH = -\log_{10}[H_3O^+] (Negative logarithm base 10 of hydronium concentration)"
    assert _should_render_equation_as_latex(mixed) is False
    max_chars = int(max(18, round((4.7 - 0.85) * 7.5)))
    tagged = _split_equation_lines_tagged(mixed, max_chars)
    assert len(tagged) >= 2
    assert tagged[0] == (r"pH = -\log_{10}[H_3O^+]", True)
    assert all(is_tex is False for _, is_tex in tagged[1:])
    assert " ".join(line for line, _ in tagged[1:]) == "(Negative logarithm base 10 of hydronium concentration)"

    mixed_box = make_equation_box(mixed, max_width=4.7)
    assert isinstance(mixed_box[1], VGroup)
    assert isinstance(mixed_box[1].submobjects[0], MathTex)
    assert all(isinstance(mob, Text) for mob in mixed_box[1].submobjects[1:])
    prose_joined = " ".join(mob.original_text for mob in mixed_box[1].submobjects[1:])
    assert "Negative logarithm base 10" in prose_joined
    assert "of hydronium concentration" in prose_joined


def test_non_unicode_subscripts_drop_underscore_without_corrupting_snake_case() -> None:
    title_text = "Basic Solutions and the Ion Product Constant K_w"
    assert _normalize_inline_latex_to_unicode(title_text) == (
        "Basic Solutions and the Ion Product Constant Kw"
    )
    mixed = "K_b, F_g, v_y with scene_01 and my_var_name"
    assert _normalize_inline_latex_to_unicode(mixed) == "Kb, Fg, vy with scene_01 and my_var_name"


def test_make_title_and_make_card_repair_double_escaped_latex() -> None:
    title = make_title(r"Derivative: f(x) = x^2 \\quad \\implies \\quad f'(1) = 2")
    assert isinstance(title, Text)
    assert title.original_text == "Derivative: f(x) = x² ⇒ f'(1) = 2"
    assert "quad" not in title.original_text
    assert "implies" not in title.original_text

    card = make_card(
        r"Free Energy \\Delta G",
        r"x^2 \\quad \\implies \\quad 2x\n\\frac{a}{b}",
    )
    assert isinstance(card, VGroup)
    assert len(card.submobjects) == 2
    assert card[1][0].original_text == "Free Energy ΔG"
    assert card[1][1].original_text == "x² ⇒ 2x\na/b"
    assert "quad" not in card[1][1].original_text
    assert "implies" not in card[1][1].original_text

