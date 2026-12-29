"""Unit tests for static AST pre-validation, live API introspection, and sandbox blocking."""

from __future__ import annotations

import inspect

import pytest

import manim_layout
from repair_context import format_helper_signatures
from validator import validate_manim_code

pytestmark = pytest.mark.unit


def test_valid_scene_with_manim_layout_passes() -> None:
    code = """from manim import *
from manim_layout import CaptionManager, make_title

class GeneratedScene(Scene):
    def construct(self):
        title = make_title("Law of Inertia", color=BLUE)
        captions = CaptionManager(self)
        ax = Axes(axis_config={"include_numbers": False})
        x_lbl = Text("t", font_size=22).set_z_index(10)
        y_lbl = Text("x", font_size=22).set_z_index(10)
        labels = ax.get_axis_labels(x_label=x_lbl, y_label=y_lbl)
        self.play(Write(title), Create(ax), Write(labels))
        captions.show("Motion continues at constant velocity.")
        self.wait(2)
"""
    res = validate_manim_code(code)
    assert res.valid, res.errors


def test_valid_edge_cases_have_zero_false_positives() -> None:
    code = """from manim import *
from manim_layout import fit_to_stage, make_labeled_axes

class GeneratedScene(Scene):
    def helper(self, msg):
        idx = msg.find("=")
        return msg if idx >= 0 else msg

    def construct(self):
        axes, labels, ticks = make_labeled_axes(
            x_range=[-2, 3, 1],
            y_range=[-1, 5, 1],
            x_ticks=[-1, 1, 2],
            y_ticks=[1, 2, 4],
        )
        c1 = axes.plot(lambda x: x + 2, x_range=[0, 2], color=BLUE, use_smoothing=True)
        c2 = axes.plot(lambda x: 0.5 * x ** 2, x_range=[0, 2], color=YELLOW)
        area = axes.get_area(c1, x_range=[0, 2], bounded_graph=c2, color=TEAL, opacity=0.3, fill_opacity=0.25)
        tri = Polygon(ORIGIN, RIGHT, UP, color=GREEN, fill_opacity=0.2, stroke_width=2.0)
        dots = [Dot(axes.c2p(i, i), color=ORANGE) for i in range(3)]
        note = Text(self.helper("y = x"), font_size=20)
        fit_to_stage(VGroup(axes, labels, ticks, c1, c2, area, tri, note, *dots))
        self.play(GrowFromEdge(tri, DOWN), FadeIn(area))
        self.play(dots[0].animate.shift(RIGHT * 0.2))
        self.wait(1)
"""
    res = validate_manim_code(code)
    assert res.valid, res.errors


def test_syntax_and_structure_errors_rejected() -> None:
    assert not validate_manim_code("class Broken(: pass").valid
    assert not validate_manim_code("from manim import *\nclass Other(Scene):\n    def construct(self): pass\n").valid
    assert not validate_manim_code("from manim import *\nclass GeneratedScene(Scene):\n    pass\n").valid
    assert not validate_manim_code("from manim import *\nclass GeneratedScene(ThreeDScene):\n    def construct(self): pass\n").valid


@pytest.mark.parametrize(
    "code",
    [
        "from manim import MathTex as MT\nclass GeneratedScene(Scene):\n    def construct(self): pass\n",
        "import manim\nclass GeneratedScene(Scene):\n    def construct(self): manim.MathTex('x')\n",
        "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self): getattr(__builtins__, 'open')('/etc/passwd')\n",
        "from manim import *\nimport numpy as np\nclass GeneratedScene(Scene):\n    def construct(self): np.loadtxt('x')\n",
        "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        ax = Axes()\n        fn = ax.add_coordinates\n",
        "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        cfg = {'include_numbers': True}\n        Axes(axis_config=cfg)\n",
        "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self): Axes(include_numbers=1)\n",
        "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self): Axes(**{'include_numbers': True})\n",
        "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        ax = Axes()\n        ax.get_axis_labels('x', f'y')\n",
        "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self): Table([['1', '2']])\n",
        "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self): BarChart([1, 2])\n",
        "from manim import *\nprint('side effect')\nclass GeneratedScene(Scene):\n    def construct(self): pass\n",
        "from manim import *\nimport random\nclass GeneratedScene(Scene):\n    def construct(self): random._os.system('id')\n",
        "import os\nclass GeneratedScene(Scene):\n    def construct(self): pass\n",
    ],
)
def test_adversarial_bypasses_and_banned_apis_rejected(code: str) -> None:
    res = validate_manim_code(code)
    assert not res.valid
    assert res.errors


@pytest.mark.parametrize(
    ("code", "expected_substrings"),
    [
        # Polygon invalid curve kwargs (direct and aliased)
        (
            "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        c = Axes().plot(lambda x: x)\n        Polygon(ORIGIN, RIGHT, bottom_curve=c)\n",
            ("bottom_curve", "axes.get_area"),
        ),
        (
            "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        c = Axes().plot(lambda x: x)\n        Polygon(ORIGIN, RIGHT, lower_curve=c)\n",
            ("lower_curve", "axes.get_area"),
        ),
        (
            "from manim import Polygon as Poly, ORIGIN, RIGHT, Scene\nclass GeneratedScene(Scene):\n    def construct(self):\n        Poly(ORIGIN, RIGHT, bottom_curve=None)\n",
            ("bottom_curve", "axes.get_area"),
        ),
        (
            "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        Polygon(ORIGIN, RIGHT, bogus_arg=1)\n",
            ("bogus_arg", "axes.get_area"),
        ),
        # Nonexistent Axes.get_under_graph (call and attr reference)
        (
            "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        ax = Axes()\n        c = ax.plot(lambda x: x)\n        ax.get_under_graph(c, x_range=[0, 1])\n",
            ("get_under_graph", "axes.get_area"),
        ),
        (
            "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        ax = Axes()\n        fn = ax.get_under_graph\n",
            ("get_under_graph", "axes.get_area"),
        ),
        # Banned/nonexistent GrowFromBottom animation
        (
            "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        self.play(GrowFromBottom(Square()))\n",
            ("GrowFromBottom", "GrowFromEdge(mobject, DOWN)"),
        ),
        (
            "from manim import Scene, GrowFromBottom\nclass GeneratedScene(Scene):\n    def construct(self): pass\n",
            ("GrowFromBottom", "GrowFromEdge(mobject, DOWN)"),
        ),
        (
            "import manim\nclass GeneratedScene(manim.Scene):\n    def construct(self):\n        manim.GrowFromBottom(manim.Square())\n",
            ("GrowFromBottom", "GrowFromEdge(mobject, DOWN)"),
        ),
        # Nonexistent Text.find (direct, via variable, via make_title, via place_label_with_clearance)
        (
            "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        Text('hello').find('e')\n",
            ("Text", "find", "str"),
        ),
        (
            "from manim import *\nfrom manim_layout import make_title\nclass GeneratedScene(Scene):\n    def construct(self):\n        t = make_title('hello')\n        t.find('e')\n",
            ("Text", "find", "str"),
        ),
        (
            "from manim import *\nfrom manim_layout import place_label_with_clearance\nclass GeneratedScene(Scene):\n    def construct(self):\n        lbl = place_label_with_clearance(Text('hi'), Dot())\n        lbl.find('h')\n",
            ("Text", "find", "str"),
        ),
        # Guessed kwargs on manim_layout helpers
        (
            "from manim import *\nfrom manim_layout import fit_to_stage\nclass GeneratedScene(Scene):\n    def construct(self):\n        fit_to_stage(Square(), max_width=10.0)\n",
            ("max_width", "max_w="),
        ),
        (
            "from manim import *\nimport manim_layout as ml\nclass GeneratedScene(Scene):\n    def construct(self):\n        ml.fit_to_stage(Square(), max_height=3.0)\n",
            ("max_height", "max_h="),
        ),
        (
            "from manim import *\nfrom manim_layout import make_equation_box\nclass GeneratedScene(Scene):\n    def construct(self):\n        make_equation_box(text='E = mc^2')\n",
            ("text", "equation"),
        ),
        (
            "from manim import *\nfrom manim_layout import make_card\nclass GeneratedScene(Scene):\n    def construct(self):\n        make_card('Step 1', subtitle='Details')\n",
            ("subtitle", "body="),
        ),
        (
            "from manim import *\nfrom manim_layout import place_label_with_clearance\nclass GeneratedScene(Scene):\n    def construct(self):\n        place_label_with_clearance(Text('x'), Dot(), offset=0.3)\n",
            ("offset", "buff="),
        ),
        (
            "from manim import *\nfrom manim_layout import CaptionManager\nclass GeneratedScene(Scene):\n    def construct(self):\n        caps = CaptionManager(self)\n        caps.show('hi', duration=1.0)\n",
            ("duration", "run_time="),
        ),
        (
            "from manim import *\nfrom manim_layout import layout_two_panels\nclass GeneratedScene(Scene):\n    def construct(self):\n        layout_two_panels(Square(), Circle(), spacing=0.5)\n",
            ("spacing", "buff="),
        ),
        # Undefined Manim class / import / method
        (
            "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        RoundedBox(width=2)\n",
            ("RoundedBox",),
        ),
        (
            "from manim import Scene, TotallyFakeShape\nclass GeneratedScene(Scene):\n    def construct(self): pass\n",
            ("TotallyFakeShape",),
        ),
        (
            "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        ax = Axes()\n        ax.plot_tangent_line(None)\n",
            ("plot_tangent_line",),
        ),
        (
            "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        ax = Axes()\n        c = ax.plot(lambda x: x)\n        ax.get_area(c, bottom_curve=c)\n",
            ("bottom_curve", "Axes.get_area"),
        ),
        (
            "from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        d = Dot()\n        self.play(d.animate.set_glow(True))\n",
            ("set_glow",),
        ),
        (
            "from manim import *\nfrom manim_layout import make_labeled_axes\nclass GeneratedScene(Scene):\n    def construct(self):\n        ax, lbls, ticks = make_labeled_axes(x_range=[0, 2, 1], y_range=[0, 2, 1])\n        ax.get_under_graph(None)\n",
            ("get_under_graph", "axes.get_area"),
        ),
    ],
)
def test_v3_crash_classes_rejected_with_hints(
    code: str, expected_substrings: tuple[str, ...]
) -> None:
    res = validate_manim_code(code)
    assert not res.valid, f"Expected failure for:\n{code}"
    joined = "\n".join(res.errors)
    for substr in expected_substrings:
        assert substr in joined, f"Expected {substr!r} in errors:\n{joined}"


def test_repair_context_helper_signatures_reflect_live_introspection() -> None:
    summary = format_helper_signatures()
    public_funcs = [
        name
        for name, obj in vars(manim_layout).items()
        if not name.startswith("_")
        and inspect.isfunction(obj)
        and obj.__module__ == "manim_layout"
    ]
    assert public_funcs
    for name in public_funcs:
        assert f"- {name}(" in summary
        sig = inspect.signature(getattr(manim_layout, name))
        for param_name in sig.parameters:
            assert param_name in summary
    assert "- CaptionManager(" in summary
    assert "- CaptionManager.build(text)" in summary
    assert "- CaptionManager.show(text," in summary
    assert "- Axes.get_area(" in summary
    assert "bounded_graph=" in summary


def test_validator_allows_make_math_and_still_rejects_raw_tex() -> None:
    allowed = """from manim import *
from manim_layout import make_math

class GeneratedScene(Scene):
    def construct(self):
        eq = make_math(r"\\frac{a}{b}", color=YELLOW, font_size=36, max_width=5.0)
        self.play(Write(eq))
        self.wait(1)
"""
    assert validate_manim_code(allowed).valid

    raw_mathtex = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        self.add(MathTex("x"))
"""
    raw_template = """from manim import *
class GeneratedScene(Scene):
    def construct(self):
        TexTemplate()
"""
    assert not validate_manim_code(raw_mathtex).valid
    assert not validate_manim_code(raw_template).valid


@pytest.mark.parametrize(
    ("code", "expected_substrings"),
    [
        (
            'from manim import *\nfrom manim_layout import make_math\nclass GeneratedScene(Scene):\n    def construct(self):\n        make_math("Negative logarithm base 10 of hydronium concentration")\n',
            ("use make_equation_box or Text for prose/units",),
        ),
        (
            'from manim import *\nfrom manim_layout import make_math\nclass GeneratedScene(Scene):\n    def construct(self):\n        make_math("Ohm\'s Law: V = I R")\n',
            ("use make_equation_box or Text for prose/units",),
        ),
        (
            'from manim import *\nfrom manim_layout import make_math\nclass GeneratedScene(Scene):\n    def construct(self):\n        make_math("v = 2 m/s, d = 24 m")\n',
            ("use make_equation_box or Text for prose/units",),
        ),
        (
            'from manim import *\nfrom manim_layout import make_math\nclass GeneratedScene(Scene):\n    def construct(self):\n        make_math("f(x) = x^2 \\\\\\\\quad \\\\\\\\implies f\'(1) = 2")\n',
            ("quad",),
        ),
        (
            'from manim import *\nfrom manim_layout import make_equation_box\nclass GeneratedScene(Scene):\n    def construct(self):\n        make_equation_box("f(x) = x^2 \\\\\\\\quad \\\\\\\\implies f\'(1) = 2")\n',
            ("quad",),
        ),
        (
            'from manim import *\nfrom manim_layout import make_math\nclass GeneratedScene(Scene):\n    def construct(self):\n        make_math("\\frac{1}{2}")\n',
            ('Use r"..." raw strings',),
        ),
        (
            'from manim import *\nfrom manim_layout import make_math\nclass GeneratedScene(Scene):\n    def construct(self):\n        make_math("\\times")\n',
            ('Use r"..." raw strings',),
        ),
        (
            'from manim import *\nfrom manim_layout import make_math\nclass GeneratedScene(Scene):\n    def construct(self):\n        make_math("\\beta + \\right)")\n',
            ('Use r"..." raw strings',),
        ),
        (
            'from manim import *\nfrom manim_layout import make_math\nclass GeneratedScene(Scene):\n    def construct(self):\n        make_math(r"\\Δv / \\Δt")\n',
            ("Δ",),
        ),
        (
            'from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        Text(r"\\Δv / \\Δt")\n',
            ("Δ",),
        ),
        (
            'from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        Text("v_0=2")\n',
            ("make_math", "make_equation_box"),
        ),
        (
            'from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        Text("K_w = 10^-14")\n',
            ("make_math", "make_equation_box"),
        ),
        (
            'from manim import *\nclass GeneratedScene(Scene):\n    def construct(self):\n        Text(r"\\frac{a}{b}")\n',
            ("make_math", "make_equation_box"),
        ),
    ],
)
def test_shift_left_latex_and_text_string_bugs_rejected(
    code: str, expected_substrings: tuple[str, ...]
) -> None:
    res = validate_manim_code(code)
    assert not res.valid, f"Expected failure for:\n{code}"
    joined = "\n".join(res.errors)
    for substr in expected_substrings:
        assert substr in joined, f"Expected {substr!r} in errors:\n{joined}"


def test_shift_left_latex_checks_allow_clean_prose_units_and_valid_latex() -> None:
    code = '''from manim import *
from manim_layout import make_equation_box, make_math

class GeneratedScene(Scene):
    def construct(self):
        t1 = Text("Circuit A: 3 A")
        t2 = Text("Step 1: Rise +2")
        t3 = Text("y = 2x + 1")
        t4 = Text("Col A\\tCol B")
        t5 = Text("scene_01 my_var_name")
        eq1 = make_equation_box("Ohm's Law: V = I R")
        eq2 = make_equation_box("v = 2 m/s, d = 24 m")
        eq3 = make_equation_box("Col A\\tCol B")
        m1 = make_math(r"a \\\\ b")
        m2 = make_math("\\\\frac{1}{2}")
        self.add(t1, t2, t3, t4, t5, eq1, eq2, eq3, m1, m2)
'''
    res = validate_manim_code(code)
    assert res.valid, res.errors


def test_shift_left_text_check_survives_manim_layout_star_import() -> None:
    code = '''from manim import *
from manim_layout import *

class GeneratedScene(Scene):
    def construct(self):
        lbl = Text("v_0=2")
        self.add(lbl)
'''
    res = validate_manim_code(code)
    assert not res.valid
    assert any("v_0" in err or "subscript" in err.lower() for err in res.errors)


def test_detect_latex_string_issues_shared_pure_function() -> None:
    from manim_layout import detect_latex_string_issues

    assert detect_latex_string_issues("Ohm's Law: V = I R", mode="math")
    assert not detect_latex_string_issues("Ohm's Law: V = I R", mode="equation_box")
    assert not detect_latex_string_issues("Circuit A: 3 A", mode="text")
    assert not detect_latex_string_issues("Col A\tCol B", mode="text")
    assert not detect_latex_string_issues("Col A\tCol B", mode="equation_box")
    assert detect_latex_string_issues("\times", mode="math")
    assert detect_latex_string_issues("\frac{1}{2}", mode="equation_box")
    assert detect_latex_string_issues("v_0=2", mode="text")
    assert detect_latex_string_issues("K_w = 10^-14", mode="text")
    assert detect_latex_string_issues(r"\frac{a}{b}", mode="text")
    assert detect_latex_string_issues(r"\Δv / \Δt", mode="math")
    assert detect_latex_string_issues(r"\Δv / \Δt", mode="text")
    assert not detect_latex_string_issues(r"a \\ b", mode="math")
    assert not detect_latex_string_issues(r"f(x) = \frac{1}{2}x^2", mode="math")
