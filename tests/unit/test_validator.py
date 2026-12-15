"""Unit tests for static AST pre-validation and sandbox bypass blocking."""

from __future__ import annotations

import pytest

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
