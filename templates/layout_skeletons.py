"""Deterministic Python layout skeletons replacing legacy 25-row Postgres Template RAG."""

from __future__ import annotations

from pydantic import BaseModel

from schemas import VisualArchetype


class LayoutSkeleton(BaseModel):
    archetype: VisualArchetype
    description: str
    code: str


LAYOUT_SKELETONS: dict[VisualArchetype, LayoutSkeleton] = {
    "axes_plot": LayoutSkeleton(
        archetype="axes_plot",
        description="Coordinate axes with Text labels, plotted curve, moving point, and sequential captions.",
        code='''from manim import *
from manim_layout import CaptionManager, fit_to_stage, make_equation_box, make_title, place_label_with_clearance


class GeneratedScene(Scene):
    def construct(self):
        title = make_title("Function Plot & Rate of Change", color=BLUE)
        captions = CaptionManager(self)
        self.play(Write(title), run_time=0.6)

        axes = Axes(
            x_range=[-3, 3, 1],
            y_range=[-1, 9, 2],
            x_length=5.6,
            y_length=3.4,
            axis_config={"include_numbers": False},
            tips=True,
        )
        x_lbl = Text("x", font_size=22, color=WHITE).set_z_index(10)
        y_lbl = Text("f(x)", font_size=22, color=WHITE).set_z_index(10)
        axis_labels = axes.get_axis_labels(x_label=x_lbl, y_label=y_lbl)
        eq_box = make_equation_box("f(x) = x²", color=YELLOW).next_to(axes, RIGHT, buff=0.6)
        fit_to_stage(VGroup(axes, axis_labels, eq_box))
        curve = axes.plot(lambda x: x ** 2, x_range=[-2.5, 2.5], color=YELLOW)

        self.play(Create(axes), Write(axis_labels), FadeIn(eq_box), run_time=1.2)
        self.play(Create(curve), run_time=1.0)
        captions.show("The curve shows how y changes with the square of x.")

        dot = Dot(axes.c2p(2, 4), color=ORANGE)
        dot_lbl = place_label_with_clearance(
            Text("(2, 4)", font_size=20, color=ORANGE),
            dot,
            direction=UR,
            obstacles=[axes, curve, axis_labels, eq_box, dot],
        )
        self.play(FadeIn(dot), Write(dot_lbl), run_time=0.8)
        self.wait(2.0)

        captions.show("Each plotted point links input values to output height.")
        self.wait(2.2)
''',
    ),
    "two_panel_comparison": LayoutSkeleton(
        archetype="two_panel_comparison",
        description="Side-by-side comparison cards arranged cleanly with Equation summary and sequential captions.",
        code='''from manim import *
from manim_layout import CaptionManager, layout_two_panels, make_card, make_equation_box, make_title


class GeneratedScene(Scene):
    def construct(self):
        title = make_title("Direct vs. Inverse Comparison", color=BLUE)
        captions = CaptionManager(self)
        self.play(Write(title), run_time=0.6)

        left_card = make_card(
            "Case A: Direct Input",
            "Quantity rises together\\nDouble x gives double y",
            color=BLUE,
            width=4.4,
            min_height=2.1,
        )
        right_card = make_card(
            "Case B: Inverse Input",
            "Output drops as x grows\\nDouble x gives half y",
            color=ORANGE,
            width=4.4,
            min_height=2.1,
        )
        panels = layout_two_panels(left_card, right_card, buff=0.9)
        summary = make_equation_box("Direct: y = kx   |   Inverse: y = k / x", color=YELLOW)
        summary.next_to(panels, DOWN, buff=0.45)

        self.play(FadeIn(left_card), FadeIn(right_card), run_time=1.1)
        captions.show("Compare how both cases respond when the input increases.")
        self.wait(2.0)

        self.play(FadeIn(summary), run_time=0.9)
        captions.show("Balanced proportions distinguish direct and inverse trends.")
        self.wait(2.2)
''',
    ),
    "process_flow": LayoutSkeleton(
        archetype="process_flow",
        description="Step-by-step left-to-right flow of auto-sized cards linked by edge-to-edge arrows.",
        code='''from manim import *
from manim_layout import CaptionManager, layout_flow_row, make_card, make_title


class GeneratedScene(Scene):
    def construct(self):
        title = make_title("Three-Stage Process Flow", color=TEAL)
        captions = CaptionManager(self)
        self.play(Write(title), run_time=0.6)

        step1 = make_card("1. Input", "Reactants enter\\nInitial energy state", color=BLUE, width=2.9)
        step2 = make_card("2. Transform", "Bonds rearrange\\nIntermediate state", color=YELLOW, width=2.9)
        step3 = make_card("3. Output", "Stable products\\nEnergy released", color=GREEN, width=2.9)
        flow = layout_flow_row([step1, step2, step3], buff=0.95, arrow_color=WHITE, labels=["mix", "stabilize"])

        self.play(FadeIn(step1), run_time=0.7)
        captions.show("Step 1 introduces the starting inputs in the left stage.")
        self.wait(1.6)

        self.play(FadeIn(flow[3]), FadeIn(flow[5]), FadeIn(step2), run_time=0.9)
        self.play(FadeIn(flow[4]), FadeIn(flow[6]), FadeIn(step3), run_time=0.9)
        captions.show("Arrows connect each stage cleanly without text overlap.")
        self.wait(2.2)
''',
    ),
    "energy_stack": LayoutSkeleton(
        archetype="energy_stack",
        description="Stacked energy levels with left-side labels and an offset vertical transition arrow.",
        code='''from manim import *
from manim_layout import CaptionManager, layout_energy_stack, make_title


class GeneratedScene(Scene):
    def construct(self):
        title = make_title("Discrete Energy Level Transition", color=YELLOW)
        captions = CaptionManager(self)
        self.play(Write(title), run_time=0.6)

        diagram = layout_energy_stack(
            levels=[
                ("Ground State E₁", BLUE),
                ("First Excited E₂", TEAL),
                ("High Excited E₃*", ORANGE),
            ],
            transition=(2, 0, "γ photon", YELLOW),
        )
        self.play(Create(diagram), run_time=1.3)
        captions.show("Particles occupy discrete horizontal energy levels.")
        self.wait(2.0)

        self.play(Indicate(diagram[6], color=YELLOW), run_time=0.9)
        captions.show("Dropping from E₃* to E₁ emits a single γ photon.")
        self.wait(2.2)
''',
    ),
    "particle_motion": LayoutSkeleton(
        archetype="particle_motion",
        description="Bounded container showing animated particle dots and clearance-placed labels.",
        code='''from manim import *
from manim_layout import CaptionManager, fit_to_stage, make_title, place_label_with_clearance


class GeneratedScene(Scene):
    def construct(self):
        title = make_title("Charged Particle Motion", color=BLUE)
        captions = CaptionManager(self)
        self.play(Write(title), run_time=0.6)

        chamber = RoundedRectangle(
            corner_radius=0.2,
            width=7.0,
            height=3.2,
            color=BLUE,
            fill_color=BLUE,
            fill_opacity=0.08,
            stroke_width=2.5,
        )
        fit_to_stage(chamber)

        p1 = Dot(chamber.get_center() + LEFT * 2.0 + UP * 0.5, radius=0.18, color=RED)
        p2 = Dot(chamber.get_center() + LEFT * 2.0 + DOWN * 0.5, radius=0.18, color=YELLOW)
        lbl1 = place_label_with_clearance(
            Text("Ion A⁺", font_size=20, color=RED),
            p1,
            direction=UP,
            obstacles=[p1, p2],
        )
        lbl2 = place_label_with_clearance(
            Text("Electron e⁻", font_size=20, color=YELLOW),
            p2,
            direction=DOWN,
            obstacles=[p1, p2, lbl1],
        )

        self.play(Create(chamber), FadeIn(p1), FadeIn(p2), Write(lbl1), Write(lbl2), run_time=1.1)
        captions.show("Two charged particles begin on the left side of the field.")
        self.wait(1.8)

        self.play(
            p1.animate.shift(RIGHT * 3.8),
            lbl1.animate.shift(RIGHT * 3.8),
            p2.animate.shift(RIGHT * 3.8),
            lbl2.animate.shift(RIGHT * 3.8),
            run_time=1.8,
        )
        captions.show("Both particle markers and labels translate together cleanly.")
        self.wait(2.0)
''',
    ),
    "geometric_diagram": LayoutSkeleton(
        archetype="geometric_diagram",
        description="Centered geometric figure with exterior clearance-checked labels and side equation box.",
        code='''from manim import *
from manim_layout import CaptionManager, fit_to_stage, make_equation_box, make_title, place_label_with_clearance


class GeneratedScene(Scene):
    def construct(self):
        title = make_title("Right Triangle Area Relation", color=GREEN)
        captions = CaptionManager(self)
        self.play(Write(title), run_time=0.6)

        tri = Polygon(
            ORIGIN,
            RIGHT * 2.8,
            RIGHT * 2.8 + UP * 2.1,
            color=WHITE,
            fill_color=BLUE,
            fill_opacity=0.15,
            stroke_width=3.0,
        )
        lbl_a = Text("a = 3", font_size=22, color=BLUE).set_z_index(10)
        lbl_b = Text("b = 4", font_size=22, color=GREEN).set_z_index(10)
        lbl_c = Text("c = 5", font_size=22, color=YELLOW).set_z_index(10)

        lbl_a.next_to(tri.get_right(), RIGHT, buff=0.32)
        lbl_b.next_to(tri.get_bottom(), DOWN, buff=0.32)
        lbl_c.move_to(tri.get_center() + UL * 0.95)

        eq_box = make_equation_box("a² + b² = c²   (9 + 16 = 25)", color=YELLOW)
        diagram = VGroup(tri, lbl_a, lbl_b, lbl_c)
        layout = fit_to_stage(VGroup(diagram, eq_box).arrange(RIGHT, buff=1.1))

        self.play(Create(layout), run_time=1.4)
        captions.show("Each leg and hypotenuse receives a clear exterior label.")
        self.wait(2.0)

        highlight = place_label_with_clearance(
            Text("90° angle", font_size=18, color=ORANGE),
            tri.get_corner(DR),
            direction=DR,
            obstacles=[tri, lbl_a, lbl_b, lbl_c, eq_box],
        )
        self.play(FadeIn(highlight), run_time=0.8)
        captions.show("Clearance placement prevents labels from crossing lines.")
        self.wait(2.2)
''',
    ),
}


def get_skeleton(archetype: VisualArchetype) -> LayoutSkeleton:
    """Return the deterministic Python layout skeleton matching an archetype."""
    return LAYOUT_SKELETONS[archetype]


def format_skeleton_context(archetype: VisualArchetype) -> str:
    """Format one compact layout skeleton as Stage B guidance."""
    skel = get_skeleton(archetype)
    return (
        f"Deterministic Layout Skeleton ({skel.archetype}):\n"
        f"{skel.description}\n"
        "Reuse the `manim_layout` helpers shown below instead of guessing raw coordinates:\n"
        f"```python\n{skel.code.strip()}\n```"
    )
