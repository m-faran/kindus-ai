"""15 verified, zero-LaTeX Manim Community scene templates for Template RAG."""

from __future__ import annotations

MANIM_TEMPLATES: list[dict[str, str]] = [
    {
        "name": "caption_and_title_scaffold",
        "category": "layout",
        "description": (
            "Reusable 3-zone anti-overlap scaffold with top title, center stage, "
            "auto-scaled bottom caption helper that always fades out the previous caption."
        ),
        "code": """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Concept Overview", font_size=32).to_edge(UP, buff=0.3)
        self.play(FadeIn(title))

        current_caption = None

        def set_caption(msg: str) -> None:
            nonlocal current_caption
            new_cap = Text(msg, font_size=22).to_edge(DOWN, buff=0.3)
            if new_cap.width > 11.5:
                new_cap.scale_to_fit_width(11.5)
            if current_caption is not None:
                self.play(FadeOut(current_caption), FadeIn(new_cap))
            else:
                self.play(FadeIn(new_cap))
            current_caption = new_cap

        box = RoundedRectangle(corner_radius=0.2, width=4.2, height=2.2, color=BLUE)
        label = Text("Center Visual Zone", font_size=24).move_to(box.get_center())
        self.play(Create(box), Write(label))
        set_caption("Step 1: Introduce the main visual cleanly in the center.")
        self.wait(2)

        set_caption("Step 2: Always fade out old captions before showing new ones.")
        self.wait(2)
        self.play(FadeOut(VGroup(title, box, label, current_caption)))
""",
    },
    {
        "name": "coordinate_axes_parabola",
        "category": "algebra",
        "description": (
            "Coordinate axes without LaTeX plotting a quadratic parabola y = x² - 2x - 3, "
            "highlighting the vertex dot, dashed projections, and non-overlapping captions."
        ),
        "code": """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Parabola: y = x² − 2x − 3", font_size=32).to_edge(UP, buff=0.3)
        axes = Axes(
            x_range=[-2, 4, 1],
            y_range=[-5, 5, 1],
            x_length=6.2,
            y_length=3.8,
            axis_config={"include_numbers": False},
        ).shift(UP * 0.1)
        labels = axes.get_axis_labels(
            x_label=Text("x", font_size=22),
            y_label=Text("y", font_size=22),
        )
        curve = axes.plot(lambda x: x**2 - 2 * x - 3, x_range=[-1.5, 3.5], color=BLUE)

        self.play(FadeIn(title), Create(axes), Write(labels))
        self.play(Create(curve))

        vertex = Dot(axes.c2p(1, -4), color=YELLOW, radius=0.09)
        v_dash = DashedLine(axes.c2p(1, 0), axes.c2p(1, -4), color=GRAY)
        h_dash = DashedLine(axes.c2p(0, -4), axes.c2p(1, -4), color=GRAY)
        v_text = Text("Vertex (1, −4)", font_size=20, color=YELLOW).next_to(vertex, RIGHT, buff=0.18)

        caption = Text("The vertex (1, −4) is the lowest point (minimum).", font_size=22).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(vertex), Create(v_dash), Create(h_dash), Write(v_text), FadeIn(caption))
        self.wait(2)
        self.play(FadeOut(VGroup(title, axes, labels, curve, vertex, v_dash, h_dash, v_text, caption)))
""",
    },
    {
        "name": "secant_to_tangent_curve",
        "category": "calculus",
        "description": (
            "Animated secant line sliding toward a tangent line along y = 0.25x² "
            "using ValueTracker and always_redraw with clean Text labels."
        ),
        "code": """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Secant Approaching Tangent", font_size=32).to_edge(UP, buff=0.3)
        axes = Axes(
            x_range=[0, 5, 1],
            y_range=[0, 7, 1],
            x_length=6.2,
            y_length=3.8,
            axis_config={"include_numbers": False},
        ).shift(UP * 0.1)
        labels = axes.get_axis_labels(x_label=Text("x", font_size=22), y_label=Text("y", font_size=22))
        curve = axes.plot(lambda x: 0.25 * x**2, x_range=[0.2, 4.8], color=BLUE)

        self.play(FadeIn(title), Create(axes), Write(labels), Create(curve))

        p1 = Dot(axes.c2p(2, 1), color=YELLOW)
        x2 = ValueTracker(4.2)
        p2 = always_redraw(lambda: Dot(axes.c2p(x2.get_value(), 0.25 * x2.get_value() ** 2), color=RED))
        secant = always_redraw(
            lambda: Line(
                axes.c2p(2, 1),
                axes.c2p(x2.get_value(), 0.25 * x2.get_value() ** 2),
                color=GREEN,
            ).scale(1.6)
        )
        caption = Text("As Δx → 0, the secant line becomes the tangent line.", font_size=22).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(p1), FadeIn(p2), Create(secant), FadeIn(caption))
        self.play(x2.animate.set_value(2.05), run_time=3)
        self.wait(2)
        self.play(FadeOut(VGroup(title, axes, labels, curve, p1, p2, secant, caption)))
""",
    },
    {
        "name": "newton_force_mass_boxes",
        "category": "physics_mechanics",
        "description": (
            "Newton's Second Law (F = ma) comparing a light mass and heavy mass "
            "pushed by equal horizontal force arrows with different accelerations."
        ),
        "code": """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Newton's Second Law: F = ma", font_size=32).to_edge(UP, buff=0.3)
        self.play(FadeIn(title))

        light_box = Square(side_length=0.8, color=BLUE, fill_opacity=0.4).move_to([-4.2, 1.0, 0])
        light_lbl = Text("1 kg", font_size=20).move_to(light_box.get_center())
        light_grp = VGroup(light_box, light_lbl)
        f1 = Arrow([-5.4, 1.0, 0], [-4.65, 1.0, 0], buff=0, color=YELLOW)

        heavy_box = Square(side_length=1.35, color=RED, fill_opacity=0.4).move_to([-4.2, -1.0, 0])
        heavy_lbl = Text("5 kg", font_size=22).move_to(heavy_box.get_center())
        heavy_grp = VGroup(heavy_box, heavy_lbl)
        f2 = Arrow([-5.65, -1.0, 0], [-4.9, -1.0, 0], buff=0, color=YELLOW)

        caption = Text("Equal force F accelerates the lighter mass 5× faster.", font_size=22).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(light_grp), FadeIn(heavy_grp), GrowArrow(f1), GrowArrow(f2), FadeIn(caption))
        self.play(
            light_grp.animate.shift(RIGHT * 7.5),
            f1.animate.shift(RIGHT * 7.5),
            heavy_grp.animate.shift(RIGHT * 2.2),
            f2.animate.shift(RIGHT * 2.2),
            run_time=2.5,
            rate_func=rush_into,
        )
        self.wait(2)
        self.play(FadeOut(VGroup(title, light_grp, heavy_grp, f1, f2, caption)))
""",
    },
    {
        "name": "projectile_trajectory_arc",
        "category": "physics_mechanics",
        "description": (
            "Parabolic projectile trajectory on coordinate axes marking the launch angle, "
            "maximum height peak, and horizontal/vertical velocity arrows."
        ),
        "code": """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Projectile Motion Trajectory", font_size=32).to_edge(UP, buff=0.3)
        axes = Axes(
            x_range=[0, 6, 1],
            y_range=[0, 3.5, 1],
            x_length=6.4,
            y_length=3.6,
            axis_config={"include_numbers": False},
        ).shift(UP * 0.1)
        labels = axes.get_axis_labels(x_label=Text("x", font_size=22), y_label=Text("y", font_size=22))
        arc = axes.plot(lambda x: x - 0.18 * x**2, x_range=[0, 5.55], color=ORANGE)

        ball = Dot(axes.c2p(0, 0), color=YELLOW, radius=0.1)
        peak = Dot(axes.c2p(2.78, 1.39), color=RED, radius=0.09)
        peak_lbl = Text("Peak (v_y = 0)", font_size=20, color=RED).next_to(peak, UP, buff=0.15)
        vx_arrow = Arrow(axes.c2p(2.78, 1.39), axes.c2p(3.8, 1.39), buff=0, color=GREEN)

        caption = Text("Gravity slows v_y to 0 at peak while v_x stays constant.", font_size=22).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(title), Create(axes), Write(labels), FadeIn(caption))
        self.play(MoveAlongPath(ball, arc), Create(arc), run_time=2.5)
        self.play(FadeIn(peak), Write(peak_lbl), GrowArrow(vx_arrow))
        self.wait(2)
        self.play(FadeOut(VGroup(title, axes, labels, arc, ball, peak, peak_lbl, vx_arrow, caption)))
""",
    },
    {
        "name": "shm_mass_spring_wave",
        "category": "physics_oscillations",
        "description": (
            "Simple harmonic motion showing a mass oscillating horizontally around x = 0 "
            "with a restoring force arrow F = -kx and synchronized cosine graph."
        ),
        "code": """from manim import *
import numpy as np


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Simple Harmonic Motion: F = −kx", font_size=32).to_edge(UP, buff=0.3)
        eq_line = DashedLine([0, 0.4, 0], [0, 2.0, 0], color=GRAY)
        eq_lbl = Text("x = 0", font_size=18, color=GRAY).next_to(eq_line, UP, buff=0.08)

        phase = ValueTracker(0.0)
        mass = always_redraw(
            lambda: Square(side_length=0.65, color=BLUE, fill_opacity=0.6).move_to(
                [1.8 * np.cos(phase.get_value()), 1.2, 0]
            )
        )
        axes = Axes(
            x_range=[0, 6.3, 1],
            y_range=[-1.5, 1.5, 1],
            x_length=5.8,
            y_length=2.2,
            axis_config={"include_numbers": False},
        ).shift(DOWN * 1.1)
        wave = axes.plot(lambda t: np.cos(t), x_range=[0, 6.28], color=YELLOW)
        caption = Text("Restoring force always pulls the mass back toward x = 0.", font_size=22).to_edge(DOWN, buff=0.3)

        self.play(FadeIn(title), Create(eq_line), Write(eq_lbl), FadeIn(mass), Create(axes), FadeIn(caption))
        self.play(phase.animate.set_value(2 * PI), Create(wave), run_time=3.5, rate_func=linear)
        self.wait(2)
        self.play(FadeOut(VGroup(title, eq_line, eq_lbl, mass, axes, wave, caption)))
""",
    },
    {
        "name": "simple_pendulum_swing",
        "category": "physics_oscillations",
        "description": (
            "Simple pendulum swinging smoothly using Rotate(..., about_point=...) "
            "around a fixed pivot with vertical equilibrium dashed line and period text."
        ),
        "code": """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Simple Pendulum: T = 2π√(L/g)", font_size=32).to_edge(UP, buff=0.3)
        pivot_pt = UP * 2.1
        pivot = Dot(pivot_pt, color=YELLOW, radius=0.07)
        eq_line = DashedLine(pivot_pt, pivot_pt + DOWN * 3.0, color=GRAY)

        rod = Line(pivot_pt, pivot_pt + DOWN * 2.6, color=WHITE)
        bob = Dot(pivot_pt + DOWN * 2.6, color=BLUE, radius=0.18)
        pendulum = VGroup(rod, bob)
        pendulum.rotate(-PI / 6, about_point=pivot_pt)

        caption = Text("Potential energy peaks at endpoints; kinetic peaks at bottom.", font_size=22).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(title), FadeIn(pivot), Create(eq_line), Create(pendulum), FadeIn(caption))
        self.play(Rotate(pendulum, angle=PI / 3, about_point=pivot_pt), run_time=1.8)
        self.play(Rotate(pendulum, angle=-PI / 3, about_point=pivot_pt), run_time=1.8)
        self.wait(2)
        self.play(FadeOut(VGroup(title, pivot, eq_line, pendulum, caption)))
""",
    },
    {
        "name": "dc_circuit_electron_flow",
        "category": "electricity",
        "description": (
            "Direct Current (DC) battery-and-resistor loop with electrons flowing steadily "
            "in one constant direction above a flat constant I(t) = I₀ graph."
        ),
        "code": """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Direct Current (DC): Steady One-Way Flow", font_size=32).to_edge(UP, buff=0.3)
        loop = RoundedRectangle(corner_radius=0.15, width=5.6, height=1.8, color=GRAY_B).shift(UP * 1.1)
        battery = Rectangle(width=0.6, height=0.8, color=YELLOW, fill_opacity=0.5).move_to(loop.get_left())
        bat_lbl = Text("DC", font_size=18, color=YELLOW).move_to(battery.get_center())

        electrons = VGroup(*[Dot(color=BLUE_B, radius=0.07) for _ in range(6)])
        axes = Axes(
            x_range=[0, 4, 1],
            y_range=[-1.5, 1.5, 1],
            x_length=5.4,
            y_length=1.8,
            axis_config={"include_numbers": False},
        ).shift(DOWN * 1.3)
        dc_line = axes.plot(lambda t: 1.0, x_range=[0, 4], color=GREEN)
        caption = Text("DC drives electrons steadily in one direction: I(t) = I₀.", font_size=22).to_edge(DOWN, buff=0.3)

        self.play(FadeIn(title), Create(loop), FadeIn(battery), Write(bat_lbl), Create(axes), FadeIn(caption))
        self.play(
            *[MoveAlongPath(dot, loop, rate_func=linear) for dot in electrons],
            Create(dc_line),
            run_time=3.0,
        )
        self.wait(2)
        self.play(FadeOut(VGroup(title, loop, battery, bat_lbl, electrons, axes, dc_line, caption)))
""",
    },
    {
        "name": "ac_circuit_sine_wave",
        "category": "electricity",
        "description": (
            "Alternating Current (AC) wire loop with oscillating electrons above a "
            "synchronized sinusoidal current-vs-time graph alternating between +I and -I."
        ),
        "code": """from manim import *
import numpy as np


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Alternating Current (AC): Periodic Reversal", font_size=32).to_edge(UP, buff=0.3)
        wire = Line([-3.0, 1.3, 0], [3.0, 1.3, 0], color=GRAY_B, stroke_width=6)

        phase = ValueTracker(0.0)
        electrons = always_redraw(
            lambda: VGroup(
                *[
                    Dot([x0 + 0.55 * np.sin(phase.get_value()), 1.3, 0], color=BLUE_B, radius=0.08)
                    for x0 in [-2.0, -1.0, 0.0, 1.0, 2.0]
                ]
            )
        )
        axes = Axes(
            x_range=[0, 6.3, 1],
            y_range=[-1.5, 1.5, 1],
            x_length=5.8,
            y_length=2.1,
            axis_config={"include_numbers": False},
        ).shift(DOWN * 1.0)
        labels = axes.get_axis_labels(x_label=Text("t", font_size=20), y_label=Text("I", font_size=20))
        ac_curve = axes.plot(lambda t: np.sin(t), x_range=[0, 6.28], color=ORANGE)
        caption = Text("AC electrons oscillate back and forth as I(t) = I₀ sin(ωt).", font_size=22).to_edge(DOWN, buff=0.3)

        self.play(FadeIn(title), Create(wire), FadeIn(electrons), Create(axes), Write(labels), FadeIn(caption))
        self.play(phase.animate.set_value(2 * PI), Create(ac_curve), run_time=3.5, rate_func=linear)
        self.wait(2)
        self.play(FadeOut(VGroup(title, wire, electrons, axes, labels, ac_curve, caption)))
""",
    },
    {
        "name": "ac_vs_dc_comparison",
        "category": "electricity",
        "description": (
            "Side-by-side comparison panel contrasting DC constant horizontal waveform "
            "on the left against AC sinusoidal reversing waveform on the right."
        ),
        "code": """from manim import *
import numpy as np


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Comparing DC vs. AC Current", font_size=32).to_edge(UP, buff=0.3)
        dc_axes = Axes(x_range=[0, 4, 1], y_range=[-1.5, 1.5, 1], x_length=4.5, y_length=2.6, axis_config={"include_numbers": False}).move_to([-3.1, 0.1, 0])
        ac_axes = Axes(x_range=[0, 6.3, 1], y_range=[-1.5, 1.5, 1], x_length=4.5, y_length=2.6, axis_config={"include_numbers": False}).move_to([3.1, 0.1, 0])

        dc_lbl = Text("DC (One Direction)", font_size=22, color=GREEN).next_to(dc_axes, UP, buff=0.2)
        ac_lbl = Text("AC (Reverses Direction)", font_size=22, color=ORANGE).next_to(ac_axes, UP, buff=0.2)

        dc_wave = dc_axes.plot(lambda t: 1.0, x_range=[0, 4], color=GREEN)
        ac_wave = ac_axes.plot(lambda t: np.sin(t), x_range=[0, 6.28], color=ORANGE)
        caption = Text("DC stays constant; AC smoothly reverses between +I and −I.", font_size=22).to_edge(DOWN, buff=0.3)

        self.play(FadeIn(title), Create(dc_axes), Create(ac_axes), Write(dc_lbl), Write(ac_lbl), FadeIn(caption))
        self.play(Create(dc_wave), Create(ac_wave), run_time=2.5)
        self.wait(2)
        self.play(FadeOut(VGroup(title, dc_axes, ac_axes, dc_lbl, ac_lbl, dc_wave, ac_wave, caption)))
""",
    },
    {
        "name": "special_relativity_light_clock",
        "category": "relativity",
        "description": (
            "Special Relativity time dilation light-clock comparison showing vertical photon "
            "bounce in stationary clock vs. longer diagonal photon path in moving clock."
        ),
        "code": """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Time Dilation: Stationary vs. Moving Light Clock", font_size=30).to_edge(UP, buff=0.3)
        # Left: stationary clock
        top_l = Line([-4.3, 1.5, 0], [-2.7, 1.5, 0], color=BLUE_B, stroke_width=5)
        bot_l = Line([-4.3, -1.1, 0], [-2.7, -1.1, 0], color=BLUE_B, stroke_width=5)
        lbl_l = Text("Stationary Clock", font_size=20).next_to(bot_l, DOWN, buff=0.2)
        v_path = DashedLine([-3.5, -1.1, 0], [-3.5, 1.5, 0], color=YELLOW)
        photon_l = Dot([-3.5, -1.1, 0], color=YELLOW, radius=0.09)

        # Right: moving clock diagonal path
        top_r = Line([1.8, 1.5, 0], [3.4, 1.5, 0], color=RED_B, stroke_width=5)
        bot_r = Line([0.8, -1.1, 0], [2.4, -1.1, 0], color=RED_B, stroke_width=5)
        lbl_r = Text("Moving Clock (v)", font_size=20).next_to(bot_r, DOWN, buff=0.2)
        diag_path = DashedLine([1.6, -1.1, 0], [2.6, 1.5, 0], color=YELLOW)
        photon_r = Dot([1.6, -1.1, 0], color=YELLOW, radius=0.09)

        caption = Text("Light speed c is constant, so the longer diagonal path takes more time.", font_size=21).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(title), Create(VGroup(top_l, bot_l, top_r, bot_r)), Write(lbl_l), Write(lbl_r), FadeIn(caption))
        self.play(Create(v_path), Create(diag_path), photon_l.animate.move_to([-3.5, 1.5, 0]), photon_r.animate.move_to([2.6, 1.5, 0]), run_time=2.5)
        self.wait(2)
        self.play(FadeOut(VGroup(title, top_l, bot_l, lbl_l, v_path, photon_l, top_r, bot_r, lbl_r, diag_path, photon_r, caption)))
""",
    },
    {
        "name": "pythagorean_area_squares",
        "category": "geometry",
        "description": (
            "Geometric visual of the Pythagorean theorem a² + b² = c² with a 3-4-5 right triangle "
            "and colored area squares attached to legs and hypotenuse."
        ),
        "code": """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Pythagorean Theorem: a² + b² = c²", font_size=32).to_edge(UP, buff=0.3)
        p_o = np.array([-1.2, -1.0, 0])
        p_a = np.array([0.8, -1.0, 0])
        p_b = np.array([-1.2, 0.5, 0])
        tri = Polygon(p_o, p_a, p_b, color=WHITE, stroke_width=4)

        sq_a = Polygon(p_o, p_a, p_a + DOWN * 2.0, p_o + DOWN * 2.0, color=BLUE, fill_opacity=0.35).scale(0.65, about_point=p_o)
        sq_b = Polygon(p_o, p_b, p_b + LEFT * 1.5, p_o + LEFT * 1.5, color=GREEN, fill_opacity=0.35)
        sq_c = Square(side_length=2.5, color=ORANGE, fill_opacity=0.35).rotate(np.arctan2(-1.5, 2.0)).move_to([0.55, 0.65, 0])

        lbl_a = Text("a²", font_size=22, color=BLUE).move_to(sq_a.get_center())
        lbl_b = Text("b²", font_size=22, color=GREEN).move_to(sq_b.get_center())
        lbl_c = Text("c²", font_size=22, color=ORANGE).move_to(sq_c.get_center())
        caption = Text("Area of square a² + Area of square b² = Area of square c².", font_size=22).to_edge(DOWN, buff=0.3)

        self.play(FadeIn(title), Create(tri), FadeIn(caption))
        self.play(Create(sq_a), Create(sq_b), Create(sq_c), Write(lbl_a), Write(lbl_b), Write(lbl_c))
        self.wait(2)
        self.play(FadeOut(VGroup(title, tri, sq_a, sq_b, sq_c, lbl_a, lbl_b, lbl_c, caption)))
""",
    },
    {
        "name": "sine_wave_amplitude_frequency",
        "category": "waves",
        "description": (
            "Sine wave y = A sin(ωx) using ValueTracker to animate vertical stretching "
            "via amplitude A and horizontal compression via frequency ω."
        ),
        "code": """from manim import *
import numpy as np


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Sine Wave: y = A sin(ωx)", font_size=32).to_edge(UP, buff=0.3)
        axes = Axes(
            x_range=[-4, 4, 1],
            y_range=[-3, 3, 1],
            x_length=6.4,
            y_length=3.8,
            axis_config={"include_numbers": False},
        ).shift(UP * 0.1)
        amp = ValueTracker(1.0)
        freq = ValueTracker(1.0)
        wave = always_redraw(
            lambda: axes.plot(
                lambda x: amp.get_value() * np.sin(freq.get_value() * x),
                x_range=[-3.9, 3.9],
                color=BLUE,
            )
        )
        cap1 = Text("Increasing amplitude A stretches the wave vertically.", font_size=22).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(title), Create(axes), Create(wave), FadeIn(cap1))
        self.play(amp.animate.set_value(2.2), run_time=2)
        self.wait(1)

        cap2 = Text("Increasing frequency ω compresses the wave horizontally.", font_size=22).to_edge(DOWN, buff=0.3)
        self.play(FadeOut(cap1), FadeIn(cap2))
        self.play(freq.animate.set_value(2.5), run_time=2)
        self.wait(2)
        self.play(FadeOut(VGroup(title, axes, wave, cap2)))
""",
    },
    {
        "name": "vector_addition_head_to_tail",
        "category": "vectors",
        "description": (
            "2D vector addition A + B = R on coordinate axes showing head-to-tail arrow placement "
            "and resultant vector arrow."
        ),
        "code": """from manim import *


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Vector Addition: A + B = R", font_size=32).to_edge(UP, buff=0.3)
        axes = Axes(
            x_range=[-1, 6, 1],
            y_range=[-1, 5, 1],
            x_length=6.0,
            y_length=3.8,
            axis_config={"include_numbers": False},
        ).shift(UP * 0.1)
        vec_a = Arrow(axes.c2p(0, 0), axes.c2p(3, 1), buff=0, color=BLUE)
        vec_b = Arrow(axes.c2p(3, 1), axes.c2p(5, 4), buff=0, color=GREEN)
        vec_r = Arrow(axes.c2p(0, 0), axes.c2p(5, 4), buff=0, color=YELLOW)
        lbl_a = Text("A", font_size=22, color=BLUE).next_to(vec_a.get_center(), DOWN, buff=0.15)
        lbl_b = Text("B", font_size=22, color=GREEN).next_to(vec_b.get_center(), RIGHT, buff=0.15)
        lbl_r = Text("R = A + B", font_size=22, color=YELLOW).next_to(vec_r.get_center(), UP + LEFT, buff=0.1)
        caption = Text("Place vector B tail-to-head on A; R connects start to finish.", font_size=22).to_edge(DOWN, buff=0.3)

        self.play(FadeIn(title), Create(axes), FadeIn(caption))
        self.play(GrowArrow(vec_a), Write(lbl_a))
        self.play(GrowArrow(vec_b), Write(lbl_b))
        self.play(GrowArrow(vec_r), Write(lbl_r))
        self.wait(2)
        self.play(FadeOut(VGroup(title, axes, vec_a, vec_b, vec_r, lbl_a, lbl_b, lbl_r, caption)))
""",
    },
    {
        "name": "unit_circle_trig",
        "category": "trigonometry",
        "description": (
            "Unit circle demonstrating angle θ, rotating radius vector, and right-triangle "
            "cos(θ) horizontal and sin(θ) vertical projections."
        ),
        "code": """from manim import *
import numpy as np


class GeneratedScene(Scene):
    def construct(self):
        title = Text("Unit Circle: cos(θ) and sin(θ)", font_size=32).to_edge(UP, buff=0.3)
        center = UP * 0.1
        circle = Circle(radius=1.8, color=BLUE_B).move_to(center)
        angle = PI / 4
        pt = center + 1.8 * np.array([np.cos(angle), np.sin(angle), 0])
        proj = center + 1.8 * np.array([np.cos(angle), 0, 0])

        radius_line = Line(center, pt, color=YELLOW)
        cos_line = Line(center, proj, color=GREEN, stroke_width=5)
        sin_line = Line(proj, pt, color=RED, stroke_width=5)
        cos_lbl = Text("cos(θ)", font_size=20, color=GREEN).next_to(cos_line, DOWN, buff=0.15)
        sin_lbl = Text("sin(θ)", font_size=20, color=RED).next_to(sin_line, RIGHT, buff=0.15)
        caption = Text("On the unit circle, x = cos(θ) and y = sin(θ).", font_size=22).to_edge(DOWN, buff=0.3)

        self.play(FadeIn(title), Create(circle), FadeIn(caption))
        self.play(Create(radius_line), Create(cos_line), Create(sin_line), Write(cos_lbl), Write(sin_lbl))
        self.wait(2)
        self.play(FadeOut(VGroup(title, circle, radius_line, cos_line, sin_line, cos_lbl, sin_lbl, caption)))
""",
    },
]
