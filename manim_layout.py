"""Deterministic Manim layout builders for overlap-free Stage B educational scenes."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
import re
import shutil
from typing import Any, Iterable, Literal

import numpy as np
from manim import (
    Arrow,
    Axes,
    BLUE,
    DOWN,
    DR,
    DL,
    Dot,
    FadeIn,
    FadeOut,
    GOLD,
    GRAY_B,
    GREEN,
    LEFT,
    Line,
    MathTex,
    Mobject,
    NumberLine,
    ORANGE,
    ORIGIN,
    ParametricFunction,
    PINK,
    PURPLE,
    RED,
    RIGHT,
    RoundedRectangle,
    Scene,
    TEAL,
    TexTemplate,
    Text,
    UL,
    UP,
    UR,
    VGroup,
    VMobject,
    WHITE,
    YELLOW,
)

SAFE_X_MAX = 6.2
SAFE_Y_MAX = 3.4
STAGE_TOP = 2.30
STAGE_BOTTOM = -2.35
STAGE_MAX_WIDTH = 11.8
STAGE_MAX_HEIGHT = 4.35
DEFAULT_FONT = "DejaVu Sans"

_COLOR_MAP: dict[str, Any] = {
    "BLUE": BLUE,
    "YELLOW": YELLOW,
    "ORANGE": ORANGE,
    "GREEN": GREEN,
    "RED": RED,
    "WHITE": WHITE,
    "GRAY_B": GRAY_B,
    "GREY_B": GRAY_B,
    "TEAL": TEAL,
    "PURPLE": PURPLE,
    "GOLD": GOLD,
    "PINK": PINK,
}


def resolve_color(color: Any) -> Any:
    """Resolve a color name, hex code, or Manim color object into a Manim color."""
    if isinstance(color, str):
        key = color.strip().upper()
        if key in _COLOR_MAP:
            return _COLOR_MAP[key]
        return color.strip()
    return color


def make_title(
    text: str,
    color: Any = WHITE,
    font_size: int = 28,
    font: str = DEFAULT_FONT,
    max_width: float = 10.2,
) -> Text:
    """Build a bounded top title kept clear of the top-right scene badge."""
    mob = Text(
        _normalize_inline_latex_to_unicode(_repair_double_escaped_latex(text)),
        font_size=font_size,
        color=resolve_color(color),
        font=font,
    )
    if mob.width > max_width:
        mob.scale_to_fit_width(max_width)
    mob.to_edge(UP, buff=0.35)
    if mob.get_right()[0] > 4.9:
        mob.shift(LEFT * (mob.get_right()[0] - 4.9))
    mob.set_z_index(10)
    return mob


class CaptionManager:
    """Manage sequential bottom captions so old and new captions never overlap."""

    def __init__(
        self,
        scene: Scene,
        font_size: int = 22,
        color: Any = WHITE,
        font: str = DEFAULT_FONT,
        max_width: float = 11.8,
    ) -> None:
        self.scene = scene
        self.font_size = font_size
        self.color = resolve_color(color)
        self.font = font
        self.max_width = max_width
        self.current: Text | None = None

    def build(self, text: str) -> Text:
        """Create a fitted caption mobject positioned in the bottom caption band."""
        cap = Text(
            _normalize_inline_latex_to_unicode(text),
            font_size=self.font_size,
            color=self.color,
            font=self.font,
        )
        if cap.width > self.max_width:
            cap.scale_to_fit_width(self.max_width)
        cap.to_edge(DOWN, buff=0.3)
        cap.set_z_index(10)
        return cap

    def show(self, text: str, run_time: float = 0.35) -> Text:
        """Fade out the previous caption sequentially before fading in the next one."""
        next_cap = self.build(text)
        if self.current is not None:
            self.scene.play(FadeOut(self.current), run_time=run_time)
        self.scene.play(FadeIn(next_cap), run_time=run_time)
        self.current = next_cap
        return next_cap


class BeatClock:
    """Synchronize Manim animation beats to exact pre-synthesized voiceover durations."""

    def __init__(
        self,
        scene: Scene,
        beat_durations: list[float],
        *,
        min_tail_wait: float = 0.25,
    ) -> None:
        self.scene = scene
        self.beat_durations = [max(0.5, float(d)) for d in beat_durations]
        self.min_tail_wait = max(0.0, float(min_tail_wait))
        self.timings: list[dict[str, Any]] = []
        if not hasattr(scene, "_beat_timings"):
            scene._beat_timings = []

    @contextmanager
    def beat(
        self,
        index: int,
        caption_mgr: CaptionManager | None = None,
        caption: str | None = None,
        *,
        caption_run_time: float = 0.35,
    ) -> Iterator[None]:
        start_t = float(self.scene.renderer.time)
        target = (
            self.beat_durations[index]
            if 0 <= index < len(self.beat_durations)
            else 2.0
        )
        if caption_mgr is not None and caption and caption.strip():
            caption_mgr.show(caption.strip(), run_time=caption_run_time)
        yield
        after_anim_t = float(self.scene.renderer.time)
        elapsed = max(0.0, after_anim_t - start_t)
        pad = max(self.min_tail_wait, (target + 0.12) - elapsed) if elapsed < target else 0.0
        if pad >= 0.05:
            self.scene.wait(round(pad, 3))
        end_t = float(self.scene.renderer.time)
        entry = {
            "beat_index": int(index),
            "start_s": round(start_t, 3),
            "end_s": round(end_t, 3),
            "target_s": round(target, 3),
            "anim_s": round(elapsed, 3),
            "overrun_s": round(max(0.0, elapsed - target), 3),
        }
        self.timings.append(entry)
        self.scene._beat_timings.append(entry)


def fit_to_stage(
    mob: Mobject,
    max_w: float = STAGE_MAX_WIDTH,
    max_h: float = STAGE_MAX_HEIGHT,
    center_y: float = 0.05,
) -> Mobject:
    """Proportionally scale and center a diagram inside the safe center stage."""
    scale_factors: list[float] = []
    if mob.width > max_w and mob.width > 0:
        scale_factors.append(max_w / mob.width)
    if mob.height > max_h and mob.height > 0:
        scale_factors.append(max_h / mob.height)
    if scale_factors:
        mob.scale(min(scale_factors))
    mob.move_to(np.array([0.0, center_y, 0.0]))
    return mob


def make_card(
    title: str,
    body: str = "",
    color: Any = BLUE,
    width: float = 3.6,
    min_height: float = 1.35,
    fill_opacity: float = 0.16,
    font: str = DEFAULT_FONT,
) -> VGroup:
    """Create an auto-sized card with fitted title and optional body text inside."""
    col = resolve_color(color)
    inner_max_w = max(1.2, width - 0.65)
    title_mob = Text(
        _normalize_inline_latex_to_unicode(_repair_double_escaped_latex(title)),
        font_size=22,
        color=col,
        font=font,
    )
    if title_mob.width > inner_max_w:
        title_mob.scale_to_fit_width(inner_max_w)
    title_mob.set_z_index(10)

    unescaped_body = _unescape_card_newlines(_repair_double_escaped_latex(body)).strip()
    if unescaped_body:
        normalized_body = _normalize_inline_latex_to_unicode(unescaped_body)
        body_mob = Text(normalized_body, font_size=18, color=WHITE, font=font)
        if body_mob.width > inner_max_w:
            body_mob.scale_to_fit_width(inner_max_w)
        body_mob.set_z_index(10)
        content: Mobject = VGroup(title_mob, body_mob).arrange(DOWN, buff=0.16)
    else:
        content = title_mob

    box_w = max(width, content.width + 0.65)
    box_h = max(min_height, content.height + 0.45)
    box = RoundedRectangle(
        corner_radius=0.16,
        width=box_w,
        height=box_h,
        color=col,
        fill_color=col,
        fill_opacity=fill_opacity,
        stroke_width=2.2,
    )
    box.set_z_index(1)
    content.move_to(box.get_center())
    return VGroup(box, content)


_FORBIDDEN_TEX_COMMANDS: frozenset[str] = frozenset(
    {
        "input",
        "include",
        "@@input",
        "openin",
        "openout",
        "read",
        "readline",
        "write",
        "closein",
        "closeout",
        "catcode",
        "csname",
        "endcsname",
        "def",
        "edef",
        "gdef",
        "xdef",
        "let",
        "futurelet",
        "newcommand",
        "renewcommand",
        "declarerobustcommand",
        "verbatiminput",
        "lstinputlisting",
        "usepackage",
        "documentclass",
        "newwrite",
        "newread",
        "immediate",
        "special",
        "pdffilesize",
        "pdfmdfivesum",
        "directlua",
        "luaexec",
        "scantokens",
        "everyeof",
        "everypar",
        "loop",
        "repeat",
        "expandafter",
        "noexpand",
        "string",
        "meaning",
        "jobname",
    }
)

_SUPERSCRIPT_MAP: dict[str, str] = {
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
    "⁺": "+",
    "⁻": "-",
}

_SUBSCRIPT_MAP: dict[str, str] = {
    "₀": "0",
    "₁": "1",
    "₂": "2",
    "₃": "3",
    "₄": "4",
    "₅": "5",
    "₆": "6",
    "₇": "7",
    "₈": "8",
    "₉": "9",
    "ₐ": "a",
    "ₑ": "e",
    "ₕ": "h",
    "ᵢ": "i",
    "ⱼ": "j",
    "ₖ": "k",
    "ₗ": "l",
    "ₘ": "m",
    "ₙ": "n",
    "ₒ": "o",
    "ₚ": "p",
    "ᵣ": "r",
    "ₛ": "s",
    "ₜ": "t",
    "ᵤ": "u",
    "ᵥ": "v",
    "ₓ": "x",
}

_UNICODE_TEX_MAP: tuple[tuple[str, str], ...] = (
    ("π", r"\pi "),
    ("θ", r"\theta "),
    ("ω", r"\omega "),
    ("Δ", r"\Delta "),
    ("α", r"\alpha "),
    ("β", r"\beta "),
    ("γ", r"\gamma "),
    ("δ", r"\delta "),
    ("ε", r"\epsilon "),
    ("λ", r"\lambda "),
    ("μ", r"\mu "),
    ("ν", r"\nu "),
    ("ρ", r"\rho "),
    ("σ", r"\sigma "),
    ("τ", r"\tau "),
    ("φ", r"\phi "),
    ("Ω", r"\Omega "),
    ("Σ", r"\Sigma "),
    ("→", r"\to "),
    ("←", r"\leftarrow "),
    ("↔", r"\leftrightarrow "),
    ("⇒", r"\Rightarrow "),
    ("⇐", r"\Leftarrow "),
    ("⇔", r"\iff "),
    ("↦", r"\mapsto "),
    ("−", "-"),
    ("×", r"\times "),
    ("÷", r"\div "),
    ("·", r"\cdot "),
    ("±", r"\pm "),
    ("∓", r"\mp "),
    ("≤", r"\le "),
    ("≥", r"\ge "),
    ("≈", r"\approx "),
    ("≠", r"\neq "),
    ("∝", r"\propto "),
    ("∞", r"\infty "),
    ("°", r"^\circ "),
    ("√", r"\sqrt "),
)

_TEX_COMMAND_RE = re.compile(r"\\([A-Za-z@]+)")
_BACKSLASH_UNICODE_GREEK_RE = re.compile(r"\\+([\u0391-\u03A9\u03B1-\u03C9])")
_SUPERSCRIPT_RUN_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+")
_SUBSCRIPT_RUN_RE = re.compile(r"[" + "".join(_SUBSCRIPT_MAP) + r"]+")
_SQRT_PAREN_RE = re.compile(r"√\(([^()]+)\)")
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_MATH_NOTATION_RE = re.compile(r"[=^_⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻₀₁₂₃₄₅₆₇₈₉πθωΔαβγλμστφ√]")
_LONG_WORD_RE = re.compile(r"\b[A-Za-z]{4,}\b")
_SUPERSCRIPT_INV: dict[str, str] = {v: k for k, v in _SUPERSCRIPT_MAP.items()}
_SUBSCRIPT_INV: dict[str, str] = {
    **{v: k for k, v in _SUBSCRIPT_MAP.items()},
    **{v.upper(): k for k, v in _SUBSCRIPT_MAP.items() if v.isalpha()},
}
_BARE_SUP_RE = re.compile(r"([A-Za-z0-9)\]])\^(-?[0-9]+|[+-])(?![A-Za-z0-9_])")
_BARE_UPPER_SUB_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Z]{1,2})_([A-Za-z]{2,3})(?![A-Za-z0-9_])")
_BARE_SUB_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z]{1,2})_([0-9]+|[A-Za-z])(?![A-Za-z0-9_])")
_TEX_TO_UNICODE_MAP: dict[str, str] = {
    **{
        tex.strip()[1:]: uni
        for uni, tex in _UNICODE_TEX_MAP
        if tex.strip().startswith("\\")
    },
    "implies": "⇒",
    "rightarrow": "→",
    "longrightarrow": "→",
    "longleftarrow": "←",
    "Leftrightarrow": "⇔",
    "rightleftharpoons": "⇌",
    "leq": "≤",
    "geq": "≥",
    "ne": "≠",
    "nabla": "∇",
    "circ": "°",
}
_GREEK_TEX_COMMANDS: frozenset[str] = frozenset(
    {
        "pi",
        "theta",
        "omega",
        "Delta",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "lambda",
        "mu",
        "rho",
        "sigma",
        "tau",
        "phi",
        "Omega",
        "Sigma",
    }
)
_INLINE_MATH_SPAN_RE = re.compile(
    r"\$\$([^$]+?)\$\$|\\\((.+?)\\\)|\\\[(.+?)\\\]|\$([^$\n]+?)\$",
    re.DOTALL,
)
_LATEX_WRAPPER_RE = re.compile(r"\\(frac|sqrt|text|mathrm|ce)\b[ \t]*")
_TEX_TEXT_MODE_WRAPPER_RE = re.compile(
    r"\\(text|textrm|textbf|textit|mathrm|operatorname|ce)\b[ \t]*"
)
_FRAC_BINARY_CMD_RE = re.compile(r"\\(pm|mp|times|div|cdot)\b")
_DEGREE_SUP_RE = re.compile(r"\^(?:\{\\circ\}|\\circ\b)")
_SUP_BRACED_RE = re.compile(r"\^\{([^{}]+)\}")
_SUP_SINGLE_RE = re.compile(r"\^([0-9+-])")
_SUB_BRACED_RE = re.compile(r"_\{([^{}]+)\}")
_SUB_SINGLE_RE = re.compile(r"_([0-9])")
_TEX_TOKEN_RE = re.compile(r"\\([A-Za-z]+)([ \t]*)")
_GREEK_FOLLOW_RE = re.compile(r"[A-Za-z](?![a-z])")
_CARD_LITERAL_NEWLINE_RE = re.compile(
    r"\\n(?!(?:eq|eg|ewline|earrow|e|u|abla|i|otin|less|gtr|leq|geq|mid|parallel|sim|cong|approx|subset|supset|subseteq|supseteq|oindent|ormalsize|atural|warrow|exists|vdash|leftarrow|rightarrow|leftrightarrow|prec|succ|triangleleft|triangleright)(?![a-zA-Z]))"
)
_CTRL_TAB_LATEX_RE = re.compile(r"\t(ext\{|imes\b|heta\b|au\b|an\b|riangle\b|o(?=\s|$))")
_CTRL_FF_LATEX_RE = re.compile(r"\f(rac\{|orall\b)")
_CTRL_CR_LATEX_RE = re.compile(r"\r(ho\b|ight(?:arrow\b|leftharpoons\b|\b|(?=[)\]}|.\\])))")
_CTRL_BS_LATEX_RE = re.compile(r"\x08(eta\b|ar\{|inom\{|egin\{)")
_DOUBLE_ESCAPED_LATEX_CMD_RE = re.compile(r"(?<!\\)\\\\([A-Za-z]{2,})\b")
_MANGLED_TAB_RE = re.compile(r"\t(?:imes|ext|heta|au|an|riangle)\b|\to(?=\s|$)")
_MANGLED_CTRL_ALPHA_RE = re.compile(r"[\f\r\x08][A-Za-z]+")
_RAW_LATEX_IN_TEXT_RE = re.compile(r"\\[A-Za-z]{2,}")
_BRACED_SCRIPT_IN_TEXT_RE = re.compile(r"[A-Za-z0-9)\]][\^_]\{[^{}]+\}")
_CONTRACTION_RE = re.compile(r"\b[A-Za-z]{2,}'[a-z]+\b")
_PROSE_COLON_RE = re.compile(r"\b([A-Za-z]{3,})\s*:")
_CONSECUTIVE_WORDS_RE = re.compile(r"\b([A-Za-z]{2,})[ \t]+([A-Za-z]{2,})\b")
_BRACED_SUB_WORD_RE = re.compile(r"_\{[A-Za-z0-9,\s+-]+\}")
_BARE_COMPOUND_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?[ \t]+[A-Za-z]{1,3}/[A-Za-z]{1,3}(?:[\^²³⁻⁰¹⁴⁵⁶⁷⁸⁹+-]|\b)"
)
_BARE_SINGLE_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?[ \t]+"
    r"(?:m|s|kg|g|mg|cm|mm|km|ms|ns|Hz|kHz|MHz|GHz|N|J|kJ|W|kW|V|mV|A|mA|C|K|"
    r"Pa|kPa|atm|bar|mol|M|L|mL|rad|deg|eV|MeV|GeV|cal|kcal|lb|ft|in|mi|hr|min|Ω|°C|°F)"
    r"(?![A-Za-z0-9_])"
)


def _unescape_card_newlines(text: str) -> str:
    return _CARD_LITERAL_NEWLINE_RE.sub("\n", text)


def _repair_double_escaped_latex(expression: str) -> str:
    repaired = _CTRL_TAB_LATEX_RE.sub(r"\\t\1", expression)
    repaired = _CTRL_FF_LATEX_RE.sub(r"\\f\1", repaired)
    repaired = _CTRL_CR_LATEX_RE.sub(r"\\r\1", repaired)
    repaired = _CTRL_BS_LATEX_RE.sub(r"\\b\1", repaired)
    return _DOUBLE_ESCAPED_LATEX_CMD_RE.sub(r"\\\1", repaired)


def _extract_braced_group(text: str, start: int) -> tuple[str, int] | None:
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    idx = start
    while idx < len(text):
        ch = text[idx]
        if ch == "\\" and idx + 1 < len(text):
            idx += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : idx], idx + 1
        idx += 1
    return None


def _is_wrapped_in_parens(text: str) -> bool:
    if len(text) < 2 or text[0] != "(" or text[-1] != ")":
        return False
    depth = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and idx < len(text) - 1:
                return False
    return depth == 0


def _needs_frac_parens(expr: str) -> bool:
    s = expr.strip()
    if not s or _is_wrapped_in_parens(s):
        return False
    brace_depth = 0
    paren_depth = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\":
            if brace_depth == 0 and paren_depth == 0 and i > 0:
                if _FRAC_BINARY_CMD_RE.match(s, i):
                    return True
            if i + 1 < n and s[i + 1].isalpha():
                i += 2
                while i < n and s[i].isalpha():
                    i += 1
            else:
                i += 2
            continue
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        elif ch in "([":
            paren_depth += 1
        elif ch in ")]":
            paren_depth = max(0, paren_depth - 1)
        elif brace_depth == 0 and paren_depth == 0 and i > 0:
            if ch in "+-−±∓/×÷·=":
                if not (ch in "+-" and s[i - 1] in "^_("):
                    return True
        i += 1
    return False


def _expand_latex_wrappers(text: str) -> str:
    out: list[str] = []
    idx = 0
    n = len(text)
    while idx < n:
        if text[idx] == "\\":
            match = _LATEX_WRAPPER_RE.match(text, idx)
            if match:
                cmd = match.group(1)
                pos = match.end()
                if cmd == "frac":
                    first = _extract_braced_group(text, pos)
                    if first is not None:
                        num, after_num = first
                        while after_num < n and text[after_num] in " \t":
                            after_num += 1
                        second = _extract_braced_group(text, after_num)
                        if second is not None:
                            den, after_den = second
                            exp_num = _expand_latex_wrappers(num)
                            exp_den = _expand_latex_wrappers(den)
                            num_str = f"({exp_num})" if _needs_frac_parens(exp_num) else exp_num
                            den_str = f"({exp_den})" if _needs_frac_parens(exp_den) else exp_den
                            out.append(f"{num_str}/{den_str}")
                            idx = after_den
                            continue
                else:
                    group = _extract_braced_group(text, pos)
                    if group is not None:
                        inner, after_inner = group
                        expanded = _expand_latex_wrappers(inner)
                        out.append(f"√({expanded})" if cmd == "sqrt" else expanded)
                        idx = after_inner
                        continue
        out.append(text[idx])
        idx += 1
    return "".join(out)


def _strip_tex_text_wrappers(text: str) -> str:
    out: list[str] = []
    idx = 0
    n = len(text)
    while idx < n:
        if text[idx] == "\\":
            match = _TEX_TEXT_MODE_WRAPPER_RE.match(text, idx)
            if match:
                group = _extract_braced_group(text, match.end())
                if group is not None:
                    _, after_group = group
                    out.append(" ")
                    idx = after_group
                    continue
        out.append(text[idx])
        idx += 1
    return "".join(out)


def _convert_braced_scripts(text: str) -> str:
    if "^{" in text:
        text = _SUP_BRACED_RE.sub(
            lambda m: "".join(_SUPERSCRIPT_INV[c] for c in m.group(1))
            if m.group(1) and all(c in _SUPERSCRIPT_INV for c in m.group(1))
            else f"^{m.group(1)}",
            text,
        )
    if "_{" in text:
        text = _SUB_BRACED_RE.sub(
            lambda m: "".join(_SUBSCRIPT_INV[c] for c in m.group(1))
            if m.group(1) and all(c in _SUBSCRIPT_INV for c in m.group(1))
            else f" ({m.group(1)})",
            text,
        )
    return text


def _convert_latex_fragment(fragment: str, *, convert_scripts: bool) -> str:
    converted = _BACKSLASH_UNICODE_GREEK_RE.sub(r"\1", fragment)
    converted = _expand_latex_wrappers(converted)
    converted = _DEGREE_SUP_RE.sub("°", converted)
    converted = re.sub(r"\\(?:[,;: ]|quad\b|qquad\b)", " ", converted)
    converted = converted.replace(r"\!", "")

    def _replace_cmd(match: re.Match[str]) -> str:
        cmd = match.group(1)
        ws = match.group(2)
        if cmd in ("left", "right", "displaystyle", "limits"):
            return ""
        sym = _TEX_TO_UNICODE_MAP.get(cmd)
        if sym is None:
            return cmd + ws
        if ws and cmd in _GREEK_TEX_COMMANDS and _GREEK_FOLLOW_RE.match(converted, match.end()):
            return sym
        return sym + ws

    converted = _TEX_TOKEN_RE.sub(_replace_cmd, converted)
    if convert_scripts:
        converted = _convert_braced_scripts(converted)
        converted = _SUP_SINGLE_RE.sub(lambda m: _SUPERSCRIPT_INV[m.group(1)], converted)
        converted = _SUB_SINGLE_RE.sub(lambda m: _SUBSCRIPT_INV[m.group(1)], converted)
    return re.sub(r"[ \t]{2,}", " ", converted)


def _is_stem_bare_sub(base: str, sub: str) -> bool:
    return sub.isdigit() or len(base) == 1 or any(ch.isupper() for ch in base)


def _replace_bare_sub(match: re.Match[str]) -> str:
    base, sub = match.group(1), match.group(2)
    if all(c in _SUBSCRIPT_INV for c in sub):
        return base + "".join(_SUBSCRIPT_INV[c] for c in sub)
    if len(sub) == 1 and sub.isalpha() and _is_stem_bare_sub(base, sub):
        return base + sub
    return match.group(0)


def _normalize_bare_math_scripts(text: str) -> str:
    if "^{" in text or "_{" in text:
        text = _convert_braced_scripts(text)
    if "^" in text:
        text = _BARE_SUP_RE.sub(
            lambda m: m.group(1) + "".join(_SUPERSCRIPT_INV[c] for c in m.group(2))
            if all(c in _SUPERSCRIPT_INV for c in m.group(2))
            else m.group(0),
            text,
        )
    if "_" in text:
        text = _BARE_UPPER_SUB_RE.sub(
            lambda m: m.group(1) + "".join(_SUBSCRIPT_INV[c] for c in m.group(2))
            if all(c in _SUBSCRIPT_INV for c in m.group(2))
            else m.group(0),
            text,
        )
        text = _BARE_SUB_RE.sub(_replace_bare_sub, text)
    return text


def _normalize_inline_latex_to_unicode(text: str) -> str:
    text = _repair_double_escaped_latex(text)
    if "\n" in text and "$$" not in text:
        return "\n".join(
            _normalize_inline_latex_to_unicode(line) if line.strip() else ""
            for line in text.split("\n")
        )
    if "$" not in text and "\\" not in text:
        return _normalize_bare_math_scripts(text)

    saw_span = False

    def _replace_span(match: re.Match[str]) -> str:
        nonlocal saw_span
        saw_span = True
        inner = next(g for g in match.groups() if g is not None)
        return _convert_latex_fragment(inner.strip(), convert_scripts=True)

    normalized = _INLINE_MATH_SPAN_RE.sub(_replace_span, text)
    if not saw_span:
        if "\\" not in normalized:
            return _normalize_bare_math_scripts(text)
        normalized = _convert_latex_fragment(normalized, convert_scripts=True)
    elif "\\" in normalized:
        normalized = _convert_latex_fragment(normalized, convert_scripts=False)
    normalized = _normalize_bare_math_scripts(normalized)
    return re.sub(r"[ \t]{2,}", " ", normalized).strip()
_MATH_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "log",
        "exp",
        "sqrt",
        "lim",
        "max",
        "min",
        "det",
        "sec",
        "csc",
        "cot",
        "sinh",
        "cosh",
        "tanh",
    }
)


def _sanitize_latex_expression(expression: str) -> str:
    expr = _repair_double_escaped_latex(expression).strip()
    if not expr or len(expr) > 400:
        raise ValueError("LaTeX expression must be non-empty and at most 400 characters.")
    if re.search(r"\^\^", expr):
        raise ValueError("Forbidden TeX control sequence '^^' in LaTeX expression.")
    for match in _TEX_COMMAND_RE.finditer(expr):
        cmd = match.group(1).lower()
        if cmd in _FORBIDDEN_TEX_COMMANDS:
            raise ValueError(f"Forbidden TeX command '\\{match.group(1)}' in LaTeX expression.")

    for left, right in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
        if expr.startswith(left) and expr.endswith(right) and len(expr) > len(left) + len(right):
            expr = expr[len(left) : -len(right)].strip()
            break
    if not expr:
        raise ValueError("LaTeX expression is empty after stripping wrappers.")

    depth = 0
    escaped = False
    for ch in expr:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced braces in LaTeX expression.")
    if depth != 0:
        raise ValueError("Unbalanced braces in LaTeX expression.")

    expr = _SUPERSCRIPT_RUN_RE.sub(
        lambda m: "^{" + "".join(_SUPERSCRIPT_MAP[c] for c in m.group(0)) + "}",
        expr,
    )
    expr = _SUBSCRIPT_RUN_RE.sub(
        lambda m: "_{" + "".join(_SUBSCRIPT_MAP[c] for c in m.group(0)) + "}",
        expr,
    )
    expr = _SQRT_PAREN_RE.sub(r"\\sqrt{\1}", expr)
    expr = _BACKSLASH_UNICODE_GREEK_RE.sub(r"\1", expr)
    for src, dst in _UNICODE_TEX_MAP:
        if src in expr:
            expr = expr.replace(src, dst)

    if re.search(r"\^\^", expr):
        raise ValueError("Forbidden TeX control sequence '^^' in normalized LaTeX expression.")
    return expr


@lru_cache(maxsize=1)
def _get_math_tex_template() -> TexTemplate:
    template = TexTemplate()
    template.add_to_preamble(r"\usepackage[version=4]{mhchem}")
    template.add_to_preamble(r"\usepackage{cancel}")
    return template


def _is_latex_available() -> bool:
    return shutil.which("latex") is not None and shutil.which("dvisvgm") is not None


def _has_prose_or_units(text: str) -> bool:
    stripped = _strip_tex_text_wrappers(text)
    if _BARE_COMPOUND_UNIT_RE.search(stripped) or _BARE_SINGLE_UNIT_RE.search(stripped):
        return True
    outside_tex = _LATEX_CMD_RE.sub(" ", _BRACED_SUB_WORD_RE.sub(" ", stripped))
    if _CONTRACTION_RE.search(outside_tex):
        return True
    for match in _PROSE_COLON_RE.finditer(outside_tex):
        if match.group(1).lower() not in _MATH_FUNCTION_WORDS:
            return True
    if any(word.lower() not in _MATH_FUNCTION_WORDS for word in _LONG_WORD_RE.findall(outside_tex)):
        return True
    for w1, w2 in _CONSECUTIVE_WORDS_RE.findall(outside_tex):
        if (
            (len(w1) >= 3 or len(w2) >= 3)
            and w1.lower() not in _MATH_FUNCTION_WORDS
            and w2.lower() not in _MATH_FUNCTION_WORDS
        ):
            return True
    return False


def _should_render_equation_as_latex(equation: str) -> bool:
    stripped = _unescape_card_newlines(equation).strip()
    if not stripped or "\n" in stripped:
        return False
    if len(_split_top_level_pipes(stripped)) > 1:
        return False
    if _has_prose_or_units(stripped):
        return False
    if _LATEX_CMD_RE.search(stripped):
        return True
    return bool(_MATH_NOTATION_RE.search(stripped))


def detect_latex_string_issues(
    value: str,
    *,
    mode: Literal["math", "equation_box", "text"],
) -> list[str]:
    """Detect pre-render LaTeX, control-char, prose-in-math, and raw-script issues."""
    issues: list[str] = []
    if not value:
        return issues

    if _MANGLED_TAB_RE.search(value) or _MANGLED_CTRL_ALPHA_RE.search(value):
        issues.append(
            'Control-character mangling from unescaped backslash in LaTeX command '
            '(e.g. "\\frac" -> form-feed, "\\times" -> tab). Use r"..." raw strings.'
        )

    double_match = _DOUBLE_ESCAPED_LATEX_CMD_RE.search(value)
    if double_match:
        cmd = double_match.group(1)
        issues.append(
            f'Double-escaped LaTeX command "\\\\{cmd}" will leak literal tokens; '
            f'use a single backslash r"\\{cmd}".'
        )

    greek_match = _BACKSLASH_UNICODE_GREEK_RE.search(value)
    if greek_match:
        sym = greek_match.group(1)
        issues.append(
            f'Invalid backslash before Unicode Greek "{greek_match.group(0)}"; '
            f'use plain Unicode "{sym}" in Text or ASCII LaTeX (e.g. r"\\Delta") in make_math.'
        )

    if mode == "math":
        if _has_prose_or_units(value) or len(_split_top_level_pipes(value)) > 1:
            issues.append(
                "Prose or bare units inside make_math(...) will strip spaces in MathTex; "
                "use make_equation_box or Text for prose/units (or wrap text in \\text{...})."
            )
    elif mode == "text":
        if _RAW_LATEX_IN_TEXT_RE.search(value):
            issues.append(
                "Raw LaTeX command in Text(...) renders literally; "
                "use Unicode (e.g. v₀, x², Δ) or make_math/make_equation_box."
            )
        has_raw_script = bool(
            _BARE_SUP_RE.search(value)
            or _BARE_UPPER_SUB_RE.search(value)
            or _BRACED_SCRIPT_IN_TEXT_RE.search(value)
            or any(
                _is_stem_bare_sub(m.group(1), m.group(2))
                for m in _BARE_SUB_RE.finditer(value)
            )
        )
        if has_raw_script:
            issues.append(
                'Raw math subscript/superscript in Text(...) renders literal "_" or "^"; '
                "use Unicode (e.g. v₀, x²) or make_math/make_equation_box."
            )

    return issues


def make_math(
    expression: str,
    color: Any = WHITE,
    font_size: int = 36,
    max_width: float | None = None,
    font: str = DEFAULT_FONT,
) -> VMobject:
    """Render a sanitized LaTeX or Unicode STEM formula via MathTex with safe Text fallback."""
    col = resolve_color(color)
    mob: VMobject | None = None
    try:
        sanitized = _sanitize_latex_expression(expression)
        if _is_latex_available():
            mob = MathTex(
                sanitized,
                tex_template=_get_math_tex_template(),
                font_size=font_size,
                color=col,
            )
    except Exception:
        mob = None

    if mob is None:
        fallback_text = _normalize_inline_latex_to_unicode(
            _unescape_card_newlines(_repair_double_escaped_latex(expression))
        )
        mob = Text(
            fallback_text,
            font_size=max(16, int(round(font_size * 0.68))),
            color=col,
            font=font,
        )

    if max_width is not None and mob.width > max_width:
        mob.scale_to_fit_width(max_width)
    mob.set_z_index(10)
    mob.original_text = expression
    return mob


_SPLIT_ARROW_TOKENS: tuple[str, ...] = (
    r"\rightarrow",
    r"\Rightarrow",
    r"\implies",
    r"\to",
    "->",
    "→",
)
_SPLIT_RELATION_TOKENS: tuple[str, ...] = (
    r"\approx",
    r"\propto",
    r"\equiv",
    r"\leq",
    r"\geq",
    r"\neq",
    r"\le",
    r"\ge",
    "=",
    "≈",
    "≤",
    "≥",
    "≠",
)
_SPLIT_ADDITIVE_TOKENS: tuple[str, ...] = (
    r"\pm",
    "+",
    "-",
    "−",
    "±",
)
_TRAILING_TEX_CMD_RE = re.compile(r"\\[A-Za-z]+$")


def _iter_safe_equation_positions(line: str) -> Iterator[tuple[int, int]]:
    """Yield `(index, paren_depth)` at characters outside `{...}`, `\\left..`, `\\begin..`, and `\\cmd`."""
    n = len(line)
    brace_depth = 0
    paren_depth = 0
    left_right_depth = 0
    env_depth = 0
    i = 0

    while i < n:
        ch = line[i]
        if ch == "\\":
            if i + 1 < n and line[i + 1].isalpha():
                end = i + 2
                while end < n and line[end].isalpha():
                    end += 1
                cmd = line[i + 1 : end]
                if cmd == "left":
                    left_right_depth += 1
                elif cmd == "right":
                    left_right_depth = max(0, left_right_depth - 1)
                elif cmd == "begin":
                    env_depth += 1
                elif cmd == "end":
                    env_depth = max(0, env_depth - 1)
                i = end
            else:
                i += 2
            continue
        if ch == "{":
            brace_depth += 1
            i += 1
            continue
        if ch == "}":
            brace_depth = max(0, brace_depth - 1)
            i += 1
            continue
        if ch in "([":
            paren_depth += 1
            i += 1
            continue
        if ch in ")]":
            paren_depth = max(0, paren_depth - 1)
            i += 1
            continue

        if brace_depth == 0 and left_right_depth == 0 and env_depth == 0:
            yield i, paren_depth
        i += 1


def _split_top_level_pipes(line: str) -> list[str]:
    """Split a line on whitespace-delimited `|` outside braces, parens, and \\left..\\right."""
    n = len(line)
    parts: list[str] = []
    start = 0
    skip_until = 0

    for i, paren_depth in _iter_safe_equation_positions(line):
        if i < skip_until or paren_depth != 0 or not line[i].isspace():
            continue
        j = i
        while j < n and line[j].isspace():
            j += 1
        if j < n and line[j] == "|" and j + 1 < n and line[j + 1].isspace():
            chunk = line[start:i].strip()
            if chunk:
                parts.append(chunk)
            k = j + 1
            while k < n and line[k].isspace():
                k += 1
            start = k
            skip_until = k
        else:
            skip_until = j

    tail = line[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _find_equation_split_candidates(
    line: str,
) -> list[tuple[str, str, int, int]]:
    """Return safe (left, right, priority, in_paren) splits outside braces and LaTeX commands."""
    n = len(line)
    candidates: list[tuple[str, str, int, int]] = []
    skip_until = 0

    for i, paren_depth in _iter_safe_equation_positions(line):
        if i < skip_until:
            continue
        ch = line[i]
        in_paren = 1 if paren_depth > 0 else 0

        if ch in (",", ";") and i + 1 < n and line[i + 1].isspace():
            left = line[: i + 1].rstrip()
            right = line[i + 1 :].lstrip()
            if len(left) >= 2 and len(right) >= 2:
                candidates.append((left, right, 1, in_paren))
            continue

        if not ch.isspace():
            continue

        j = i
        while j < n and line[j].isspace():
            j += 1
        skip_until = j
        if j >= n:
            break

        matched = False
        if line[j] == "|" and in_paren == 0 and j + 1 < n and line[j + 1].isspace():
            left = line[:i].rstrip()
            right = line[j + 1 :].lstrip()
            if len(left) >= 2 and len(right) >= 2:
                candidates.append((left, right, 0, 0))
            matched = True
        else:
            for priority, tokens in (
                (2, _SPLIT_ARROW_TOKENS),
                (3, _SPLIT_RELATION_TOKENS),
                (4, _SPLIT_ADDITIVE_TOKENS),
            ):
                for tok in tokens:
                    end_tok = j + len(tok)
                    if (
                        line.startswith(tok, j)
                        and end_tok < n
                        and line[end_tok].isspace()
                    ):
                        left = line[:i].rstrip()
                        right = line[j:].lstrip()
                        if len(left) >= 4 and len(right) >= 4:
                            candidates.append((left, right, priority, in_paren))
                        matched = True
                        break
                if matched:
                    break

        if not matched:
            left = line[:i].rstrip()
            right = line[j:].lstrip()
            if (
                len(left) >= 4
                and len(right) >= 4
                and not _TRAILING_TEX_CMD_RE.search(left)
            ):
                candidates.append((left, right, 5, in_paren))

    return candidates


def _wrap_equation_clause(clause: str, max_chars: int, max_lines: int) -> list[str]:
    """Wrap a single equation clause into at most `max_lines` balanced lines."""
    if max_lines <= 1 or len(clause) <= max_chars:
        return [clause]

    lines: list[str] = []
    remaining = clause
    budget = max_lines

    while budget > 1 and len(remaining) > max_chars:
        candidates = _find_equation_split_candidates(remaining)
        if not candidates:
            break
        needed_lines = min(budget, (len(remaining) + max_chars - 1) // max_chars)
        target = len(remaining) / float(needed_lines)
        best_left, best_right, _, _ = min(
            candidates,
            key=lambda cand: (
                (max(0, len(cand[0]) - max_chars) + max(0, len(cand[1]) - max_chars * (budget - 1))) > 0,
                cand[3],
                cand[2] == 5,
                max(0, len(cand[0]) - max_chars) + max(0, len(cand[1]) - max_chars * (budget - 1)),
                abs(len(cand[0]) - target) + cand[2] * 2.5,
            ),
        )
        lines.append(best_left)
        remaining = best_right
        budget -= 1

    if remaining:
        lines.append(remaining)
    return lines


def _split_equation_clauses(equation: str, max_chars: int) -> list[str]:
    """Split an equation on explicit newlines and, when needed, top-level ` | ` separators."""
    unescaped = _unescape_card_newlines(equation)
    raw_lines = [part.strip() for part in unescaped.split("\n") if part.strip()]
    if not raw_lines:
        return [""]

    clauses: list[str] = []
    for raw in raw_lines:
        pipe_parts = _split_top_level_pipes(raw)
        if len(pipe_parts) > 1 and (len(raw) > max_chars or max_chars <= 34):
            clauses.extend(pipe_parts)
        else:
            clauses.append(raw)
    return clauses


def _split_equation_lines_tagged(equation: str, max_chars: int) -> list[tuple[str, bool]]:
    """Split and wrap an equation into up to 3 `(line, is_latex)` entries."""
    clauses = _split_equation_clauses(equation, max_chars)
    if len(clauses) >= 3:
        return [(clause, _should_render_equation_as_latex(clause)) for clause in clauses]

    tagged: list[tuple[str, bool]] = []
    remaining_clauses = len(clauses)
    for clause in clauses:
        remaining_clauses -= 1
        budget = max(1, 3 - len(tagged) - remaining_clauses)
        clause_is_latex = _should_render_equation_as_latex(clause)
        for subline in _wrap_equation_clause(clause, max_chars, budget):
            tagged.append((subline, clause_is_latex or _should_render_equation_as_latex(subline)))
    return tagged or [("", False)]


def _strip_outer_math_delimiters(equation: str) -> str:
    """Strip a single matching outer math delimiter pair wrapping the whole equation."""
    stripped = equation.strip()
    for left, right in (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")):
        if not (
            stripped.startswith(left)
            and stripped.endswith(right)
            and len(stripped) > len(left) + len(right)
        ):
            continue
        if left == right:
            clean_outer = stripped.count(left) == 2 and (
                left != "$$" or stripped.count("$") == 4
            )
        else:
            clean_outer = stripped.count(left) == 1 and stripped.count(right) == 1
        if clean_outer:
            inner = stripped[len(left) : -len(right)].strip()
            if inner:
                return inner
    return equation


def make_equation_box(
    equation: str,
    color: Any = YELLOW,
    font_size: int = 24,
    max_width: float = 10.2,
    fill_opacity: float = 0.14,
    font: str = DEFAULT_FONT,
) -> VGroup:
    """Create a fitted math or Unicode equation centered inside a rounded highlight box."""
    equation = _strip_outer_math_delimiters(
        _unescape_card_newlines(_repair_double_escaped_latex(equation))
    )
    col = resolve_color(color)
    inner_max_w = max(1.2, max_width - 0.85)
    max_chars = int(max(18, round(inner_max_w * 7.5)))
    tagged_lines = _split_equation_lines_tagged(equation, max_chars)

    if len(tagged_lines) == 1:
        single_line, is_latex = tagged_lines[0]
        if is_latex:
            eq: VMobject = make_math(
                single_line,
                color=col,
                font_size=int(round(font_size * 1.45)),
                max_width=inner_max_w,
                font=font,
            )
        else:
            eq = Text(
                _normalize_inline_latex_to_unicode(single_line),
                font_size=font_size,
                color=col,
                font=font,
            )
            if eq.width > inner_max_w:
                eq.scale_to_fit_width(inner_max_w)
            eq.set_z_index(10)
    elif not any(is_latex for _, is_latex in tagged_lines):
        joined = "\n".join(
            _normalize_inline_latex_to_unicode(line) for line, _ in tagged_lines
        )
        eq = Text(
            joined,
            font_size=font_size,
            color=col,
            font=font,
        )
        if eq.width > inner_max_w:
            eq.scale_to_fit_width(inner_max_w)
        if eq.height > 2.4:
            eq.scale_to_fit_height(2.4)
        eq.set_z_index(10)
    else:
        line_mobs: list[VMobject] = []
        multi_math_fs = int(round(font_size * 1.35))
        for line, is_latex in tagged_lines:
            if is_latex:
                mob: VMobject = make_math(
                    line,
                    color=col,
                    font_size=multi_math_fs,
                    max_width=inner_max_w,
                    font=font,
                )
            else:
                mob = Text(
                    _normalize_inline_latex_to_unicode(line),
                    font_size=font_size,
                    color=col,
                    font=font,
                )
                if mob.width > inner_max_w:
                    mob.scale_to_fit_width(inner_max_w)
                mob.set_z_index(10)
            line_mobs.append(mob)
        eq = VGroup(*line_mobs).arrange(DOWN, buff=0.14, aligned_edge=ORIGIN)
        if eq.width > inner_max_w:
            eq.scale_to_fit_width(inner_max_w)
        if eq.height > 2.4:
            eq.scale_to_fit_height(2.4)
        eq.set_z_index(10)

    box = RoundedRectangle(
        corner_radius=0.14,
        width=eq.width + 0.85,
        height=eq.height + 0.42,
        color=col,
        fill_color=col,
        fill_opacity=fill_opacity,
        stroke_width=2.2,
    )
    box.set_z_index(1)
    eq.move_to(box.get_center())
    return VGroup(box, eq)


def _bbox(mob: Mobject) -> tuple[float, float, float, float]:
    return (
        float(mob.get_left()[0]),
        float(mob.get_bottom()[1]),
        float(mob.get_right()[0]),
        float(mob.get_top()[1]),
    )


def _padded_bbox(mob: Mobject, pad: float = 0.08) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = _bbox(mob)
    return (x0 - pad, y0 - pad, x1 + pad, y1 + pad)


def _sample_curve_points(mob: Mobject, steps: int = 17) -> list[tuple[float, float]] | None:
    if not hasattr(mob, "point_from_proportion"):
        return None
    pts: list[tuple[float, float]] = []
    try:
        for t in np.linspace(0.0, 1.0, steps):
            pt = mob.point_from_proportion(float(t))
            pts.append((float(pt[0]), float(pt[1])))
    except Exception:  # noqa: BLE001
        return None
    return pts


def _overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    if dx <= 0.0 or dy <= 0.0:
        return 0.0
    return dx * dy


def _segment_intersects_rect(
    p0: Iterable[float],
    p1: Iterable[float],
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
) -> bool:
    p0_list = list(p0)
    p1_list = list(p1)
    dx = float(p1_list[0]) - float(p0_list[0])
    dy = float(p1_list[1]) - float(p0_list[1])
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, float(p0_list[0]) - rx0),
        (dx, rx1 - float(p0_list[0])),
        (-dy, float(p0_list[1]) - ry0),
        (dy, ry1 - float(p0_list[1])),
    ):
        if abs(p) < 1e-9:
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _collect_obstacle_geometry(
    mob: Mobject,
    skip: Mobject,
    obs_boxes: list[tuple[float, float, float, float]],
    segment_sets: list[list[tuple[float, float]]],
) -> None:
    if mob is skip:
        return
    if isinstance(mob, Axes):
        _collect_obstacle_geometry(mob.x_axis, skip, obs_boxes, segment_sets)
        _collect_obstacle_geometry(mob.y_axis, skip, obs_boxes, segment_sets)
        return
    if isinstance(mob, NumberLine):
        try:
            p0 = mob.get_start()
            p1 = mob.get_end()
            segment_sets.append([(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))])
        except Exception:  # noqa: BLE001
            pass
        ticks = getattr(mob, "ticks", None)
        if ticks is not None:
            for tick in ticks:
                _collect_obstacle_geometry(tick, skip, obs_boxes, segment_sets)
        return
    if isinstance(mob, (Line, Arrow)):
        try:
            p0 = mob.get_start()
            p1 = mob.get_end()
            segment_sets.append([(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))])
            return
        except Exception:  # noqa: BLE001
            pass
    if isinstance(mob, ParametricFunction):
        pts = _sample_curve_points(mob, steps=25)
        if pts:
            segment_sets.append(pts)
            return
    if isinstance(mob, VGroup) and getattr(mob, "submobjects", None):
        for sub in mob.submobjects:
            _collect_obstacle_geometry(sub, skip, obs_boxes, segment_sets)
        return
    obs_boxes.append(_padded_bbox(mob, pad=0.08))


def _closest_bbox_points(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return shortest Euclidean gap and closest points between two 2D bounding boxes."""
    acx, acy = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
    bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])

    px_a = float(np.clip(bcx, a[0], a[2]))
    py_a = float(np.clip(bcy, a[1], a[3]))
    px_b = float(np.clip(acx, b[0], b[2]))
    py_b = float(np.clip(acy, b[1], b[3]))

    # Refine for diagonally separated boxes using true box-to-box closest corners.
    if a[2] < b[0]:
        px_a, px_b = a[2], b[0]
    elif b[2] < a[0]:
        px_a, px_b = a[0], b[2]
    if a[3] < b[1]:
        py_a, py_b = a[3], b[1]
    elif b[3] < a[1]:
        py_a, py_b = a[1], b[3]

    pa = np.array([px_a, py_a, 0.0])
    pb = np.array([px_b, py_b, 0.0])
    return float(np.linalg.norm(pb - pa)), pa, pb


def _collect_text_boxes(mob: Mobject, skip: Mobject, out: list[tuple[float, float, float, float]]) -> None:
    if mob is skip:
        return
    if isinstance(mob, (Text, MathTex)):
        out.append(_padded_bbox(mob, pad=0.06))
        return
    if isinstance(mob, VGroup) and getattr(mob, "submobjects", None):
        for sub in mob.submobjects:
            _collect_text_boxes(sub, skip, out)


def _build_leader_line(
    anchor: Mobject | np.ndarray,
    label: Mobject,
    *,
    color: Any,
    obstacles: Iterable[Mobject] | None,
    min_gap: float = 0.55,
) -> Line | None:
    """Create a thin leader line when label shifts more than `min_gap` units from anchor."""
    if isinstance(anchor, Mobject):
        a_box = _bbox(anchor)
    else:
        ax, ay = float(anchor[0]), float(anchor[1])
        a_box = (ax, ay, ax, ay)
    l_box = _bbox(label)
    gap, pa, pb = _closest_bbox_points(a_box, l_box)
    if gap <= min_gap:
        return None

    vec = pb - pa
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    unit = vec / norm

    # Trim endpoints slightly outside both anchor and label so layout_guard's 0.04 text pad stays clear.
    start = pa + unit * 0.08
    end = pb - unit * 0.12
    if float(np.linalg.norm(end - start)) < 0.14:
        return None

    text_boxes: list[tuple[float, float, float, float]] = []
    for o in obstacles or []:
        _collect_text_boxes(o, label, text_boxes)
    for tx0, ty0, tx1, ty1 in text_boxes:
        if _segment_intersects_rect(start, end, tx0, ty0, tx1, ty1):
            return None

    line = Line(
        start,
        end,
        color=resolve_color(color),
        stroke_width=1.4,
        stroke_opacity=0.65,
    )
    line.set_z_index(2)
    return line


def place_label_with_clearance(
    label: Mobject,
    anchor: Mobject,
    direction: np.ndarray = UP,
    obstacles: Iterable[Mobject] | None = None,
    buff: float = 0.28,
    attach_leader: bool = True,
    leader_threshold: float = 0.55,
    leader_color: Any = None,
    leaders_out: list[Mobject] | None = None,
) -> Mobject:
    """Place a label beside anchor avoiding obstacles, curves, axes, and stage borders.

    When `attach_leader` is True and the edge-to-edge gap exceeds `leader_threshold`
    world units, attaches a thin `Line` to `label.leader_line`; otherwise sets it to `None`.
    """
    label.set_z_index(10)
    obs_list = list(obstacles or [])
    obs_boxes: list[tuple[float, float, float, float]] = []
    segment_sets: list[list[tuple[float, float]]] = []
    for o in obs_list:
        _collect_obstacle_geometry(o, label, obs_boxes, segment_sets)

    candidate_dirs = [direction, UP, DOWN, RIGHT, LEFT, UR, UL, DR, DL]
    candidate_buffs = [buff, buff + 0.16, buff + 0.34, buff + 0.55, buff + 0.80]

    best_pos = None
    best_penalty: tuple[float, float] | None = None

    for d in candidate_dirs:
        for b in candidate_buffs:
            label.next_to(anchor, d, buff=b)
            lx0, ly0, lx1, ly1 = _bbox(label)
            out_pen = 0.0
            if lx0 < -SAFE_X_MAX:
                out_pen += -SAFE_X_MAX - lx0
            if lx1 > SAFE_X_MAX:
                out_pen += lx1 - SAFE_X_MAX
            if ly0 < STAGE_BOTTOM - 0.15:
                out_pen += (STAGE_BOTTOM - 0.15) - ly0
            if ly1 > STAGE_TOP:
                out_pen += ly1 - STAGE_TOP
            # Avoid top-right scene badge
            if lx1 > 4.9 and ly1 > 2.3:
                out_pen += 5.0

            overlap_pen = sum(_overlap_area((lx0, ly0, lx1, ly1), ob) for ob in obs_boxes)
            seg_hits = 0
            px0, py0, px1, py1 = lx0 - 0.09, ly0 - 0.09, lx1 + 0.09, ly1 + 0.09
            for pts in segment_sets:
                for idx in range(len(pts) - 1):
                    if _segment_intersects_rect(pts[idx], pts[idx + 1], px0, py0, px1, py1):
                        seg_hits += 1
            total_overlap = overlap_pen * 10.0 + seg_hits * 0.5
            penalty = (round(out_pen + total_overlap, 5), b)
            if best_penalty is None or penalty < best_penalty:
                best_penalty = penalty
                best_pos = label.get_center().copy()
            if out_pen == 0.0 and total_overlap == 0.0:
                best_pos = label.get_center().copy()
                break
        if best_penalty is not None and best_penalty[0] == 0.0:
            break

    if best_pos is not None:
        label.move_to(best_pos)

    if attach_leader:
        lcol = leader_color
        if lcol is None:
            try:
                lcol = label.get_color()
            except Exception:  # noqa: BLE001
                lcol = GRAY_B
        leader = _build_leader_line(
            anchor,
            label,
            color=lcol,
            obstacles=obs_list,
            min_gap=leader_threshold,
        )
        label.leader_line = leader  # type: ignore[attr-defined]
        if leader is not None and leaders_out is not None:
            leaders_out.append(leader)
    else:
        label.leader_line = None  # type: ignore[attr-defined]
    return label


def _format_tick_number(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def make_labeled_axes(
    x_range: tuple[float, float, float] | list[float],
    y_range: tuple[float, float, float] | list[float],
    x_label: str = "x",
    y_label: str = "y",
    x_ticks: list[float] | None = None,
    y_ticks: list[float] | None = None,
    x_length: float = 5.6,
    y_length: float = 3.3,
    axis_color: Any = GRAY_B,
    label_color: Any = WHITE,
    tick_color: Any = GRAY_B,
    label_font_size: int = 20,
    tick_font_size: int = 15,
    font: str = DEFAULT_FONT,
) -> tuple[Axes, VGroup, VGroup]:
    """Build Axes with non-LaTeX labels and numeric ticks placed strictly clear of axis strokes."""
    xr = [float(x_range[0]), float(x_range[1]), float(x_range[2])]
    yr = [float(y_range[0]), float(y_range[1]), float(y_range[2])]
    axes = Axes(
        x_range=xr,
        y_range=yr,
        x_length=x_length,
        y_length=y_length,
        axis_config={"include_numbers": False, "color": resolve_color(axis_color)},
        tips=True,
    )

    x_lbl = Text(
        _normalize_inline_latex_to_unicode(x_label),
        font_size=label_font_size,
        color=resolve_color(label_color),
        font=font,
    ).set_z_index(10)
    x_lbl.next_to(axes.x_axis.get_right(), RIGHT, buff=0.20)
    y_lbl = Text(
        _normalize_inline_latex_to_unicode(y_label),
        font_size=label_font_size,
        color=resolve_color(label_color),
        font=font,
    ).set_z_index(10)
    y_lbl.next_to(axes.y_axis.get_top(), UP, buff=0.20)

    tick_mobs: list[Text] = []
    placed_boxes: list[tuple[float, float, float, float]] = [
        _padded_bbox(x_lbl, pad=0.08),
        _padded_bbox(y_lbl, pad=0.08),
    ]

    y_axis_x = float(axes.y_axis.get_center()[0])
    x_axis_y = float(axes.x_axis.get_center()[1])
    x_axis_bot = float(axes.x_axis.get_bottom()[1])
    y_axis_left = float(axes.y_axis.get_left()[0])

    for xv in x_ticks or []:
        xv_f = float(xv)
        if not (xr[0] - 1e-6 <= xv_f <= xr[1] + 1e-6):
            continue
        x_px = float(axes.x_axis.n2p(xv_f)[0])
        t = Text(_format_tick_number(xv_f), font_size=tick_font_size, color=resolve_color(tick_color), font=font)
        t.set_z_index(10)
        t.next_to(np.array([x_px, x_axis_bot, 0.0]), DOWN, buff=0.18)
        tb = _padded_bbox(t, pad=0.08)
        # Keep clear of the vertical y-axis stroke and other placed labels
        if (tb[0] - 0.06) <= y_axis_x <= (tb[2] + 0.06):
            continue
        if any(_overlap_area(tb, pb) > 0.0 for pb in placed_boxes):
            continue
        placed_boxes.append(tb)
        tick_mobs.append(t)

    for yv in y_ticks or []:
        yv_f = float(yv)
        if not (yr[0] - 1e-6 <= yv_f <= yr[1] + 1e-6):
            continue
        y_py = float(axes.y_axis.n2p(yv_f)[1])
        t = Text(_format_tick_number(yv_f), font_size=tick_font_size, color=resolve_color(tick_color), font=font)
        t.set_z_index(10)
        t.next_to(np.array([y_axis_left, y_py, 0.0]), LEFT, buff=0.18)
        tb = _padded_bbox(t, pad=0.08)
        if (tb[1] - 0.06) <= x_axis_y <= (tb[3] + 0.06):
            continue
        if any(_overlap_area(tb, pb) > 0.0 for pb in placed_boxes):
            continue
        placed_boxes.append(tb)
        tick_mobs.append(t)

    return axes, VGroup(x_lbl, y_lbl), VGroup(*tick_mobs)


def _score_label_placement(
    label: Mobject,
    obs_boxes: list[tuple[float, float, float, float]],
    segment_sets: list[list[tuple[float, float]]],
) -> float:
    lx0, ly0, lx1, ly1 = _bbox(label)
    out_pen = 0.0
    if lx0 < -SAFE_X_MAX:
        out_pen += -SAFE_X_MAX - lx0
    if lx1 > SAFE_X_MAX:
        out_pen += lx1 - SAFE_X_MAX
    if ly0 < STAGE_BOTTOM - 0.15:
        out_pen += (STAGE_BOTTOM - 0.15) - ly0
    if ly1 > STAGE_TOP:
        out_pen += ly1 - STAGE_TOP
    if lx1 > 4.9 and ly1 > 2.3:
        out_pen += 5.0

    overlap_pen = sum(_overlap_area((lx0, ly0, lx1, ly1), ob) for ob in obs_boxes)
    seg_hits = 0
    px0, py0, px1, py1 = lx0 - 0.09, ly0 - 0.09, lx1 + 0.09, ly1 + 0.09
    for pts in segment_sets:
        for idx in range(len(pts) - 1):
            if _segment_intersects_rect(pts[idx], pts[idx + 1], px0, py0, px1, py1):
                seg_hits += 1
    return out_pen + overlap_pen * 10.0 + seg_hits * 0.5


def prune_overlapping_ticks(tick_labels: VGroup, obstacles: Iterable[Mobject]) -> VGroup:
    """Drop individual numeric ticks if a plotted curve or shaded area passes over them."""
    obs_boxes: list[tuple[float, float, float, float]] = []
    segment_sets: list[list[tuple[float, float]]] = []
    for o in obstacles:
        _collect_obstacle_geometry(o, tick_labels, obs_boxes, segment_sets)

    kept: list[Mobject] = []
    for tick in list(tick_labels.submobjects):
        tx0, ty0, tx1, ty1 = _bbox(tick)
        tbox = (tx0 - 0.05, ty0 - 0.05, tx1 + 0.05, ty1 + 0.05)
        box_hit = any(_overlap_area(tbox, ob) > 0.0 for ob in obs_boxes)
        seg_hit = False
        for pts in segment_sets:
            for idx in range(len(pts) - 1):
                if _segment_intersects_rect(pts[idx], pts[idx + 1], tbox[0], tbox[1], tbox[2], tbox[3]):
                    seg_hit = True
                    break
            if seg_hit:
                break
        if not box_hit and not seg_hit:
            kept.append(tick)

    tick_labels.submobjects = kept
    return tick_labels


def place_curve_label(
    label: Mobject,
    curve: ParametricFunction,
    obstacles: Iterable[Mobject] | None = None,
    proportions: tuple[float, ...] = (0.78, 0.28, 0.88, 0.18, 0.55),
    buff: float = 0.26,
) -> Mobject:
    """Place a curve label beside the cleanest point along the plotted curve."""
    label.set_z_index(10)
    obs_list = list(obstacles or [])
    obs_boxes: list[tuple[float, float, float, float]] = []
    segment_sets: list[list[tuple[float, float]]] = []
    for o in obs_list:
        _collect_obstacle_geometry(o, label, obs_boxes, segment_sets)

    best_pos = None
    best_score: float | None = None
    for prop in proportions:
        pt = curve.point_from_proportion(float(prop))
        anchor = Dot(pt, radius=0.01)
        place_label_with_clearance(
            label,
            anchor,
            direction=UR,
            obstacles=obs_list,
            buff=buff,
            attach_leader=False,
        )
        score = _score_label_placement(label, obs_boxes, segment_sets)
        if best_score is None or score < best_score:
            best_score = score
            best_pos = label.get_center().copy()
        if score == 0.0:
            return label

    if best_pos is not None:
        label.move_to(best_pos)
    return label


def layout_two_panels(left: Mobject, right: Mobject, buff: float = 0.8) -> VGroup:
    """Arrange two panels side by side and fit both cleanly inside the center stage."""
    group = VGroup(left, right).arrange(RIGHT, buff=buff)
    fit_to_stage(group)
    return group


def _layout_flow(
    items: list[Mobject],
    axis_dir: np.ndarray,
    buff: float,
    arrow_color: Any,
    labels: list[str] | None,
) -> VGroup:
    if not items:
        return VGroup()
    col = resolve_color(arrow_color)
    arranged = VGroup(*items).arrange(axis_dir, buff=buff)
    arrows: list[Mobject] = []
    label_mobs: list[Mobject] = []
    horizontal = abs(float(axis_dir[0])) >= abs(float(axis_dir[1]))
    label_dir = UP if horizontal else RIGHT

    for idx in range(len(items) - 1):
        start = items[idx].get_edge_center(axis_dir)
        end = items[idx + 1].get_edge_center(-axis_dir)
        arrow = Arrow(start, end, buff=0.08, color=col, stroke_width=3.2, max_tip_length_to_length_ratio=0.22)
        arrows.append(arrow)
        if labels and idx < len(labels) and labels[idx].strip():
            lbl = Text(
                _normalize_inline_latex_to_unicode(labels[idx].strip()),
                font_size=18,
                color=col,
                font=DEFAULT_FONT,
            )
            if horizontal:
                max_lbl_w = max(0.85, buff - 0.14)
                if lbl.width > max_lbl_w:
                    lbl.scale_to_fit_width(max_lbl_w)
            place_label_with_clearance(
                lbl,
                arrow,
                direction=label_dir,
                obstacles=[*items, *arrows, *label_mobs],
                buff=0.28,
            )
            label_mobs.append(lbl)

    group = VGroup(*arranged, *arrows, *label_mobs)
    fit_to_stage(group)
    return group


def layout_flow_row(
    items: list[Mobject],
    buff: float = 0.8,
    arrow_color: Any = WHITE,
    labels: list[str] | None = None,
) -> VGroup:
    """Arrange nodes horizontally left to right with connecting arrows and optional labels."""
    return _layout_flow(items, RIGHT, buff=buff, arrow_color=arrow_color, labels=labels)


def layout_flow_column(
    items: list[Mobject],
    buff: float = 0.65,
    arrow_color: Any = WHITE,
    labels: list[str] | None = None,
) -> VGroup:
    """Arrange nodes vertically top to bottom with connecting arrows and optional labels."""
    return _layout_flow(items, DOWN, buff=buff, arrow_color=arrow_color, labels=labels)


def layout_energy_stack(
    levels: list[tuple[str, Any]],
    line_width: float = 4.6,
    transition: tuple[int, int, str, Any] | None = None,
) -> VGroup:
    """Build horizontal energy levels ordered bottom-to-top with optional transition arrow."""
    if not levels:
        return VGroup()
    step = min(1.05, 3.4 / max(len(levels) - 1, 1))
    base_y = -0.5 * step * (len(levels) - 1)
    lines: list[Line] = []
    labels: list[Text] = []

    for idx, (label_text, color) in enumerate(levels):
        col = resolve_color(color)
        y = base_y + idx * step
        line = Line(
            np.array([-line_width * 0.4, y, 0.0]),
            np.array([line_width * 0.6, y, 0.0]),
            color=col,
            stroke_width=4.0,
        )
        lbl = Text(
            _normalize_inline_latex_to_unicode(label_text),
            font_size=20,
            color=col,
            font=DEFAULT_FONT,
        ).set_z_index(10)
        lbl.next_to(line, LEFT, buff=0.35)
        lines.append(line)
        labels.append(lbl)

    parts: list[Mobject] = [*lines, *labels]
    if transition is not None:
        from_idx, to_idx, trans_text, arrow_color = transition
        col = resolve_color(arrow_color)
        y0 = lines[from_idx].get_center()[1]
        y1 = lines[to_idx].get_center()[1]
        x_arrow = line_width * 0.6 + 0.4
        arrow = Arrow(
            np.array([x_arrow, y0, 0.0]),
            np.array([x_arrow, y1, 0.0]),
            buff=0.06,
            color=col,
            stroke_width=3.5,
        )
        parts.append(arrow)
        if trans_text.strip():
            t_lbl = Text(
                _normalize_inline_latex_to_unicode(trans_text.strip()),
                font_size=20,
                color=col,
                font=DEFAULT_FONT,
            ).set_z_index(10)
            t_lbl.next_to(arrow, RIGHT, buff=0.28)
            parts.append(t_lbl)

    group = VGroup(*parts)
    fit_to_stage(group)
    return group
