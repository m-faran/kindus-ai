"""Smart repair context builder: line-numbered code + live Manim API signatures."""

from __future__ import annotations

import inspect
import re
from typing import Any

MANIM_SYMBOLS: tuple[str, ...] = (
    "Axes.plot",
    "Axes.get_axis_labels",
    "Axes.c2p",
    "Axes",
    "Dot",
    "Arrow",
    "Rotate",
    "Arc",
    "DashedLine",
    "Line",
    "Text",
    "VGroup",
    "ValueTracker",
    "Create",
    "MoveAlongPath",
    "Polygon",
    "Square",
    "Circle",
    "Rectangle",
    "RoundedRectangle",
    "SurroundingRectangle",
    "FadeIn",
    "FadeOut",
    "Write",
    "GrowArrow",
)


def extract_error_line_numbers(error_feedback: str) -> set[int]:
    """Extract 1-based user-script line numbers referenced in Python/Manim tracebacks."""
    lines: set[int] = set()
    patterns = (
        r"\.py:(\d+)\b",
        r"\bline\s+(\d+)\b",
        r"\bLine\s+(\d+)\s*:",
    )
    for raw_line in error_feedback.splitlines():
        if "site-packages/" in raw_line or ".venv/" in raw_line:
            continue
        for pattern in patterns:
            for match in re.finditer(pattern, raw_line):
                num = int(match.group(1))
                if num > 0:
                    lines.add(num)
    return lines


def extract_error_symbol_lines(code: str, error_feedback: str) -> set[int]:
    """Locate lines defining or registering local callbacks named in internal tracebacks."""
    hits: set[int] = set()
    local_names = set(re.findall(r"<locals>\.(\w+)", error_feedback))
    updater_issue = any(
        tok in error_feedback for tok in ("add_updater", "update_self", "positional argument: 'dt'")
    )
    for idx, line in enumerate(code.splitlines(), start=1):
        if any(re.search(rf"\b{re.escape(name)}\b", line) for name in local_names):
            hits.add(idx)
        elif updater_issue and "add_updater" in line:
            hits.add(idx)
    return hits


def format_numbered_code(
    code: str,
    highlight_lines: set[int] | None = None,
) -> str:
    """Format Python code with 1-based line numbers and `>>` markers on failing lines."""
    highlights = highlight_lines or set()
    code_lines = code.splitlines()
    width = max(2, len(str(len(code_lines))))
    formatted: list[str] = []
    for idx, line in enumerate(code_lines, start=1):
        prefix = ">>" if idx in highlights else "  "
        formatted.append(f"{prefix} {idx:0{width}d}: {line}")
    return "\n".join(formatted)


def _resolve_manim_symbol(symbol: str) -> Any | None:
    try:
        import manim
    except Exception:  # noqa: BLE001
        return None

    target: Any = manim
    for part in symbol.split("."):
        target = getattr(target, part, None)
        if target is None:
            return None
    return target


def extract_manim_signatures(
    code: str,
    error_feedback: str,
    max_sigs: int = 5,
) -> str:
    """Look up live `inspect.signature` strings for Manim APIs relevant to the failure."""
    highlights = extract_error_line_numbers(error_feedback)
    code_lines = code.splitlines()
    highlighted_text = "\n".join(
        code_lines[ln - 1] for ln in sorted(highlights) if 1 <= ln <= len(code_lines)
    )

    ordered_candidates: list[str] = []
    for search_blob in (error_feedback, highlighted_text, code):
        for sym in MANIM_SYMBOLS:
            leaf = sym.split(".")[-1]
            if sym in ordered_candidates:
                continue
            if re.search(rf"\b{re.escape(leaf)}\b", search_blob):
                ordered_candidates.append(sym)

    sig_lines: list[str] = []
    for sym in ordered_candidates:
        obj = _resolve_manim_symbol(sym)
        if obj is None:
            continue
        try:
            sig = inspect.signature(obj)
        except (TypeError, ValueError):
            continue
        sig_lines.append(f"- {sym}{sig}")
        if len(sig_lines) >= max_sigs:
            break

    return "\n".join(sig_lines)


def build_repair_context(broken_code: str, error_feedback: str) -> str:
    """Assemble error traceback, live Manim signatures, and line-numbered broken code."""
    highlights = extract_error_line_numbers(error_feedback) | extract_error_symbol_lines(
        broken_code, error_feedback
    )
    numbered = format_numbered_code(broken_code, highlight_lines=highlights)
    sigs = extract_manim_signatures(broken_code, error_feedback)

    sections = [f"Error / Critique:\n{error_feedback.strip()}"]
    if any(
        tok in error_feedback for tok in ("add_updater", "update_self", "positional argument: 'dt'")
    ):
        sections.append(
            "Manim Updater Hint: `self.add_updater(fn)` passes ONLY `(dt,)`, whereas "
            "`mobject.add_updater(fn)` passes `(mob, dt)`. Prefer `always_redraw(lambda: ...)` "
            "or `TracedPath(dot.get_center)` instead of custom `add_updater` callbacks."
        )
    if sigs:
        sections.append(f"Live Manim Community API Signatures:\n{sigs}")
    sections.append(f"Broken Python Script (lines marked >> failed):\n{numbered}")
    return "\n\n".join(sections)
