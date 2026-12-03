"""Static AST pre-validator and safety guard for generated Manim scripts."""

from __future__ import annotations

import ast
from pydantic import BaseModel, Field

ALLOWED_IMPORTS: frozenset[str] = frozenset({"manim", "numpy", "math", "typing", "random"})

BANNED_CALL_NAMES: frozenset[str] = frozenset(
    {
        "MathTex",
        "Tex",
        "SingleStringMathTex",
        "Title",
        "BulletedList",
        "TexTemplate",
        "DecimalNumber",
        "Integer",
        "Variable",
        "Matrix",
        "IntegerMatrix",
        "DecimalMatrix",
        "MobjectMatrix",
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
    }
)

BANNED_ATTR_CALLS: frozenset[str] = frozenset(
    {
        "add_coordinates",
        "add_numbers",
        "get_graph_label",
        "get_T_label",
    }
)

AXIS_CONFIG_KEYS: frozenset[str] = frozenset({"axis_config", "x_axis_config", "y_axis_config"})


class ValidationResult(BaseModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)


def _is_true_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _is_str_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def validate_manim_code(code: str, scene_name: str = "GeneratedScene") -> ValidationResult:
    """Validate generated Manim Python code via AST before executing Manim."""
    errors: list[str] = []

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        line_info = f"line {exc.lineno}" if exc.lineno is not None else "unknown line"
        return ValidationResult(
            valid=False,
            errors=[f"SyntaxError at {line_info}: {exc.msg}"],
        )

    scene_classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == scene_name
    ]
    if not scene_classes:
        errors.append(f"Missing top-level class `{scene_name}(Scene)`.")
    else:
        has_construct = any(
            isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            and item.name == "construct"
            for item in scene_classes[0].body
        )
        if not has_construct:
            errors.append(f"Class `{scene_name}` must define a `construct(self)` method.")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    errors.append(
                        f"Line {node.lineno}: Disallowed import `{alias.name}`. "
                        f"Allowed modules: {sorted(ALLOWED_IMPORTS)}."
                    )

        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                errors.append(f"Line {node.lineno}: Relative imports are not allowed.")
            else:
                root_mod = node.module.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    errors.append(
                        f"Line {node.lineno}: Disallowed import from `{node.module}`. "
                        f"Allowed modules: {sorted(ALLOWED_IMPORTS)}."
                    )

        elif isinstance(node, ast.Name):
            if node.id in BANNED_CALL_NAMES:
                errors.append(
                    f"Line {node.lineno}: Banned identifier `{node.id}` "
                    "(LaTeX/unsafe builtins are forbidden; use Text() instead)."
                )

        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute):
                if func.attr in BANNED_ATTR_CALLS:
                    errors.append(
                        f"Line {node.lineno}: Banned method `.{func.attr}()` "
                        "(invokes LaTeX; use Text() labels instead)."
                    )
                if func.attr == "get_axis_labels":
                    for arg in node.args:
                        if _is_str_constant(arg):
                            errors.append(
                                f"Line {node.lineno}: `get_axis_labels(...)` received a plain string "
                                "which invokes MathTex; pass `Text(...)` objects instead."
                            )
                    for kw in node.keywords:
                        if kw.arg in {"x_label", "y_label", None} and _is_str_constant(kw.value):
                            errors.append(
                                f"Line {node.lineno}: `get_axis_labels({kw.arg}=...)` received a plain "
                                "string which invokes MathTex; pass a `Text(...)` object instead."
                            )
            elif isinstance(func, ast.Name) and func.id == "get_axis_labels":
                for arg in node.args:
                    if _is_str_constant(arg):
                        errors.append(
                            f"Line {node.lineno}: `get_axis_labels(...)` received a plain string "
                            "which invokes MathTex; pass `Text(...)` objects instead."
                        )

            for kw in node.keywords:
                if kw.arg == "include_numbers" and _is_true_constant(kw.value):
                    errors.append(
                        f"Line {node.lineno}: `include_numbers=True` is forbidden "
                        "(invokes LaTeX; use `include_numbers=False`)."
                    )
                if kw.arg in AXIS_CONFIG_KEYS and isinstance(kw.value, ast.Dict):
                    for key_node, val_node in zip(kw.value.keys, kw.value.values):
                        if (
                            key_node is not None
                            and _is_str_constant(key_node)
                            and key_node.value == "include_numbers"
                            and _is_true_constant(val_node)
                        ):
                            errors.append(
                                f"Line {node.lineno}: `{kw.arg}` sets `include_numbers=True`, "
                                "which is forbidden (invokes LaTeX)."
                            )

    deduped_errors = list(dict.fromkeys(errors))
    return ValidationResult(valid=len(deduped_errors) == 0, errors=deduped_errors)
