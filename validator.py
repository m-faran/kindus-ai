"""Static AST pre-validator and safety guard for generated Manim scripts."""

from __future__ import annotations

import ast
from pydantic import BaseModel, Field

ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {"manim", "manim_layout", "numpy", "math", "typing", "random"}
)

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
        "Table",
        "MathTable",
        "IntegerTable",
        "DecimalTable",
        "BarChart",
        "Code",
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "input",
        "__builtins__",
    }
)

BANNED_ATTR_NAMES: frozenset[str] = frozenset(
    {
        "add_coordinates",
        "add_numbers",
        "get_graph_label",
        "get_T_label",
        "get_x_axis_label",
        "get_y_axis_label",
        "fromfile",
        "loadtxt",
        "genfromtxt",
        "save",
        "savez",
        "savez_compressed",
        "savetxt",
        "load",
        "memmap",
        "tofile",
        "_os",
    }
)

AXIS_CONFIG_KEYS: frozenset[str] = frozenset({"axis_config", "x_axis_config", "y_axis_config"})


class ValidationResult(BaseModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)


def _is_false_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


def _is_str_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _is_text_call_chain(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id == "Text":
            return True
        if isinstance(func, ast.Attribute):
            return _is_text_call_chain(func.value)
    return False


def _is_safe_text_expr(node: ast.AST, text_vars: set[str]) -> bool:
    if _is_text_call_chain(node):
        return True
    if isinstance(node, ast.Name):
        return node.id in text_vars
    return False


def _has_unsafe_include_numbers(dict_node: ast.Dict) -> bool:
    for key_node, val_node in zip(dict_node.keys, dict_node.values):
        if key_node is not None and _is_str_constant(key_node) and key_node.value == "include_numbers":
            if not _is_false_constant(val_node):
                return True
    return False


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

    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(stmt, ast.Expr) and _is_str_constant(stmt.value):
            continue
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            rhs = stmt.value
            if rhs is not None and any(isinstance(sub, ast.Call) for sub in ast.walk(rhs)):
                errors.append(
                    f"Line {stmt.lineno}: Top-level executable calls are not allowed outside `{scene_name}`."
                )
            continue
        errors.append(
            f"Line {stmt.lineno}: Top-level `{type(stmt).__name__}` statements are not allowed outside `{scene_name}`."
        )

    scene_classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == scene_name
    ]
    if not scene_classes:
        errors.append(f"Missing top-level class `{scene_name}(Scene)`.")
    else:
        cls_node = scene_classes[0]
        has_scene_base = any(
            isinstance(base, ast.Name) and base.id == "Scene" for base in cls_node.bases
        )
        if not has_scene_base:
            errors.append(f"Class `{scene_name}` must directly subclass `Scene`.")
        has_construct = any(
            isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            and item.name == "construct"
            for item in cls_node.body
        )
        if not has_construct:
            errors.append(f"Class `{scene_name}` must define a `construct(self)` method.")

    text_vars: set[str] = set()
    dict_bindings: dict[str, ast.Dict] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            if _is_text_call_chain(node.value):
                text_vars.add(target_name)
            elif isinstance(node.value, ast.Dict):
                dict_bindings[target_name] = node.value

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
            for alias in node.names:
                if alias.name in BANNED_CALL_NAMES:
                    errors.append(
                        f"Line {node.lineno}: Banned import `{alias.name}` "
                        "(LaTeX/unsafe builtins are forbidden; use Text() instead)."
                    )

        elif isinstance(node, ast.Name):
            if node.id in BANNED_CALL_NAMES:
                errors.append(
                    f"Line {node.lineno}: Banned identifier `{node.id}` "
                    "(LaTeX/unsafe builtins are forbidden; use Text() instead)."
                )

        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_CALL_NAMES or node.attr in BANNED_ATTR_NAMES:
                errors.append(
                    f"Line {node.lineno}: Banned attribute `.{node.attr}` "
                    "(invokes LaTeX or restricted API; use Text() and safe primitives instead)."
                )

        elif isinstance(node, ast.Call):
            func = node.func
            if (isinstance(func, ast.Attribute) and func.attr == "get_axis_labels") or (
                isinstance(func, ast.Name) and func.id == "get_axis_labels"
            ):
                for arg in node.args:
                    if not _is_safe_text_expr(arg, text_vars):
                        errors.append(
                            f"Line {node.lineno}: `get_axis_labels(...)` arguments must be `Text(...)` objects."
                        )
                for kw in node.keywords:
                    if kw.arg in {"x_label", "y_label", None} and not _is_safe_text_expr(kw.value, text_vars):
                        errors.append(
                            f"Line {node.lineno}: `get_axis_labels({kw.arg}=...)` must pass a `Text(...)` object."
                        )

            for kw in node.keywords:
                if kw.arg == "include_numbers" and not _is_false_constant(kw.value):
                    errors.append(
                        f"Line {node.lineno}: `include_numbers` must be literally `False` "
                        "(invokes LaTeX otherwise)."
                    )
                if kw.arg in AXIS_CONFIG_KEYS:
                    if isinstance(kw.value, ast.Dict):
                        if _has_unsafe_include_numbers(kw.value):
                            errors.append(
                                f"Line {node.lineno}: `{kw.arg}` sets `include_numbers` to a non-False value "
                                "(invokes LaTeX)."
                            )
                    elif isinstance(kw.value, ast.Name) and kw.value.id in dict_bindings:
                        if _has_unsafe_include_numbers(dict_bindings[kw.value.id]):
                            errors.append(
                                f"Line {node.lineno}: `{kw.arg}` sets `include_numbers` to a non-False value "
                                "(invokes LaTeX)."
                            )
                if kw.arg is None:
                    if isinstance(kw.value, ast.Dict) and _has_unsafe_include_numbers(kw.value):
                        errors.append(
                            f"Line {node.lineno}: unpacked kwargs sets `include_numbers` to a non-False value "
                            "(invokes LaTeX)."
                        )
                    elif isinstance(kw.value, ast.Name) and kw.value.id in dict_bindings:
                        if _has_unsafe_include_numbers(dict_bindings[kw.value.id]):
                            errors.append(
                                f"Line {node.lineno}: unpacked kwargs sets `include_numbers` to a non-False value "
                                "(invokes LaTeX)."
                            )

    deduped_errors = list(dict.fromkeys(errors))
    return ValidationResult(valid=len(deduped_errors) == 0, errors=deduped_errors)
