"""Static AST pre-validator, live Manim/manim_layout introspection, and safety guard."""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass
import difflib
from functools import lru_cache
import inspect
from typing import Any, Literal

from pydantic import BaseModel, Field

from manim_layout import detect_latex_string_issues
from repair_context import format_callable_signature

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

POLYGON_INVALID_CURVE_KWARGS: frozenset[str] = frozenset(
    {"bottom_curve", "lower_curve", "top_curve", "upper_curve"}
)

MISSING_SYMBOL_HINTS: dict[str, str] = {
    "GrowFromBottom": "Use `GrowFromEdge(mobject, DOWN)` instead.",
    "GrowFromTop": "Use `GrowFromEdge(mobject, UP)` instead.",
    "GrowFromLeft": "Use `GrowFromEdge(mobject, LEFT)` instead.",
    "GrowFromRight": "Use `GrowFromEdge(mobject, RIGHT)` instead.",
    "FadeInFromDown": "Use `FadeIn(mobject, shift=UP)` instead.",
    "FadeInFrom": "Use `FadeIn(mobject, shift=direction)` instead.",
    "BOTTOM": "Use `DOWN` instead.",
    "TOP": "Use `UP` instead.",
    "CENTER": "Use `ORIGIN` instead.",
}

MISSING_METHOD_HINTS: dict[str, str] = {
    "get_under_graph": "Use `axes.get_area(curve, x_range=[a, b], bounded_graph=other_curve)` instead.",
    "get_area_under_graph": "Use `axes.get_area(curve, x_range=[a, b])` instead.",
}

_FLUENT_MOBJECT_METHODS: frozenset[str] = frozenset(
    {
        "set_z_index",
        "set_color",
        "set_fill",
        "set_stroke",
        "set_opacity",
        "next_to",
        "move_to",
        "to_edge",
        "to_corner",
        "shift",
        "scale",
        "scale_to_fit_width",
        "scale_to_fit_height",
        "rotate",
        "align_to",
        "center",
        "arrange",
        "arrange_in_grid",
        "flip",
    }
)

_PRESERVE_ARG0_LAYOUT_HELPERS: frozenset[str] = frozenset(
    {"fit_to_stage", "place_label_with_clearance", "place_curve_label"}
)

_STRING_CHECK_SPECS: dict[
    tuple[str, str],
    tuple[tuple[int, str, Literal["math", "equation_box", "text"]], ...],
] = {
    ("manim_layout", "make_math"): ((0, "expression", "math"),),
    ("manim_layout", "make_equation_box"): ((0, "equation", "equation_box"),),
    ("manim_layout", "make_title"): ((0, "text", "equation_box"),),
    ("manim_layout", "make_card"): (
        (0, "title", "equation_box"),
        (1, "body", "equation_box"),
    ),
    ("manim", "Text"): ((0, "text", "text"),),
    ("manim_layout", "Text"): ((0, "text", "text"),),
}

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | {
    "__name__",
    "__doc__",
    "__package__",
}


@dataclass(frozen=True)
class _CallableSpec:
    name: str
    sig: inspect.Signature
    accepts_var_kw: bool
    formatted: str


@dataclass(frozen=True)
class _NamespaceCache:
    manim_version: str
    manim_public: frozenset[str]
    manim_classes: dict[str, type[Any]]
    layout_public: frozenset[str]
    layout_callables: dict[str, _CallableSpec]
    caption_methods: dict[str, _CallableSpec]
    layout_return_types: dict[str, type[Any]]
    method_return_types: dict[tuple[type[Any], str], type[Any]]
    polygon_valid_kwargs: frozenset[str]
    axes_get_area_valid_kwargs: frozenset[str]
    axes_get_area_formatted: str
    scene_cls: type[Any]
    axes_cls: type[Any]
    text_like_classes: frozenset[type[Any]]
    caption_manager_cls: type[Any]


def _collect_mro_init_kwargs(cls: type[Any]) -> frozenset[str]:
    params: set[str] = set()
    for base in cls.__mro__:
        if base is object:
            continue
        init = base.__dict__.get("__init__")
        if init is None:
            continue
        try:
            sig = inspect.signature(init)
        except (TypeError, ValueError):
            continue
        for pname, param in sig.parameters.items():
            if pname == "self":
                continue
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            params.add(pname)
    return frozenset(params)


@lru_cache(maxsize=1)
def _get_namespace_cache() -> _NamespaceCache:
    import manim
    import manim_layout

    manim_public = frozenset(name for name in dir(manim) if not name.startswith("_"))
    manim_classes = {
        name: getattr(manim, name)
        for name in manim_public
        if isinstance(getattr(manim, name), type)
    }

    layout_public = frozenset(name for name in dir(manim_layout) if not name.startswith("_"))
    layout_callables: dict[str, _CallableSpec] = {}
    caption_methods: dict[str, _CallableSpec] = {}
    for name, obj in vars(manim_layout).items():
        if name.startswith("_"):
            continue
        if inspect.isfunction(obj) and obj.__module__ == "manim_layout":
            sig = inspect.signature(obj)
            has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            layout_callables[name] = _CallableSpec(
                name=name,
                sig=sig,
                accepts_var_kw=has_kw,
                formatted=format_callable_signature(name, obj),
            )
        elif name == "CaptionManager" and inspect.isclass(obj):
            sig = inspect.signature(obj)
            has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            layout_callables[name] = _CallableSpec(
                name=name,
                sig=sig,
                accepts_var_kw=has_kw,
                formatted=format_callable_signature(name, obj),
            )
            for mname, mobj in vars(obj).items():
                if not mname.startswith("_") and inspect.isfunction(mobj):
                    msig = inspect.signature(mobj)
                    mhas_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in msig.parameters.values()
                    )
                    caption_methods[mname] = _CallableSpec(
                        name=f"CaptionManager.{mname}",
                        sig=msig,
                        accepts_var_kw=mhas_kw,
                        formatted=format_callable_signature(
                            f"CaptionManager.{mname}", mobj, drop_self=True
                        ),
                    )

    layout_return_types: dict[str, type[Any]] = {
        "make_title": manim.Text,
        "CaptionManager": manim_layout.CaptionManager,
        "make_card": manim.VGroup,
        "make_math": manim.VMobject,
        "make_equation_box": manim.VGroup,
        "layout_two_panels": manim.VGroup,
        "layout_flow_row": manim.VGroup,
        "layout_flow_column": manim.VGroup,
        "layout_energy_stack": manim.VGroup,
        "prune_overlapping_ticks": manim.VGroup,
    }
    method_return_types: dict[tuple[type[Any], str], type[Any]] = {
        (manim.Axes, "plot"): manim.ParametricFunction,
        (manim.Axes, "get_axis_labels"): manim.VGroup,
        (manim.Axes, "get_area"): manim.Polygon,
        (manim_layout.CaptionManager, "build"): manim.Text,
        (manim_layout.CaptionManager, "show"): manim.Text,
    }
    text_like = frozenset(
        cls
        for cname in ("Text", "MarkupText", "Paragraph", "MathTex", "SingleStringMathTex", "Tex")
        if (cls := getattr(manim, cname, None)) is not None
    )
    polygon_valid_kwargs = _collect_mro_init_kwargs(manim.Polygon)
    axes_get_area_params = frozenset(
        p.name
        for p in inspect.signature(manim.Axes.get_area).parameters.values()
        if p.name != "self"
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    )
    return _NamespaceCache(
        manim_version=getattr(manim, "__version__", "unknown"),
        manim_public=manim_public,
        manim_classes=manim_classes,
        layout_public=layout_public,
        layout_callables=layout_callables,
        caption_methods=caption_methods,
        layout_return_types=layout_return_types,
        method_return_types=method_return_types,
        polygon_valid_kwargs=polygon_valid_kwargs,
        axes_get_area_valid_kwargs=axes_get_area_params | polygon_valid_kwargs,
        axes_get_area_formatted=format_callable_signature(
            "Axes.get_area", manim.Axes.get_area, drop_self=True
        ),
        scene_cls=manim.Scene,
        axes_cls=manim.Axes,
        text_like_classes=text_like,
        caption_manager_cls=manim_layout.CaptionManager,
    )


class ValidationResult(BaseModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)


def _is_false_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


def _is_str_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _extract_call_str_arg(node: ast.Call, pos: int, kw_name: str) -> str | None:
    if pos < len(node.args):
        arg_node = node.args[pos]
        if isinstance(arg_node, ast.Constant) and isinstance(arg_node.value, str):
            return arg_node.value
        return None
    for kw in node.keywords:
        if (
            kw.arg == kw_name
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
        ):
            return kw.value.value
    return None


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


def _extract_target_names(target: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.update(_extract_target_names(elt))
    elif isinstance(target, ast.Starred):
        names.update(_extract_target_names(target.value))
    return names


def _collect_scope_bindings(stmts: list[ast.stmt]) -> set[str]:
    """Collect names bound directly in a scope without descending into nested functions/classes."""
    names: set[str] = set()
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            continue
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
            continue
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
            continue
        if isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(_extract_target_names(target))
        elif isinstance(node, ast.AnnAssign):
            names.update(_extract_target_names(node.target))
        elif isinstance(node, ast.AugAssign):
            names.update(_extract_target_names(node.target))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            names.update(_extract_target_names(node.target))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    names.update(_extract_target_names(item.optional_vars))
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                names.add(node.name)
        elif isinstance(node, ast.NamedExpr):
            names.update(_extract_target_names(node.target))
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return names


def _collect_arg_names(args: ast.arguments) -> set[str]:
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names


def _format_close_matches(name: str, pool: frozenset[str] | list[str]) -> str:
    matches = difflib.get_close_matches(name, list(pool), n=3, cutoff=0.6)
    if not matches:
        return ""
    return f" Did you mean: {', '.join(f'`{m}`' for m in matches)}?"


def _public_attrs_of(cls: type[Any]) -> list[str]:
    return [name for name in dir(cls) if not name.startswith("_")]


class _LiveApiChecker:
    """Scope- and type-aware AST checker backed by live manim and manim_layout introspection."""

    def __init__(self, tree: ast.Module, cache: _NamespaceCache, errors: list[str]) -> None:
        self.tree = tree
        self.cache = cache
        self.errors = errors
        self.imported_modules: dict[str, str] = {}
        self.imported_names: dict[str, tuple[str, str]] = {}
        self.star_imports: set[str] = set()
        self.module_bindings: set[str] = set()
        self._collect_imports()

    def _collect_imports(self) -> None:
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in ALLOWED_IMPORTS:
                        local = alias.asname or root_mod
                        self.imported_modules[local] = root_mod
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0 or not node.module:
                    continue
                root_mod = node.module.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        self.star_imports.add(root_mod)
                        continue
                    if alias.name in BANNED_CALL_NAMES:
                        continue
                    local = alias.asname or alias.name
                    self.imported_names[local] = (root_mod, alias.name)
                    self._validate_import_symbol(node.lineno, root_mod, alias.name)

        self.module_bindings = _collect_scope_bindings(self.tree.body)

    def _validate_import_symbol(self, lineno: int, root_mod: str, name: str) -> None:
        if root_mod == "manim" and name not in self.cache.manim_public:
            hint = MISSING_SYMBOL_HINTS.get(name) or _format_close_matches(
                name, self.cache.manim_public
            )
            detail = f" {hint.strip()}" if hint else ""
            self.errors.append(
                f"Line {lineno}: Undefined `manim` symbol `{name}` in installed "
                f"manim {self.cache.manim_version}.{detail}"
            )
        elif root_mod == "manim_layout" and name not in self.cache.layout_public:
            hint = _format_close_matches(name, self.cache.layout_public)
            self.errors.append(
                f"Line {lineno}: Undefined `manim_layout` symbol `{name}`.{hint}"
            )

    def run(self) -> None:
        base_scope = frozenset(self.module_bindings)
        empty_types: dict[str, type[Any]] = {}
        for stmt in self.tree.body:
            self._visit_stmt(stmt, base_scope, empty_types, self_type=None, class_methods=frozenset())

    def _resolve_symbol_origin(
        self, name: str, scope: frozenset[str]
    ) -> tuple[str, str] | None:
        """Return (root_module, original_name) if `name` refers to a known module symbol."""
        if name in self.imported_names:
            root_mod, orig = self.imported_names[name]
            # Only treat as shadowed if a local non-import binding overwrote it outside module scope.
            if name in scope and name not in self.module_bindings:
                return None
            return (root_mod, orig)
        if name in scope:
            return None
        if "manim_layout" in self.star_imports and name in self.cache.layout_public:
            return ("manim_layout", name)
        if "manim" in self.star_imports and name in self.cache.manim_public:
            return ("manim", name)
        return None

    def _resolve_module_alias(self, expr: ast.AST, scope: frozenset[str]) -> str | None:
        if isinstance(expr, ast.Name) and expr.id in self.imported_modules:
            if expr.id in scope and expr.id not in self.module_bindings:
                return None
            return self.imported_modules[expr.id]
        return None

    def _infer_type(
        self,
        expr: ast.AST | None,
        scope: frozenset[str],
        var_types: dict[str, type[Any]],
        self_type: type[Any] | None,
    ) -> type[Any] | None:
        if expr is None:
            return None
        if isinstance(expr, ast.Name):
            if expr.id == "self" and self_type is not None:
                return self_type
            return var_types.get(expr.id)
        if isinstance(expr, ast.Call):
            func = expr.func
            if isinstance(func, ast.Name):
                origin = self._resolve_symbol_origin(func.id, scope)
                if origin is not None:
                    root_mod, orig = origin
                    if root_mod == "manim" and orig in self.cache.manim_classes:
                        return self.cache.manim_classes[orig]
                    if root_mod == "manim_layout":
                        if orig in _PRESERVE_ARG0_LAYOUT_HELPERS and expr.args:
                            return self._infer_type(expr.args[0], scope, var_types, self_type)
                        return self.cache.layout_return_types.get(orig)
            elif isinstance(func, ast.Attribute):
                mod_name = self._resolve_module_alias(func.value, scope)
                if mod_name == "manim" and func.attr in self.cache.manim_classes:
                    return self.cache.manim_classes[func.attr]
                if mod_name == "manim_layout":
                    if func.attr in _PRESERVE_ARG0_LAYOUT_HELPERS and expr.args:
                        return self._infer_type(expr.args[0], scope, var_types, self_type)
                    return self.cache.layout_return_types.get(func.attr)
                recv_type = self._infer_type(func.value, scope, var_types, self_type)
                if recv_type is not None:
                    if func.attr in _FLUENT_MOBJECT_METHODS and hasattr(recv_type, func.attr):
                        return recv_type
                    for (base_cls, mname), ret_cls in self.cache.method_return_types.items():
                        if mname == func.attr and issubclass(recv_type, base_cls):
                            return ret_cls
        return None

    def _validate_name_load(self, node: ast.Name, scope: frozenset[str]) -> None:
        name = node.id
        if name in BANNED_CALL_NAMES or name in scope or name in _BUILTIN_NAMES:
            return
        if name in self.imported_names or name in self.imported_modules:
            return
        if "manim" in self.star_imports and name in self.cache.manim_public:
            return
        if "manim_layout" in self.star_imports and name in self.cache.layout_public:
            return

        if name in MISSING_SYMBOL_HINTS:
            self.errors.append(
                f"Line {node.lineno}: `{name}` does not exist in Manim Community "
                f"{self.cache.manim_version}. {MISSING_SYMBOL_HINTS[name]}"
            )
            return
        if name in self.cache.manim_public:
            self.errors.append(
                f"Line {node.lineno}: `{name}` is not imported. "
                f"Add `from manim import {name}` or `from manim import *`."
            )
            return
        if name in self.cache.layout_public:
            self.errors.append(
                f"Line {node.lineno}: `{name}` is not imported from `manim_layout`. "
                f"Add `from manim_layout import {name}`."
            )
            return
        hint = _format_close_matches(name, self.cache.manim_public | self.cache.layout_public)
        self.errors.append(
            f"Line {node.lineno}: Undefined symbol `{name}` "
            f"(not in installed manim {self.cache.manim_version} or manim_layout).{hint}"
        )

    def _validate_layout_kwargs(self, node: ast.Call, spec: _CallableSpec) -> None:
        if spec.accepts_var_kw:
            return
        valid_params = set(spec.sig.parameters.keys())
        for kw in node.keywords:
            if kw.arg is None:
                continue
            if kw.arg not in valid_params:
                close = _format_close_matches(kw.arg, list(valid_params))
                self.errors.append(
                    f"Line {node.lineno}: Invalid keyword argument `{kw.arg}=` for "
                    f"`{spec.name}(...)`.{close} Valid signature: `{spec.formatted}`."
                )

    def _validate_polygon_kwargs(self, node: ast.Call) -> None:
        for kw in node.keywords:
            if kw.arg is None:
                continue
            if kw.arg in POLYGON_INVALID_CURVE_KWARGS:
                self.errors.append(
                    f"Line {node.lineno}: Invalid keyword argument `{kw.arg}=` for `Polygon(...)`. "
                    "`Polygon` only accepts vertex points and style kwargs; pass explicit vertices "
                    "or call `axes.get_area(curve, x_range=[a, b], bounded_graph=other_curve)`."
                )
            elif kw.arg not in self.cache.polygon_valid_kwargs:
                close = _format_close_matches(kw.arg, self.cache.polygon_valid_kwargs)
                self.errors.append(
                    f"Line {node.lineno}: Invalid keyword argument `{kw.arg}=` for `Polygon(...)`.{close} "
                    "Pass vertex points and valid style kwargs or call `axes.get_area(...)`."
                )

    def _validate_latex_string_args(
        self, node: ast.Call, root_mod: str, orig: str
    ) -> None:
        specs = _STRING_CHECK_SPECS.get((root_mod, orig))
        if not specs:
            return
        for pos, kw_name, mode in specs:
            val = _extract_call_str_arg(node, pos, kw_name)
            if val is None:
                continue
            for issue in detect_latex_string_issues(val, mode=mode):
                self.errors.append(f"Line {node.lineno}: `{orig}(...)`: {issue}")

    def _validate_call(
        self,
        node: ast.Call,
        scope: frozenset[str],
        var_types: dict[str, type[Any]],
        self_type: type[Any] | None,
        class_methods: frozenset[str],
    ) -> None:
        func = node.func
        if isinstance(func, ast.Name):
            origin = self._resolve_symbol_origin(func.id, scope)
            if origin is None:
                return
            root_mod, orig = origin
            self._validate_latex_string_args(node, root_mod, orig)
            if root_mod == "manim_layout" and orig in self.cache.layout_callables:
                self._validate_layout_kwargs(node, self.cache.layout_callables[orig])
            elif root_mod == "manim" and orig == "Polygon":
                self._validate_polygon_kwargs(node)
            return

        if not isinstance(func, ast.Attribute):
            return
        attr = func.attr
        if attr in BANNED_ATTR_NAMES or attr in BANNED_CALL_NAMES:
            return

        mod_name = self._resolve_module_alias(func.value, scope)
        if mod_name == "manim":
            if attr not in self.cache.manim_public:
                hint = MISSING_SYMBOL_HINTS.get(attr) or _format_close_matches(
                    attr, self.cache.manim_public
                )
                detail = f" {hint.strip()}" if hint else ""
                self.errors.append(
                    f"Line {node.lineno}: Undefined `manim.{attr}` in installed "
                    f"manim {self.cache.manim_version}.{detail}"
                )
            else:
                self._validate_latex_string_args(node, "manim", attr)
                if attr == "Polygon":
                    self._validate_polygon_kwargs(node)
            return

        if mod_name == "manim_layout":
            if attr not in self.cache.layout_public:
                hint = _format_close_matches(attr, self.cache.layout_public)
                self.errors.append(
                    f"Line {node.lineno}: Undefined `manim_layout.{attr}`.{hint}"
                )
            else:
                self._validate_latex_string_args(node, "manim_layout", attr)
                if attr in self.cache.layout_callables:
                    self._validate_layout_kwargs(node, self.cache.layout_callables[attr])
            return

        # Unwrap `.animate.<method>(...)` so animation builder calls check the target mobject class.
        is_animate = isinstance(func.value, ast.Attribute) and func.value.attr == "animate"
        recv_expr = func.value.value if is_animate else func.value
        recv_type = self._infer_type(recv_expr, scope, var_types, self_type)

        if recv_type is self.cache.caption_manager_cls:
            if attr in self.cache.caption_methods:
                self._validate_layout_kwargs(node, self.cache.caption_methods[attr])
            elif not hasattr(recv_type, attr):
                hint = _format_close_matches(attr, _public_attrs_of(recv_type))
                self.errors.append(
                    f"Line {node.lineno}: `CaptionManager` has no method `.{attr}`.{hint}"
                )
            return

        if recv_type is None:
            return

        if (
            recv_type is self.cache.scene_cls
            and isinstance(recv_expr, ast.Name)
            and recv_expr.id == "self"
            and attr in class_methods
        ):
            return

        if is_animate and attr == "build":
            return

        if not hasattr(recv_type, attr):
            if attr in MISSING_METHOD_HINTS:
                self.errors.append(
                    f"Line {node.lineno}: `{recv_type.__name__}` has no method `.{attr}` "
                    f"in manim {self.cache.manim_version}. {MISSING_METHOD_HINTS[attr]}"
                )
            elif attr == "find" and recv_type in self.cache.text_like_classes:
                self.errors.append(
                    f"Line {node.lineno}: `{recv_type.__name__}` is a Manim mobject and has no "
                    "`.find()` method. Call `.find()` on the Python `str` before wrapping it in "
                    f"`{recv_type.__name__}(...)` (or style substrings via `t2c`/`t2w`)."
                )
            else:
                hint = _format_close_matches(attr, _public_attrs_of(recv_type))
                self.errors.append(
                    f"Line {node.lineno}: `{recv_type.__name__}` has no method `.{attr}` "
                    f"in installed manim {self.cache.manim_version}.{hint}"
                )
        elif attr == "get_area" and issubclass(recv_type, self.cache.axes_cls):
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in self.cache.axes_get_area_valid_kwargs:
                    close = _format_close_matches(kw.arg, self.cache.axes_get_area_valid_kwargs)
                    self.errors.append(
                        f"Line {node.lineno}: Invalid keyword argument `{kw.arg}=` for "
                        f"`Axes.get_area(...)`.{close} Valid signature: "
                        f"`{self.cache.axes_get_area_formatted}`."
                    )

    def _visit_expr(
        self,
        node: ast.AST | None,
        scope: frozenset[str],
        var_types: dict[str, type[Any]],
        self_type: type[Any] | None,
        class_methods: frozenset[str],
    ) -> None:
        if node is None:
            return
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                self._validate_name_load(node, scope)
            return
        if isinstance(node, ast.Lambda):
            for default in (*node.args.defaults, *node.args.kw_defaults):
                self._visit_expr(default, scope, var_types, self_type, class_methods)
            inner_scope = scope | _collect_arg_names(node.args)
            self._visit_expr(node.body, inner_scope, {}, self_type, class_methods)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            comp_scope = scope
            for gen in node.generators:
                self._visit_expr(gen.iter, comp_scope, var_types, self_type, class_methods)
                comp_scope = comp_scope | _extract_target_names(gen.target)
                for cond in gen.ifs:
                    self._visit_expr(cond, comp_scope, var_types, self_type, class_methods)
            self._visit_expr(node.elt, comp_scope, var_types, self_type, class_methods)
            return
        if isinstance(node, ast.DictComp):
            comp_scope = scope
            for gen in node.generators:
                self._visit_expr(gen.iter, comp_scope, var_types, self_type, class_methods)
                comp_scope = comp_scope | _extract_target_names(gen.target)
                for cond in gen.ifs:
                    self._visit_expr(cond, comp_scope, var_types, self_type, class_methods)
            self._visit_expr(node.key, comp_scope, var_types, self_type, class_methods)
            self._visit_expr(node.value, comp_scope, var_types, self_type, class_methods)
            return
        if isinstance(node, ast.Attribute):
            mod_name = self._resolve_module_alias(node.value, scope)
            if mod_name == "manim" and node.attr not in self.cache.manim_public:
                if node.attr not in BANNED_ATTR_NAMES and node.attr not in BANNED_CALL_NAMES:
                    hint = MISSING_SYMBOL_HINTS.get(node.attr) or _format_close_matches(
                        node.attr, self.cache.manim_public
                    )
                    detail = f" {hint.strip()}" if hint else ""
                    self.errors.append(
                        f"Line {node.lineno}: Undefined `manim.{node.attr}` in installed "
                        f"manim {self.cache.manim_version}.{detail}"
                    )
            elif mod_name == "manim_layout" and node.attr not in self.cache.layout_public:
                hint = _format_close_matches(node.attr, self.cache.layout_public)
                self.errors.append(
                    f"Line {node.lineno}: Undefined `manim_layout.{node.attr}`.{hint}"
                )
            elif (
                node.attr in MISSING_METHOD_HINTS
                and node.attr not in BANNED_ATTR_NAMES
                and node.attr not in BANNED_CALL_NAMES
            ):
                self.errors.append(
                    f"Line {node.lineno}: Nonexistent method `.{node.attr}` in installed "
                    f"manim {self.cache.manim_version}. {MISSING_METHOD_HINTS[node.attr]}"
                )
            self._visit_expr(node.value, scope, var_types, self_type, class_methods)
            return
        if isinstance(node, ast.Call):
            self._validate_call(node, scope, var_types, self_type, class_methods)
        for child in ast.iter_child_nodes(node):
            self._visit_expr(child, scope, var_types, self_type, class_methods)

    def _update_var_types_for_assign(
        self,
        target: ast.AST,
        value: ast.AST | None,
        scope: frozenset[str],
        var_types: dict[str, type[Any]],
        self_type: type[Any] | None,
    ) -> None:
        if isinstance(target, ast.Name):
            inferred = self._infer_type(value, scope, var_types, self_type)
            if inferred is not None:
                var_types[target.id] = inferred
            else:
                var_types.pop(target.id, None)
            return
        # Handle `axes, axis_labels, tick_labels = make_labeled_axes(...)` tuple unpacking.
        if (
            isinstance(target, (ast.Tuple, ast.List))
            and len(target.elts) == 3
            and isinstance(value, ast.Call)
        ):
            origin: tuple[str, str] | None = None
            if isinstance(value.func, ast.Name):
                origin = self._resolve_symbol_origin(value.func.id, scope)
            elif isinstance(value.func, ast.Attribute):
                mod_name = self._resolve_module_alias(value.func.value, scope)
                if mod_name is not None:
                    origin = (mod_name, value.func.attr)
            if origin == ("manim_layout", "make_labeled_axes"):
                vgroup_cls = self.cache.manim_classes.get("VGroup")
                expected = (self.cache.axes_cls, vgroup_cls, vgroup_cls)
                for elt, typ in zip(target.elts, expected):
                    if isinstance(elt, ast.Name) and typ is not None:
                        var_types[elt.id] = typ
                return
        for name in _extract_target_names(target):
            var_types.pop(name, None)

    def _visit_stmt(
        self,
        stmt: ast.stmt,
        scope: frozenset[str],
        var_types: dict[str, type[Any]],
        self_type: type[Any] | None,
        class_methods: frozenset[str],
    ) -> None:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            return
        if isinstance(stmt, ast.ClassDef):
            for base in stmt.bases:
                self._visit_expr(base, scope, var_types, self_type, class_methods)
            for dec in stmt.decorator_list:
                self._visit_expr(dec, scope, var_types, self_type, class_methods)
            is_scene = any(
                isinstance(b, ast.Name) and b.id == "Scene" for b in stmt.bases
            )
            methods = frozenset(
                item.name
                for item in stmt.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
            child_self = self.cache.scene_cls if is_scene else None
            for item in stmt.body:
                self._visit_stmt(item, scope, {}, self_type=child_self, class_methods=methods)
            return
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                self._visit_expr(dec, scope, var_types, self_type, class_methods)
            for default in (*stmt.args.defaults, *stmt.args.kw_defaults):
                self._visit_expr(default, scope, var_types, self_type, class_methods)
            fn_scope = scope | _collect_arg_names(stmt.args) | _collect_scope_bindings(stmt.body)
            fn_types: dict[str, type[Any]] = {}
            for item in stmt.body:
                self._visit_stmt(item, fn_scope, fn_types, self_type=self_type, class_methods=class_methods)
            return
        if isinstance(stmt, ast.Assign):
            self._visit_expr(stmt.value, scope, var_types, self_type, class_methods)
            for target in stmt.targets:
                self._update_var_types_for_assign(target, stmt.value, scope, var_types, self_type)
            return
        if isinstance(stmt, ast.AnnAssign):
            self._visit_expr(stmt.value, scope, var_types, self_type, class_methods)
            self._update_var_types_for_assign(stmt.target, stmt.value, scope, var_types, self_type)
            return
        if isinstance(stmt, ast.AugAssign):
            self._visit_expr(stmt.target, scope, var_types, self_type, class_methods)
            self._visit_expr(stmt.value, scope, var_types, self_type, class_methods)
            return
        if isinstance(stmt, ast.Expr):
            self._visit_expr(stmt.value, scope, var_types, self_type, class_methods)
            return
        if isinstance(stmt, ast.Return):
            self._visit_expr(stmt.value, scope, var_types, self_type, class_methods)
            return
        if isinstance(stmt, ast.If):
            self._visit_expr(stmt.test, scope, var_types, self_type, class_methods)
            body_types = dict(var_types)
            for item in stmt.body:
                self._visit_stmt(item, scope, body_types, self_type, class_methods)
            else_types = dict(var_types)
            for item in stmt.orelse:
                self._visit_stmt(item, scope, else_types, self_type, class_methods)
            return
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._visit_expr(stmt.iter, scope, var_types, self_type, class_methods)
            body_types = dict(var_types)
            for name in _extract_target_names(stmt.target):
                body_types.pop(name, None)
            for item in stmt.body:
                self._visit_stmt(item, scope, body_types, self_type, class_methods)
            else_types = dict(var_types)
            for item in stmt.orelse:
                self._visit_stmt(item, scope, else_types, self_type, class_methods)
            return
        if isinstance(stmt, ast.While):
            self._visit_expr(stmt.test, scope, var_types, self_type, class_methods)
            body_types = dict(var_types)
            for item in stmt.body:
                self._visit_stmt(item, scope, body_types, self_type, class_methods)
            else_types = dict(var_types)
            for item in stmt.orelse:
                self._visit_stmt(item, scope, else_types, self_type, class_methods)
            return
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            body_types = dict(var_types)
            for withitem in stmt.items:
                self._visit_expr(withitem.context_expr, scope, body_types, self_type, class_methods)
                if withitem.optional_vars is not None:
                    for name in _extract_target_names(withitem.optional_vars):
                        body_types.pop(name, None)
            for item in stmt.body:
                self._visit_stmt(item, scope, body_types, self_type, class_methods)
            return
        if isinstance(stmt, ast.Try):
            body_types = dict(var_types)
            for item in stmt.body:
                self._visit_stmt(item, scope, body_types, self_type, class_methods)
            for handler in stmt.handlers:
                self._visit_expr(handler.type, scope, var_types, self_type, class_methods)
                h_types = dict(var_types)
                for item in handler.body:
                    self._visit_stmt(item, scope, h_types, self_type, class_methods)
            for item in stmt.orelse:
                self._visit_stmt(item, scope, dict(var_types), self_type, class_methods)
            for item in stmt.finalbody:
                self._visit_stmt(item, scope, dict(var_types), self_type, class_methods)
            return
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.expr):
                self._visit_expr(child, scope, var_types, self_type, class_methods)


def validate_manim_code(code: str, scene_name: str = "GeneratedScene") -> ValidationResult:
    """Validate generated Manim Python code via AST and live namespace introspection."""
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

    _LiveApiChecker(tree, _get_namespace_cache(), errors).run()

    deduped_errors = list(dict.fromkeys(errors))
    return ValidationResult(valid=len(deduped_errors) == 0, errors=deduped_errors)
