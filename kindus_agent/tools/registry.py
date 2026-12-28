"""Typed tool registry, sandbox path confinement, and observation projection."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import openai
from pydantic import BaseModel, ValidationError

from kindus_agent.context_engine import canonicalize_tools
from kindus_agent.types import ArtifactKind, ArtifactRef, ToolCallRequest, ToolObservation

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_HARD_MAX_OBSERVATION_BYTES = 4_000


class SandboxPathError(ValueError):
    """Raised when a path escapes the run sandbox root or artifacts directory."""


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65_536)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _format_validation_error(tool_name: str, exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(segment) for segment in err.get("loc", ())) or "<root>"
        parts.append(f"{loc}: {err.get('msg', 'invalid value')}")
    detail = "; ".join(parts)
    if len(exc.errors()) > 5:
        detail += f" (+{len(exc.errors()) - 5} more)"
    return f"Invalid arguments for '{tool_name}': {detail}"


def _sanitize_token(value: str, fallback: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", value.strip()).strip("._")
    return cleaned[:48] or fallback


class RunSandbox:
    """Path-confined filesystem workspace for a single autonomous agent run."""

    def __init__(
        self,
        run_id: str,
        base_dir: Path | str = Path("output/agent_runs"),
        scene_badge: str | None = None,
    ) -> None:
        if (
            not isinstance(run_id, str)
            or not run_id.strip()
            or run_id != run_id.strip()
            or run_id in (".", "..")
            or "/" in run_id
            or "\\" in run_id
            or ".." in run_id
            or "\x00" in run_id
        ):
            raise SandboxPathError(f"Unsafe run_id: {run_id!r}")

        self.run_id = run_id
        self.scene_badge: str | None = scene_badge
        self.base_dir = Path(base_dir).resolve()
        self.root = (self.base_dir / run_id).resolve()
        if not self.root.is_relative_to(self.base_dir) or self.root == self.base_dir:
            raise SandboxPathError(f"Run root escapes base directory: {run_id!r}")

        self.artifacts_dir = self.root / "artifacts"
        self.media_dir = self.root / "media"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self._artifact_seq = 0

    def _next_artifact_id(self, sha256: str) -> str:
        self._artifact_seq += 1
        return f"art_{self._artifact_seq:04d}_{sha256[:8]}"

    def relative_path(self, path: Path) -> str:
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root):
            raise SandboxPathError(f"Path outside sandbox root: {path}")
        return resolved.relative_to(self.root).as_posix()

    def resolve_path(self, path_str: str, *, default_subdir: str = "artifacts") -> Path:
        if not isinstance(path_str, str) or not path_str.strip() or "\x00" in path_str:
            raise SandboxPathError(f"Invalid sandbox path: {path_str!r}")

        raw = Path(path_str)
        if raw.is_absolute():
            resolved = raw.resolve()
            if not resolved.is_relative_to(self.root):
                raise SandboxPathError(f"Absolute path outside sandbox root: {path_str!r}")
            return resolved

        if default_subdir:
            subdir_raw = Path(default_subdir)
            if subdir_raw.is_absolute() or ".." in subdir_raw.parts:
                raise SandboxPathError(f"Unsafe default_subdir: {default_subdir!r}")
            subdir_root = (self.root / subdir_raw).resolve()
            if not subdir_root.is_relative_to(self.root):
                raise SandboxPathError(f"Subdir escapes sandbox root: {default_subdir!r}")
        else:
            subdir_root = self.root

        if ".." in raw.parts:
            candidate = (self.root / raw).resolve()
            if not candidate.is_relative_to(self.root):
                raise SandboxPathError(f"Path traversal outside sandbox root: {path_str!r}")
            return candidate

        if len(raw.parts) == 1 and raw.parts[0] not in (".", "") and default_subdir:
            direct = self.root / raw
            if direct.is_symlink() or direct.exists():
                resolved = direct.resolve()
                if not resolved.is_relative_to(self.root):
                    raise SandboxPathError(f"Symlink escapes sandbox root: {path_str!r}")
                return resolved
            candidate = (subdir_root / raw).resolve()
            if not candidate.is_relative_to(self.root):
                raise SandboxPathError(f"Path escapes sandbox root: {path_str!r}")
            return candidate

        candidate = (self.root / raw).resolve()
        if not candidate.is_relative_to(self.root):
            raise SandboxPathError(f"Path escapes sandbox root: {path_str!r}")
        return candidate

    def resolve_artifact_path(self, filename: str) -> Path:
        if not isinstance(filename, str) or not filename.strip() or "\x00" in filename:
            raise SandboxPathError(f"Invalid artifact filename: {filename!r}")

        raw = Path(filename)
        if raw.is_absolute():
            resolved = raw.resolve()
        else:
            resolved = (self.artifacts_dir / raw).resolve()

        if not resolved.is_relative_to(self.artifacts_dir) or resolved == self.artifacts_dir:
            raise SandboxPathError(f"Artifact path escapes artifacts directory: {filename!r}")
        return resolved

    def write_artifact(
        self,
        kind: ArtifactKind,
        filename: str,
        content: str | bytes,
        summary: str,
    ) -> ArtifactRef:
        target = self.resolve_artifact_path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            data = content.encode("utf-8")
        else:
            data = bytes(content)
        target.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        return ArtifactRef(
            artifact_id=self._next_artifact_id(digest),
            kind=kind,
            path=self.relative_path(target),
            sha256=digest,
            summary=summary,
            byte_size=len(data),
        )

    def register_existing_artifact(
        self,
        kind: ArtifactKind,
        path: Path,
        summary: str,
    ) -> ArtifactRef:
        resolved = path.resolve() if path.is_absolute() else self.resolve_path(str(path))
        if not resolved.is_relative_to(self.root):
            raise SandboxPathError(f"Artifact path escapes sandbox root: {path}")
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"Artifact file does not exist: {resolved}")
        digest, byte_size = _sha256_file(resolved)
        return ArtifactRef(
            artifact_id=self._next_artifact_id(digest),
            kind=kind,
            path=self.relative_path(resolved),
            sha256=digest,
            summary=summary,
            byte_size=byte_size,
        )


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any, RunSandbox], ToolObservation]


class ToolRegistry:
    """Registers Pydantic-typed tools, exports OpenAI schemas, and dispatches safely."""

    def __init__(
        self,
        sandbox: RunSandbox,
        *,
        max_observation_chars: int = 2_400,
    ) -> None:
        if max_observation_chars <= 256 or max_observation_chars >= 2_500:
            raise ValueError("max_observation_chars must be in (256, 2500).")
        self.sandbox = sandbox
        self.max_observation_chars = max_observation_chars
        self.max_observation_bytes = min(_HARD_MAX_OBSERVATION_BYTES, max_observation_chars * 2)
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: Callable[[Any, RunSandbox], ToolObservation],
    ) -> None:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Tool name must not be empty.")
        if clean_name in self._tools:
            raise ValueError(f"Tool '{clean_name}' is already registered.")
        self._tools[clean_name] = RegisteredTool(
            name=clean_name,
            description=description.strip(),
            args_model=args_model,
            handler=handler,
        )

    def unregister(self, name: str) -> bool:
        return self._tools.pop(name.strip(), None) is not None

    def tool_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def openai_tools(self) -> list[dict[str, Any]]:
        exported: list[dict[str, Any]] = []
        for tool_name in self.tool_names():
            tool = self._tools[tool_name]
            schema_dict = dict(
                openai.pydantic_function_tool(
                    tool.args_model,
                    name=tool.name,
                    description=tool.description,
                )
            )
            exported.append(schema_dict)
        return canonicalize_tools(exported)

    def _within_budget(self, obs: ToolObservation) -> bool:
        serialized = obs.to_tool_message_content()
        return (
            len(serialized) <= self.max_observation_chars
            and len(serialized.encode("utf-8")) <= self.max_observation_bytes
        )

    def _project_observation(
        self,
        call: ToolCallRequest,
        obs: ToolObservation,
    ) -> ToolObservation:
        stamped = obs.model_copy(
            update={"call_id": call.call_id, "tool_name": call.name}
        )
        if self._within_budget(stamped):
            return stamped

        safe_name = _sanitize_token(call.name, "tool")
        safe_call = _sanitize_token(call.call_id, "call")
        overflow_filename = f"{safe_name}_{safe_call}_overflow.json"
        raw_dump = json.dumps(
            stamped.model_dump(mode="json", exclude_none=True),
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        overflow_ref = self.sandbox.write_artifact(
            "other",
            overflow_filename,
            raw_dump,
            summary=f"Full overflow output for {call.name}",
        )

        compact_payload: dict[str, Any] = {
            "truncated_keys": sorted(stamped.payload.keys()),
            "overflow_artifact_id": overflow_ref.artifact_id,
            "overflow_path": overflow_ref.path,
        }
        artifacts = [*stamped.artifacts, overflow_ref]
        summary = stamped.summary

        projected = stamped.model_copy(
            update={
                "summary": summary,
                "payload": compact_payload,
                "artifacts": artifacts,
                "truncated": True,
            }
        )
        if self._within_budget(projected):
            return projected

        if len(summary) > 240:
            summary = summary[:237].rstrip() + "..."
            projected = projected.model_copy(update={"summary": summary})
            if self._within_budget(projected):
                return projected

        trimmed_artifacts = [
            art.model_copy(
                update={
                    "summary": (
                        art.summary[:77].rstrip() + "..."
                        if len(art.summary) > 80
                        else art.summary
                    )
                }
            )
            for art in artifacts
        ]
        projected = projected.model_copy(update={"artifacts": trimmed_artifacts})
        if self._within_budget(projected):
            return projected

        projected = projected.model_copy(
            update={
                "artifacts": [trimmed_artifacts[-1]],
                "payload": {
                    "truncated_keys": sorted(stamped.payload.keys())[:10],
                    "overflow_artifact_id": overflow_ref.artifact_id,
                    "overflow_path": overflow_ref.path,
                },
            }
        )
        while not self._within_budget(projected) and len(projected.summary) > 32:
            next_len = max(32, len(projected.summary) // 2)
            projected = projected.model_copy(
                update={"summary": projected.summary[: next_len - 3].rstrip() + "..."}
            )
        return projected

    def dispatch(self, call: ToolCallRequest) -> ToolObservation:
        tool = self._tools.get(call.name)
        if tool is None:
            available = ", ".join(self.tool_names())
            obs = ToolObservation(
                call_id=call.call_id,
                tool_name=call.name,
                ok=False,
                error_code="unknown_tool",
                summary=f"Unknown tool '{call.name}'. Available tools: {available}.",
            )
            return self._project_observation(call, obs)

        raw_json = call.arguments_json.strip() or "{}"
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            obs = ToolObservation(
                call_id=call.call_id,
                tool_name=call.name,
                ok=False,
                error_code="validation_error",
                summary=f"Malformed JSON arguments for '{call.name}': {exc.msg}.",
            )
            return self._project_observation(call, obs)

        if not isinstance(parsed, dict):
            obs = ToolObservation(
                call_id=call.call_id,
                tool_name=call.name,
                ok=False,
                error_code="validation_error",
                summary=f"Arguments for '{call.name}' must be a JSON object.",
            )
            return self._project_observation(call, obs)

        def _validation_summary(exc: ValidationError) -> str:
            base = _format_validation_error(call.name, exc)
            hint_fn = getattr(tool.args_model, "validation_error_hint", None)
            hint = hint_fn(exc, parsed) if callable(hint_fn) else ""
            return f"{base} {hint}".strip() if hint else base

        try:
            validated_args = tool.args_model.model_validate(parsed)
        except ValidationError as exc:
            obs = ToolObservation(
                call_id=call.call_id,
                tool_name=call.name,
                ok=False,
                error_code="validation_error",
                summary=_validation_summary(exc),
            )
            return self._project_observation(call, obs)

        try:
            obs = tool.handler(validated_args, self.sandbox)
        except SandboxPathError as exc:
            obs = ToolObservation(
                call_id=call.call_id,
                tool_name=call.name,
                ok=False,
                error_code="path_violation",
                summary=str(exc),
            )
        except ValidationError as exc:
            obs = ToolObservation(
                call_id=call.call_id,
                tool_name=call.name,
                ok=False,
                error_code="validation_error",
                summary=_validation_summary(exc),
            )
        except Exception as exc:  # noqa: BLE001
            obs = ToolObservation(
                call_id=call.call_id,
                tool_name=call.name,
                ok=False,
                error_code="tool_error",
                summary=f"{type(exc).__name__}: {exc}",
            )

        return self._project_observation(call, obs)


__all__ = [
    "RegisteredTool",
    "RunSandbox",
    "SandboxPathError",
    "ToolRegistry",
]
