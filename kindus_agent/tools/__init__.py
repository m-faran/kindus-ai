"""Sandboxed typed tool registry and Kindus Manim/Media tool adapters."""

from __future__ import annotations

from typing import Any

from kindus_agent.tools.manim_tools import register_manim_tools
from kindus_agent.tools.media_tools import register_media_tools
from kindus_agent.tools.registry import (
    RegisteredTool,
    RunSandbox,
    SandboxPathError,
    ToolRegistry,
)


def build_default_tool_registry(
    sandbox: RunSandbox,
    *,
    vqa_client: Any | None = None,
) -> ToolRegistry:
    registry = ToolRegistry(sandbox)
    register_manim_tools(registry)
    register_media_tools(registry, vqa_client=vqa_client)
    return registry


__all__ = [
    "RegisteredTool",
    "RunSandbox",
    "SandboxPathError",
    "ToolRegistry",
    "build_default_tool_registry",
    "register_manim_tools",
    "register_media_tools",
]
