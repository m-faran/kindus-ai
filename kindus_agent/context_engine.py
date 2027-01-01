"""Append-only KV-cache-safe ContextLedger with two-tier hysteresis compaction."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from kindus_agent.types import (
    COMPACTION_PINNED_FIELDS,
    ArtifactRef,
    CompactionCheckpoint,
    ToolCallRequest,
    ToolObservation,
)

_CHARS_PER_TOKEN = 3.5
_TRUNCATION_SUFFIX = "\n...[truncated to bootstrap budget]"
_BUDGET_WARNING_THRESHOLD = 0.75
_MAX_EXTERNALIZED_SUMMARY_CHARS = 240
_BULKY_TOOL_CONTENT_CHARS = 320
_PROTECTED_GOAL_KEYS = frozenset(
    {
        "run_id",
        "topic",
        "subject",
        "scene_label",
        "lesson_topic",
        "target_duration_seconds",
        "beats",
        "completed_scenes",
        "planned_scene_numbers",
        "latest_stitched_path",
    }
)
_PRESERVED_PATH_KEYS = frozenset(
    {
        "video_path",
        "latest_stitched_path",
        "run_id",
        "scene_label",
    }
)


def _canonical_json(obj: Any) -> str:
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="json")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def estimate_tokens(obj: Any) -> int:
    if obj is None:
        return 0
    if isinstance(obj, str):
        length = len(obj)
    else:
        length = len(_canonical_json(obj))
    if length == 0:
        return 0
    return math.ceil(length / _CHARS_PER_TOKEN)


def canonicalize_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = [
        json.loads(json.dumps(tool, sort_keys=True, ensure_ascii=False))
        for tool in tools
    ]
    normalized.sort(
        key=lambda tool: (
            str(tool.get("function", {}).get("name", ""))
            if isinstance(tool.get("function"), dict)
            else "",
            str(tool.get("name", "")),
            _canonical_json(tool),
        )
    )
    return normalized


@dataclass(frozen=True)
class Slot0Prefix:
    system_prompt: str
    tools: tuple[dict[str, Any], ...]
    sha256: str

    @classmethod
    def create(cls, system_prompt: str, tools: list[dict[str, Any]]) -> Slot0Prefix:
        canonical = canonicalize_tools(tools)
        digest = hashlib.sha256(
            _canonical_json({"system": system_prompt, "tools": canonical}).encode("utf-8")
        ).hexdigest()
        return cls(
            system_prompt=system_prompt,
            tools=tuple(copy.deepcopy(canonical)),
            sha256=digest,
        )


class CompactionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tier_used: Literal["none", "tier1", "tier2"]
    tokens_before: int = Field(ge=0)
    tokens_after: int = Field(ge=0)
    epoch: int = Field(ge=0)
    elapsed_ms: float = Field(ge=0.0)
    dropped_pinned_fields: list[str] = Field(default_factory=list)
    externalized_count: int = Field(default=0, ge=0)


@dataclass
class _HistoryEntry:
    message: dict[str, Any]
    is_budget_warning: bool = False


@dataclass
class _EphemeralImage:
    artifact: ArtifactRef | None
    message: dict[str, Any]


def _truncate_to_token_budget(text: str, max_tokens: int) -> str:
    if estimate_tokens(text) <= max_tokens:
        return text
    max_chars = max(0, int(math.floor(max_tokens * _CHARS_PER_TOKEN)))
    if max_chars <= len(_TRUNCATION_SUFFIX):
        return text[:max_chars]
    keep_chars = max_chars - len(_TRUNCATION_SUFFIX)
    candidate = text[:keep_chars].rstrip() + _TRUNCATION_SUFFIX
    while candidate and estimate_tokens(candidate) > max_tokens:
        keep_chars = max(0, keep_chars - 8)
        candidate = text[:keep_chars].rstrip() + _TRUNCATION_SUFFIX
    return candidate


def _trim_str(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    if max_chars <= 3:
        return value[: max(0, max_chars)]
    return value[: max_chars - 3].rstrip() + "..."


def _payload_fits(payload: dict[str, Any], max_tokens: int) -> bool:
    return estimate_tokens(_canonical_json(payload)) <= max_tokens


def _shrink_list_from_front(
    items: list[Any],
    payload: dict[str, Any],
    max_tokens: int,
) -> bool:
    if _payload_fits(payload, max_tokens):
        return True
    if not items:
        return False
    saved = items.copy()
    items.clear()
    if not _payload_fits(payload, max_tokens):
        return False
    lo, hi = 0, len(saved)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        items[:] = saved[-mid:] if mid > 0 else []
        if _payload_fits(payload, max_tokens):
            lo = mid
        else:
            hi = mid - 1
    items[:] = saved[-lo:] if lo > 0 else []
    return True


def _trim_top_level_strings(
    mapping: dict[str, Any],
    max_chars: int,
    *,
    skip_keys: frozenset[str] = _PRESERVED_PATH_KEYS,
) -> None:
    for key, value in list(mapping.items()):
        if key in skip_keys:
            continue
        if isinstance(value, str) and len(value) > max_chars:
            mapping[key] = _trim_str(value, max_chars)


def _trim_nested_strings(
    obj: Any,
    max_chars: int,
    *,
    skip_keys: frozenset[str] = _PRESERVED_PATH_KEYS,
) -> None:
    if isinstance(obj, dict):
        for key, value in list(obj.items()):
            if key in skip_keys:
                continue
            if isinstance(value, str):
                if len(value) > max_chars:
                    obj[key] = _trim_str(value, max_chars)
            elif isinstance(value, (dict, list)):
                _trim_nested_strings(value, max_chars, skip_keys=skip_keys)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, str):
                if len(item) > max_chars:
                    obj[idx] = _trim_str(item, max_chars)
            elif isinstance(item, (dict, list)):
                _trim_nested_strings(item, max_chars, skip_keys=skip_keys)


def _fit_checkpoint_payload(payload: dict[str, Any], max_tokens: int) -> dict[str, Any]:
    fitted = copy.deepcopy(payload)
    if _payload_fits(fitted, max_tokens):
        return fitted

    facts = fitted.get("curriculum_facts")
    if isinstance(facts, list) and facts:
        for cap in (240, 120):
            for idx, item in enumerate(facts):
                if isinstance(item, str):
                    facts[idx] = _trim_str(item, cap)
            if _payload_fits(fitted, max_tokens):
                return fitted
        if _shrink_list_from_front(facts, fitted, max_tokens):
            return fitted

    artifacts = fitted.get("verified_artifacts")
    if isinstance(artifacts, list) and artifacts:
        for cap in (120, 60):
            for item in artifacts:
                if isinstance(item, dict) and isinstance(item.get("summary"), str):
                    item["summary"] = _trim_str(item["summary"], cap)
            if _payload_fits(fitted, max_tokens):
                return fitted
        if _shrink_list_from_front(artifacts, fitted, max_tokens):
            return fitted

    reflexions = fitted.get("active_reflexions")
    if isinstance(reflexions, list) and reflexions:
        for cap in (160, 80):
            for item in reflexions:
                if isinstance(item, dict):
                    for field in ("root_cause", "do_not_repeat", "next_action"):
                        if isinstance(item.get(field), str):
                            item[field] = _trim_str(item[field], cap)
            if _payload_fits(fitted, max_tokens):
                return fitted
        if _shrink_list_from_front(reflexions, fitted, max_tokens):
            return fitted

    goal = fitted.get("goal_and_constraints")
    continuity = fitted.get("shared_continuity")
    for cap in (400, 200, 120):
        if isinstance(goal, dict):
            _trim_top_level_strings(goal, cap)
            if _payload_fits(fitted, max_tokens):
                return fitted
        if isinstance(continuity, dict):
            _trim_top_level_strings(continuity, cap)
            if _payload_fits(fitted, max_tokens):
                return fitted

    for cap in (240, 120):
        if isinstance(goal, dict):
            _trim_nested_strings(goal, cap)
            if _payload_fits(fitted, max_tokens):
                return fitted
        if isinstance(continuity, dict):
            _trim_nested_strings(continuity, cap)
            if _payload_fits(fitted, max_tokens):
                return fitted

    open_work = fitted.get("open_work")
    if isinstance(open_work, list) and open_work:
        for idx, item in enumerate(open_work):
            if isinstance(item, str):
                open_work[idx] = _trim_str(item, 100)
        if _payload_fits(fitted, max_tokens):
            return fitted
        if _shrink_list_from_front(open_work, fitted, max_tokens):
            return fitted

    if isinstance(continuity, dict):
        for cap in (60, 32):
            _trim_nested_strings(continuity, cap)
            if _payload_fits(fitted, max_tokens):
                return fitted
        by_size = sorted(
            continuity.keys(),
            key=lambda k: len(_canonical_json(continuity[k])),
            reverse=True,
        )
        for key in by_size:
            value = continuity[key]
            if isinstance(value, list) and _shrink_list_from_front(value, fitted, max_tokens):
                return fitted
        for key in by_size:
            del continuity[key]
            if _payload_fits(fitted, max_tokens):
                return fitted

    if isinstance(goal, dict):
        non_protected = sorted(
            (k for k in goal.keys() if k not in _PROTECTED_GOAL_KEYS),
            key=lambda k: len(_canonical_json(goal[k])),
            reverse=True,
        )
        for key in non_protected:
            value = goal[key]
            if isinstance(value, list) and _shrink_list_from_front(value, fitted, max_tokens):
                return fitted
            del goal[key]
            if _payload_fits(fitted, max_tokens):
                return fitted

        for cap in (60, 32):
            _trim_nested_strings(goal, cap)
            if _payload_fits(fitted, max_tokens):
                return fitted

        protected_present = sorted(
            (k for k in goal.keys() if k in _PROTECTED_GOAL_KEYS),
            key=lambda k: (k in _PRESERVED_PATH_KEYS, -len(_canonical_json(goal[k]))),
        )
        for key in protected_present:
            value = goal[key]
            if isinstance(value, list) and _shrink_list_from_front(value, fitted, max_tokens):
                return fitted
            del goal[key]
            if _payload_fits(fitted, max_tokens):
                return fitted

    return fitted


def _group_turns(entries: list[_HistoryEntry]) -> list[list[_HistoryEntry]]:
    turns: list[list[_HistoryEntry]] = []
    idx = 0
    total = len(entries)
    while idx < total:
        entry = entries[idx]
        if entry.message.get("role") == "assistant":
            turn = [entry]
            idx += 1
            while idx < total and entries[idx].message.get("role") == "tool":
                turn.append(entries[idx])
                idx += 1
            turns.append(turn)
        else:
            turns.append([entry])
            idx += 1
    return turns


def _split_recent_turns(
    entries: list[_HistoryEntry],
    keep_recent_turns: int,
) -> tuple[list[_HistoryEntry], list[_HistoryEntry]]:
    turns = _group_turns(entries)
    non_warning_indices = [
        i for i, turn in enumerate(turns) if not (len(turn) == 1 and turn[0].is_budget_warning)
    ]
    if keep_recent_turns <= 0 or not non_warning_indices:
        return entries, []

    keep_start_turn = non_warning_indices[-min(keep_recent_turns, len(non_warning_indices))]
    older: list[_HistoryEntry] = []
    recent: list[_HistoryEntry] = []
    for i, turn in enumerate(turns):
        if i < keep_start_turn:
            older.extend(turn)
        else:
            recent.extend(turn)
    return older, recent


def _externalize_message(message: dict[str, Any]) -> bool:
    role = message.get("role")
    if role == "tool":
        raw_content = message.get("content")
        if not isinstance(raw_content, str):
            return False
        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError:
            if len(raw_content) <= _BULKY_TOOL_CONTENT_CHARS:
                return False
            compact = {
                "tool_name": message.get("name", "unknown"),
                "summary": raw_content[:_MAX_EXTERNALIZED_SUMMARY_CHARS].rstrip() + "...",
                "externalized": True,
            }
            compacted_str = _canonical_json(compact)
            if len(compacted_str) < len(raw_content):
                message["content"] = compacted_str
                return True
            return False

        if not isinstance(parsed, dict):
            return False

        has_payload = bool(parsed.get("payload"))
        if not has_payload and len(raw_content) <= _BULKY_TOOL_CONTENT_CHARS:
            return False

        summary = str(parsed.get("summary", ""))
        if len(summary) > _MAX_EXTERNALIZED_SUMMARY_CHARS:
            summary = summary[: _MAX_EXTERNALIZED_SUMMARY_CHARS - 3].rstrip() + "..."

        compact_obs: dict[str, Any] = {
            "call_id": parsed.get("call_id", message.get("tool_call_id", "")),
            "tool_name": parsed.get("tool_name", message.get("name", "")),
            "ok": parsed.get("ok", True),
            "summary": summary,
            "externalized": True,
        }
        if parsed.get("error_code") is not None:
            compact_obs["error_code"] = parsed["error_code"]
        if parsed.get("artifacts"):
            compact_obs["artifacts"] = parsed["artifacts"]

        compacted_str = _canonical_json(compact_obs)
        if len(compacted_str) < len(raw_content):
            message["content"] = compacted_str
            return True
        return False

    if role == "user" and isinstance(message.get("content"), list):
        replaced = False
        new_parts: list[dict[str, Any]] = []
        for part in message["content"]:
            if isinstance(part, dict) and part.get("type") == "image_url":
                new_parts.append({"type": "text", "text": "[externalized image]"})
                replaced = True
            else:
                new_parts.append(part)
        if replaced:
            message["content"] = new_parts
            return True
    return False


class ContextLedger:
    """Single owner of the OpenAI chat message list with KV-cache prefix stability."""

    def __init__(
        self,
        system_prompt: str,
        tools: list[dict[str, Any]] | None = None,
        working_context_tokens: int = 16_000,
        high_water_ratio: float = 0.70,
        low_water_ratio: float = 0.35,
        keep_recent_turns: int = 2,
        bootstrap_max_tokens: int = 2_000,
    ) -> None:
        if working_context_tokens <= 0:
            raise ValueError("working_context_tokens must be positive.")
        if not (0.0 < low_water_ratio < high_water_ratio <= 1.0):
            raise ValueError("Require 0.0 < low_water_ratio < high_water_ratio <= 1.0.")
        if keep_recent_turns < 0:
            raise ValueError("keep_recent_turns must be >= 0.")
        if bootstrap_max_tokens <= 0:
            raise ValueError("bootstrap_max_tokens must be positive.")

        self._slot0 = Slot0Prefix.create(system_prompt, list(tools or []))
        self.working_context_tokens = working_context_tokens
        self.high_water_ratio = high_water_ratio
        self.low_water_ratio = low_water_ratio
        self.keep_recent_turns = keep_recent_turns
        self.bootstrap_max_tokens = bootstrap_max_tokens

        self._epoch: int = 0
        self._slot1_message: dict[str, Any] | None = None
        self._history: list[_HistoryEntry] = []
        self._ephemeral_images: list[_EphemeralImage] = []
        self._budget_warning_emitted: bool = False

    @property
    def slot0(self) -> Slot0Prefix:
        return self._slot0

    @property
    def slot0_sha256(self) -> str:
        return self._slot0.sha256

    @property
    def tools(self) -> list[dict[str, Any]]:
        return copy.deepcopy(list(self._slot0.tools))

    @property
    def epoch(self) -> int:
        return self._epoch

    def set_bootstrap(self, content: str) -> None:
        if self._slot1_message is not None:
            raise RuntimeError("Slot 1 bootstrap message is already set for this epoch.")
        bounded = _truncate_to_token_budget(content, self.bootstrap_max_tokens)
        self._slot1_message = {"role": "user", "content": bounded}

    def append_user_message(self, content: str) -> None:
        self._history.append(_HistoryEntry(message={"role": "user", "content": content}))

    def append_assistant_message(
        self,
        content: str | None,
        tool_calls: list[ToolCallRequest] | None = None,
    ) -> None:
        msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if tool_calls:
            serialized_calls: list[dict[str, Any]] = []
            for tc in tool_calls:
                entry: dict[str, Any] = {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_json},
                }
                if tc.extra_content is not None:
                    entry["extra_content"] = copy.deepcopy(tc.extra_content)
                serialized_calls.append(entry)
            msg["tool_calls"] = serialized_calls
        self._history.append(_HistoryEntry(message=msg))

    def append_tool_observation(
        self,
        observation: ToolObservation,
        *,
        image_data_url: str | None = None,
    ) -> None:
        self._history.append(
            _HistoryEntry(
                message={
                    "role": "tool",
                    "tool_call_id": observation.call_id,
                    "name": observation.tool_name,
                    "content": observation.to_tool_message_content(),
                }
            )
        )
        if image_data_url:
            artifact = next(
                (a for a in observation.artifacts if a.kind == "contact_sheet_png"),
                observation.artifacts[0] if observation.artifacts else None,
            )
            if artifact is not None:
                self.attach_ephemeral_image(artifact, image_data_url)
            else:
                self._ephemeral_images.append(
                    _EphemeralImage(
                        artifact=None,
                        message={
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"Visual inspection image for {observation.tool_name}: {observation.summary}",
                                },
                                {"type": "image_url", "image_url": {"url": image_data_url}},
                            ],
                        },
                    )
                )

    def attach_ephemeral_image(self, artifact: ArtifactRef, data_url: str) -> None:
        self._ephemeral_images.append(
            _EphemeralImage(
                artifact=artifact,
                message={
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Visual inspection image for artifact {artifact.artifact_id} "
                                f"({artifact.path}): {artifact.summary}"
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            )
        )

    def retire_ephemeral_images(self) -> list[ArtifactRef]:
        retired = [item.artifact for item in self._ephemeral_images if item.artifact is not None]
        self._ephemeral_images.clear()
        return retired

    def maybe_append_budget_warning(self, utilization_ratio: float, label: str) -> bool:
        if self._budget_warning_emitted or utilization_ratio < _BUDGET_WARNING_THRESHOLD:
            return False
        pct = int(round(utilization_ratio * 100))
        self._history.append(
            _HistoryEntry(
                message={
                    "role": "user",
                    "content": (
                        f"[BUDGET_WARNING] {label} utilization reached {pct}%. "
                        "Prioritize finishing open verification steps concisely."
                    ),
                },
                is_budget_warning=True,
            )
        )
        self._budget_warning_emitted = True
        return True

    def build_messages(self) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._slot0.system_prompt}
        ]
        if self._slot1_message is not None:
            messages.append(copy.deepcopy(self._slot1_message))
        for entry in self._history:
            messages.append(copy.deepcopy(entry.message))
        for item in self._ephemeral_images:
            messages.append(copy.deepcopy(item.message))
        return messages

    def prefix_sha256(self, message_count: int | None = None) -> str:
        messages = self.build_messages()
        if message_count is not None:
            if message_count < 0 or message_count > len(messages):
                raise ValueError(
                    f"message_count={message_count} out of bounds for {len(messages)} messages."
                )
            messages = messages[:message_count]
        payload = _canonical_json({"tools": list(self._slot0.tools), "messages": messages})
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def estimated_tokens(self) -> int:
        return estimate_tokens(
            {"tools": list(self._slot0.tools), "messages": self.build_messages()}
        )

    def utilization_ratio(self) -> float:
        return self.estimated_tokens() / self.working_context_tokens

    def needs_compaction(self) -> bool:
        high_water = int(self.working_context_tokens * self.high_water_ratio)
        return self.estimated_tokens() >= high_water

    def compact(
        self,
        checkpoint: CompactionCheckpoint,
        *,
        force_epoch: bool = False,
    ) -> CompactionResult:
        t0 = time.perf_counter()
        tokens_before = self.estimated_tokens()
        low_water = int(self.working_context_tokens * self.low_water_ratio)

        if not force_epoch and not self.needs_compaction():
            return CompactionResult(
                tier_used="none",
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                epoch=self._epoch,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                dropped_pinned_fields=[],
                externalized_count=0,
            )

        externalized_count = 0
        if self._ephemeral_images:
            externalized_count += len(self._ephemeral_images)
            self._ephemeral_images.clear()

        if not force_epoch:
            older_entries, _ = _split_recent_turns(self._history, self.keep_recent_turns)
            for entry in older_entries:
                if _externalize_message(entry.message):
                    externalized_count += 1

            tokens_after_t1 = self.estimated_tokens()
            if tokens_after_t1 <= low_water:
                return CompactionResult(
                    tier_used="tier1",
                    tokens_before=tokens_before,
                    tokens_after=tokens_after_t1,
                    epoch=self._epoch,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    dropped_pinned_fields=[],
                    externalized_count=externalized_count,
                )

        validated = CompactionCheckpoint.model_validate(checkpoint)
        older_entries, recent_entries = _split_recent_turns(self._history, self.keep_recent_turns)
        kept_entries = [
            copy.deepcopy(entry) for entry in recent_entries if not entry.is_budget_warning
        ]

        self._epoch = max(self._epoch + 1, validated.epoch)
        compacted_turns = (
            validated.compacted_turn_count
            if validated.compacted_turn_count > 0
            else len(_group_turns([e for e in older_entries if not e.is_budget_warning]))
        )
        checkpoint_model = validated.model_copy(
            update={"epoch": self._epoch, "compacted_turn_count": compacted_turns}
        )
        checkpoint_payload = checkpoint_model.model_dump(mode="json")

        header = f"[COMPACTION_CHECKPOINT epoch={self._epoch}]\n"
        slot1_budget = min(self.bootstrap_max_tokens, max(256, low_water // 2))
        raw_slot1 = header + _canonical_json(checkpoint_payload)
        if estimate_tokens(raw_slot1) > slot1_budget:
            payload_budget = max(1, slot1_budget - estimate_tokens(header))
            checkpoint_payload = _fit_checkpoint_payload(checkpoint_payload, payload_budget)
            raw_slot1 = header + _canonical_json(checkpoint_payload)

        self._slot1_message = {
            "role": "user",
            "content": raw_slot1,
        }
        self._history = kept_entries
        self._budget_warning_emitted = False

        if self.estimated_tokens() > low_water:
            for entry in self._history:
                if _externalize_message(entry.message):
                    externalized_count += 1

        dropped_pinned = [
            field for field in COMPACTION_PINNED_FIELDS if field not in checkpoint_payload
        ]
        return CompactionResult(
            tier_used="tier2",
            tokens_before=tokens_before,
            tokens_after=self.estimated_tokens(),
            epoch=self._epoch,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            dropped_pinned_fields=dropped_pinned,
            externalized_count=externalized_count,
        )


__all__ = [
    "CompactionResult",
    "ContextLedger",
    "Slot0Prefix",
    "canonicalize_tools",
    "estimate_tokens",
]
