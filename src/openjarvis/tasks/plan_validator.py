"""Bind strict planner envelopes to an immutable tool catalog and validate arguments."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from types import MappingProxyType, SimpleNamespace
from typing import Any, Optional, Tuple

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from openjarvis.core.registry import ToolRegistry
from openjarvis.security.capabilities import DEFAULT_TOOL_CAPABILITIES, Capability
from openjarvis.tasks.argument_validator import (
    ArgumentValidationError,
    _json_equal,
    _safe_label,
    validate_tool_arguments,
)
from openjarvis.tasks.planner import (
    MAX_PLANNER_DEPENDENCY_DEPTH,
    MAX_PLANNER_STEPS,
    ImmutableJsonObject,
    PlanningEnvelope,
    _copy_and_validate_json_tree,
    _freeze_json_tree,
)
from openjarvis.tasks.tool_catalog import ToolCatalog, ToolCatalogEntry
from openjarvis.tools._stubs import ToolSpec

_MISSING = object()
_MAX_REQUEST_SUMMARY_CHARS = 2_048
_MAX_STEP_ID_CHARS = 128
_MAX_TOOL_NAME_CHARS = 128
_MAX_EXPECTED_OUTCOME_CHARS = 4_096

# Trusted canonical metadata floors for built-in tools in DEFAULT_TOOL_CAPABILITIES.
_CANONICAL_CONFIRMATION_REQUIRED = frozenset(
    {"agent_kill", "git_commit", "shell_exec"}
)
_CANONICAL_NON_LOCAL_TOOLS = frozenset(
    {
        "audio_transcribe",
        "browser_axtree",
        "browser_click",
        "browser_extract",
        "browser_navigate",
        "browser_screenshot",
        "browser_type",
        "channel_send",
        "fx_macro_data",
        "get_weather",
        "http_request",
        "image_generate",
        "text_to_speech",
        "web_search",
    }
)


class PlanValidationError(ValueError):
    """Raised when a planner envelope cannot be safely bound to a tool catalog."""

    def __init__(
        self,
        message: str,
        *,
        step_id: Optional[str] = None,
        issues: Tuple[str, ...] = (),
    ) -> None:
        self.step_id = step_id
        self.issues = issues or (message,)
        super().__init__(message)


def _normalize_capabilities(values: Tuple[str, ...]) -> Tuple[str, ...]:
    cleaned: set[str] = set()
    for cap in values:
        if not isinstance(cap, str) or not cap.strip():
            raise ValueError(f"invalid capability value: {cap!r}")
        cleaned.add(cap.strip())
    return tuple(sorted(cleaned))


_FILE_TOOLS = frozenset(
    {"file_read", "file_write", "apply_patch", "browser_screenshot"}
)
_AUDITED_BUILTIN_CLASSES: dict[str, tuple[str, str]] = {
    "agent_kill": ("openjarvis.tools.agent_tools", "AgentKillTool"),
    "agent_list": ("openjarvis.tools.agent_tools", "AgentListTool"),
    "agent_send": ("openjarvis.tools.agent_tools", "AgentSendTool"),
    "agent_spawn": ("openjarvis.tools.agent_tools", "AgentSpawnTool"),
    "apply_patch": ("openjarvis.tools.apply_patch", "ApplyPatchTool"),
    "audio_transcribe": ("openjarvis.tools.audio_tool", "AudioTranscribeTool"),
    "browser_axtree": ("openjarvis.tools.browser_axtree", "BrowserAXTreeTool"),
    "browser_click": ("openjarvis.tools.browser", "BrowserClickTool"),
    "browser_extract": ("openjarvis.tools.browser", "BrowserExtractTool"),
    "browser_navigate": ("openjarvis.tools.browser", "BrowserNavigateTool"),
    "browser_screenshot": ("openjarvis.tools.browser", "BrowserScreenshotTool"),
    "browser_type": ("openjarvis.tools.browser", "BrowserTypeTool"),
    "calculator": ("openjarvis.tools.calculator", "CalculatorTool"),
    "calendar_search": ("openjarvis.tools.apple_calendar", "CalendarSearchTool"),
    "calendar_upcoming": ("openjarvis.tools.apple_calendar", "CalendarUpcomingTool"),
    "cancel_scheduled_task": ("openjarvis.scheduler.tools", "CancelScheduledTaskTool"),
    "channel_list": ("openjarvis.tools.channel_tools", "ChannelListTool"),
    "channel_send": ("openjarvis.tools.channel_tools", "ChannelSendTool"),
    "channel_status": ("openjarvis.tools.channel_tools", "ChannelStatusTool"),
    "check_permission": ("openjarvis.tools.proactive_tools", "CheckPermissionTool"),
    "code_interpreter": ("openjarvis.tools.code_interpreter", "CodeInterpreterTool"),
    "code_interpreter_docker": (
        "openjarvis.tools.code_interpreter_docker",
        "DockerCodeInterpreterTool",
    ),
    "db_query": ("openjarvis.tools.db_query", "DatabaseQueryTool"),
    "digest_collect": ("openjarvis.tools.digest_collect", "DigestCollectTool"),
    "docker_shell_exec": ("openjarvis.tools.docker_shell_exec", "DockerShellExecTool"),
    "execute_pending_actions": (
        "openjarvis.tools.proactive_tools",
        "ExecutePendingActionsTool",
    ),
    "file_read": ("openjarvis.tools.file_read", "FileReadTool"),
    "file_write": ("openjarvis.tools.file_write", "FileWriteTool"),
    "fx_macro_data": ("openjarvis.tools.fx_macro", "FXMacroDataTool"),
    "get_pending_actions": (
        "openjarvis.tools.proactive_tools",
        "GetPendingActionsTool",
    ),
    "get_weather": ("openjarvis.tools.weather", "WeatherTool"),
    "git_commit": ("openjarvis.tools.git_tool", "GitCommitTool"),
    "git_diff": ("openjarvis.tools.git_tool", "GitDiffTool"),
    "git_log": ("openjarvis.tools.git_tool", "GitLogTool"),
    "git_status": ("openjarvis.tools.git_tool", "GitStatusTool"),
    "http_request": ("openjarvis.tools.http_request", "HttpRequestTool"),
    "image_generate": ("openjarvis.tools.image_tool", "ImageGenerateTool"),
    "kg_add_entity": ("openjarvis.tools.knowledge_tools", "KGAddEntityTool"),
    "kg_add_relation": ("openjarvis.tools.knowledge_tools", "KGAddRelationTool"),
    "kg_neighbors": ("openjarvis.tools.knowledge_tools", "KGNeighborsTool"),
    "kg_query": ("openjarvis.tools.knowledge_tools", "KGQueryTool"),
    "knowledge_search": ("openjarvis.tools.knowledge_search", "KnowledgeSearchTool"),
    "knowledge_sql": ("openjarvis.tools.knowledge_sql", "KnowledgeSQLTool"),
    "list_scheduled_tasks": ("openjarvis.scheduler.tools", "ListScheduledTasksTool"),
    "llm": ("openjarvis.tools.llm_tool", "LLMTool"),
    "memory_index": ("openjarvis.tools.storage_tools", "MemoryIndexTool"),
    "memory_manage": ("openjarvis.tools.memory_manage", "MemoryManageTool"),
    "memory_retrieve": ("openjarvis.tools.storage_tools", "MemoryRetrieveTool"),
    "memory_search": ("openjarvis.tools.storage_tools", "MemorySearchTool"),
    "memory_store": ("openjarvis.tools.storage_tools", "MemoryStoreTool"),
    "pause_scheduled_task": ("openjarvis.scheduler.tools", "PauseScheduledTaskTool"),
    "pdf_extract": ("openjarvis.tools.pdf_tool", "PDFExtractTool"),
    "queue_action": ("openjarvis.tools.proactive_tools", "QueueActionTool"),
    "record_decision": ("openjarvis.tools.proactive_tools", "RecordDecisionTool"),
    "repl": ("openjarvis.tools.repl", "ReplTool"),
    "resume_scheduled_task": ("openjarvis.scheduler.tools", "ResumeScheduledTaskTool"),
    "retrieval": ("openjarvis.tools.retrieval", "RetrievalTool"),
    "scan_chunks": ("openjarvis.tools.scan_chunks", "ScanChunksTool"),
    "schedule_task": ("openjarvis.scheduler.tools", "ScheduleTaskTool"),
    "shell_exec": ("openjarvis.tools.shell_exec", "ShellExecTool"),
    "skill_manage": ("openjarvis.tools.skill_manage", "SkillManageTool"),
    "text_to_speech": ("openjarvis.tools.text_to_speech", "TextToSpeechTool"),
    "think": ("openjarvis.tools.think", "ThinkTool"),
    "user_profile_manage": (
        "openjarvis.tools.user_profile_manage",
        "UserProfileManageTool",
    ),
    "web_search": ("openjarvis.tools.web_search", "WebSearchTool"),
}
_INERT_WEATHER_CONFIG = SimpleNamespace(
    provider="",
    default_location="",
    units="metric",
    lang="en",
)


def _is_trusted_builtin_class(name: str, tool_cls: type[Any]) -> bool:
    """Verify exact class identity against the audited built-in allowlist."""
    expected = _AUDITED_BUILTIN_CLASSES.get(name)
    if expected is None:
        return False
    module_name, qualname = expected
    if tool_cls.__module__ != module_name or tool_cls.__qualname__ != qualname:
        return False
    module = sys.modules.get(module_name)
    if module is None:
        return False
    return getattr(module, qualname, None) is tool_cls


def _load_live_tool_metadata(name: str, safe_key: str) -> Tuple[ToolSpec, bool]:
    """Safely inspect an audited built-in tool's canonical spec and locality.

    - Only exact class objects matching ``_AUDITED_BUILTIN_CLASSES`` are
      instantiated.
    - File/browser tools receive ``allowed_dirs=[]`` to avoid ``load_config()``.
    - ``get_weather`` receives an inert config and connector to avoid
      ``load_config()``, directory creation, and hardware-detection subprocesses.
    - Untrusted or custom classes are never instantiated and their ``spec``
      property is never accessed; verification fails closed instead.
    """
    tool_cls = ToolRegistry.get(name)
    if not _is_trusted_builtin_class(name, tool_cls):
        raise PlanValidationError(
            f"catalog entry '{safe_key}': canonical tool verification cannot "
            "safely inspect unverified tool class"
        )
    try:
        if name in _FILE_TOOLS:
            instance = tool_cls(allowed_dirs=[])
        elif name == "get_weather":
            instance = tool_cls(config=_INERT_WEATHER_CONFIG, connector=object())
        else:
            instance = tool_cls()
        spec = instance.spec
    except Exception as exc:
        raise PlanValidationError(
            f"catalog entry '{safe_key}': canonical tool verification failed"
        ) from exc
    if not isinstance(spec, ToolSpec):
        raise PlanValidationError(
            f"catalog entry '{safe_key}': canonical tool spec is invalid"
        )
    is_local = bool(getattr(instance, "is_local", getattr(tool_cls, "is_local", True)))
    return spec, is_local


def _canonical_floor_for_name(tool_name: str) -> Tuple[str, ...]:
    floor = DEFAULT_TOOL_CAPABILITIES.get(tool_name)
    if not floor:
        return ()
    return tuple(sorted({getattr(cap, "value", cap) for cap in floor}))


def _require_non_blank_unpadded_str(
    value: Any,
    label: str,
    *,
    max_len: int,
    step_id: Optional[str] = None,
) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or len(value) > max_len
    ):
        raise PlanValidationError(
            f"{label} must be a non-blank, unpadded string (max {max_len} chars)",
            step_id=step_id,
        )
    return value


def _validate_step_graph(
    steps: Any,
    *,
    max_depth: int = MAX_PLANNER_DEPENDENCY_DEPTH,
) -> None:
    """Enforce non-empty, unique, valid, acyclic, depth-bounded step graphs."""
    if not isinstance(steps, (tuple, list)):
        raise PlanValidationError("plan steps must be a sequence")
    if not steps:
        raise PlanValidationError("plan must contain at least one step")
    if len(steps) > MAX_PLANNER_STEPS:
        raise PlanValidationError(
            f"plan exceeds max step count ({MAX_PLANNER_STEPS})"
        )

    ids: list[str] = []
    by_id: dict[str, Any] = {}
    for step in steps:
        step_id = getattr(step, "step_id", _MISSING)
        if step_id is _MISSING:
            raise PlanValidationError("plan step is missing step_id")
        step_id = _require_non_blank_unpadded_str(
            step_id, "plan step ID", max_len=_MAX_STEP_ID_CHARS
        )
        if step_id in by_id:
            raise PlanValidationError(
                f"duplicate step ID '{_safe_label(step_id)}'",
                step_id=step_id,
            )
        ids.append(step_id)
        by_id[step_id] = step

    known = set(ids)
    for step in steps:
        step_id = step.step_id
        safe_id = _safe_label(step_id)
        deps = getattr(step, "depends_on", _MISSING)
        if deps is _MISSING or not isinstance(deps, (tuple, list)):
            raise PlanValidationError(
                f"step '{safe_id}': depends_on must be a sequence",
                step_id=step_id,
            )
        seen_deps: set[str] = set()
        for dep in deps:
            if (
                not isinstance(dep, str)
                or not dep.strip()
                or dep != dep.strip()
            ):
                raise PlanValidationError(
                    f"step '{safe_id}': dependency must be a valid string ID",
                    step_id=step_id,
                )
            if dep in seen_deps:
                raise PlanValidationError(
                    f"step '{safe_id}': duplicate dependency entry",
                    step_id=step_id,
                )
            seen_deps.add(dep)
            if dep not in known:
                raise PlanValidationError(
                    f"step '{safe_id}': unknown dependency '{_safe_label(dep)}'",
                    step_id=step_id,
                )
            if dep == step_id:
                raise PlanValidationError(
                    f"step '{safe_id}': cannot depend on itself",
                    step_id=step_id,
                )

    visiting: set[str] = set()
    heights: dict[str, int] = {}

    def height(step_id: str) -> int:
        if step_id in visiting:
            raise PlanValidationError(
                "plan dependencies must be acyclic",
                step_id=step_id,
            )
        if step_id in heights:
            return heights[step_id]
        visiting.add(step_id)
        dep_height = max(
            (height(dep) for dep in by_id[step_id].depends_on),
            default=0,
        )
        visiting.remove(step_id)
        node_height = dep_height + 1
        if node_height > max_depth:
            raise PlanValidationError(
                f"plan dependency depth exceeds the limit ({max_depth})",
                step_id=step_id,
            )
        heights[step_id] = node_height
        return node_height

    for step_id in ids:
        height(step_id)


def _thaw_for_revalidation(
    value: Any,
    *,
    depth: int = 0,
    max_depth: int = 32,
    active_ids: Optional[set[int]] = None,
) -> Any:
    """Convert frozen MappingProxyType/tuple containers to dict/list safely."""
    if depth > max_depth:
        raise PlanValidationError("catalog entry parameters exceed max nesting depth")
    active = active_ids if active_ids is not None else set()
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in active:
            raise PlanValidationError("catalog entry parameters contain a cycle")
        active.add(obj_id)
        try:
            out: dict[Any, Any] = {}
            for k, v in value.items():
                out[k] = _thaw_for_revalidation(
                    v, depth=depth + 1, max_depth=max_depth, active_ids=active
                )
            return out
        finally:
            active.discard(obj_id)
    if isinstance(value, (list, tuple)):
        obj_id = id(value)
        if obj_id in active:
            raise PlanValidationError("catalog entry parameters contain a cycle")
        active.add(obj_id)
        try:
            return [
                _thaw_for_revalidation(
                    item, depth=depth + 1, max_depth=max_depth, active_ids=active
                )
                for item in value
            ]
        finally:
            active.discard(obj_id)
    return value


def _revalidate_catalog(catalog: ToolCatalog) -> dict[str, ToolCatalogEntry]:
    """Revalidate catalog structure and every entry before trusting metadata."""
    entries = getattr(catalog, "entries", _MISSING)
    if entries is _MISSING or not isinstance(entries, Mapping):
        raise PlanValidationError("tool catalog entries must be a mapping")

    validated: dict[str, ToolCatalogEntry] = {}
    for key, entry in entries.items():
        if not isinstance(key, str) or not key.strip() or key != key.strip():
            raise PlanValidationError("tool catalog keys must be valid strings")
        safe_key = _safe_label(key)
        if not isinstance(entry, ToolCatalogEntry):
            raise PlanValidationError(
                f"catalog entry '{safe_key}' must be a ToolCatalogEntry"
            )

        raw_name = getattr(entry, "name", _MISSING)
        raw_desc = getattr(entry, "description", _MISSING)
        raw_params = getattr(entry, "parameters", _MISSING)
        raw_caps = getattr(entry, "required_capabilities", _MISSING)
        raw_confirm = getattr(entry, "requires_confirmation", _MISSING)
        raw_local = getattr(entry, "is_local", _MISSING)
        raw_mcp = getattr(entry, "is_mcp", _MISSING)

        if any(
            field is _MISSING
            for field in (
                raw_name,
                raw_desc,
                raw_params,
                raw_caps,
                raw_confirm,
                raw_local,
                raw_mcp,
            )
        ):
            raise PlanValidationError(
                f"catalog entry '{safe_key}' is missing required metadata"
            )

        if not isinstance(raw_desc, str):
            raise PlanValidationError(
                f"catalog entry '{safe_key}': description must be a string"
            )
        if not isinstance(raw_params, Mapping):
            raise PlanValidationError(
                f"catalog entry '{safe_key}': parameters must be a JSON object"
            )
        if not isinstance(raw_caps, tuple):
            raise PlanValidationError(
                f"catalog entry '{safe_key}': required_capabilities must be a tuple"
            )
        for cap in raw_caps:
            if not isinstance(cap, str) or not cap.strip() or cap != cap.strip():
                raise PlanValidationError(
                    f"catalog entry '{safe_key}': invalid capability entry"
                )
        if not isinstance(raw_confirm, bool):
            raise PlanValidationError(
                f"catalog entry '{safe_key}': requires_confirmation must be a bool"
            )
        if not isinstance(raw_local, bool):
            raise PlanValidationError(
                f"catalog entry '{safe_key}': is_local must be a bool"
            )
        if not isinstance(raw_mcp, bool):
            raise PlanValidationError(
                f"catalog entry '{safe_key}': is_mcp must be a bool"
            )

        if raw_mcp:
            if raw_local:
                raise PlanValidationError(
                    f"catalog entry '{safe_key}': MCP tools must have is_local=False"
                )
            if Capability.TOOL_INVOKE.value not in {cap.strip() for cap in raw_caps}:
                raise PlanValidationError(
                    f"catalog entry '{safe_key}': MCP tools must require 'tool:invoke'"
                )

        thawed_params = _thaw_for_revalidation(raw_params)
        try:
            clean_entry = ToolCatalogEntry(
                name=raw_name,
                description=raw_desc,
                parameters=thawed_params,
                required_capabilities=raw_caps,
                requires_confirmation=raw_confirm,
                is_local=raw_local,
                is_mcp=raw_mcp,
            )
        except (ValidationError, ValueError, TypeError) as exc:
            raise PlanValidationError(
                f"catalog entry '{safe_key}' failed validation"
            ) from exc

        if clean_entry.name != key:
            raise PlanValidationError(
                f"catalog key '{safe_key}' does not match entry name "
                f"'{_safe_label(clean_entry.name)}'"
            )

        if clean_entry.is_mcp:
            if clean_entry.is_local:
                raise PlanValidationError(
                    f"catalog entry '{safe_key}': MCP tools must have is_local=False"
                )
            if Capability.TOOL_INVOKE.value not in clean_entry.required_capabilities:
                raise PlanValidationError(
                    f"catalog entry '{safe_key}': MCP tools must require 'tool:invoke'"
                )

        floor = _canonical_floor_for_name(clean_entry.name)
        missing_caps = set(floor) - set(clean_entry.required_capabilities)
        if missing_caps:
            raise PlanValidationError(
                f"catalog entry '{safe_key}' is missing canonical capability floor: "
                f"{', '.join(sorted(missing_caps))}"
            )

        # Revalidate confirmation, locality, and parameter schema against
        # trusted canonical built-in and live ToolRegistry metadata.
        # Confirmation and capabilities are floors so legitimate wrappers may
        # tighten them without being rejected.
        if (
            clean_entry.name in _CANONICAL_CONFIRMATION_REQUIRED
            and not clean_entry.requires_confirmation
        ):
            raise PlanValidationError(
                f"catalog entry '{safe_key}' must require confirmation"
            )

        is_builtin = clean_entry.name in DEFAULT_TOOL_CAPABILITIES
        if not clean_entry.is_mcp and is_builtin:
            expected_local = clean_entry.name not in _CANONICAL_NON_LOCAL_TOOLS
            if clean_entry.is_local is not expected_local:
                raise PlanValidationError(
                    f"catalog entry '{safe_key}' has inconsistent locality metadata"
                )

        if not clean_entry.is_mcp and is_builtin:
            if not ToolRegistry.contains(clean_entry.name):
                raise PlanValidationError(
                    f"catalog entry '{safe_key}': canonical tool verification "
                    "is unavailable"
                )
            live_spec, live_local = _load_live_tool_metadata(
                clean_entry.name, safe_key
            )
            if live_spec.requires_confirmation and not clean_entry.requires_confirmation:
                raise PlanValidationError(
                    f"catalog entry '{safe_key}' must require confirmation"
                )
            if clean_entry.is_local is not live_local:
                raise PlanValidationError(
                    f"catalog entry '{safe_key}' has inconsistent locality metadata"
                )
            canonical_params = _copy_and_validate_json_tree(live_spec.parameters)
            if not _json_equal(thawed_params, canonical_params):
                raise PlanValidationError(
                    f"catalog entry '{safe_key}' does not match canonical "
                    "parameter schema"
                )
        elif ToolRegistry.contains(clean_entry.name):
            live_spec, live_local = _load_live_tool_metadata(
                clean_entry.name, safe_key
            )
            if live_spec.requires_confirmation and not clean_entry.requires_confirmation:
                raise PlanValidationError(
                    f"catalog entry '{safe_key}' must require confirmation"
                )
            if not clean_entry.is_mcp and not live_local and clean_entry.is_local:
                raise PlanValidationError(
                    f"catalog entry '{safe_key}' has inconsistent locality metadata"
                )

        validated[key] = clean_entry

    return validated


class ValidatedPlanStep(BaseModel):
    """Immutable step bound to trusted metadata from a :class:`ToolCatalogEntry`.

    Holds no live tool instance and cannot execute tools.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        arbitrary_types_allowed=True,
    )

    step_id: str = Field(min_length=1, max_length=_MAX_STEP_ID_CHARS)
    tool_name: str = Field(min_length=1, max_length=_MAX_TOOL_NAME_CHARS)
    tool_arguments: ImmutableJsonObject = Field(
        default_factory=lambda: MappingProxyType({})
    )
    depends_on: Tuple[str, ...] = Field(default_factory=tuple)
    expected_outcome: str = Field(default="", max_length=_MAX_EXPECTED_OUTCOME_CHARS)
    required_capabilities: Tuple[str, ...] = Field(default_factory=tuple)
    requires_confirmation: bool = False
    is_local: bool = True
    is_mcp: bool = False

    @field_validator("tool_arguments", mode="after")
    @classmethod
    def freeze_tool_arguments(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return _freeze_json_tree(value)

    @field_validator("depends_on")
    @classmethod
    def validate_dependencies(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        seen: set[str] = set()
        for dep in value:
            if not isinstance(dep, str) or not dep.strip() or dep != dep.strip():
                raise ValueError("depends_on entries must be valid strings")
            if dep in seen:
                raise ValueError("depends_on must not contain duplicates")
            seen.add(dep)
        return value

    @field_validator("required_capabilities")
    @classmethod
    def normalize_capabilities(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        return _normalize_capabilities(value)

    @model_validator(mode="after")
    def validate_mcp_invariants(self) -> "ValidatedPlanStep":
        if self.is_mcp:
            if self.is_local:
                raise ValueError("MCP validated plan steps must have is_local=False")
            if Capability.TOOL_INVOKE.value not in self.required_capabilities:
                raise ValueError(
                    "MCP validated plan steps must require 'tool:invoke'"
                )
        return self


class ValidatedPlan(BaseModel):
    """Immutable, non-executing plan verified against a request ToolCatalog."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        arbitrary_types_allowed=True,
    )

    request_summary: str = Field(min_length=1, max_length=_MAX_REQUEST_SUMMARY_CHARS)
    steps: Tuple[ValidatedPlanStep, ...] = Field(
        min_length=1, max_length=MAX_PLANNER_STEPS
    )
    required_capabilities: Tuple[str, ...] = Field(default_factory=tuple)
    requires_approval: bool = False
    has_external_tools: bool = False
    has_mcp_tools: bool = False

    @field_validator("required_capabilities")
    @classmethod
    def normalize_capabilities(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        return _normalize_capabilities(value)

    @model_validator(mode="after")
    def validate_plan_integrity(self) -> "ValidatedPlan":
        _validate_step_graph(self.steps)

        expected_caps = tuple(
            sorted({cap for step in self.steps for cap in step.required_capabilities})
        )
        expected_approval = any(step.requires_confirmation for step in self.steps)
        expected_external = any(not step.is_local for step in self.steps)
        expected_mcp = any(step.is_mcp for step in self.steps)

        if self.required_capabilities != expected_caps:
            raise ValueError(
                "required_capabilities must match the union of step capabilities"
            )
        if self.requires_approval is not expected_approval:
            raise ValueError(
                "requires_approval must match step confirmation requirements"
            )
        if self.has_external_tools is not expected_external:
            raise ValueError(
                "has_external_tools must match step locality metadata"
            )
        if self.has_mcp_tools is not expected_mcp:
            raise ValueError("has_mcp_tools must match step MCP metadata")
        return self


def validate_plan(
    envelope: PlanningEnvelope,
    catalog: ToolCatalog,
    *,
    allow_mcp: bool = False,
) -> ValidatedPlan:
    """Bind *envelope* to *catalog* and validate every step's tool and arguments.

    - Resolves every step strictly by exact catalog name (no aliases or fallbacks).
    - Revalidates catalog structure and every entry before trusting metadata.
    - Enforces MCP exclusion unless ``allow_mcp=True`` is explicitly passed.
    - Validates every step's arguments with :func:`validate_tool_arguments`.
    - Re-validates step fields, IDs, dependencies, cycles, and depth bounds.
    - Never executes tools or invokes ``ToolExecutor``.
    """
    if not isinstance(envelope, PlanningEnvelope):
        raise TypeError("validate_plan requires a PlanningEnvelope instance")
    if not isinstance(catalog, ToolCatalog):
        raise TypeError("validate_plan requires a ToolCatalog instance")
    if not isinstance(allow_mcp, bool):
        raise TypeError("allow_mcp must be a bool")

    request_summary = getattr(envelope, "request_summary", _MISSING)
    if request_summary is _MISSING or not isinstance(request_summary, str):
        raise PlanValidationError("plan is missing a valid request_summary")
    stripped_summary = request_summary.strip()
    if not stripped_summary or len(stripped_summary) > _MAX_REQUEST_SUMMARY_CHARS:
        raise PlanValidationError(
            "plan request_summary must be non-blank and within size limits"
        )

    raw_steps = getattr(envelope, "steps", _MISSING)
    if raw_steps is _MISSING:
        raise PlanValidationError("plan is missing steps")
    _validate_step_graph(raw_steps)

    catalog_entries = _revalidate_catalog(catalog)

    validated_steps: list[ValidatedPlanStep] = []
    for step in raw_steps:
        step_id = step.step_id
        safe_step_id = _safe_label(step_id)

        raw_tool_name = getattr(step, "tool_name", _MISSING)
        if raw_tool_name is _MISSING:
            raise PlanValidationError(
                f"step '{safe_step_id}': missing tool_name",
                step_id=step_id,
            )
        tool_name = _require_non_blank_unpadded_str(
            raw_tool_name,
            f"step '{safe_step_id}': tool_name",
            max_len=_MAX_TOOL_NAME_CHARS,
            step_id=step_id,
        )

        raw_args = getattr(step, "tool_arguments", _MISSING)
        if raw_args is _MISSING or not isinstance(raw_args, Mapping):
            raise PlanValidationError(
                f"step '{safe_step_id}': tool_arguments must be a JSON object",
                step_id=step_id,
            )

        raw_outcome = getattr(step, "expected_outcome", _MISSING)
        if raw_outcome is _MISSING or not isinstance(raw_outcome, str):
            raise PlanValidationError(
                f"step '{safe_step_id}': expected_outcome must be a string",
                step_id=step_id,
            )
        if len(raw_outcome) > _MAX_EXPECTED_OUTCOME_CHARS:
            raise PlanValidationError(
                f"step '{safe_step_id}': expected_outcome exceeds max length",
                step_id=step_id,
            )

        entry = catalog_entries.get(tool_name)
        safe_tool = _safe_label(tool_name)
        if entry is None:
            raise PlanValidationError(
                f"step '{safe_step_id}': unknown or unavailable tool '{safe_tool}'",
                step_id=step_id,
            )
        if entry.is_mcp and not allow_mcp:
            raise PlanValidationError(
                f"step '{safe_step_id}': MCP tool '{safe_tool}' is not permitted",
                step_id=step_id,
            )

        try:
            validated_args = validate_tool_arguments(raw_args, entry.parameters)
        except ArgumentValidationError as exc:
            raise PlanValidationError(
                f"step '{safe_step_id}' ({safe_tool}): {exc}",
                step_id=step_id,
                issues=exc.issues,
            ) from exc

        try:
            validated_steps.append(
                ValidatedPlanStep(
                    step_id=step_id,
                    tool_name=entry.name,
                    tool_arguments=validated_args,
                    depends_on=tuple(step.depends_on),
                    expected_outcome=raw_outcome,
                    required_capabilities=entry.required_capabilities,
                    requires_confirmation=entry.requires_confirmation,
                    is_local=entry.is_local,
                    is_mcp=entry.is_mcp,
                )
            )
        except (ValidationError, ValueError, TypeError) as exc:
            raise PlanValidationError(
                f"step '{safe_step_id}' failed validation: {exc}",
                step_id=step_id,
            ) from exc

    steps_tuple = tuple(validated_steps)
    try:
        return ValidatedPlan(
            request_summary=stripped_summary,
            steps=steps_tuple,
            required_capabilities=tuple(
                sorted(
                    {cap for step in steps_tuple for cap in step.required_capabilities}
                )
            ),
            requires_approval=any(step.requires_confirmation for step in steps_tuple),
            has_external_tools=any(not step.is_local for step in steps_tuple),
            has_mcp_tools=any(step.is_mcp for step in steps_tuple),
        )
    except (ValidationError, ValueError, TypeError) as exc:
        raise PlanValidationError(f"plan failed validation: {exc}") from exc


__all__ = [
    "PlanValidationError",
    "ValidatedPlan",
    "ValidatedPlanStep",
    "validate_plan",
]
