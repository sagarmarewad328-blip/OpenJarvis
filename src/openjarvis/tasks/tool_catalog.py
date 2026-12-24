"""Immutable, non-executing tool catalog built from resolved live tools."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Any, Optional, Tuple

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from openjarvis.agents.tool_resolver import ResolvedAgentTools, _SpecOverrideTool
from openjarvis.security.capabilities import Capability, canonical_tool_capabilities
from openjarvis.tasks.planner import (
    ImmutableJsonObject,
    _copy_and_validate_json_tree,
    _freeze_json_tree,
)
from openjarvis.tools import description_loader
from openjarvis.tools._stubs import BaseTool, ToolSpec

_MCP_ADAPTER_MODULE = "openjarvis.tools.mcp_adapter"
try:
    from openjarvis.tools.mcp_adapter import MCPToolAdapter as _INITIAL_MCP_ADAPTER
except ImportError:
    _INITIAL_MCP_ADAPTER = None


def _unwrap_tool(tool: Any) -> Tuple[BaseTool, Tuple[Any, ...]]:
    """Unwrap ``_SpecOverrideTool`` layers while detecting wrapper cycles."""
    wrappers: list[Any] = []
    current = tool
    seen_ids: set[int] = set()
    while isinstance(current, _SpecOverrideTool):
        if id(current) in seen_ids:
            raise ValueError("circular _SpecOverrideTool wrapper detected")
        seen_ids.add(id(current))
        wrappers.append(current)
        current = current._wrapped
    if not isinstance(current, BaseTool):
        raise TypeError(
            f"resolved tool must be a BaseTool instance, got {type(current).__name__}"
        )
    return current, tuple(wrappers)


def _validate_override_integrity(
    backing: BaseTool,
    wrappers: Tuple[Any, ...],
) -> None:
    """Reject ``_SpecOverrideTool`` wrappers that alias names or alter schemas."""
    backing_spec = backing.spec
    if not isinstance(backing_spec, ToolSpec):
        raise TypeError("backing tool spec must be a ToolSpec instance")
    canonical_name = backing_spec.name
    canonical_params = _copy_and_validate_json_tree(backing_spec.parameters)
    for wrapper in wrappers:
        wrapped_spec = wrapper.spec
        if not isinstance(wrapped_spec, ToolSpec):
            raise TypeError("wrapped tool spec must be a ToolSpec instance")
        if wrapped_spec.name != canonical_name:
            raise ValueError(
                f"tool spec override cannot alias '{canonical_name}' "
                f"as '{wrapped_spec.name}'"
            )
        wrapped_params = _copy_and_validate_json_tree(wrapped_spec.parameters)
        if wrapped_params != canonical_params:
            raise ValueError(
                f"tool spec override for '{canonical_name}' cannot alter "
                "canonical parameter schema"
            )


def _capability_value(capability: Any) -> str:
    value = getattr(capability, "value", capability)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"invalid capability value: {capability!r}")
    return value.strip()


def _is_mcp_tool(tool: BaseTool) -> bool:
    """Detect MCP adapters via trusted class identity, failing closed on spoofing."""
    trusted_classes: list[type[Any]] = []
    if _INITIAL_MCP_ADAPTER is not None:
        trusted_classes.append(_INITIAL_MCP_ADAPTER)
    try:
        from openjarvis.tools.mcp_adapter import MCPToolAdapter as current_adapter
    except ImportError:
        current_adapter = None
    if current_adapter is not None and current_adapter not in trusted_classes:
        trusted_classes.append(current_adapter)
    if trusted_classes:
        if any(isinstance(tool, cls) for cls in trusted_classes):
            return True
        if any(cls.__module__ == _MCP_ADAPTER_MODULE for cls in type(tool).__mro__):
            raise ValueError(
                f"tool '{type(tool).__name__}' claims MCP adapter module provenance "
                "without inheriting from MCPToolAdapter"
            )
        return False
    return any(cls.__module__ == _MCP_ADAPTER_MODULE for cls in type(tool).__mro__)


def _canonical_capabilities(
    backing: BaseTool,
    wrappers: Tuple[Any, ...],
    *,
    is_mcp: bool,
) -> Tuple[str, ...]:
    """Return the deduplicated union of declared and canonical capabilities."""
    capabilities: set[str] = set()
    for cap in backing.spec.required_capabilities:
        capabilities.add(_capability_value(cap))
    for wrapper in wrappers:
        for cap in wrapper.spec.required_capabilities:
            capabilities.add(_capability_value(cap))
    for cap in canonical_tool_capabilities(backing):
        capabilities.add(_capability_value(cap))
    if is_mcp:
        capabilities.add(Capability.TOOL_INVOKE.value)
    return tuple(sorted(capabilities))


def _resolve_display_description(name: str, fallback: str) -> str:
    """Return prompt-display description only; never used for security logic."""
    try:
        override = description_loader.get_tool_description_override(name)
    except Exception:
        override = None
    if isinstance(override, str) and override.strip():
        return override.strip()
    return fallback if isinstance(fallback, str) else ""


class ToolCatalogEntry(BaseModel):
    """Immutable metadata describing one resolved live tool.

    This model holds no live tool reference, cannot execute tools, and is safe
    to expose to a planner prompt via :meth:`prompt_view`.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        arbitrary_types_allowed=True,
    )

    name: str = Field(min_length=1, max_length=128)
    description: str = ""
    parameters: ImmutableJsonObject = Field(
        default_factory=lambda: MappingProxyType({})
    )
    required_capabilities: Tuple[str, ...] = Field(default_factory=tuple)
    requires_confirmation: bool = False
    is_local: bool = True
    is_mcp: bool = False

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError("tool catalog entry name must not be blank or padded")
        return value

    @field_validator("parameters", mode="before")
    @classmethod
    def validate_parameters(cls, value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError("tool parameters schema must be a JSON object")
        return _copy_and_validate_json_tree(value)

    @field_validator("parameters", mode="after")
    @classmethod
    def freeze_parameters(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return _freeze_json_tree(value)

    @field_validator("required_capabilities")
    @classmethod
    def normalize_capabilities(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        return tuple(sorted({_capability_value(cap) for cap in value}))

    @model_validator(mode="after")
    def validate_mcp_invariants(self) -> "ToolCatalogEntry":
        if self.is_mcp:
            if self.is_local:
                raise ValueError("MCP tool catalog entries must have is_local=False")
            if Capability.TOOL_INVOKE.value not in self.required_capabilities:
                raise ValueError(
                    "MCP tool catalog entries must require 'tool:invoke'"
                )
        return self

    def prompt_view(self) -> dict[str, Any]:
        """Return a fresh plain-dict view suitable for planner prompt rendering."""
        dumped = self.model_dump()
        return {
            "name": dumped["name"],
            "description": dumped["description"],
            "parameters": dumped["parameters"],
            "required_capabilities": list(dumped["required_capabilities"]),
            "requires_confirmation": dumped["requires_confirmation"],
            "is_local": dumped["is_local"],
            "is_mcp": dumped["is_mcp"],
        }


def _thaw_catalog_entries(
    value: Mapping[str, ToolCatalogEntry],
) -> dict[str, dict[str, Any]]:
    return {name: entry.model_dump() for name, entry in value.items()}


ImmutableCatalogEntries = Annotated[
    Mapping[str, ToolCatalogEntry],
    PlainSerializer(
        _thaw_catalog_entries,
        return_type=dict[str, dict[str, Any]],
        when_used="always",
    ),
    WithJsonSchema(
        {
            "type": "object",
            "additionalProperties": ToolCatalogEntry.model_json_schema(),
        }
    ),
]


class ToolCatalog(BaseModel):
    """Immutable mapping of exact resolved tools available to one request."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        arbitrary_types_allowed=True,
    )

    entries: ImmutableCatalogEntries = Field(
        default_factory=lambda: MappingProxyType({})
    )

    @field_validator("entries", mode="after")
    @classmethod
    def freeze_entries(
        cls, value: Mapping[str, ToolCatalogEntry]
    ) -> Mapping[str, ToolCatalogEntry]:
        for key, entry in value.items():
            if key != entry.name:
                raise ValueError(
                    f"catalog key '{key}' does not match entry name '{entry.name}'"
                )
        return MappingProxyType(dict(value))

    @property
    def names(self) -> Tuple[str, ...]:
        """Return exact tool names in deterministic insertion order."""
        return tuple(self.entries.keys())

    def contains(self, name: str) -> bool:
        return name in self.entries

    def get(self, name: str) -> Optional[ToolCatalogEntry]:
        return self.entries.get(name)

    def prompt_view(self) -> list[dict[str, Any]]:
        """Return defensive plain-dict views of all entries for planning."""
        return [entry.prompt_view() for entry in self.entries.values()]


def build_tool_catalog(
    resolved: ResolvedAgentTools,
    *,
    allow_mcp: bool = False,
) -> ToolCatalog:
    """Build an immutable :class:`ToolCatalog` from resolved live tools.

    Only actual instances inside *resolved* are included. MCP tools are
    excluded unless ``allow_mcp=True`` is explicitly supplied. Capabilities,
    confirmation requirements, locality, and MCP provenance are always derived
    from the unwrapped backing tool and ``canonical_tool_capabilities()``.
    """
    if not isinstance(resolved, ResolvedAgentTools):
        raise TypeError("build_tool_catalog requires a ResolvedAgentTools instance")
    if not isinstance(allow_mcp, bool):
        raise TypeError("allow_mcp must be a bool")

    entries: dict[str, ToolCatalogEntry] = {}
    for tool in resolved.instances:
        backing, wrappers = _unwrap_tool(tool)
        _validate_override_integrity(backing, wrappers)

        backing_spec = backing.spec
        name = backing_spec.name
        is_mcp = _is_mcp_tool(backing)
        if is_mcp and not allow_mcp:
            continue

        if name in entries:
            raise ValueError(f"duplicate tool name in resolved toolkit: '{name}'")

        description = _resolve_display_description(name, backing_spec.description)
        capabilities = _canonical_capabilities(backing, wrappers, is_mcp=is_mcp)
        requires_confirmation = bool(
            backing_spec.requires_confirmation
            or any(w.spec.requires_confirmation for w in wrappers)
        )
        is_local = False if is_mcp else bool(getattr(backing, "is_local", True))

        entries[name] = ToolCatalogEntry(
            name=name,
            description=description,
            parameters=backing_spec.parameters,
            required_capabilities=capabilities,
            requires_confirmation=requires_confirmation,
            is_local=is_local,
            is_mcp=is_mcp,
        )

    return ToolCatalog(entries=entries)


__all__ = [
    "ToolCatalog",
    "ToolCatalogEntry",
    "build_tool_catalog",
]
