"""Strict, non-executing contract for model-generated task plans."""

from __future__ import annotations

import json
import math
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Literal, Mapping, Tuple, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    RootModel,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from openjarvis.engine._stubs import ResponseFormat

MAX_PLANNER_OUTPUT_CHARS = 32_768
MAX_PLANNER_STEPS = 64
MAX_PLANNER_DEPENDENCY_DEPTH = 32
MAX_PLANNER_JSON_DEPTH = 32
MAX_PLANNER_JSON_NODES = 4_096


class PlannerRequest(BaseModel):
    """Trusted input supplied to the planning boundary."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    user_request: str = Field(min_length=1, max_length=8_192)


def _freeze_json_tree(value: Any) -> Any:
    """Recursively convert validated JSON containers to immutable equivalents."""
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _freeze_json_tree(child) for key, child in value.items()}
        )
    if isinstance(value, list):
        return tuple(_freeze_json_tree(child) for child in value)
    return value


def _thaw_json_tree(value: Any) -> Any:
    """Convert frozen JSON containers back to plain dict/list for serialization."""
    if isinstance(value, Mapping):
        return {key: _thaw_json_tree(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json_tree(child) for child in value]
    return value


ImmutableJsonObject = Annotated[
    Mapping[str, Any],
    PlainSerializer(_thaw_json_tree, return_type=dict[str, Any], when_used="always"),
    WithJsonSchema({"type": "object", "additionalProperties": True}),
]


class PlannerStepDraft(BaseModel):
    """Model-generated step data, intentionally excluding runtime fields."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        arbitrary_types_allowed=True,
    )

    step_id: str = Field(min_length=1, max_length=128)
    tool_name: str = Field(min_length=1, max_length=128)
    tool_arguments: ImmutableJsonObject = Field(
        default_factory=lambda: MappingProxyType({})
    )
    depends_on: Tuple[str, ...] = Field(default_factory=tuple)
    expected_outcome: str = Field(default="", max_length=4_096)

    @field_validator("tool_arguments", mode="before")
    @classmethod
    def validate_tool_arguments(cls, value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError("tool_arguments must be a JSON object")
        return _copy_and_validate_json_tree(value)

    @field_validator("tool_arguments", mode="after")
    @classmethod
    def freeze_tool_arguments(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return _freeze_json_tree(value)

    @field_validator("depends_on")
    @classmethod
    def validate_dependencies(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        if len(value) != len(set(value)):
            raise ValueError("depends_on must not contain duplicates")
        return value


class PlanningEnvelope(BaseModel):
    """A structurally valid, but not yet execution-authorized, plan."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    kind: Literal["plan"]
    request_summary: str = Field(min_length=1, max_length=2_048)
    steps: Tuple[PlannerStepDraft, ...] = Field(min_length=1, max_length=MAX_PLANNER_STEPS)

    _max_dependency_depth: ClassVar[int] = MAX_PLANNER_DEPENDENCY_DEPTH

    @model_validator(mode="after")
    def validate_structure(self) -> "PlanningEnvelope":
        ids = [step.step_id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("planning step IDs must be unique")

        known = set(ids)
        by_id = {step.step_id: step for step in self.steps}
        for step in self.steps:
            unknown = set(step.depends_on) - known
            if unknown:
                raise ValueError(
                    f"step {step.step_id} depends on unknown steps: {sorted(unknown)}"
                )
            if step.step_id in step.depends_on:
                raise ValueError(f"step {step.step_id} cannot depend on itself")

        visiting: set[str] = set()
        heights: dict[str, int] = {}

        def height(step_id: str) -> int:
            # The limit is the maximum number of nodes in one dependency path,
            # independent of step ordering.
            if step_id in visiting:
                raise ValueError("planning dependencies must be acyclic")
            if step_id in heights:
                return heights[step_id]
            visiting.add(step_id)
            dep_height = max(
                (height(dependency) for dependency in by_id[step_id].depends_on),
                default=0,
            )
            visiting.remove(step_id)
            node_height = dep_height + 1
            if node_height > self._max_dependency_depth:
                raise ValueError("planning dependency depth exceeds the limit")
            heights[step_id] = node_height
            return node_height

        for step_id in ids:
            height(step_id)
        return self


class ClarificationRequired(BaseModel):
    """Safe planner outcome when the request lacks required information."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    kind: Literal["clarification"]
    question: str = Field(min_length=1, max_length=2_048)
    missing_information: Tuple[str, ...] = Field(default_factory=tuple, max_length=16)

    @field_validator("missing_information")
    @classmethod
    def validate_missing_information(
        cls, value: Tuple[str, ...]
    ) -> Tuple[str, ...]:
        if any(not item.strip() for item in value):
            raise ValueError("missing_information entries must not be empty")
        if len(value) != len(set(value)):
            raise ValueError("missing_information must not contain duplicates")
        return value


PlannerOutcome = Annotated[
    Union[PlanningEnvelope, ClarificationRequired],
    Field(discriminator="kind"),
]


class PlannerResult(RootModel[PlannerOutcome]):
    """Typed union of the only two accepted planner outcomes."""

    model_config = ConfigDict(frozen=True)

    @property
    def outcome(self) -> PlannerOutcome:
        return self.root

    @property
    def is_clarification(self) -> bool:
        return isinstance(self.root, ClarificationRequired)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_non_finite_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON value is not allowed: {value}")


def _parse_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite JSON value is not allowed: {value}")
    return parsed


def _copy_json_tree(value: Any) -> Any:
    """Return a defensive plain dict/list copy of an already validated tree."""
    if isinstance(value, dict):
        return {key: _copy_json_tree(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_copy_json_tree(child) for child in value]
    return value


def _copy_and_validate_json_tree(value: Any) -> Any:
    """Validate JSON-compatible data iteratively and return a defensive copy."""

    pending: list[tuple[Any, int]] = [(value, 0)]
    nodes = 0
    while pending:
        current, depth = pending.pop()
        nodes += 1
        if nodes > MAX_PLANNER_JSON_NODES:
            raise ValueError("planner JSON contains too many values")
        if depth > MAX_PLANNER_JSON_DEPTH:
            raise ValueError("planner JSON nesting exceeds the limit")

        if current is None or isinstance(current, (str, int, bool)):
            continue
        if isinstance(current, float):
            if not math.isfinite(current):
                raise ValueError("planner JSON contains a non-finite number")
            continue
        if isinstance(current, dict):
            for key, child in current.items():
                if not isinstance(key, str):
                    raise ValueError("planner JSON object keys must be strings")
                pending.append((child, depth + 1))
            continue
        if isinstance(current, list):
            pending.extend((child, depth + 1) for child in current)
            continue
        raise ValueError("planner JSON contains a non-JSON value")

    return _copy_json_tree(value)


def parse_planner_output(
    output: str,
    *,
    max_chars: int = MAX_PLANNER_OUTPUT_CHARS,
) -> PlannerResult:
    """Parse one complete model response without recovering partial output.

    This function validates only the planner contract and plan structure. It
    does not select tools, validate tool argument schemas, authorize actions,
    create runtime task state, or execute tools.
    """
    if not isinstance(output, str) or not output.strip():
        raise ValueError("planner output must be a non-empty JSON object")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise ValueError("max_chars must be a positive integer")
    if len(output) > max_chars:
        raise ValueError("planner output exceeds the size limit")

    try:
        payload = json.loads(
            output,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
            parse_float=_parse_finite_float,
        )
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ValueError("planner output is not valid strict JSON") from exc

    if not isinstance(payload, dict):
        raise ValueError("planner output must be a JSON object")
    try:
        payload = _copy_and_validate_json_tree(payload)
        return PlannerResult.model_validate(payload)
    except Exception as exc:
        raise ValueError("planner output does not match the strict contract") from exc


def planner_response_format() -> ResponseFormat:
    """Return the engine-native structured-output request for this contract.

    This JSON Schema is a portable request contract, not a guarantee that every
    provider enforces it identically. Because ``PlannerResult`` is a
    discriminated union, the generated schema uses top-level ``oneOf``,
    ``$defs``, and ``discriminator`` without a root ``"type": "object"``, and
    ``tool_arguments`` uses ``additionalProperties: true``:

    - OpenAI: non-strict ``json_schema`` accepts the schema; strict mode does
      not accept top-level ``oneOf``, ``additionalProperties: true``, or
      optional fields omitted from ``required``.
    - Anthropic: tool ``input_schema`` expects a root ``"type": "object"`` and
      rejects top-level ``oneOf``.
    - Gemini: ``response_schema`` has limited support for ``discriminator``,
      ``$defs``, and freeform ``additionalProperties: true``.
    - Ollama: currently sends ``format: "json"`` without enforcing the schema.

    The local strict parser (``parse_planner_output``) remains authoritative
    for all providers. Provider integration is intentionally out of scope for
    this milestone.
    """
    return ResponseFormat(
        type="json_schema",
        schema=PlannerResult.model_json_schema(),
    )


__all__ = [
    "ClarificationRequired",
    "MAX_PLANNER_DEPENDENCY_DEPTH",
    "MAX_PLANNER_OUTPUT_CHARS",
    "MAX_PLANNER_STEPS",
    "MAX_PLANNER_JSON_DEPTH",
    "MAX_PLANNER_JSON_NODES",
    "PlannerRequest",
    "PlannerResult",
    "PlannerStepDraft",
    "PlanningEnvelope",
    "parse_planner_output",
    "planner_response_format",
]
