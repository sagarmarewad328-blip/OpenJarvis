"""Pure-Python JSON Schema subset validator for planner tool arguments.

Covers the schema keywords actually used across OpenJarvis's built-in tools
plus standard string/array length bounds, with zero external dependencies.
Never executes tools and never embeds raw argument values in error messages.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from openjarvis.tasks.planner import (
    MAX_PLANNER_JSON_DEPTH,
    MAX_PLANNER_JSON_NODES,
)

MAX_FREEFORM_OBJECT_KEYS = 64
MAX_FREEFORM_ARRAY_ITEMS = 64
MAX_FREEFORM_STRING_CHARS = 4_096
_MAX_LABEL_CHARS = 64
_ANYOF_WORK_MULTIPLIER = 4

_UNSAFE_LABEL_CHARS = re.compile(r"[^A-Za-z0-9_.\-\[\]$]")

_ALLOWED_SCHEMA_KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "enum",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "items",
        "anyOf",
        "description",
        "default",
        "title",
    }
)
_SUPPORTED_TYPES = frozenset(
    {"null", "boolean", "integer", "number", "string", "array", "object"}
)
_RESERVED_NESTED_KEYS = frozenset({"_taint"})


class ArgumentValidationError(ValueError):
    """Raised when tool arguments violate a tool's JSON Schema or safety bounds."""

    def __init__(self, message: str, *, issues: tuple[str, ...] = ()) -> None:
        self.issues = issues or (message,)
        super().__init__(message)


class _GlobalLimitError(ArgumentValidationError):
    """Internal error that must abort combinator backtracking immediately."""


def _safe_label(value: Any, *, max_len: int = _MAX_LABEL_CHARS) -> str:
    """Sanitize a field name or path token for safe inclusion in error messages."""
    text = str(value)
    cleaned = _UNSAFE_LABEL_CHARS.sub("?", text)
    if len(cleaned) > max_len:
        return f"{cleaned[:max_len]}..."
    return cleaned


def _safe_child_path(parent: str, key: str) -> str:
    return f"{parent}.{_safe_label(key)}"


@dataclass
class _ValidationState:
    max_depth: int
    max_nodes: int
    max_total_nodes: int
    nodes: int = 0
    total_nodes: int = 0
    active_value_ids: set[int] = field(default_factory=set)
    active_schema_ids: set[int] = field(default_factory=set)

    def visit(self, depth: int, path: str) -> None:
        self.nodes += 1
        self.total_nodes += 1
        if self.total_nodes > self.max_total_nodes:
            raise _GlobalLimitError(
                f"{path}: argument validation exceeded global work limit "
                f"({self.max_total_nodes})"
            )
        if self.nodes > self.max_nodes:
            raise ArgumentValidationError(
                f"{path}: argument payload exceeds max node count ({self.max_nodes})"
            )
        if depth > self.max_depth:
            raise ArgumentValidationError(
                f"{path}: argument nesting exceeds max depth ({self.max_depth})"
            )

    def branch_copy(self) -> "_ValidationState":
        return _ValidationState(
            max_depth=self.max_depth,
            max_nodes=self.max_nodes,
            max_total_nodes=self.max_total_nodes,
            nodes=self.nodes,
            total_nodes=self.total_nodes,
            active_value_ids=set(self.active_value_ids),
            active_schema_ids=set(self.active_schema_ids),
        )


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _compare_numbers(left: int | float, right: int | float) -> int:
    """Compare two finite numbers without raising OverflowError on huge ints."""
    try:
        if left < right:
            return -1
        if left > right:
            return 1
        return 0
    except OverflowError:
        # Only possible when comparing a huge int against a float.
        if isinstance(left, int):
            return -1 if left < 0 else 1
        return 1 if right < 0 else -1


def _is_reserved_key(key: str, *, is_root: bool) -> bool:
    if is_root and key.startswith("_"):
        return True
    return (
        key in _RESERVED_NESTED_KEYS
        or key.startswith("_openjarvis_")
        or (key.startswith("__") and key.endswith("__"))
    )


def _json_equal(
    left: Any,
    right: Any,
    *,
    _depth: int = 0,
    _max_depth: int = MAX_PLANNER_JSON_DEPTH,
    _active_left: set[int] | None = None,
    _active_right: set[int] | None = None,
) -> bool:
    """Compare JSON values safely without bool/int conflation or cycles."""
    if _depth > _max_depth:
        raise _GlobalLimitError(
            f"$: comparison nesting exceeds max depth ({_max_depth})"
        )
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if _is_finite_number(left) and _is_finite_number(right):
        return _compare_numbers(left, right) == 0

    active_left = _active_left if _active_left is not None else set()
    active_right = _active_right if _active_right is not None else set()

    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if id(left) in active_left or id(right) in active_right:
            raise _GlobalLimitError("$: cyclic structure detected during enum check")
        if set(left.keys()) != set(right.keys()):
            return False
        active_left.add(id(left))
        active_right.add(id(right))
        try:
            return all(
                _json_equal(
                    left[k],
                    right[k],
                    _depth=_depth + 1,
                    _max_depth=_max_depth,
                    _active_left=active_left,
                    _active_right=active_right,
                )
                for k in left
            )
        finally:
            active_left.discard(id(left))
            active_right.discard(id(right))

    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if id(left) in active_left or id(right) in active_right:
            raise _GlobalLimitError("$: cyclic structure detected during enum check")
        if len(left) != len(right):
            return False
        active_left.add(id(left))
        active_right.add(id(right))
        try:
            return all(
                _json_equal(
                    a,
                    b,
                    _depth=_depth + 1,
                    _max_depth=_max_depth,
                    _active_left=active_left,
                    _active_right=active_right,
                )
                for a, b in zip(left, right)
            )
        finally:
            active_left.discard(id(left))
            active_right.discard(id(right))

    return type(left) is type(right) and left == right


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    return value


def _check_type(value: Any, expected: str, path: str) -> None:
    if expected not in _SUPPORTED_TYPES:
        raise ArgumentValidationError(
            f"{path}: unsupported schema type '{_safe_label(expected)}'"
        )
    if expected == "null":
        ok = value is None
    elif expected == "boolean":
        ok = isinstance(value, bool)
    elif expected == "integer":
        ok = _is_strict_int(value)
    elif expected == "number":
        ok = _is_finite_number(value)
    elif expected == "string":
        ok = isinstance(value, str)
    elif expected == "array":
        ok = isinstance(value, (list, tuple))
    elif expected == "object":
        ok = isinstance(value, Mapping)
    else:
        ok = False
    if not ok:
        raise ArgumentValidationError(f"{path}: expected type '{expected}'")


def _check_schema_keywords(schema: Mapping[str, Any], path: str) -> None:
    unsupported = sorted(
        _safe_label(key) for key in set(schema.keys()) - _ALLOWED_SCHEMA_KEYWORDS
    )
    if unsupported:
        raise ArgumentValidationError(
            f"{path}: unsupported schema keyword(s): {', '.join(unsupported)}"
        )


def _validate_freeform_value(
    value: Any,
    path: str,
    depth: int,
    state: _ValidationState,
    *,
    is_root: bool = False,
) -> None:
    """Validate an unconstrained JSON-compatible value with strict bounds."""
    state.visit(depth, path)
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ArgumentValidationError(f"{path}: non-finite number is not allowed")
        return
    if isinstance(value, str):
        if len(value) > MAX_FREEFORM_STRING_CHARS:
            raise ArgumentValidationError(
                f"{path}: string exceeds max length ({MAX_FREEFORM_STRING_CHARS})"
            )
        return
    if isinstance(value, (list, tuple)):
        obj_id = id(value)
        if obj_id in state.active_value_ids:
            raise _GlobalLimitError(f"{path}: cyclic argument structure is not allowed")
        if len(value) > MAX_FREEFORM_ARRAY_ITEMS:
            raise ArgumentValidationError(
                f"{path}: array exceeds max items ({MAX_FREEFORM_ARRAY_ITEMS})"
            )
        state.active_value_ids.add(obj_id)
        try:
            for index, item in enumerate(value):
                _validate_freeform_value(
                    item, f"{path}[{index}]", depth + 1, state
                )
        finally:
            state.active_value_ids.discard(obj_id)
        return
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in state.active_value_ids:
            raise _GlobalLimitError(f"{path}: cyclic argument structure is not allowed")
        if len(value) > MAX_FREEFORM_OBJECT_KEYS:
            raise ArgumentValidationError(
                f"{path}: object exceeds max keys ({MAX_FREEFORM_OBJECT_KEYS})"
            )
        state.active_value_ids.add(obj_id)
        try:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ArgumentValidationError(
                        f"{path}: object keys must be strings"
                    )
                child_path = _safe_child_path(path, key)
                if _is_reserved_key(key, is_root=is_root):
                    raise ArgumentValidationError(
                        f"{child_path}: reserved key is forbidden"
                    )
                _validate_freeform_value(item, child_path, depth + 1, state)
        finally:
            state.active_value_ids.discard(obj_id)
        return
    raise ArgumentValidationError(f"{path}: non-JSON value is not allowed")


def _validate_enum_structure(
    value: Any,
    path: str,
    depth: int,
    max_depth: int,
    active_ids: set[int],
    max_entries: int,
    entry_count: list[int],
    state: "_ValidationState",
) -> None:
    if depth > max_depth:
        raise _GlobalLimitError(
            f"{path}: schema enum nesting exceeds max depth ({max_depth})"
        )
    entry_count[0] += 1
    state.total_nodes += 1
    if entry_count[0] > max_entries:
        raise _GlobalLimitError(
            f"{path}: schema enum exceeds max entries ({max_entries})"
        )
    if state.total_nodes > state.max_total_nodes:
        raise _GlobalLimitError(
            f"{path}: argument validation exceeded global work limit "
            f"({state.max_total_nodes})"
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise ArgumentValidationError(f"{path}: schema 'enum' contains non-finite number")
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in active_ids:
            raise _GlobalLimitError(f"{path}: cyclic schema enum is not allowed")
        active_ids.add(obj_id)
        try:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ArgumentValidationError(
                        f"{path}: schema 'enum' object keys must be strings"
                    )
                _validate_enum_structure(
                    item,
                    path,
                    depth + 1,
                    max_depth,
                    active_ids,
                    max_entries,
                    entry_count,
                    state,
                )
        finally:
            active_ids.discard(obj_id)
    elif isinstance(value, (list, tuple)):
        obj_id = id(value)
        if obj_id in active_ids:
            raise _GlobalLimitError(f"{path}: cyclic schema enum is not allowed")
        active_ids.add(obj_id)
        try:
            for item in value:
                _validate_enum_structure(
                    item,
                    path,
                    depth + 1,
                    max_depth,
                    active_ids,
                    max_entries,
                    entry_count,
                    state,
                )
        finally:
            active_ids.discard(obj_id)


def _validate_additional_properties(
    value: Mapping[str, Any],
    extra_keys: list[str],
    additional: Any,
    path: str,
    depth: int,
    state: _ValidationState,
    *,
    is_root: bool,
) -> None:
    if additional is False or additional is None:
        if extra_keys:
            first = _safe_label(sorted(extra_keys)[0])
            raise ArgumentValidationError(f"{path}: unexpected field '{first}'")
        return
    if additional is True:
        if len(extra_keys) > MAX_FREEFORM_OBJECT_KEYS:
            raise ArgumentValidationError(
                f"{path}: object exceeds max extra keys ({MAX_FREEFORM_OBJECT_KEYS})"
            )
        for key in extra_keys:
            child_path = _safe_child_path(path, key)
            if _is_reserved_key(key, is_root=is_root):
                raise ArgumentValidationError(
                    f"{child_path}: reserved key is forbidden"
                )
            _validate_freeform_value(value[key], child_path, depth + 1, state)
        return
    if isinstance(additional, Mapping):
        for key in extra_keys:
            child_path = _safe_child_path(path, key)
            if _is_reserved_key(key, is_root=is_root):
                raise ArgumentValidationError(
                    f"{child_path}: reserved key is forbidden"
                )
            _validate_against_schema(
                value[key], additional, child_path, depth + 1, state
            )
        return
    raise ArgumentValidationError(
        f"{path}: schema 'additionalProperties' must be a boolean or object"
    )


def _collect_anyof_properties(
    schema: Mapping[str, Any],
    *,
    active_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Collect properties declared by directly applicable anyOf branches."""
    result: dict[str, Any] = {}
    branches = schema.get("anyOf")
    if not isinstance(branches, (list, tuple)):
        return result
    active = active_ids if active_ids is not None else set()
    schema_id = id(schema)
    if schema_id in active:
        raise _GlobalLimitError("$: cyclic schema definition is not allowed")
    active.add(schema_id)
    try:
        for branch in branches:
            if not isinstance(branch, Mapping):
                continue
            branch_id = id(branch)
            if branch_id in active:
                raise _GlobalLimitError("$: cyclic schema definition is not allowed")
            properties = branch.get("properties")
            if isinstance(properties, Mapping):
                result.update(dict(properties))
            result.update(_collect_anyof_properties(branch, active_ids=active))
    finally:
        active.discard(schema_id)
    return result


def _validate_against_schema(
    value: Any,
    schema: Mapping[str, Any],
    path: str,
    depth: int,
    state: _ValidationState,
    *,
    is_root: bool = False,
    in_combinator: bool = False,
    inherited_properties: Mapping[str, Any] | None = None,
    inherited_additional: Any = None,
    has_inherited_additional: bool = False,
) -> None:
    if not isinstance(schema, Mapping):
        raise ArgumentValidationError(f"{path}: schema must be a JSON object")
    schema_id = id(schema)
    if schema_id in state.active_schema_ids:
        raise _GlobalLimitError(f"{path}: cyclic schema definition is not allowed")

    state.active_schema_ids.add(schema_id)
    try:
        _check_schema_keywords(schema, path)
        if not in_combinator:
            state.visit(depth, path)

        if isinstance(value, float) and not math.isfinite(value):
            raise ArgumentValidationError(f"{path}: non-finite number is not allowed")
        if not (
            value is None
            or isinstance(value, (bool, int, float, str, list, tuple, Mapping))
        ):
            raise ArgumentValidationError(f"{path}: non-JSON value is not allowed")

        expected_type = schema.get("type")
        if expected_type is not None:
            if not isinstance(expected_type, str):
                raise ArgumentValidationError(f"{path}: schema 'type' must be a string")
            _check_type(value, expected_type, path)

        if "enum" in schema:
            enum_values = schema["enum"]
            if not isinstance(enum_values, (list, tuple)) or not enum_values:
                raise ArgumentValidationError(
                    f"{path}: schema 'enum' must be a non-empty list"
                )
            enum_active_ids: set[int] = {id(enum_values)}
            enum_entry_count = [0]
            for candidate in enum_values:
                _validate_enum_structure(
                    candidate,
                    path,
                    depth,
                    state.max_depth,
                    enum_active_ids,
                    state.max_nodes,
                    enum_entry_count,
                    state,
                )
            if not any(
                _json_equal(value, candidate, _max_depth=state.max_depth)
                for candidate in enum_values
            ):
                raise ArgumentValidationError(f"{path}: value is not in allowed enum")

        if "minimum" in schema:
            minimum = schema["minimum"]
            if not _is_finite_number(minimum):
                raise ArgumentValidationError(
                    f"{path}: schema 'minimum' must be a finite number"
                )
            if _is_finite_number(value) and _compare_numbers(value, minimum) < 0:
                raise ArgumentValidationError(
                    f"{path}: value is below minimum ({minimum})"
                )

        if "maximum" in schema:
            maximum = schema["maximum"]
            if not _is_finite_number(maximum):
                raise ArgumentValidationError(
                    f"{path}: schema 'maximum' must be a finite number"
                )
            if _is_finite_number(value) and _compare_numbers(value, maximum) > 0:
                raise ArgumentValidationError(
                    f"{path}: value exceeds maximum ({maximum})"
                )

        if "minLength" in schema:
            min_len = schema["minLength"]
            if not _is_strict_int(min_len) or min_len < 0:
                raise ArgumentValidationError(
                    f"{path}: schema 'minLength' must be a non-negative integer"
                )
            if isinstance(value, str) and len(value) < min_len:
                raise ArgumentValidationError(
                    f"{path}: string length is below minLength ({min_len})"
                )

        if "maxLength" in schema:
            max_len = schema["maxLength"]
            if not _is_strict_int(max_len) or max_len < 0:
                raise ArgumentValidationError(
                    f"{path}: schema 'maxLength' must be a non-negative integer"
                )
            if isinstance(value, str) and len(value) > max_len:
                raise ArgumentValidationError(
                    f"{path}: string length exceeds maxLength ({max_len})"
                )

        if "minItems" in schema:
            min_items = schema["minItems"]
            if not _is_strict_int(min_items) or min_items < 0:
                raise ArgumentValidationError(
                    f"{path}: schema 'minItems' must be a non-negative integer"
                )
            if isinstance(value, (list, tuple)) and len(value) < min_items:
                raise ArgumentValidationError(
                    f"{path}: array length is below minItems ({min_items})"
                )

        if "maxItems" in schema:
            max_items = schema["maxItems"]
            if not _is_strict_int(max_items) or max_items < 0:
                raise ArgumentValidationError(
                    f"{path}: schema 'maxItems' must be a non-negative integer"
                )
            if isinstance(value, (list, tuple)) and len(value) > max_items:
                raise ArgumentValidationError(
                    f"{path}: array length exceeds maxItems ({max_items})"
                )

        if isinstance(value, (list, tuple)):
            value_id = id(value)
            if value_id in state.active_value_ids:
                raise _GlobalLimitError(
                    f"{path}: cyclic argument structure is not allowed"
                )
            items_schema = schema.get("items")
            state.active_value_ids.add(value_id)
            try:
                if items_schema is not None:
                    if not isinstance(items_schema, Mapping):
                        raise ArgumentValidationError(
                            f"{path}: schema 'items' must be a JSON object"
                        )
                    for index, item in enumerate(value):
                        _validate_against_schema(
                            item, items_schema, f"{path}[{index}]", depth + 1, state
                        )
                elif expected_type == "array":
                    if len(value) > MAX_FREEFORM_ARRAY_ITEMS:
                        raise ArgumentValidationError(
                            f"{path}: array exceeds max items "
                            f"({MAX_FREEFORM_ARRAY_ITEMS})"
                        )
                    for index, item in enumerate(value):
                        _validate_freeform_value(
                            item, f"{path}[{index}]", depth + 1, state
                        )
            finally:
                state.active_value_ids.discard(value_id)

        own_properties = schema.get("properties")
        has_own_properties = isinstance(own_properties, Mapping)
        if own_properties is not None and not has_own_properties:
            raise ArgumentValidationError(
                f"{path}: schema 'properties' must be a JSON object"
            )
        has_own_additional = "additionalProperties" in schema
        own_additional = schema.get("additionalProperties")

        if isinstance(value, Mapping):
            value_id = id(value)
            if not in_combinator and value_id in state.active_value_ids:
                raise _GlobalLimitError(
                    f"{path}: cyclic argument structure is not allowed"
                )

            if not in_combinator:
                state.active_value_ids.add(value_id)
            try:
                for key in value:
                    if not isinstance(key, str):
                        raise ArgumentValidationError(
                            f"{path}: object keys must be strings"
                        )
                    if _is_reserved_key(key, is_root=is_root):
                        child_path = _safe_child_path(path, key)
                        raise ArgumentValidationError(
                            f"{child_path}: reserved key is forbidden"
                        )

                required = schema.get("required")
                if required is not None:
                    if not isinstance(required, (list, tuple)) or any(
                        not isinstance(field, str) for field in required
                    ):
                        raise ArgumentValidationError(
                            f"{path}: schema 'required' must be a list of strings"
                        )
                    for field in required:
                        if field not in value:
                            raise ArgumentValidationError(
                                f"{path}: missing required field "
                                f"'{_safe_label(field)}'"
                            )

                if has_own_properties:
                    for key, item in value.items():
                        if key in own_properties:
                            _validate_against_schema(
                                item,
                                own_properties[key],
                                _safe_child_path(path, key),
                                depth + 1,
                                state,
                            )

                # Enforce additionalProperties both on normal objects and inside
                # every anyOf branch. Branch properties are merged with applicable
                # parent properties, and both parent and branch additionalProperties
                # constraints remain in effect.
                if in_combinator:
                    effective_props = dict(inherited_properties or {})
                    if has_own_properties:
                        effective_props.update(dict(own_properties))
                    extra_keys = [
                        key for key in value if key not in effective_props
                    ]

                    if has_inherited_additional:
                        _validate_additional_properties(
                            value,
                            extra_keys,
                            inherited_additional,
                            path,
                            depth,
                            state,
                            is_root=is_root,
                        )
                    if has_own_additional:
                        _validate_additional_properties(
                            value,
                            extra_keys,
                            own_additional,
                            path,
                            depth,
                            state,
                            is_root=is_root,
                        )
                    if not has_inherited_additional and not has_own_additional:
                        _validate_additional_properties(
                            value,
                            extra_keys,
                            None,
                            path,
                            depth,
                            state,
                            is_root=is_root,
                        )
                elif has_own_properties or has_own_additional:
                    effective_props = dict(own_properties) if has_own_properties else {}
                    if "anyOf" in schema:
                        effective_props.update(_collect_anyof_properties(schema))
                    extra_keys = [key for key in value if key not in effective_props]
                    _validate_additional_properties(
                        value,
                        extra_keys,
                        own_additional,
                        path,
                        depth,
                        state,
                        is_root=is_root,
                    )
                elif expected_type == "object" and "anyOf" not in schema:
                    if len(value) > MAX_FREEFORM_OBJECT_KEYS:
                        raise ArgumentValidationError(
                            f"{path}: object exceeds max keys "
                            f"({MAX_FREEFORM_OBJECT_KEYS})"
                        )
                    for key, item in value.items():
                        _validate_freeform_value(
                            item, _safe_child_path(path, key), depth + 1, state
                        )
                elif in_combinator and "anyOf" not in schema:
                    if len(value) > MAX_FREEFORM_OBJECT_KEYS:
                        raise ArgumentValidationError(
                            f"{path}: object exceeds max keys "
                            f"({MAX_FREEFORM_OBJECT_KEYS})"
                        )
                    for key, item in value.items():
                        _validate_freeform_value(
                            item, _safe_child_path(path, key), depth + 1, state
                        )
            finally:
                if not in_combinator:
                    state.active_value_ids.discard(value_id)

        if "anyOf" in schema:
            branches = schema["anyOf"]
            if not isinstance(branches, (list, tuple)) or not branches:
                raise ArgumentValidationError(
                    f"{path}: schema 'anyOf' must be a non-empty list"
                )
            matched = False
            matched_nodes = state.nodes
            for branch in branches:
                branch_state = state.branch_copy()
                branch_state.total_nodes += 1
                if branch_state.total_nodes > branch_state.max_total_nodes:
                    state.total_nodes = branch_state.total_nodes
                    raise _GlobalLimitError(
                        f"{path}: argument validation exceeded global work limit "
                        f"({branch_state.max_total_nodes})"
                    )
                try:
                    _validate_against_schema(
                        value,
                        branch,
                        path,
                        depth,
                        branch_state,
                        is_root=is_root,
                        in_combinator=True,
                        inherited_properties=(
                            own_properties
                            if has_own_properties
                            else inherited_properties
                        ),
                        inherited_additional=(
                            own_additional
                            if has_own_additional
                            else inherited_additional
                        ),
                        has_inherited_additional=(
                            has_own_additional or has_inherited_additional
                        ),
                    )
                except _GlobalLimitError:
                    state.total_nodes = branch_state.total_nodes
                    raise
                except ArgumentValidationError:
                    state.total_nodes = branch_state.total_nodes
                    continue
                state.total_nodes = branch_state.total_nodes
                matched_nodes = max(matched_nodes, branch_state.nodes)
                matched = True
                break
            if not matched:
                raise ArgumentValidationError(
                    f"{path}: value does not satisfy any allowed 'anyOf' branch"
                )
            state.nodes = matched_nodes
    finally:
        state.active_schema_ids.discard(schema_id)


def validate_tool_arguments(
    arguments: Mapping[str, Any],
    schema: Mapping[str, Any],
    *,
    max_depth: int = MAX_PLANNER_JSON_DEPTH,
    max_nodes: int = MAX_PLANNER_JSON_NODES,
) -> Mapping[str, Any]:
    """Validate *arguments* against a tool's JSON Schema and return a frozen copy.

    - Unknown fields are rejected by default even when ``additionalProperties``
      is omitted on an object schema with ``properties`` or inside ``anyOf``.
    - Reserved keys (``_``-prefixed at root; ``_taint``, ``_openjarvis_*``, and
      dunder keys when nested) are rejected even if declared in ``properties``.
    - ``bool`` is rejected where ``integer`` or ``number`` is expected.
    - Non-finite floats (``NaN``, ``Infinity``, ``-Infinity``) are rejected.
    - Huge integers never raise ``OverflowError``.
    - Cyclic arguments, cyclic enums, and cyclic schemas are rejected safely.
    - Node counts are isolated across ``anyOf`` branches under a global work cap.
    - Error messages sanitize field names and never embed raw argument values.
    """
    if not _is_strict_int(max_depth) or max_depth <= 0:
        raise ValueError("max_depth must be a positive integer")
    if not _is_strict_int(max_nodes) or max_nodes <= 0:
        raise ValueError("max_nodes must be a positive integer")
    if not isinstance(schema, Mapping) or schema.get("type") != "object":
        raise ArgumentValidationError(
            "$: tool parameter schema must be an object schema"
        )
    if not isinstance(arguments, Mapping):
        raise ArgumentValidationError("$: tool arguments must be a JSON object")

    state = _ValidationState(
        max_depth=max_depth,
        max_nodes=max_nodes,
        max_total_nodes=max_nodes * _ANYOF_WORK_MULTIPLIER,
    )
    _validate_against_schema(arguments, schema, "$", 0, state, is_root=True)
    return _freeze_value(arguments)


__all__ = [
    "ArgumentValidationError",
    "MAX_FREEFORM_ARRAY_ITEMS",
    "MAX_FREEFORM_OBJECT_KEYS",
    "MAX_FREEFORM_STRING_CHARS",
    "validate_tool_arguments",
]
