"""Focused positive, negative, boundary, and security tests for Task 3.2.2."""

from __future__ import annotations

import pytest

import openjarvis.tasks as tasks_pkg
from openjarvis.agents.tool_resolver import ResolvedAgentTools, ensure_registries_populated
from openjarvis.core.registry import ToolRegistry
from openjarvis.tasks.argument_validator import (
    MAX_FREEFORM_ARRAY_ITEMS,
    MAX_FREEFORM_OBJECT_KEYS,
    MAX_FREEFORM_STRING_CHARS,
    ArgumentValidationError,
    validate_tool_arguments,
)
from openjarvis.tasks.planner import MAX_PLANNER_JSON_NODES
from openjarvis.tasks.tool_catalog import build_tool_catalog
from openjarvis.tools.apply_patch import ApplyPatchTool
from openjarvis.tools.browser import BrowserScreenshotTool
from openjarvis.tools.file_read import FileReadTool
from openjarvis.tools.file_write import FileWriteTool


def _all_builtin_catalog():
    ensure_registries_populated()
    overrides = {
        "file_read": lambda: FileReadTool(allowed_dirs=["/tmp"]),
        "file_write": lambda: FileWriteTool(allowed_dirs=["/tmp"]),
        "apply_patch": lambda: ApplyPatchTool(allowed_dirs=["/tmp"]),
        "browser_screenshot": lambda: BrowserScreenshotTool(allowed_dirs=["/tmp"]),
    }
    instances = [
        overrides[name]() if name in overrides else ToolRegistry.get(name)()
        for name in sorted(ToolRegistry.keys())
    ]
    return build_tool_catalog(ResolvedAgentTools(instances=instances))


def test_all_56_builtin_schemas_are_supported_by_validator():
    catalog = _all_builtin_catalog()
    assert len(catalog.names) >= 56

    for entry in catalog.entries.values():
        schema = entry.parameters
        assert schema.get("type") == "object"
        # Build minimal argument dict satisfying required fields / anyOf.
        args: dict = {}
        props = schema.get("properties", {})
        needed = list(schema.get("required", ()))
        if "anyOf" in schema and not needed:
            first_req = schema["anyOf"][0].get("required", ())
            needed.extend(first_req)
        for field in needed:
            ps = props[field]
            if "enum" in ps:
                args[field] = ps["enum"][0]
            elif ps.get("type") == "string":
                args[field] = "ok"
            elif ps.get("type") == "integer":
                args[field] = ps.get("minimum", 1)
            elif ps.get("type") == "number":
                args[field] = ps.get("minimum", 1.0)
            elif ps.get("type") == "boolean":
                args[field] = False
            elif ps.get("type") == "array":
                item_schema = ps.get("items", {})
                args[field] = ["a"] if item_schema.get("type") == "string" else []
            elif ps.get("type") == "object":
                args[field] = {}
        validated = validate_tool_arguments(args, schema)
        with pytest.raises(TypeError):
            validated["injected"] = "x"  # type: ignore[index]


def test_types_required_and_unknown_fields_default_closed():
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "count": {"type": "integer"},
            "score": {"type": "number"},
            "enabled": {"type": "boolean"},
            "tag": {"type": "null"},
        },
        "required": ["name", "count"],
    }
    ok = validate_tool_arguments(
        {"name": "alpha", "count": 3, "score": 1.5, "enabled": True, "tag": None},
        schema,
    )
    assert ok == {
        "name": "alpha",
        "count": 3,
        "score": 1.5,
        "enabled": True,
        "tag": None,
    }

    with pytest.raises(ArgumentValidationError, match="missing required field 'count'"):
        validate_tool_arguments({"name": "alpha"}, schema)

    with pytest.raises(ArgumentValidationError, match="unexpected field 'extra'"):
        validate_tool_arguments({"name": "alpha", "count": 1, "extra": "nope"}, schema)

    with pytest.raises(ArgumentValidationError, match="expected type 'string'"):
        validate_tool_arguments({"name": 123, "count": 1}, schema)

    with pytest.raises(ArgumentValidationError, match="expected type 'integer'"):
        validate_tool_arguments({"name": "a", "count": 1.0}, schema)

    with pytest.raises(ArgumentValidationError, match="expected type 'boolean'"):
        validate_tool_arguments({"name": "a", "count": 1, "enabled": 1}, schema)

    with pytest.raises(ArgumentValidationError, match="expected type 'null'"):
        validate_tool_arguments({"name": "a", "count": 1, "tag": ""}, schema)


@pytest.mark.parametrize("bad_bool", [True, False])
def test_bool_rejected_for_integer_and_number(bad_bool):
    schema = {
        "type": "object",
        "properties": {"i": {"type": "integer"}, "n": {"type": "number"}},
    }
    with pytest.raises(ArgumentValidationError, match="integer"):
        validate_tool_arguments({"i": bad_bool}, schema)
    with pytest.raises(ArgumentValidationError, match="number"):
        validate_tool_arguments({"n": bad_bool}, schema)


@pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_rejected(bad_num):
    typed = {"type": "object", "properties": {"n": {"type": "number"}}}
    with pytest.raises(ArgumentValidationError):
        validate_tool_arguments({"n": bad_num}, typed)

    freeform = {"type": "object", "properties": {"payload": {"type": "object"}}}
    with pytest.raises(ArgumentValidationError, match="non-finite"):
        validate_tool_arguments({"payload": {"nested": bad_num}}, freeform)


def test_enum_is_type_strict():
    schema = {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["read", "write"]},
            "flag": {"enum": [1, 2]},
        },
    }
    assert validate_tool_arguments({"mode": "read", "flag": 1}, schema)["flag"] == 1
    with pytest.raises(ArgumentValidationError, match="enum"):
        validate_tool_arguments({"mode": "delete"}, schema)
    with pytest.raises(ArgumentValidationError, match="enum"):
        validate_tool_arguments({"flag": True}, schema)  # True != 1 in JSON


def test_numeric_string_and_array_bounds():
    schema = {
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            "label": {"type": "string", "minLength": 2, "maxLength": 5},
            "tags": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "minItems": 1,
                "maxItems": 2,
            },
        },
    }
    ok = validate_tool_arguments({"limit": 1, "label": "ab", "tags": ["x"]}, schema)
    assert ok["tags"] == ("x",)

    with pytest.raises(ArgumentValidationError, match="minimum"):
        validate_tool_arguments({"limit": 0}, schema)
    with pytest.raises(ArgumentValidationError, match="maximum"):
        validate_tool_arguments({"limit": 101}, schema)
    with pytest.raises(ArgumentValidationError, match="minLength"):
        validate_tool_arguments({"label": "a"}, schema)
    with pytest.raises(ArgumentValidationError, match="maxLength"):
        validate_tool_arguments({"label": "abcdef"}, schema)
    with pytest.raises(ArgumentValidationError, match="minItems"):
        validate_tool_arguments({"tags": []}, schema)
    with pytest.raises(ArgumentValidationError, match="maxItems"):
        validate_tool_arguments({"tags": ["a", "b", "c"]}, schema)
    with pytest.raises(ArgumentValidationError, match="expected type 'string'"):
        validate_tool_arguments({"tags": [123]}, schema)


def test_anyof_browser_click_pattern_and_unknown_key_rejection():
    catalog = _all_builtin_catalog()
    schema = catalog.get("browser_click").parameters

    assert validate_tool_arguments({"selector": "#submit"}, schema)["selector"] == "#submit"
    assert validate_tool_arguments({"query": "first result"}, schema)["query"] == "first result"

    with pytest.raises(ArgumentValidationError, match="anyOf"):
        validate_tool_arguments({"by_text": True}, schema)
    with pytest.raises(ArgumentValidationError, match="unexpected field"):
        validate_tool_arguments({"selector": "#ok", "invented": 1}, schema)


def test_four_underspecified_builtin_schemas_are_bounded_safely():
    catalog = _all_builtin_catalog()

    # 1. http_request.headers
    headers_schema = catalog.get("http_request").parameters
    assert validate_tool_arguments(
        {"url": "https://example.com", "headers": {"Accept": "application/json"}},
        headers_schema,
    )["headers"] == {"Accept": "application/json"}
    with pytest.raises(ArgumentValidationError, match="max keys"):
        validate_tool_arguments(
            {
                "url": "https://example.com",
                "headers": {f"X-{i}": "v" for i in range(MAX_FREEFORM_OBJECT_KEYS + 1)},
            },
            headers_schema,
        )
    with pytest.raises(ArgumentValidationError, match="reserved key"):
        validate_tool_arguments(
            {"url": "https://example.com", "headers": {"_taint": "x"}},
            headers_schema,
        )

    # 2. kg_add_entity.properties
    kg_schema = catalog.get("kg_add_entity").parameters
    with pytest.raises(ArgumentValidationError, match="max length"):
        validate_tool_arguments(
            {
                "entity_id": "e1",
                "entity_type": "concept",
                "name": "n",
                "properties": {"bio": "a" * (MAX_FREEFORM_STRING_CHARS + 1)},
            },
            kg_schema,
        )

    # 3. queue_action.payload
    queue_schema = catalog.get("queue_action").parameters
    with pytest.raises(ArgumentValidationError, match="non-JSON"):
        validate_tool_arguments(
            {
                "action_type": "notify",
                "description": "d",
                "payload": {"bad": object()},
                "permission_key": "k",
                "tier": "low",
            },
            queue_schema,
        )

    # 4. skill_manage.steps
    skill_schema = catalog.get("skill_manage").parameters
    assert validate_tool_arguments(
        {"action": "create", "steps": [{"tool_name": "file_read"}]},
        skill_schema,
    )["steps"] == ({"tool_name": "file_read"},)
    with pytest.raises(ArgumentValidationError, match="max items"):
        validate_tool_arguments(
            {"action": "create", "steps": [{}] * (MAX_FREEFORM_ARRAY_ITEMS + 1)},
            skill_schema,
        )


def test_depth_node_count_and_additional_properties_modes():
    freeform = {"type": "object", "properties": {"data": {"type": "object"}}}
    deep: dict = {"v": 1}
    for _ in range(10):
        deep = {"n": deep}
    with pytest.raises(ArgumentValidationError, match="max depth"):
        validate_tool_arguments({"data": deep}, freeform, max_depth=5)

    with pytest.raises(ArgumentValidationError, match="max node count"):
        validate_tool_arguments({"data": {"a": 1, "b": 2, "c": 3}}, freeform, max_nodes=3)

    explicit_true = {
        "type": "object",
        "properties": {"x": {"type": "integer"}},
        "additionalProperties": True,
    }
    assert validate_tool_arguments({"x": 1, "extra": "ok"}, explicit_true)["extra"] == "ok"
    with pytest.raises(ArgumentValidationError, match="reserved key"):
        validate_tool_arguments({"x": 1, "_taint": "forge"}, explicit_true)

    explicit_schema = {
        "type": "object",
        "properties": {"x": {"type": "integer"}},
        "additionalProperties": {"type": "string"},
    }
    assert validate_tool_arguments({"x": 1, "extra": "ok"}, explicit_schema)["extra"] == "ok"
    with pytest.raises(ArgumentValidationError, match="expected type 'string'"):
        validate_tool_arguments({"x": 1, "extra": 42}, explicit_schema)


def test_error_messages_do_not_leak_secret_argument_values():
    schema = {
        "type": "object",
        "properties": {"token": {"type": "integer"}},
        "required": ["token"],
    }
    secret = "sk-do-not-leak-this-secret-value"
    with pytest.raises(ArgumentValidationError) as exc_info:
        validate_tool_arguments({"token": secret}, schema)
    assert secret not in str(exc_info.value)


def test_unsupported_schema_keywords_and_invalid_bounds_fail_closed():
    with pytest.raises(ArgumentValidationError, match="unsupported schema keyword"):
        validate_tool_arguments({}, {"type": "object", "oneOf": [{}]})
    with pytest.raises(ArgumentValidationError, match="object schema"):
        validate_tool_arguments({}, {})
    with pytest.raises(ArgumentValidationError, match="JSON object"):
        validate_tool_arguments(["not-object"], {"type": "object"})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive integer"):
        validate_tool_arguments({}, {"type": "object"}, max_depth=True)  # type: ignore[arg-type]


def test_public_validator_exports():
    for name in (
        "ArgumentValidationError",
        "MAX_FREEFORM_ARRAY_ITEMS",
        "MAX_FREEFORM_OBJECT_KEYS",
        "MAX_FREEFORM_STRING_CHARS",
        "validate_tool_arguments",
    ):
        assert name in tasks_pkg.__all__
        assert hasattr(tasks_pkg, name)


def test_anyof_enforces_additional_properties_inside_every_branch():
    variant_schema = {
        "type": "object",
        "anyOf": [
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "required": ["a"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {"b": {"type": "integer"}},
                "required": ["b"],
                "additionalProperties": False,
            },
        ],
    }
    assert validate_tool_arguments({"a": "ok"}, variant_schema)["a"] == "ok"
    assert validate_tool_arguments({"b": 7}, variant_schema)["b"] == 7

    with pytest.raises(ArgumentValidationError, match="anyOf"):
        validate_tool_arguments({"a": "ok", "b": 7}, variant_schema)
    with pytest.raises(ArgumentValidationError, match="anyOf"):
        validate_tool_arguments({"a": "ok", "extra": 1}, variant_schema)

    # Also default-closed inside a branch that omits additionalProperties.
    implicit_closed_branch = {
        "type": "object",
        "anyOf": [
            {"properties": {"a": {"type": "string"}}},
            {"properties": {"b": {"type": "integer"}}},
        ],
    }
    with pytest.raises(ArgumentValidationError, match="anyOf"):
        validate_tool_arguments({"a": "ok", "extra": 1}, implicit_closed_branch)


def test_anyof_merges_parent_and_branch_properties_for_additional_properties():
    schema = {
        "type": "object",
        "properties": {"outer": {"type": "string"}},
        "required": ["outer"],
        "additionalProperties": False,
        "anyOf": [
            {
                "properties": {"branch_a": {"type": "integer"}},
                "required": ["branch_a"],
            },
            {
                "properties": {"branch_b": {"type": "boolean"}},
                "required": ["branch_b"],
            },
        ],
    }

    assert validate_tool_arguments(
        {"outer": "ok", "branch_a": 1}, schema
    )["branch_a"] == 1
    assert validate_tool_arguments(
        {"outer": "ok", "branch_b": True}, schema
    )["branch_b"] is True

    with pytest.raises(ArgumentValidationError, match="unexpected field"):
        validate_tool_arguments(
            {"outer": "ok", "branch_a": 1, "extra": 1}, schema
        )

    branch_relaxes_parent = {
        "type": "object",
        "properties": {"outer": {"type": "string"}},
        "additionalProperties": False,
        "anyOf": [
            {
                "properties": {"branch": {"type": "integer"}},
                "required": ["branch"],
                "additionalProperties": True,
            }
        ],
    }
    with pytest.raises(ArgumentValidationError, match="unexpected field"):
        validate_tool_arguments(
            {"outer": "ok", "branch": 1, "extra": 1},
            branch_relaxes_parent,
        )


def test_oversized_enum_structures_are_rejected():
    oversized_enum = list(range(MAX_PLANNER_JSON_NODES + 1))
    schema = {
        "type": "object",
        "properties": {"value": {"enum": oversized_enum}},
    }
    with pytest.raises(ArgumentValidationError, match="enum"):
        validate_tool_arguments({"value": 1}, schema)


def test_reserved_keys_rejected_even_when_declared_in_properties():
    root_schema = {
        "type": "object",
        "properties": {"_taint": {"type": "string"}, "ok": {"type": "string"}},
    }
    with pytest.raises(ArgumentValidationError, match="reserved key"):
        validate_tool_arguments({"_taint": "forge"}, root_schema)
    assert validate_tool_arguments({"ok": "fine"}, root_schema)["ok"] == "fine"

    nested_schema = {
        "type": "object",
        "properties": {
            "meta": {
                "type": "object",
                "properties": {
                    "_taint": {"type": "string"},
                    "_openjarvis_internal": {"type": "string"},
                    "__proto__": {"type": "string"},
                },
            }
        },
    }
    for key in ("_taint", "_openjarvis_internal", "__proto__"):
        with pytest.raises(ArgumentValidationError, match="reserved key"):
            validate_tool_arguments({"meta": {key: "bad"}}, nested_schema)


def test_huge_integers_do_not_raise_overflow_error():
    huge_pos = 10**400
    huge_neg = -(10**400)
    schema = {
        "type": "object",
        "properties": {
            "n": {"type": "number", "minimum": 0.5, "maximum": 1e308},
            "e": {"enum": [1.0, 2.0]},
        },
    }
    with pytest.raises(ArgumentValidationError, match="maximum"):
        validate_tool_arguments({"n": huge_pos}, schema)
    with pytest.raises(ArgumentValidationError, match="minimum"):
        validate_tool_arguments({"n": huge_neg}, schema)
    with pytest.raises(ArgumentValidationError, match="enum"):
        validate_tool_arguments({"e": huge_pos}, schema)
    assert validate_tool_arguments({"n": 100.0}, schema)["n"] == 100.0


def test_cyclic_arguments_enums_and_schemas_fail_safely():
    # Cyclic freeform argument dict.
    cyc_arg: dict = {}
    cyc_arg["self"] = cyc_arg
    freeform_schema = {"type": "object", "properties": {"p": {"type": "object"}}}
    with pytest.raises(ArgumentValidationError, match="cyclic"):
        validate_tool_arguments({"p": cyc_arg}, freeform_schema)

    # Cyclic argument list.
    cyc_list: list = []
    cyc_list.append(cyc_list)
    arr_schema = {"type": "object", "properties": {"a": {"type": "array"}}}
    with pytest.raises(ArgumentValidationError, match="cyclic"):
        validate_tool_arguments({"a": cyc_list}, arr_schema)

    # Cyclic enum in schema.
    cyc_enum_item: list = []
    cyc_enum_item.append(cyc_enum_item)
    enum_schema = {"type": "object", "properties": {"x": {"enum": [cyc_enum_item]}}}
    with pytest.raises(ArgumentValidationError, match="cyclic"):
        validate_tool_arguments({"x": []}, enum_schema)

    # Cyclic schema definition.
    cyc_schema: dict = {"type": "object", "properties": {}}
    cyc_schema["properties"]["next"] = cyc_schema
    with pytest.raises(ArgumentValidationError, match="cyclic"):
        validate_tool_arguments({"next": {}}, cyc_schema)


def test_anyof_isolates_branch_node_counts_with_global_limit():
    # Failed earlier branches must not consume the matching branch's node budget.
    schema = {
        "type": "object",
        "anyOf": [
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "required": ["a"],
            },
            {
                "type": "object",
                "properties": {"b": {"type": "string"}},
                "required": ["b"],
            },
            {
                "type": "object",
                "properties": {"items": {"type": "array", "items": {"type": "integer"}}},
                "required": ["items"],
            },
        ],
    }
    # root(1) + items(2) + 3 ints(3,4,5) = 5 nodes; fails branches 1 & 2 first.
    validated = validate_tool_arguments({"items": [1, 2, 3]}, schema, max_nodes=5)
    assert validated["items"] == (1, 2, 3)

    # Pathological many-branch failure still hits the global work limit.
    many_branches = {
        "type": "object",
        "anyOf": [
            {
                "type": "object",
                "properties": {f"k{i}": {"type": "string"}},
                "required": [f"k{i}"],
            }
            for i in range(20)
        ],
    }
    with pytest.raises(ArgumentValidationError, match="global work limit"):
        validate_tool_arguments({"other": {"a": 1, "b": 2}}, many_branches, max_nodes=3)


def test_error_messages_sanitize_attacker_controlled_field_names():
    malicious_key = "bad\nFAKE\r\x1b[31mKEY_" + ("X" * 100)
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "string"}},
    }
    with pytest.raises(ArgumentValidationError) as exc_info:
        validate_tool_arguments({malicious_key: "secret-val"}, schema)
    message = str(exc_info.value)
    assert "\n" not in message
    assert "\r" not in message
    assert "\x1b" not in message
    assert "secret-val" not in message
    assert "..." in message


def test_collect_anyof_properties_rejects_cycles_and_allows_shared_schemas():
    # Self-referential anyOf cycle inside schema with own properties.
    self_cycle: dict = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
    }
    self_cycle["anyOf"] = [self_cycle]
    with pytest.raises(ArgumentValidationError, match="cyclic"):
        validate_tool_arguments({"a": "ok"}, self_cycle)

    # Mutual anyOf cycle (branch A -> branch B -> branch A).
    branch_a: dict = {"properties": {"a": {"type": "string"}}}
    branch_b: dict = {"properties": {"b": {"type": "string"}}, "anyOf": [branch_a]}
    branch_a["anyOf"] = [branch_b]
    mutual_schema = {
        "type": "object",
        "properties": {"root": {"type": "string"}},
        "anyOf": [branch_a],
    }
    with pytest.raises(ArgumentValidationError, match="cyclic"):
        validate_tool_arguments({"root": "ok"}, mutual_schema)

    # Non-cyclic shared schema reference must remain valid.
    shared_branch = {
        "properties": {"x": {"type": "string"}},
        "required": ["x"],
    }
    shared_schema = {
        "type": "object",
        "properties": {"flag": {"type": "boolean"}},
        "anyOf": [shared_branch, shared_branch],
    }
    result = validate_tool_arguments({"flag": True, "x": "ok"}, shared_schema)
    assert result == {"flag": True, "x": "ok"}


def test_enum_entry_count_accepts_exact_max_nodes_and_rejects_plus_one():
    exact_schema = {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": ["a", "b", "c"]}},
    }
    assert validate_tool_arguments({"choice": "b"}, exact_schema, max_nodes=3)["choice"] == "b"

    over_schema = {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": ["a", "b", "c", "d"]}},
    }
    with pytest.raises(ArgumentValidationError, match="enum exceeds max entries"):
        validate_tool_arguments({"choice": "b"}, over_schema, max_nodes=3)

    # Self-referential enum list itself is also rejected as cyclic.
    cyclic_enum: list = []
    cyclic_enum.append(cyclic_enum)
    cyclic_enum_schema = {
        "type": "object",
        "properties": {"choice": {"enum": cyclic_enum}},
    }
    with pytest.raises(ArgumentValidationError, match="cyclic"):
        validate_tool_arguments({"choice": []}, cyclic_enum_schema, max_nodes=5)


