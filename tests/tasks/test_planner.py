"""Focused tests for the non-executing typed planner contract."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

import openjarvis.tasks as tasks_pkg
from openjarvis.engine._stubs import ResponseFormat
from openjarvis.tasks.planner import (
    MAX_PLANNER_DEPENDENCY_DEPTH,
    MAX_PLANNER_JSON_DEPTH,
    MAX_PLANNER_JSON_NODES,
    MAX_PLANNER_OUTPUT_CHARS,
    MAX_PLANNER_STEPS,
    ClarificationRequired,
    PlannerRequest,
    PlannerResult,
    PlannerStepDraft,
    PlanningEnvelope,
    parse_planner_output,
    planner_response_format,
)


def _plan_json() -> str:
    return json.dumps(
        {
            "kind": "plan",
            "request_summary": "Read the approved document",
            "steps": [
                {
                    "step_id": "read",
                    "tool_name": "file_read",
                    "tool_arguments": {"path": "approved.txt"},
                    "depends_on": [],
                    "expected_outcome": "Document contents are available",
                }
            ],
        }
    )


def test_planner_request_is_typed_and_rejects_unknown_fields():
    request = PlannerRequest(user_request="Read the document")
    assert request.user_request == "Read the document"
    with pytest.raises(ValidationError):
        PlannerRequest(user_request="Read", status="running")


def test_valid_plan_outcome_is_structural_only():
    result = parse_planner_output(_plan_json())
    assert isinstance(result, PlannerResult)
    assert isinstance(result.outcome, PlanningEnvelope)
    assert result.outcome.steps[0].tool_name == "file_read"
    assert result.outcome.steps[0].tool_arguments == {"path": "approved.txt"}


def test_valid_clarification_outcome():
    result = parse_planner_output(
        json.dumps(
            {
                "kind": "clarification",
                "question": "Which approved document should I read?",
                "missing_information": ["document identifier"],
            }
        )
    )
    assert isinstance(result.outcome, ClarificationRequired)
    assert result.is_clarification is True


@pytest.mark.parametrize(
    "output",
    [
        "",
        "not json",
        "null",
        "[]",
        '{"kind":"plan",',
        '{"kind":"plan","request_summary":"x","steps":[]}',
        '{"kind":"clarification","question":""}',
        '{"kind":"clarification","question":"Need this","steps":[]}',
        '{"kind":"unknown","question":"Need this"}',
    ],
)
def test_malformed_non_object_and_invalid_outcomes_are_rejected(output):
    with pytest.raises(ValueError):
        parse_planner_output(output)


@pytest.mark.parametrize(
    "payload",
    [
        {"request_summary": "x", "steps": []},
        {"kind": "plan", "steps": []},
        {"kind": "plan", "request_summary": "x"},
        {
            "kind": "plan",
            "request_summary": "x",
            "steps": [{"step_id": "s"}],
        },
        {"kind": "clarification"},
    ],
)
def test_missing_required_fields_are_rejected(payload):
    with pytest.raises(ValueError):
        parse_planner_output(json.dumps(payload))


def test_duplicate_keys_are_rejected():
    output = (
        '{"kind":"plan","kind":"clarification",'
        '"question":"Which file?"}'
    )
    with pytest.raises(ValueError, match="strict JSON"):
        parse_planner_output(output)


def test_non_finite_json_values_are_rejected():
    output = (
        '{"kind":"plan","request_summary":"x","steps":[{'
        '"step_id":"s","tool_name":"calculator",'
        '"tool_arguments":{"value":NaN}}]}'
    )
    with pytest.raises(ValueError, match="strict JSON"):
        parse_planner_output(output)


def test_unknown_fields_and_runtime_fields_are_rejected():
    output = json.dumps(
        {
            "kind": "plan",
            "request_summary": "x",
            "status": "completed",
            "steps": [
                {
                    "step_id": "s",
                    "tool_name": "file_read",
                    "tool_arguments": {},
                    "created_at": "2026-01-01T00:00:00Z",
                }
            ],
        }
    )
    with pytest.raises(ValueError):
        parse_planner_output(output)


def test_duplicate_step_ids_unknown_dependencies_and_cycles_are_rejected():
    duplicate_ids = {
        "kind": "plan",
        "request_summary": "x",
        "steps": [
            {"step_id": "s", "tool_name": "a"},
            {"step_id": "s", "tool_name": "b"},
        ],
    }
    unknown_dependency = {
        "kind": "plan",
        "request_summary": "x",
        "steps": [{"step_id": "s", "tool_name": "a", "depends_on": ["missing"]}],
    }
    cycle = {
        "kind": "plan",
        "request_summary": "x",
        "steps": [
            {"step_id": "a", "tool_name": "a", "depends_on": ["b"]},
            {"step_id": "b", "tool_name": "b", "depends_on": ["a"]},
        ],
    }
    for payload in (duplicate_ids, unknown_dependency, cycle):
        with pytest.raises(ValueError):
            parse_planner_output(json.dumps(payload))


def test_oversized_output_is_rejected():
    with pytest.raises(ValueError, match="size limit"):
        parse_planner_output(_plan_json(), max_chars=10)


def test_runtime_fields_are_not_members_of_planner_step_model():
    with pytest.raises(ValidationError):
        PlannerStepDraft(
            step_id="s",
            tool_name="file_read",
            status="running",
        )


def test_response_format_uses_existing_structured_output_contract():
    response_format = planner_response_format()
    assert isinstance(response_format, ResponseFormat)
    assert response_format.type == "json_schema"
    assert isinstance(response_format.schema, dict)
    assert response_format.schema
    doc = planner_response_format.__doc__ or ""
    assert "OpenAI" in doc
    assert "Anthropic" in doc
    assert "Gemini" in doc
    assert "Ollama" in doc


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e309", "-1e309"])
def test_overflowing_and_non_finite_floats_are_rejected(literal):
    output = (
        '{"kind":"plan","request_summary":"x","steps":[{'
        '"step_id":"s","tool_name":"calculator",'
        f'"tool_arguments":{{"value":{literal}}}}}]}}'
    )
    with pytest.raises(ValueError, match="strict JSON"):
        parse_planner_output(output)


@pytest.mark.parametrize("bad_value", [float("inf"), float("-inf"), float("nan")])
def test_direct_model_rejects_non_finite_floats(bad_value):
    with pytest.raises(ValidationError):
        PlannerStepDraft(
            step_id="s",
            tool_name="calculator",
            tool_arguments={"value": bad_value},
        )


def test_deeply_nested_tool_arguments_are_rejected_and_bounded_json_serializes():
    nested = "[" * (MAX_PLANNER_JSON_DEPTH + 1) + "1" + "]" * (MAX_PLANNER_JSON_DEPTH + 1)
    output = (
        '{"kind":"plan","request_summary":"x","steps":[{'
        '"step_id":"s","tool_name":"t",'
        f'"tool_arguments":{{"a":{nested}}}}}]}}'
    )
    with pytest.raises(ValueError, match="strict contract"):
        parse_planner_output(output)

    deep_dict: dict = {"v": 1}
    for _ in range(MAX_PLANNER_JSON_DEPTH + 1):
        deep_dict = {"a": deep_dict}
    with pytest.raises(ValidationError, match="nesting"):
        PlannerStepDraft(step_id="s", tool_name="t", tool_arguments=deep_dict)

    valid = parse_planner_output(_plan_json())
    assert json.loads(valid.model_dump_json())["kind"] == "plan"


def test_excessive_json_nodes_are_rejected_in_parser_and_direct_model():
    wide = [1] * (MAX_PLANNER_JSON_NODES + 1)
    with pytest.raises(ValidationError, match="too many values"):
        PlannerStepDraft(step_id="s", tool_name="t", tool_arguments={"items": wide})

    compact = "[" + ",".join("1" for _ in range(MAX_PLANNER_JSON_NODES + 1)) + "]"
    output = (
        '{"kind":"plan","request_summary":"x","steps":[{'
        '"step_id":"s","tool_name":"t",'
        f'"tool_arguments":{{"a":{compact}}}}}]}}'
    )
    with pytest.raises(ValueError, match="strict contract"):
        parse_planner_output(output)


def test_direct_model_rejects_circular_and_non_json_tool_arguments():
    circular: dict = {}
    circular["self"] = circular
    with pytest.raises(ValidationError, match="nesting"):
        PlannerStepDraft(step_id="s", tool_name="t", tool_arguments=circular)

    with pytest.raises(ValidationError, match="non-JSON"):
        PlannerStepDraft(step_id="s", tool_name="t", tool_arguments={"x": object()})

    with pytest.raises(ValidationError, match="keys must be strings"):
        PlannerStepDraft(step_id="s", tool_name="t", tool_arguments={1: "a"})


def test_planner_contracts_and_nested_arguments_are_immutable():
    raw_args = {"path": "approved.txt", "nested": {"k": "v"}, "items": [1, 2]}
    req = PlannerRequest(user_request="Read")
    with pytest.raises(ValidationError):
        req.user_request = "Changed"

    draft = PlannerStepDraft(
        step_id="s",
        tool_name="file_read",
        tool_arguments=raw_args,
    )
    raw_args["path"] = "mutated.txt"
    raw_args["nested"]["k"] = "mutated"
    raw_args["items"].append(3)
    assert draft.tool_arguments["path"] == "approved.txt"
    assert draft.tool_arguments["nested"]["k"] == "v"
    assert draft.tool_arguments["items"] == (1, 2)

    with pytest.raises(ValidationError):
        draft.tool_name = "shell_exec"
    with pytest.raises(TypeError):
        draft.tool_arguments["path"] = "evil.txt"
    with pytest.raises(TypeError):
        draft.tool_arguments["nested"]["k"] = "evil"
    with pytest.raises(AttributeError):
        draft.tool_arguments["items"].append(9)

    # Serialization produces plain mutable JSON structures and round-trips cleanly.
    dumped = draft.model_dump()
    assert isinstance(dumped["tool_arguments"], dict)
    assert isinstance(dumped["tool_arguments"]["nested"], dict)
    assert isinstance(dumped["tool_arguments"]["items"], list)
    round_tripped = PlannerStepDraft.model_validate(dumped)
    assert round_tripped.model_dump() == dumped

    result = parse_planner_output(
        json.dumps(
            {
                "kind": "plan",
                "request_summary": "Read file",
                "steps": [
                    {
                        "step_id": "s",
                        "tool_name": "file_read",
                        "tool_arguments": {"nested": {"items": [1, 2]}},
                    }
                ],
            }
        )
    )
    with pytest.raises(ValidationError):
        result.root = ClarificationRequired(kind="clarification", question="q")
    with pytest.raises(ValidationError):
        result.outcome.request_summary = "tampered"
    with pytest.raises(TypeError):
        result.outcome.steps[0].tool_arguments["nested"]["items"] = []

    clarification = ClarificationRequired(kind="clarification", question="Which?")
    with pytest.raises(ValidationError):
        clarification.question = "Changed?"


def test_default_tool_arguments_are_immutable():
    draft = PlannerStepDraft(step_id="s", tool_name="file_read")
    with pytest.raises(TypeError):
        draft.tool_arguments["x"] = 1


def test_whitespace_only_required_strings_are_rejected():
    with pytest.raises(ValidationError):
        PlannerRequest(user_request="   \t\n  ")
    with pytest.raises(ValidationError):
        PlannerStepDraft(step_id="   ", tool_name="file_read")
    with pytest.raises(ValidationError):
        PlannerStepDraft(step_id="s", tool_name="   ")
    with pytest.raises(ValidationError):
        PlanningEnvelope(
            kind="plan",
            request_summary="   ",
            steps=[PlannerStepDraft(step_id="s", tool_name="file_read")],
        )
    with pytest.raises(ValidationError):
        ClarificationRequired(kind="clarification", question="   ")
    with pytest.raises(ValidationError):
        ClarificationRequired(
            kind="clarification",
            question="Which file?",
            missing_information=("   ",),
        )


@pytest.mark.parametrize("bad_max_chars", [True, False, 0, -5, 10.5, "10"])
def test_invalid_max_chars_values_are_rejected(bad_max_chars):
    with pytest.raises(ValueError, match="positive integer"):
        parse_planner_output(_plan_json(), max_chars=bad_max_chars)


@pytest.mark.parametrize("reverse", [False, True])
def test_dependency_depth_limit_is_enforced_regardless_of_step_order(reverse):
    def build_steps(count: int) -> list[dict]:
        steps = [
            {
                "step_id": f"s{i}",
                "tool_name": "file_read",
                "depends_on": [f"s{i - 1}"] if i > 0 else [],
            }
            for i in range(count)
        ]
        return list(reversed(steps)) if reverse else steps

    allowed = {
        "kind": "plan",
        "request_summary": "depth boundary",
        "steps": build_steps(MAX_PLANNER_DEPENDENCY_DEPTH),
    }
    parsed = parse_planner_output(json.dumps(allowed))
    assert len(parsed.outcome.steps) == MAX_PLANNER_DEPENDENCY_DEPTH

    too_deep = {
        "kind": "plan",
        "request_summary": "too deep",
        "steps": build_steps(MAX_PLANNER_DEPENDENCY_DEPTH + 1),
    }
    with pytest.raises(ValueError, match="strict contract"):
        parse_planner_output(json.dumps(too_deep))


def test_public_planner_constants_are_exported_from_tasks_package():
    expected = {
        "MAX_PLANNER_DEPENDENCY_DEPTH": MAX_PLANNER_DEPENDENCY_DEPTH,
        "MAX_PLANNER_JSON_DEPTH": MAX_PLANNER_JSON_DEPTH,
        "MAX_PLANNER_JSON_NODES": MAX_PLANNER_JSON_NODES,
        "MAX_PLANNER_OUTPUT_CHARS": MAX_PLANNER_OUTPUT_CHARS,
        "MAX_PLANNER_STEPS": MAX_PLANNER_STEPS,
    }
    for name, value in expected.items():
        assert name in tasks_pkg.__all__
        assert getattr(tasks_pkg, name) == value
