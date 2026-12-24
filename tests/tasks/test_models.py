"""Focused tests for Phase 2 task models and lifecycle transitions."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from openjarvis.tasks import (
    StepStatus,
    Task,
    TaskPlan,
    TaskStatus,
    TaskStep,
)


def _task(*steps: TaskStep) -> Task:
    return Task(
        user_request="Organize the approved documents",
        plan=TaskPlan(steps=list(steps)),
    )


def test_ids_and_timestamps_are_unique_and_utc():
    first = _task(TaskStep(tool_name="file_read"))
    second = _task(TaskStep(tool_name="file_read"))
    assert first.task_id != second.task_id
    assert first.plan.steps[0].step_id != second.plan.steps[0].step_id
    assert first.created_at.tzinfo is not None
    assert first.updated_at.tzinfo is not None


def test_valid_task_and_step_transitions():
    step = TaskStep(tool_name="file_read")
    task = _task(step)
    task.transition(TaskStatus.PLANNING)
    task.transition(TaskStatus.RUNNING)
    task.transition_step(step.step_id, StepStatus.RUNNING)
    task.transition_step(step.step_id, StepStatus.SUCCEEDED)
    task.transition(TaskStatus.VERIFYING)
    task.verification_status = "passed"
    task.transition(TaskStatus.COMPLETED)
    assert task.status is TaskStatus.COMPLETED


def test_completion_requires_passed_verification():
    step = TaskStep(tool_name="file_read")
    task = _task(step)
    task.transition(TaskStatus.PLANNING)
    task.transition(TaskStatus.RUNNING)
    task.transition_step(step.step_id, StepStatus.RUNNING)
    task.transition_step(step.step_id, StepStatus.SUCCEEDED)
    task.transition(TaskStatus.VERIFYING)
    with pytest.raises(ValueError, match="verification passes"):
        task.transition(TaskStatus.COMPLETED)

    task.verification_status = "passed"
    task.transition(TaskStatus.COMPLETED)
    assert task.status is TaskStatus.COMPLETED


def test_invalid_transitions_are_rejected_and_terminal_states_stay_terminal():
    task = _task(TaskStep(tool_name="file_read"))
    with pytest.raises(ValueError, match="Invalid task transition"):
        task.transition(TaskStatus.COMPLETED)

    task.transition(TaskStatus.CANCELLED)
    with pytest.raises(ValueError, match="Invalid task transition"):
        task.transition(TaskStatus.RUNNING)


def test_direct_assignment_cannot_reopen_completed_or_cancelled_tasks():
    completed = _task(TaskStep(tool_name="file_read"))
    completed.transition(TaskStatus.PLANNING)
    completed.transition(TaskStatus.RUNNING)
    completed.transition_step(completed.plan.steps[0].step_id, StepStatus.RUNNING)
    completed.transition_step(completed.plan.steps[0].step_id, StepStatus.SUCCEEDED)
    completed.transition(TaskStatus.VERIFYING)
    completed.verification_status = "passed"
    completed.transition(TaskStatus.COMPLETED)
    with pytest.raises(ValueError, match="Invalid task transition"):
        completed.status = TaskStatus.RUNNING

    cancelled = _task(TaskStep(tool_name="file_read"))
    cancelled.transition(TaskStatus.CANCELLED)
    with pytest.raises(ValueError, match="Invalid task transition"):
        cancelled.status = TaskStatus.RUNNING


def test_direct_assignment_cannot_bypass_step_transitions():
    step = TaskStep(tool_name="file_read")
    with pytest.raises(ValueError, match="Invalid step transition"):
        step.status = StepStatus.SUCCEEDED


def test_valid_transitions_update_timestamps():
    task = _task(TaskStep(tool_name="file_read"))
    before = task.updated_at
    task.transition(TaskStatus.PLANNING)
    assert task.updated_at >= before
    step = task.plan.steps[0]
    step_before = step.updated_at
    task.transition_step(step.step_id, StepStatus.SKIPPED)
    assert step.updated_at >= step_before
    assert task.updated_at >= before


def test_step_dependencies_must_exist_and_be_acyclic():
    with pytest.raises(ValidationError, match="unknown steps"):
        TaskPlan(
            steps=[TaskStep(step_id="a", tool_name="file_read", depends_on=["missing"])]
        )

    with pytest.raises(ValidationError, match="acyclic"):
        TaskPlan(
            steps=[
                TaskStep(step_id="a", tool_name="file_read", depends_on=["b"]),
                TaskStep(step_id="b", tool_name="file_read", depends_on=["a"]),
            ]
        )


def test_task_plan_steps_cannot_be_mutated_after_validation():
    first = TaskStep(tool_name="file_read")
    task = _task(first)

    with pytest.raises(AttributeError):
        task.plan.steps.append(TaskStep(tool_name="file_read"))
    with pytest.raises(TypeError):
        task.plan.steps[0] = TaskStep(tool_name="file_write")
    with pytest.raises(TypeError, match="immutable"):
        task.plan.steps = (TaskStep(tool_name="file_write"),)

    # The individual step remains mutable only through its validated state API.
    task.transition(TaskStatus.PLANNING)
    task.transition_step(first.step_id, StepStatus.SKIPPED)
    assert task.plan.steps[0].status is StepStatus.SKIPPED


def test_step_dependencies_cannot_be_reassigned_after_validation():
    step = TaskStep(tool_name="file_read", depends_on=["first"])
    with pytest.raises(TypeError, match="dependencies are immutable"):
        step.depends_on = ("second",)

def test_step_cannot_run_until_dependencies_succeed_or_skip():
    first = TaskStep(step_id="first", tool_name="file_read")
    second = TaskStep(step_id="second", tool_name="file_write", depends_on=["first"])
    task = _task(first, second)
    task.transition(TaskStatus.PLANNING)
    task.transition(TaskStatus.RUNNING)
    with pytest.raises(ValueError, match="dependencies"):
        task.transition_step(second.step_id, StepStatus.RUNNING)

    task.transition_step(first.step_id, StepStatus.RUNNING)
    task.transition_step(first.step_id, StepStatus.SUCCEEDED)
    task.transition_step(second.step_id, StepStatus.RUNNING)
    assert second.status is StepStatus.RUNNING


def test_progress_counts_succeeded_and_skipped_steps():
    first = TaskStep(tool_name="file_read")
    second = TaskStep(tool_name="file_read")
    task = _task(first, second)
    assert task.progress.model_dump() == {
        "completed_steps": 0,
        "total_steps": 2,
        "percent": 0,
    }
    task.transition(TaskStatus.PLANNING)
    task.transition_step(first.step_id, StepStatus.SKIPPED)
    assert task.progress.percent == 50
    task.transition_step(second.step_id, StepStatus.RUNNING)
    task.transition_step(second.step_id, StepStatus.SUCCEEDED)
    assert task.progress.percent == 100


def test_snapshot_omits_arguments_and_redacts_secrets():
    task = _task(
        TaskStep(
            tool_name="http_request",
            tool_arguments={"headers": {"Authorization": "Bearer secret-value"}},
            expected_outcome=(
                "Use api_key='do-not-expose-secret-value' to confirm the result"
            ),
        )
    )
    task.set_error("provider_error", "Authorization: Bearer super-secret token")
    snapshot = task.snapshot()
    serialized = snapshot.model_dump_json()
    assert "tool_arguments" not in serialized
    assert "secret-value" not in serialized
    assert "super-secret" not in serialized
    assert "REDACTED" in serialized
    assert snapshot.steps[0].tool_name == "http_request"


def test_snapshot_uses_project_secret_redaction_for_known_formats():
    task = _task(
        TaskStep(
            tool_name="http_request",
            expected_outcome=(
                "OpenAI key sk-abcdefghijklmnopqrstuvwxyz and "
                "AWS key AKIA1234567890ABCDEF"
            ),
        )
    )
    snapshot = task.snapshot()
    serialized = snapshot.model_dump_json()
    assert "sk-abcdefghijklmnopqrstuvwxyz" not in serialized
    assert "AKIA1234567890ABCDEF" not in serialized
    assert "REDACTED" in serialized


@pytest.mark.parametrize(
    "text",
    [
        "Authorization: Bearer [token]",
        "authorization=bearer [token]",
        "api_key='private-value'",
        "password=private-value",
    ],
)
def test_snapshot_redacts_authorization_and_assignment_credentials(text):
    task = _task(TaskStep(tool_name="http_request", expected_outcome=text))
    sanitized = task.snapshot().steps[0].expected_outcome
    assert "[token]" not in sanitized
    assert "private-value" not in sanitized
    assert "REDACTED" in sanitized


@pytest.mark.parametrize(
    "text",
    [
        '{"Authorization": "Bearer abc"}',
        '{"authorization":"Bearer xyz"}',
        '{"Authorization": "Basic dXNlcjpwYXNz"}',
        "authorization=Basic dXNlcjpwYXNz",
        '{"api_key": "json-secret"}',
        '"password":"json-password"',
        "refresh_token=refresh-secret",
        "client_secret=client-secret",
        "access_token: access-secret",
        "db_password='db-secret'",
        "Authorization: Bearer abc",
        "authorization=bearer xyz",
    ],
)
def test_snapshot_redacts_json_and_short_named_credentials(text):
    task = _task(TaskStep(tool_name="http_request", expected_outcome=text))
    sanitized = task.snapshot().steps[0].expected_outcome
    for secret in (
        "json-secret", "json-password", "client-secret", "access-secret",
        "db-secret", "abc", "xyz",
    ):
        assert secret not in sanitized
    assert "dXNlcjpwYXNz" not in sanitized
    assert "REDACTED" in sanitized


def test_snapshot_redacts_complete_pem_private_key_block():
    pem = (
        "Before text\n"
        "-----BEGIN PRIVATE KEY-----\n"
        "super-secret-key-material\n"
        "-----END PRIVATE KEY-----\n"
        "After text"
    )
    task = _task(TaskStep(tool_name="file_read", expected_outcome=pem))
    sanitized = task.snapshot().steps[0].expected_outcome
    assert "super-secret-key-material" not in sanitized
    assert "BEGIN PRIVATE KEY" not in sanitized
    assert "Before text" in sanitized
    assert "After text" in sanitized


def test_snapshot_redacts_truncated_pem_private_key_body():
    task = _task(
        TaskStep(
            tool_name="file_read",
            expected_outcome=(
                "Safe prefix\n-----BEGIN RSA PRIVATE KEY-----\n"
                "truncated-private-material"
            ),
        )
    )
    sanitized = task.snapshot().steps[0].expected_outcome
    assert "truncated-private-material" not in sanitized
    assert "BEGIN RSA PRIVATE KEY" not in sanitized
    assert "Safe prefix" in sanitized


def test_snapshot_preserves_normal_non_secret_text():
    task = _task(
        TaskStep(
            tool_name="file_read",
            expected_outcome="Read the password policy document from disk",
        )
    )
    assert (
        task.snapshot().steps[0].expected_outcome
        == "Read the password policy document from disk"
    )


def test_set_error_on_blocked_task_is_atomic():
    task = _task(TaskStep(tool_name="file_read"))
    task.transition(TaskStatus.PLANNING)
    task.transition(TaskStatus.BLOCKED)
    before = task.model_dump()
    with pytest.raises(ValueError, match="Invalid task transition"):
        task.set_error("blocked_error", "Authorization: Bearer should-not-change")
    assert task.model_dump() == before


def test_invalid_model_data_is_rejected():
    with pytest.raises(ValidationError):
        Task(user_request="")
    with pytest.raises(ValidationError, match="safe identifier"):
        TaskStep(tool_name="file_read", error_code="BAD CODE")
    with pytest.raises(ValidationError, match="duplicates"):
        TaskStep(tool_name="file_read", depends_on=["a", "a"])


def test_task_cannot_run_with_step_awaiting_approval_or_complete_unverified():
    step = TaskStep(tool_name="file_write")
    task = _task(step)
    task.transition(TaskStatus.PLANNING)
    task.transition_step(step.step_id, StepStatus.AWAITING_APPROVAL)
    with pytest.raises(ValueError, match="awaits approval"):
        task.transition(TaskStatus.RUNNING)

    task.transition(TaskStatus.CANCELLED)
    with pytest.raises(ValueError, match="terminal"):
        task.set_error("internal", "should not mutate a cancelled task")
