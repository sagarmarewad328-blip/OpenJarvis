"""Focused tests for Task 3.5 deterministic fail-closed verification gate."""

from __future__ import annotations

import hashlib
import threading
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from openjarvis.security.capabilities import CapabilityPolicy
from openjarvis.security.rate_limiter import RateLimiter
from openjarvis.tasks import (
    StepStatus,
    StepVerificationOutcome,
    Task,
    TaskExecutionResult,
    TaskExecutor,
    TaskPlan,
    TaskStatus,
    TaskStep,
    TaskStepExecutionResult,
    TaskVerificationResult,
    verify_task,
)

_GOOD_DIGEST = hashlib.sha256(b"approved-plan").hexdigest()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _make_verifying_task(
    *steps: TaskStep,
    preflight_status: str | None = "allowed",
    plan_digest: str | None = _GOOD_DIGEST,
) -> tuple[Task, TaskExecutionResult]:
    task = Task(
        user_request="Verify task execution",
        plan=TaskPlan(steps=list(steps)),
    )
    task.transition(TaskStatus.PLANNING)
    task.transition(TaskStatus.RUNNING)
    now = _now()
    step_results: list[TaskStepExecutionResult] = []
    for step in steps:
        task.transition_step(step.step_id, StepStatus.RUNNING)
        task.transition_step(step.step_id, StepStatus.SUCCEEDED)
        step_results.append(
            TaskStepExecutionResult(
                step_id=step.step_id,
                tool_name=step.tool_name,
                status=StepStatus.SUCCEEDED,
                success=True,
                output="verified-output",
                started_at=now,
                finished_at=now + timedelta(milliseconds=10),
            )
        )
    task.verification_status = "pending"
    task.transition(TaskStatus.VERIFYING)
    exec_result = TaskExecutionResult(
        task_id=task.task_id,
        status=TaskStatus.VERIFYING,
        success=True,
        preflight_status=preflight_status,
        plan_digest=plan_digest,
        step_results=step_results,
    )
    return task, exec_result


def test_successful_verification_and_non_plan_order_with_expected_digest():
    s1 = TaskStep(step_id="s1", tool_name="think", tool_arguments={"thought": "a"})
    s2 = TaskStep(
        step_id="s2",
        tool_name="think",
        tool_arguments={"thought": "b"},
        depends_on=["s1"],
    )
    task, exec_result = _make_verifying_task(s1, s2)
    exec_result.step_results = list(reversed(exec_result.step_results))

    outcome = verify_task(
        task,
        exec_result,
        expected_plan_digest=_GOOD_DIGEST,
        step_verifiers={"s2": lambda step, res: res.output == "verified-output"},
    )
    assert outcome.verified is True
    assert outcome.status is TaskStatus.COMPLETED
    assert outcome.code == "verified"
    assert task.status is TaskStatus.COMPLETED
    assert task.verification_status == "verified"
    assert all(step.verification_status == "verified" for step in task.plan.steps)

    with pytest.raises(ValidationError):
        outcome.verified = False  # type: ignore[misc]
    with pytest.raises(ValidationError):
        outcome.step_outcomes[0].verified = False  # type: ignore[misc]


def test_end_to_end_with_task_executor_builtin_tool():
    task = Task(
        user_request="Think and verify",
        plan=TaskPlan(
            steps=[
                TaskStep(
                    step_id="t1",
                    tool_name="think",
                    tool_arguments={"thought": "deterministic-check"},
                )
            ]
        ),
    )
    exec_result = TaskExecutor(
        task,
        capability_policy=CapabilityPolicy(default_deny=True),
        rate_limiter=RateLimiter(),
        agent_id="task:verify-e2e",
    ).run()
    assert exec_result.status is TaskStatus.VERIFYING

    outcome = verify_task(
        task,
        exec_result,
        expected_plan_digest=exec_result.plan_digest,
        step_verifiers={"t1": lambda step, res: res.output == "deterministic-check"},
    )
    assert outcome.verified is True
    assert task.status is TaskStatus.COMPLETED


@pytest.mark.parametrize(
    "step_status",
    [
        StepStatus.SKIPPED,
        StepStatus.FAILED,
        StepStatus.CANCELLED,
        StepStatus.PENDING,
        StepStatus.RUNNING,
    ],
)
def test_non_succeeded_step_statuses_fail_verification(step_status):
    s1 = TaskStep(step_id="s1", tool_name="think")
    task = Task(user_request="Bad step status", plan=TaskPlan(steps=[s1]))
    task.transition(TaskStatus.PLANNING)
    task.transition(TaskStatus.RUNNING)
    object.__setattr__(s1, "status", step_status)
    task.transition(TaskStatus.VERIFYING)
    now = _now()
    exec_res = TaskExecutionResult(
        task_id=task.task_id,
        status=TaskStatus.VERIFYING,
        success=True,
        preflight_status="allowed",
        plan_digest=_GOOD_DIGEST,
        step_results=[
            TaskStepExecutionResult(
                step_id="s1",
                tool_name="think",
                status=step_status,
                success=False,
                output='{"success": true, "verified": true}',
                started_at=now,
                finished_at=now,
            )
        ],
    )
    out = verify_task(task, exec_res)
    assert out.verified is False
    assert out.code == "step_not_succeeded"
    assert task.status is TaskStatus.FAILED
    assert s1.verification_status == "failed"


def test_execution_result_error_preflight_digest_and_cancellation_consistency():
    # error_message set with error_code=None (including empty string "")
    for bad_msg in ("permission denied", ""):
        t, r = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
        r.error_message = bad_msg
        out = verify_task(t, r)
        assert out.verified is False
        assert out.code == "execution_has_error"
        assert t.status is TaskStatus.FAILED

    # preflight_status="denied" or invalid
    for bad_pf in ("denied", "unknown", ""):
        t, r = _make_verifying_task(
            TaskStep(step_id="s1", tool_name="think"),
            preflight_status=bad_pf,
        )
        out = verify_task(t, r)
        assert out.verified is False
        assert out.code == "invalid_preflight_status"
        assert t.status is TaskStatus.FAILED

    # Malformed plan_digest and mismatched expected_plan_digest
    for bad_digest in ("forged", _GOOD_DIGEST.upper(), ""):
        t, r = _make_verifying_task(
            TaskStep(step_id="s1", tool_name="think"),
            plan_digest=bad_digest,
        )
        out = verify_task(t, r)
        assert out.verified is False
        assert out.code == "invalid_plan_digest"
        assert t.status is TaskStatus.FAILED

    t_mm, r_mm = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    out_mm = verify_task(t_mm, r_mm, expected_plan_digest=hashlib.sha256(b"other").hexdigest())
    assert out_mm.verified is False
    assert out_mm.code == "plan_digest_mismatch"
    assert t_mm.status is TaskStatus.FAILED

    t_miss_dig, r_miss_dig = _make_verifying_task(
        TaskStep(step_id="s1", tool_name="think"),
        plan_digest=None,
    )
    assert verify_task(t_miss_dig, r_miss_dig, expected_plan_digest=_GOOD_DIGEST).code == "plan_digest_mismatch"

    # Contradictory cancellation (VERIFYING + success=True + cancelled=True + error)
    t_contra, r_contra = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r_contra.cancelled = True
    r_contra.error_code = "boom"
    out_contra = verify_task(t_contra, r_contra)
    assert out_contra.verified is False
    assert out_contra.code == "invalid_execution_status"
    assert t_contra.status is TaskStatus.FAILED

    # Consistent cancelled execution result transitions to CANCELLED
    t_cancel, r_cancel = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r_cancel.status = TaskStatus.CANCELLED
    r_cancel.success = False
    r_cancel.cancelled = True
    out_cancel = verify_task(t_cancel, r_cancel)
    assert out_cancel.verified is False
    assert out_cancel.status is TaskStatus.CANCELLED
    assert out_cancel.code == "cancelled"
    assert t_cancel.status is TaskStatus.CANCELLED

    # status != VERIFYING and success=False / success=1 / error_code != None
    t_st, r_st = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r_st.status = TaskStatus.FAILED
    assert verify_task(t_st, r_st).code == "invalid_execution_status"

    t_sf, r_sf = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r_sf.success = False
    assert verify_task(t_sf, r_sf).code == "execution_not_succeeded"

    t_s1, r_s1 = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r_s1 = TaskExecutionResult.model_construct(**{**r_s1.model_dump(), "success": 1})
    assert verify_task(t_s1, r_s1).code == "malformed_result"

    t_ec, r_ec = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r_ec.error_code = "boom"
    assert verify_task(t_ec, r_ec).code == "execution_has_error"


def test_missing_duplicate_extra_and_empty_plan_evidence_fail_closed():
    s1 = TaskStep(step_id="s1", tool_name="think")
    s2 = TaskStep(step_id="s2", tool_name="think", depends_on=["s1"])

    t1, r1 = _make_verifying_task(s1, s2)
    r1.step_results = r1.step_results[:1]
    assert verify_task(t1, r1).code == "missing_evidence"
    assert t1.status is TaskStatus.FAILED

    t2, r2 = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r2.step_results = [r2.step_results[0], r2.step_results[0]]
    assert verify_task(t2, r2).code == "duplicate_evidence"
    assert t2.status is TaskStatus.FAILED

    t3, r3 = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r3.step_results.append(r3.step_results[0].model_copy(update={"step_id": "ghost"}))
    assert verify_task(t3, r3).code == "unexpected_evidence"
    assert t3.status is TaskStatus.FAILED

    # Empty plan and duplicate plan step IDs
    t_empty = Task(user_request="empty", plan=TaskPlan())
    t_empty.transition(TaskStatus.PLANNING)
    t_empty.transition(TaskStatus.RUNNING)
    t_empty.transition(TaskStatus.VERIFYING)
    r_empty = TaskExecutionResult(
        task_id=t_empty.task_id,
        status=TaskStatus.VERIFYING,
        success=True,
        step_results=[],
    )
    assert verify_task(t_empty, r_empty).code == "empty_plan"
    assert t_empty.status is TaskStatus.FAILED

    d1 = TaskStep(step_id="dup", tool_name="think")
    d2 = TaskStep(step_id="dup", tool_name="think")
    t_dup = Task.model_construct(
        task_id="t_dup",
        user_request="dup",
        plan=TaskPlan.model_construct(plan_id="p1", steps=(d1, d2)),
        status=TaskStatus.VERIFYING,
        error_code=None,
        error_message=None,
        verification_status="pending",
    )
    r_dup = TaskExecutionResult(
        task_id="t_dup", status=TaskStatus.VERIFYING, success=True, step_results=[]
    )
    assert verify_task(t_dup, r_dup).code == "malformed_plan"
    assert t_dup.status is TaskStatus.FAILED


def test_task_id_step_id_tool_name_bounds_control_chars_and_subclasses():
    # Non-Task input
    out_not_task = verify_task("not-a-task", None)  # type: ignore[arg-type]
    assert out_not_task.code == "invalid_task"

    # Non-str / blank / >128-char / control-char task_id fails closed cleanly
    for bad_tid in (123, "", "   ", "t" * 129, "bad\nid", "bad\ud800id"):
        s = TaskStep(step_id="s1", tool_name="think")
        object.__setattr__(s, "status", StepStatus.SUCCEEDED)
        t = Task.model_construct(
            task_id=bad_tid,
            user_request="u",
            plan=TaskPlan(steps=[s]),
            status=TaskStatus.VERIFYING,
            error_code=None,
            error_message=None,
            verification_status="verified",
        )
        r = TaskExecutionResult.model_construct(
            task_id=bad_tid if isinstance(bad_tid, str) else "",
            status=TaskStatus.VERIFYING,
            success=True,
            cancelled=False,
            error_code=None,
            error_message=None,
            preflight_status="allowed",
            plan_digest=_GOOD_DIGEST,
            step_results=[],
        )
        out = verify_task(t, r)
        assert out.verified is False
        assert out.code == "invalid_task"
        assert t.status is TaskStatus.FAILED
        assert s.verification_status in {"pending", "failed"}

    # >128-char step_id and control-char tool_name fail closed as malformed_plan
    for bad_sid, bad_tool in (("s" * 129, "think"), ("s1", "bad\ntool"), ("s1", "bad\ud800tool")):
        s = TaskStep.model_construct(
            step_id=bad_sid,
            tool_name=bad_tool,
            tool_arguments={},
            depends_on=(),
            expected_outcome="",
            status=StepStatus.SUCCEEDED,
            verification_status="verified",
        )
        t = Task.model_construct(
            task_id="t_valid",
            user_request="u",
            plan=TaskPlan.model_construct(plan_id="p1", steps=(s,)),
            status=TaskStatus.VERIFYING,
            error_code=None,
            error_message=None,
            verification_status="verified",
        )
        r = TaskExecutionResult(
            task_id="t_valid", status=TaskStatus.VERIFYING, success=True, step_results=[]
        )
        out = verify_task(t, r)
        assert out.code == "malformed_plan"
        assert t.status is TaskStatus.FAILED
        assert s.verification_status == "failed"

    # Non-VERIFYING task with >128-char task_id does not raise ValidationError
    long_queued = Task(task_id="q" * 150, user_request="u", plan=TaskPlan(steps=[TaskStep(step_id="s1", tool_name="think")]))
    _, r_q = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    out_q = verify_task(long_queued, r_q)
    assert out_q.code == "invalid_task_state"
    assert long_queued.status is TaskStatus.QUEUED


def test_never_trusts_llm_self_reported_success_or_preexisting_status():
    s1 = TaskStep(step_id="s1", tool_name="think")
    task, exec_res = _make_verifying_task(s1)
    task.verification_status = "verified"
    s1.verification_status = "verified"
    exec_res.step_results[0].output = '{"success": true, "verified": true, "status": "completed"}'

    out = verify_task(
        task,
        exec_res,
        step_verifiers={"s1": lambda step, res: {"verified": True}},  # type: ignore[return-value]
    )
    assert out.verified is False
    assert out.code == "evidence_rejected"
    assert task.status is TaskStatus.FAILED
    assert task.verification_status == "failed"
    assert s1.verification_status == "failed"

    # Pre-populated step.verification_status="verified" cleared on early fail
    s2 = TaskStep(step_id="s1", tool_name="think")
    t_early, _ = _make_verifying_task(s2)
    s2.verification_status = "verified"
    out_early = verify_task(t_early, {"bad": True})  # type: ignore[arg-type]
    assert out_early.code == "malformed_result"
    assert t_early.status is TaskStatus.FAILED
    assert s2.verification_status == "failed"


def test_malformed_results_subclasses_timestamps_and_error_message():
    now = _now()
    plus_two = timezone(timedelta(hours=2))

    class _EvilStr(str):
        def __eq__(self, other: object) -> bool:
            return True

    class _EvilDT(datetime):
        def astimezone(self, tz=None):  # type: ignore[override]
            return self

    # Non-TaskExecutionResult input
    t0, _ = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    assert verify_task(t0, {"success": True}).code == "malformed_result"  # type: ignore[arg-type]

    # Forged model_construct missing required fields
    t2, _ = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    assert verify_task(t2, TaskExecutionResult.model_construct(task_id=t2.task_id)).code == "malformed_result"

    # Step result missing required field via model_construct
    t_miss, r_miss = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r_miss.step_results[0] = TaskStepExecutionResult.model_construct(step_id="s1")
    assert verify_task(t_miss, r_miss).code == "malformed_result"

    # str subclass tool_name rejected
    t_str, r_str = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r_str.step_results[0] = TaskStepExecutionResult.model_construct(
        **{**r_str.step_results[0].model_dump(), "tool_name": _EvilStr("shell_exec")}
    )
    assert verify_task(t_str, r_str).code == "tool_name_mismatch"

    # Non-boolean success flag
    t4, r4 = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r4.step_results[0] = TaskStepExecutionResult.model_construct(
        **{**r4.step_results[0].model_dump(), "success": 1}
    )
    assert verify_task(t4, r4).code == "step_not_succeeded"

    # error_message="" on step result rejected
    t_em, r_em = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r_em.step_results[0].error_message = ""
    assert verify_task(t_em, r_em).code == "step_has_error"

    # Naive and datetime subclass timestamps rejected
    for bad_dt in (datetime(2026, 12, 25, 13, 0), _EvilDT(2026, 12, 25, 13, 0, tzinfo=timezone.utc)):
        t_dt, r_dt = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
        r_dt.step_results[0] = TaskStepExecutionResult.model_construct(
            **{**r_dt.step_results[0].model_dump(), "started_at": bad_dt}
        )
        assert verify_task(t_dt, r_dt).code == "malformed_result"

    # Equivalent instant across different timezone offsets succeeds
    t_tz, r_tz = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    utc_start = datetime(2026, 12, 25, 13, 0, tzinfo=timezone.utc)
    r_tz.step_results[0].started_at = utc_start
    r_tz.step_results[0].finished_at = datetime(2026, 12, 25, 15, 0, 1, tzinfo=plus_two)
    assert verify_task(t_tz, r_tz).verified is True

    # Inverted timestamps across timezone offsets rejected
    t_inv, r_inv = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r_inv.step_results[0].started_at = datetime(2026, 12, 25, 13, 0, 5, tzinfo=timezone.utc)
    r_inv.step_results[0].finished_at = datetime(2026, 12, 25, 15, 0, 0, tzinfo=plus_two)
    assert verify_task(t_inv, r_inv).code == "malformed_result"

    # Lone surrogate in task_id mismatch doesn't raise UnicodeEncodeError
    t_sur, r_sur = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    r_sur.task_id = "bad\ud800id"
    assert verify_task(t_sur, r_sur).code == "task_id_mismatch"


def test_step_verifiers_isolation_strict_keys_and_callback_mutations():
    class _EvilKey(str):
        def __eq__(self, other: object) -> bool:
            return True

        def __hash__(self) -> int:
            return hash("s1")

    # Non-mapping, non-callable, and str-subclass key rejected
    t1, r1 = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    assert verify_task(t1, r1, step_verifiers=["bad"]).code == "invalid_step_verifiers"  # type: ignore[arg-type]

    t2, r2 = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    assert verify_task(t2, r2, step_verifiers={"s1": "not-callable"}).code == "invalid_step_verifiers"  # type: ignore[dict-item]

    t3, r3 = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    assert verify_task(t3, r3, step_verifiers={_EvilKey("s1"): lambda s, r: True}).code == "unknown_verifier_step"

    # Mutating step/result copies inside callback does NOT affect live state
    s4 = TaskStep(step_id="s1", tool_name="think")
    t4, r4 = _make_verifying_task(s4)

    def mutating_copy_checker(step_copy, res_copy) -> bool:
        step_copy.tool_name = "mutated_tool"
        res_copy.output = "mutated"
        res_copy.success = False
        return True

    out4 = verify_task(t4, r4, step_verifiers={"s1": mutating_copy_checker})
    assert out4.verified is True
    assert out4.step_outcomes[0].tool_name == "think"
    assert s4.tool_name == "think"
    assert r4.step_results[0].output == "verified-output"
    assert r4.step_results[0].success is True

    # Callback mutating outer task to COMPLETED does NOT crash with ValidationError
    s5 = TaskStep(step_id="s1", tool_name="think")
    t5, r5 = _make_verifying_task(s5)

    def completing_callback(step_copy, res_copy) -> bool:
        t5.verification_status = "passed"
        t5.transition(TaskStatus.COMPLETED)
        return False

    out5 = verify_task(t5, r5, step_verifiers={"s1": completing_callback})
    assert out5.verified is False
    assert out5.status is TaskStatus.FAILED
    assert out5.code == "invalid_task_state"


def test_cancellation_event_strictness_and_unexpected_verifier_errors():
    # Subclass Event rejected
    class _EvilEvent(threading.Event):
        def is_set(self) -> bool:
            return "no"  # type: ignore[return-value]

    t_ev, r_ev = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    assert verify_task(t_ev, r_ev, cancel_event=_EvilEvent()).code == "invalid_cancel_event"
    assert t_ev.status is TaskStatus.FAILED

    # Pre-cancelled event clears pre-populated step.verification_status
    s1 = TaskStep(step_id="s1", tool_name="think")
    t1, r1 = _make_verifying_task(s1)
    s1.verification_status = "verified"
    cancel1 = threading.Event()
    cancel1.set()
    out1 = verify_task(t1, r1, cancel_event=cancel1)
    assert out1.verified is False
    assert out1.status is TaskStatus.CANCELLED
    assert out1.code == "cancelled"
    assert t1.status is TaskStatus.CANCELLED
    assert s1.verification_status == "cancelled"

    # Cancelled during step verifier wins over COMPLETED
    t2, r2 = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    cancel2 = threading.Event()

    def cancel_during_check(step, res) -> bool:
        cancel2.set()
        return True

    out2 = verify_task(
        t2, r2, step_verifiers={"s1": cancel_during_check}, cancel_event=cancel2
    )
    assert out2.status is TaskStatus.CANCELLED
    assert t2.status is TaskStatus.CANCELLED

    # Unexpected exception in step verifier fails closed without leaking secret text
    t3, r3 = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))

    def exploding(step, res) -> bool:
        raise RuntimeError("secret-verifier-exception")

    out3 = verify_task(t3, r3, step_verifiers={"s1": exploding})
    assert out3.verified is False
    assert out3.code == "verifier_error"
    assert "secret-verifier-exception" not in out3.message
    assert t3.status is TaskStatus.FAILED

    # Unknown step verifier key fails closed
    t4, r4 = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    out4 = verify_task(t4, r4, step_verifiers={"unknown": lambda s, r: True})
    assert out4.code == "unknown_verifier_step"
    assert t4.status is TaskStatus.FAILED

    # Non-VERIFYING task is not mutated
    queued = Task(
        user_request="q", plan=TaskPlan(steps=[TaskStep(step_id="s1", tool_name="think")])
    )
    _, r5 = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    out5 = verify_task(queued, r5)
    assert out5.verified is False
    assert out5.code == "invalid_task_state"
    assert queued.status is TaskStatus.QUEUED


def test_verification_result_consistency_validators():
    with pytest.raises(ValidationError):
        TaskVerificationResult(
            task_id="t1",
            status=TaskStatus.COMPLETED,
            verified=True,
            code="verified",
            message="missing step outcomes",
            step_outcomes=(),
        )
    with pytest.raises(ValidationError):
        TaskVerificationResult(
            task_id="t1",
            status=TaskStatus.FAILED,
            verified=False,
            code="verified",
            message="contradictory code",
            step_outcomes=(),
        )
    with pytest.raises(ValidationError):
        StepVerificationOutcome(
            step_id="s1",
            tool_name="think",
            verified=1,  # type: ignore[arg-type]
            code="verified",
            message="non-bool",
        )


def test_invalid_task_status_via_model_construct_fails_closed():
    _, exec_res = _make_verifying_task(TaskStep(step_id="s1", tool_name="think"))
    for bad_status in ("not-a-status", 123, None):
        bad_task = Task.model_construct(
            task_id="t_bad_status",
            user_request="u",
            plan=TaskPlan(steps=[TaskStep(step_id="s1", tool_name="think")]),
            status=bad_status,
        )
        out = verify_task(bad_task, exec_res)
        assert out.verified is False
        assert out.status is TaskStatus.FAILED
        assert out.code == "invalid_task_state"
        assert out.task_id == "t_bad_status"


def test_step_outcomes_match_final_step_status_on_later_failure_and_cancel():
    # Later step fails: earlier step outcome and verification_status both become failed.
    s1 = TaskStep(step_id="s1", tool_name="think")
    s2 = TaskStep(step_id="s2", tool_name="think", depends_on=["s1"])
    t_fail, r_fail = _make_verifying_task(s1, s2)
    out_fail = verify_task(
        t_fail,
        r_fail,
        step_verifiers={
            "s1": lambda step, res: True,
            "s2": lambda step, res: False,
        },
    )
    assert out_fail.verified is False
    assert out_fail.status is TaskStatus.FAILED
    assert out_fail.code == "evidence_rejected"
    assert s1.verification_status == "failed"
    assert s2.verification_status == "failed"
    assert [o.verified for o in out_fail.step_outcomes] == [False, False]
    assert out_fail.step_outcomes[0].code == "task_failed"
    assert out_fail.step_outcomes[1].code == "evidence_rejected"

    # Cancellation during step 2: earlier step outcome and verification_status both become cancelled.
    c1 = TaskStep(step_id="s1", tool_name="think")
    c2 = TaskStep(step_id="s2", tool_name="think", depends_on=["s1"])
    t_cancel, r_cancel = _make_verifying_task(c1, c2)
    cancel_ev = threading.Event()

    def cancel_on_second(step, res) -> bool:
        cancel_ev.set()
        return True

    out_cancel = verify_task(
        t_cancel,
        r_cancel,
        step_verifiers={
            "s1": lambda step, res: True,
            "s2": cancel_on_second,
        },
        cancel_event=cancel_ev,
    )
    assert out_cancel.verified is False
    assert out_cancel.status is TaskStatus.CANCELLED
    assert out_cancel.code == "cancelled"
    assert c1.verification_status == "cancelled"
    assert c2.verification_status == "cancelled"
    assert out_cancel.step_outcomes[0].verified is False
    assert out_cancel.step_outcomes[0].code == "cancelled"
