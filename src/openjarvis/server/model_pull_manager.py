"""In-memory job tracking for optional model pulls."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, replace
from enum import Enum

from openjarvis.engine.model_management import (
    ModelPullProgress,
    ModelPullProvider,
    ModelPullProviderError,
)

logger = logging.getLogger(__name__)

DEFAULT_PULL_MODELS = frozenset({"qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b"})

_SAFE_ERRORS = {
    "ollama_unreachable": "Ollama is unreachable.",
    "ollama_timeout": "Ollama did not complete the pull request in time.",
    "ollama_http_error": "Ollama rejected or failed the pull request.",
    "ollama_error": "Ollama reported a model pull error.",
    "ollama_protocol_error": "Ollama returned invalid model-pull data.",
    "ollama_incomplete_stream": "Ollama ended the pull without confirming success.",
    "invalid_progress": "Ollama returned invalid download progress.",
    "job_interrupted": "The model-pull job was interrupted.",
    "provider_error": "The model-pull provider failed unexpectedly.",
}


class ModelPullStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(slots=True)
class ModelPullJob:
    id: str
    model: str
    status: ModelPullStatus
    completed_bytes: int = 0
    total_bytes: int | None = None
    percent: int | None = None
    error_code: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the stable, JSON-safe API representation of this job."""
        return {
            "job_id": self.id,
            "model": self.model,
            "status": self.status.value,
            "completed_bytes": self.completed_bytes,
            "total_bytes": self.total_bytes,
            "percent": self.percent,
            "error_code": self.error_code,
            "error_message": self.error_message,
        }


class ModelPullUnavailableError(RuntimeError):
    """Raised when no registered provider can perform a pull."""


class ModelPullManager:
    """Track model-pull jobs and deduplicate active pulls by model ID."""

    def __init__(
        self,
        provider: ModelPullProvider | None,
        *,
        allowed_models: frozenset[str] = DEFAULT_PULL_MODELS,
    ) -> None:
        self._provider = provider
        self._allowed_models = allowed_models
        self._jobs: dict[str, ModelPullJob] = {}
        self._active_models: dict[str, str] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._lock = asyncio.Lock()
        self._closing = False

    async def start(self, model: str) -> ModelPullJob:
        """Queue a pull, returning an existing job if that model is active."""
        if not isinstance(model, str) or model.strip() not in self._allowed_models:
            raise ValueError("Model is not in the supported download catalog.")
        if self._provider is None:
            raise ModelPullUnavailableError("No model-pull provider is configured.")

        model = model.strip()
        async with self._lock:
            if self._closing:
                raise ModelPullUnavailableError("Model-pull manager is shutting down.")

            active_id = self._active_models.get(model)
            if active_id is not None:
                active_job = self._jobs[active_id]
                if active_job.status in {
                    ModelPullStatus.QUEUED,
                    ModelPullStatus.RUNNING,
                }:
                    return replace(active_job)
                del self._active_models[model]

            job = ModelPullJob(
                id=uuid.uuid4().hex,
                model=model,
                status=ModelPullStatus.QUEUED,
            )
            self._jobs[job.id] = job
            self._active_models[model] = job.id
            task = asyncio.create_task(self._run(job.id), name=f"model-pull-{job.id}")
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            return replace(job)

    async def get_job(self, job_id: str) -> ModelPullJob | None:
        """Return a snapshot of a job, or ``None`` when it is unknown."""
        async with self._lock:
            job = self._jobs.get(job_id)
            return replace(job) if job is not None else None

    async def shutdown(self) -> None:
        """Stop accepting jobs and finalize every active pull as interrupted."""
        async with self._lock:
            self._closing = True
            tasks = tuple(self._tasks)
        if tasks:
            logger.warning(
                "%d model-pull job(s) are still active during server shutdown; "
                "cancelling them",
                len(tasks),
            )
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        # A task cancelled before its first scheduling turn never enters
        # ``_run`` and therefore cannot execute its ``finally`` block. Finalize
        # those queued jobs here as well so no active-model entry survives
        # shutdown.
        async with self._lock:
            for job in self._jobs.values():
                if job.status in {ModelPullStatus.QUEUED, ModelPullStatus.RUNNING}:
                    self._fail(job.id, "job_interrupted")
            self._active_models.clear()

    async def _run(self, job_id: str) -> None:
        try:
            async with self._lock:
                job = self._jobs[job_id]
                job.status = ModelPullStatus.RUNNING

            assert self._provider is not None
            await self._provider.pull_model(
                job.model,
                lambda progress: self._update_progress(job_id, progress),
            )
        except ModelPullProviderError as exc:
            self._fail(job_id, exc.code)
        except asyncio.CancelledError:
            self._fail(job_id, "job_interrupted")
            raise
        except Exception as exc:
            logger.warning(
                "Model pull failed with provider exception type %s",
                type(exc).__name__,
            )
            self._fail(job_id, "provider_error")
        else:
            async with self._lock:
                job = self._jobs[job_id]
                job.status = ModelPullStatus.COMPLETED
                if job.total_bytes is not None:
                    job.completed_bytes = job.total_bytes
                    job.percent = 100
        finally:
            async with self._lock:
                model = self._jobs[job_id].model
                if self._active_models.get(model) == job_id:
                    del self._active_models[model]

    def _update_progress(self, job_id: str, progress: ModelPullProgress) -> None:
        completed = progress.completed_bytes
        total = progress.total_bytes
        if (
            isinstance(completed, bool)
            or not isinstance(completed, int)
            or completed < 0
            or (
                total is not None
                and (
                    isinstance(total, bool)
                    or not isinstance(total, int)
                    or total < 0
                    or completed > total
                )
            )
        ):
            raise ModelPullProviderError("invalid_progress")

        job = self._jobs.get(job_id)
        if job is None or job.status not in {
            ModelPullStatus.QUEUED,
            ModelPullStatus.RUNNING,
        }:
            return
        if job.total_bytes is not None and total is not None and total != job.total_bytes:
            raise ModelPullProviderError("invalid_progress")
        if completed < job.completed_bytes:
            raise ModelPullProviderError("invalid_progress")
        job.completed_bytes = completed
        if total is not None:
            job.total_bytes = total
        job.percent = (
            min(100, completed * 100 // job.total_bytes)
            if job.total_bytes
            else None
        )

    def _fail(self, job_id: str, code: str) -> None:
        safe_code = code if code in _SAFE_ERRORS else "provider_error"
        job = self._jobs[job_id]
        job.status = ModelPullStatus.FAILED
        job.error_code = safe_code
        job.error_message = _SAFE_ERRORS.get(safe_code, "The model download failed.")


__all__ = [
    "DEFAULT_PULL_MODELS",
    "ModelPullJob",
    "ModelPullManager",
    "ModelPullStatus",
    "ModelPullUnavailableError",
]
