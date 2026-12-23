"""Optional provider interface for model-management operations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class ModelPullProgress:
    """Downloaded byte counts reported by a model provider."""

    completed_bytes: int
    total_bytes: int | None


@runtime_checkable
class ModelPullProvider(Protocol):
    """Optional interface implemented by engines that can pull models.

    Providers must invoke ``on_progress`` synchronously from the same asyncio
    event-loop thread that is executing ``pull_model``. A provider that reports
    progress from a worker thread must marshal the callback with
    ``loop.call_soon_threadsafe`` before invoking it.
    """

    async def pull_model(
        self,
        model: str,
        on_progress: Callable[[ModelPullProgress], None],
    ) -> None:
        """Pull *model* and report progress, raising a sanitized provider error."""


class ModelPullProviderError(Exception):
    """Provider failure represented by a safe, stable error code."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


__all__ = [
    "ModelPullProgress",
    "ModelPullProvider",
    "ModelPullProviderError",
]
