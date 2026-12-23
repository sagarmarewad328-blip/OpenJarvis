"""Tests for the model-pull job manager."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from openjarvis.engine.model_management import (
    ModelPullProgress,
    ModelPullProviderError,
)
from openjarvis.server.app import create_app
from openjarvis.server.model_pull_manager import (
    ModelPullManager,
    ModelPullStatus,
    ModelPullUnavailableError,
)


class BlockingProvider:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def pull_model(self, model, on_progress) -> None:
        self.calls += 1
        self.started.set()
        on_progress(ModelPullProgress(completed_bytes=25, total_bytes=100))
        await self.release.wait()


def test_manager_tracks_progress_and_deduplicates_active_model() -> None:
    async def run() -> None:
        provider = BlockingProvider()
        manager = ModelPullManager(provider)

        queued = await manager.start("qwen3.5:4b")
        assert queued.status is ModelPullStatus.QUEUED
        assert len(queued.id) == 32

        await provider.started.wait()
        running = await manager.get_job(queued.id)
        assert running is not None
        assert running.status is ModelPullStatus.RUNNING
        assert running.completed_bytes == 25
        assert running.total_bytes == 100
        assert running.percent == 25

        duplicate = await manager.start("qwen3.5:4b")
        assert duplicate.id == queued.id
        assert provider.calls == 1

        provider.release.set()
        for _ in range(100):
            completed = await manager.get_job(queued.id)
            if completed is not None and completed.status is ModelPullStatus.COMPLETED:
                break
            await asyncio.sleep(0)
        assert completed is not None
        assert completed.status is ModelPullStatus.COMPLETED
        assert completed.error_message is None

    asyncio.run(run())


def test_manager_sanitizes_provider_failures() -> None:
    class FailingProvider:
        async def pull_model(self, model, on_progress) -> None:
            raise ModelPullProviderError("ollama_error")

    async def run() -> None:
        manager = ModelPullManager(FailingProvider())
        job = await manager.start("qwen3.5:4b")
        for _ in range(100):
            failed = await manager.get_job(job.id)
            if failed is not None and failed.status is ModelPullStatus.FAILED:
                break
            await asyncio.sleep(0)

        assert failed is not None
        assert failed.status is ModelPullStatus.FAILED
        assert failed.error_code == "ollama_error"
        assert failed.error_message == "Ollama reported a model pull error."

    asyncio.run(run())


def test_manager_uses_documented_provider_error_fallback() -> None:
    class UnexpectedProvider:
        async def pull_model(self, model, on_progress) -> None:
            raise RuntimeError("private provider detail")

    async def run() -> None:
        manager = ModelPullManager(UnexpectedProvider())
        job = await manager.start("qwen3.5:4b")
        for _ in range(100):
            failed = await manager.get_job(job.id)
            if failed is not None and failed.status is ModelPullStatus.FAILED:
                break
            await asyncio.sleep(0)

        assert failed is not None
        assert failed.error_code == "provider_error"
        assert failed.error_message == "The model-pull provider failed unexpectedly."

    asyncio.run(run())


def test_manager_rejects_models_outside_supported_catalog() -> None:
    async def run() -> None:
        manager = ModelPullManager(BlockingProvider())
        with pytest.raises(ValueError, match="supported download catalog"):
            await manager.start("unlisted/model:latest")

    asyncio.run(run())


def test_manager_requires_a_registered_provider() -> None:
    async def run() -> None:
        manager = ModelPullManager(None)
        with pytest.raises(ModelPullUnavailableError):
            await manager.start("qwen3.5:4b")

    asyncio.run(run())


def test_create_app_registers_model_pull_manager() -> None:
    engine = MagicMock()
    engine.engine_id = "test"
    engine.list_models.return_value = []
    provider = BlockingProvider()

    app = create_app(engine, "test-model", model_pull_provider=provider)

    assert isinstance(app.state.model_pull_manager, ModelPullManager)


def test_manager_shutdown_cancels_active_jobs_and_finalizes_them() -> None:
    async def run() -> None:
        provider = BlockingProvider()
        manager = ModelPullManager(provider)
        job = await manager.start("qwen3.5:4b")
        await provider.started.wait()

        await manager.shutdown()

        finalized = await manager.get_job(job.id)
        assert finalized is not None
        assert finalized.status is ModelPullStatus.FAILED
        assert finalized.error_code == "job_interrupted"
        with pytest.raises(ModelPullUnavailableError):
            await manager.start("qwen3.5:4b")

    asyncio.run(run())


def test_manager_rejects_regressing_progress() -> None:
    async def run() -> None:
        class RegressingProvider:
            async def pull_model(self, model, on_progress) -> None:
                on_progress(ModelPullProgress(completed_bytes=50, total_bytes=100))
                on_progress(ModelPullProgress(completed_bytes=25, total_bytes=100))

        manager = ModelPullManager(RegressingProvider())
        job = await manager.start("qwen3.5:4b")
        for _ in range(100):
            failed = await manager.get_job(job.id)
            if failed is not None and failed.status is ModelPullStatus.FAILED:
                break
            await asyncio.sleep(0)

        assert failed is not None
        assert failed.error_code == "invalid_progress"

    asyncio.run(run())


def test_manager_runs_different_models_concurrently() -> None:
    async def run() -> None:
        class ConcurrentProvider:
            def __init__(self) -> None:
                self.started = 0
                self.max_active = 0
                self.active = 0
                self.both_started = asyncio.Event()
                self.release = asyncio.Event()

            async def pull_model(self, model, on_progress) -> None:
                self.started += 1
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                if self.started == 2:
                    self.both_started.set()
                await self.release.wait()
                self.active -= 1

        provider = ConcurrentProvider()
        manager = ModelPullManager(provider)
        first = await manager.start("qwen3.5:2b")
        second = await manager.start("qwen3.5:4b")
        await provider.both_started.wait()
        assert first.id != second.id
        assert provider.max_active == 2

        provider.release.set()
        for _ in range(100):
            first_job = await manager.get_job(first.id)
            second_job = await manager.get_job(second.id)
            if (
                first_job is not None
                and second_job is not None
                and first_job.status is ModelPullStatus.COMPLETED
                and second_job.status is ModelPullStatus.COMPLETED
            ):
                break
            await asyncio.sleep(0)
        assert first_job is not None and first_job.status is ModelPullStatus.COMPLETED
        assert second_job is not None and second_job.status is ModelPullStatus.COMPLETED

    asyncio.run(run())


def test_manager_normalizes_success_progress_to_100_percent() -> None:
    async def run() -> None:
        class PartialThenSuccessfulProvider:
            async def pull_model(self, model, on_progress) -> None:
                on_progress(ModelPullProgress(completed_bytes=25, total_bytes=100))

        manager = ModelPullManager(PartialThenSuccessfulProvider())
        job = await manager.start("qwen3.5:4b")
        for _ in range(100):
            completed = await manager.get_job(job.id)
            if completed is not None and completed.status is ModelPullStatus.COMPLETED:
                break
            await asyncio.sleep(0)

        assert completed is not None
        assert completed.status is ModelPullStatus.COMPLETED
        assert completed.completed_bytes == 100
        assert completed.percent == 100

    asyncio.run(run())


def test_manager_completes_aggregated_multi_layer_pull() -> None:
    async def run() -> None:
        class MultiLayerProvider:
            async def pull_model(self, model, on_progress) -> None:
                on_progress(ModelPullProgress(completed_bytes=100, total_bytes=100))
                on_progress(ModelPullProgress(completed_bytes=100, total_bytes=140))
                on_progress(ModelPullProgress(completed_bytes=140, total_bytes=140))

        manager = ModelPullManager(MultiLayerProvider())
        job = await manager.start("qwen3.5:4b")
        for _ in range(100):
            completed = await manager.get_job(job.id)
            if completed is not None and completed.status is ModelPullStatus.COMPLETED:
                break
            await asyncio.sleep(0)

        assert completed is not None
        assert completed.status is ModelPullStatus.COMPLETED
        assert completed.completed_bytes == 140
        assert completed.total_bytes == 140
        assert completed.percent == 100

    asyncio.run(run())


def test_manager_documents_provider_callback_event_loop_requirement() -> None:
    from openjarvis.engine.model_management import ModelPullProvider

    assert "same asyncio" in (ModelPullProvider.__doc__ or "")
