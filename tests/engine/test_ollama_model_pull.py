"""Tests for Ollama's optional model-pull provider."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from openjarvis.engine.model_management import (
    ModelPullProgress,
    ModelPullProvider,
    ModelPullProviderError,
)
from openjarvis.engine.ollama import OllamaEngine


def _run_pull(
    payload: bytes,
    *,
    status_code: int = 200,
    handler=None,
) -> tuple[OllamaEngine, list[ModelPullProgress], httpx.Request | None]:
    requests: list[httpx.Request] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if handler is not None:
            return handler(request)
        return httpx.Response(
            status_code,
            content=payload,
            headers={"content-type": "application/x-ndjson"},
        )

    engine = OllamaEngine(host="http://ollama.test")
    engine._async_transport = httpx.MockTransport(mock_handler)
    progress: list[ModelPullProgress] = []
    asyncio.run(engine.pull_model("qwen3.5:4b", progress.append))
    return engine, progress, requests[0] if requests else None


def test_ollama_pull_sends_documented_streaming_payload_and_reports_progress() -> None:
    payload = (
        b'{"status":"downloading","digest":"sha256:a","total":100,"completed":25}\n'
        b'{"status":"success"}\n'
    )
    engine, progress, request = _run_pull(payload)
    try:
        assert isinstance(engine, ModelPullProvider)
        assert request is not None
        assert request.method == "POST"
        assert request.url.path == "/api/pull"
        assert json.loads(request.content) == {
            "model": "qwen3.5:4b",
            "stream": True,
        }
        assert progress == [ModelPullProgress(completed_bytes=25, total_bytes=100)]
    finally:
        engine.close()


@pytest.mark.parametrize(
    ("payload", "expected_code"),
    [
        (b"not-json\n", "ollama_protocol_error"),
        (b'{"status":"downloading","completed":10}\n', "ollama_protocol_error"),
        (b'{"error":"private provider response"}\n', "ollama_error"),
        (b'{"status":"downloading"}\n', "ollama_incomplete_stream"),
    ],
)
def test_ollama_pull_rejects_bad_or_incomplete_events(
    payload: bytes,
    expected_code: str,
) -> None:
    engine = OllamaEngine(host="http://ollama.test")
    engine._async_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=payload,
            headers={"content-type": "application/x-ndjson"},
        )
    )
    try:
        with pytest.raises(ModelPullProviderError) as exc_info:
            asyncio.run(engine.pull_model("qwen3.5:4b", lambda _progress: None))
        assert exc_info.value.code == expected_code
        assert "private provider response" not in str(exc_info.value)
    finally:
        engine.close()


def test_ollama_pull_aggregates_multiple_digests_and_status_only_events() -> None:
    payload = (
        b'{"status":"pulling digest-a","digest":"sha256:a","total":100,"completed":25}\n'
        b'{"status":"pulling digest-a","digest":"sha256:a","total":100,"completed":100}\n'
        b'{"status":"pulling digest-b","digest":"sha256:b","total":40,"completed":0}\n'
        b'{"status":"pulling digest-b","digest":"sha256:b","total":40,"completed":40}\n'
        b'{"status":"verifying sha256 digest"}\n'
        b'{"status":"writing manifest"}\n'
        b'{"status":"removing any unused layers"}\n'
        b'{"status":"success"}\n'
    )
    engine, progress, _request = _run_pull(payload)
    try:
        assert progress == [
            ModelPullProgress(completed_bytes=25, total_bytes=100),
            ModelPullProgress(completed_bytes=100, total_bytes=100),
            ModelPullProgress(completed_bytes=100, total_bytes=140),
            ModelPullProgress(completed_bytes=140, total_bytes=140),
        ]
    finally:
        engine.close()


def test_ollama_pull_accepts_total_before_completed() -> None:
    payload = (
        b'{"status":"pulling digest-a","digest":"sha256:a","total":100}\n'
        b'{"status":"pulling digest-a","digest":"sha256:a","total":100,"completed":40}\n'
        b'{"status":"success"}\n'
    )
    engine, progress, _request = _run_pull(payload)
    try:
        assert progress == [
            ModelPullProgress(completed_bytes=0, total_bytes=100),
            ModelPullProgress(completed_bytes=40, total_bytes=100),
        ]
    finally:
        engine.close()


def test_ollama_pull_sanitizes_http_error_body() -> None:
    engine = OllamaEngine(host="http://ollama.test")
    engine._async_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            400,
            json={"error": "private provider response"},
            request=request,
        )
    )
    try:
        with pytest.raises(ModelPullProviderError) as exc_info:
            asyncio.run(engine.pull_model("qwen3.5:4b", lambda _progress: None))
        assert exc_info.value.code == "ollama_http_error"
        assert "private provider response" not in str(exc_info.value)
    finally:
        engine.close()


def test_ollama_pull_maps_connection_failure_to_safe_error() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("private connection detail", request=request)

    engine = OllamaEngine(host="http://ollama.test")
    engine._async_transport = httpx.MockTransport(fail)
    try:
        with pytest.raises(ModelPullProviderError) as exc_info:
            asyncio.run(engine.pull_model("qwen3.5:4b", lambda _progress: None))
        assert exc_info.value.code == "ollama_unreachable"
        assert "private connection detail" not in str(exc_info.value)
    finally:
        engine.close()
