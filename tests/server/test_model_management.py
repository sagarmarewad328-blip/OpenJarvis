"""Tests for model pull / delete API endpoints and streaming resilience."""

from __future__ import annotations

import asyncio
import httpx
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from openjarvis.server.app import create_app  # noqa: E402
from openjarvis.engine.model_management import ModelPullProgress  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_engine(engine_id="mock", models=None):
    engine = MagicMock()
    engine.engine_id = engine_id
    engine.health.return_value = True
    engine.list_models.return_value = models or ["test-model"]
    engine.generate.return_value = {
        "content": "Hello",
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        "model": "test-model",
        "finish_reason": "stop",
    }

    async def mock_stream(messages, *, model, temperature=0.7, max_tokens=1024, **kw):
        for token in ["Hello", " ", "world"]:
            yield token

    engine.stream = mock_stream
    return engine


def _make_ollama_engine(models=None):
    """Create a mock engine that looks like OllamaEngine."""
    engine = _make_engine(engine_id="ollama", models=models)
    engine._host = "http://localhost:11434"
    return engine


class ImmediatePullProvider:
    async def pull_model(self, model, on_progress) -> None:
        on_progress(ModelPullProgress(completed_bytes=100, total_bytes=100))


class RecordingPullProvider:
    def __init__(self, *, host: str) -> None:
        import threading

        self.host = host
        self.models: list[str] = []
        self.started = threading.Event()

    async def pull_model(self, model, on_progress) -> None:
        self.models.append(model)
        self.started.set()
        on_progress(ModelPullProgress(completed_bytes=100, total_bytes=100))


class BlockingPullProvider:
    def __init__(self) -> None:
        import threading

        self.started = threading.Event()
        self.release = threading.Event()

    async def pull_model(self, model, on_progress) -> None:
        self.started.set()
        import asyncio

        while not self.release.is_set():
            await asyncio.sleep(0.01)


def _app(engine, engine_name="mock", provider=None, api_key=""):
    return create_app(
        engine,
        "test-model",
        engine_name=engine_name,
        model_pull_provider=provider,
        api_key=api_key,
    )


_MODEL_MUTATIONS = (
    ("POST", "/v1/models/pull", {"model": "qwen3.5:2b"}),
    ("DELETE", "/v1/models/qwen3.5:2b", None),
)


@pytest.mark.parametrize(("method", "path", "body"), _MODEL_MUTATIONS)
@pytest.mark.parametrize("engine_case", ["wrong-name", "wrong-key", "missing-host"])
def test_model_management_requires_an_ollama_host(method, path, body, engine_case):
    from openjarvis.engine.multi import MultiEngine

    engine_name = "ollama"
    if engine_case == "missing-host":
        engine = _make_engine(engine_id="ollama")
    else:
        engine = _make_engine(engine_id="vllm")
        engine._host = "http://127.0.0.1:8000"
        if engine_case == "wrong-key":
            engine = MultiEngine([("ollama", engine)])
            engine_name = "multi"
    client = TestClient(_app(engine, engine_name=engine_name))

    with patch("httpx.AsyncClient") as mock_client:
        expected_status = 503 if method == "POST" else 501
        assert client.request(method, path, json=body).status_code == expected_status
        mock_client.assert_not_called()


@pytest.mark.parametrize(("method", "path", "body"), _MODEL_MUTATIONS)
def test_wrapped_model_management_keeps_bearer_auth(method, path, body):
    from openjarvis.engine.multi import MultiEngine
    from openjarvis.security.guardrails import GuardrailsEngine

    engine = GuardrailsEngine(MultiEngine([("ollama", _make_ollama_engine())]))
    provider = ImmediatePullProvider() if method == "POST" else None
    client = TestClient(
        create_app(
            engine,
            "test-model",
            api_key="fixture-key",
            model_pull_provider=provider,
        )
    )

    with patch("httpx.AsyncClient") as mock_client:
        assert client.request(method, path, json=body).status_code == 401
        invalid = client.request(
            method, path, json=body, headers={"Authorization": "Bearer wrong-key"}
        )
        assert invalid.status_code == 401
        mock_client.assert_not_called()

        instance = mock_client.return_value.__aenter__.return_value
        method_name = "post" if method == "POST" else "request"
        setattr(instance, method_name, AsyncMock(return_value=MagicMock()))
        allowed = client.request(
            method, path, json=body, headers={"Authorization": "Bearer fixture-key"}
        )
        assert allowed.status_code == (202 if method == "POST" else 200)
        if method == "DELETE":
            getattr(instance, method_name).assert_awaited_once()


# ---------------------------------------------------------------------------
# Model pull endpoint
# ---------------------------------------------------------------------------


class TestModelPull:
    def test_pull_requires_model_field(self):
        engine = _make_ollama_engine()
        client = TestClient(
            _app(engine, engine_name="ollama", provider=ImmediatePullProvider())
        )
        resp = client.post("/v1/models/pull", json={})
        assert resp.status_code == 400

    @pytest.mark.parametrize(
        "body",
        [
            [],
            {"model": None},
            {"model": 123},
            {"model": "   "},
        ],
    )
    def test_pull_rejects_invalid_model_bodies_with_400(self, body):
        client = TestClient(
            _app(_make_ollama_engine(), provider=ImmediatePullProvider())
        )
        resp = client.post("/v1/models/pull", json=body)
        assert resp.status_code == 400

    def test_pull_rejects_null_json_with_400(self):
        client = TestClient(
            _app(_make_ollama_engine(), provider=ImmediatePullProvider())
        )
        resp = client.post(
            "/v1/models/pull",
            content="null",
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 400

    def test_pull_rejects_invalid_json_with_400(self):
        client = TestClient(
            _app(_make_ollama_engine(), provider=ImmediatePullProvider())
        )
        resp = client.post(
            "/v1/models/pull",
            content="{",
            headers={"content-type": "application/json"},
        )
        assert resp.status_code == 400

    def test_pull_returns_503_when_provider_is_unavailable(self):
        client = TestClient(_app(_make_engine()))
        resp = client.post("/v1/models/pull", json={"model": "qwen3.5:4b"})
        assert resp.status_code == 503

    def test_pull_success(self):
        engine = _make_ollama_engine()
        client = TestClient(
            _app(engine, engine_name="ollama", provider=ImmediatePullProvider())
        )
        resp = client.post("/v1/models/pull", json={"model": "qwen3.5:4b"})

        assert resp.status_code == 202
        data = resp.json()
        assert len(data["job_id"]) == 32
        assert data["status"] in {"queued", "running", "completed"}
        assert data["model"] == "qwen3.5:4b"
        assert set(data) == {
            "job_id",
            "model",
            "status",
            "completed_bytes",
            "total_bytes",
            "percent",
            "error_code",
            "error_message",
        }

    def test_pull_rejects_unsupported_model(self):
        client = TestClient(
            _app(_make_ollama_engine(), provider=ImmediatePullProvider())
        )
        resp = client.post("/v1/models/pull", json={"model": "unsupported:model"})
        assert resp.status_code == 400

    def test_pull_status_and_duplicate_active_job(self):
        provider = BlockingPullProvider()
        app = _app(_make_ollama_engine(), provider=provider)

        with TestClient(app) as client:
            try:
                first = client.post(
                    "/v1/models/pull", json={"model": "qwen3.5:4b"}
                )
                assert first.status_code == 202
                first_job = first.json()
                assert provider.started.wait(timeout=2)

                duplicate = client.post(
                    "/v1/models/pull", json={"model": "qwen3.5:4b"}
                )
                assert duplicate.status_code == 202
                assert duplicate.json()["job_id"] == first_job["job_id"]

                status = client.get(f"/v1/models/pull/{first_job['job_id']}")
                assert status.status_code == 200
                assert status.json()["status"] == "running"

                unknown = client.get("/v1/models/pull/does-not-exist")
                assert unknown.status_code == 404
            finally:
                provider.release.set()

    def test_simultaneous_duplicate_posts_share_one_job(self):
        provider = BlockingPullProvider()
        app = _app(_make_ollama_engine(), provider=provider)

        async def run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                responses = await asyncio.gather(
                    client.post("/v1/models/pull", json={"model": "qwen3.5:4b"}),
                    client.post("/v1/models/pull", json={"model": "qwen3.5:4b"}),
                )

            assert [response.status_code for response in responses] == [202, 202]
            assert responses[0].json()["job_id"] == responses[1].json()["job_id"]
            provider.release.set()
            await app.state.model_pull_manager.shutdown()

        asyncio.run(run())

    def test_model_pull_endpoints_require_authentication_when_configured(self):
        app = _app(_make_ollama_engine(), provider=ImmediatePullProvider(), api_key="key")
        client = TestClient(app)

        post = client.post("/v1/models/pull", json={"model": "qwen3.5:4b"})
        get = client.get("/v1/models/pull/unknown")

        assert post.status_code == 401
        assert get.status_code == 401

    def test_model_pull_endpoints_accept_valid_authentication(self):
        app = _app(_make_ollama_engine(), provider=ImmediatePullProvider(), api_key="key")
        client = TestClient(app)
        headers = {"Authorization": "Bearer key"}

        post = client.post(
            "/v1/models/pull",
            json={"model": "qwen3.5:4b"},
            headers=headers,
        )
        get = client.get(
            f"/v1/models/pull/{post.json()['job_id']}",
            headers=headers,
        )

        assert post.status_code == 202
        assert get.status_code == 200

    def test_pull_openapi_schema_is_flat_and_explicit(self):
        client = TestClient(_app(_make_engine(), provider=ImmediatePullProvider()))
        schema = client.get("/openapi.json").json()
        post = schema["paths"]["/v1/models/pull"]["post"]
        get = schema["paths"]["/v1/models/pull/{job_id}"]["get"]

        assert post["requestBody"]["content"]["application/json"]["schema"]
        assert post["responses"]["202"]["content"]["application/json"]["schema"]
        assert get["responses"]["200"]["content"]["application/json"]["schema"]

    def test_full_fastapi_lifespan_shutdown_finalizes_active_job(self):
        provider = BlockingPullProvider()
        app = _app(_make_ollama_engine(), provider=provider)

        with TestClient(app) as client:
            response = client.post(
                "/v1/models/pull",
                json={"model": "qwen3.5:4b"},
            )
            job_id = response.json()["job_id"]
            assert provider.started.wait(timeout=2)

        job = app.state.model_pull_manager._jobs[job_id]
        assert job.status.value == "failed"
        assert job.error_code == "job_interrupted"

    def test_pull_unwraps_multi_engine_and_wrappers(self):
        from openjarvis.core.events import EventBus
        from openjarvis.engine.multi import MultiEngine
        from openjarvis.security.guardrails import GuardrailsEngine
        from openjarvis.telemetry.instrumented_engine import InstrumentedEngine

        bus = EventBus()
        ollama = _make_ollama_engine(models=["qwen3.5:2b"])
        ollama._host = "http://127.0.0.1:11435"
        nim = _make_engine(engine_id="nim", models=["meta/llama-3.1-8b"])
        multi = MultiEngine([("ollama", InstrumentedEngine(ollama, bus)), ("nim", nim)])
        wrapped = GuardrailsEngine(InstrumentedEngine(multi, bus))
        provider = RecordingPullProvider(host=ollama._host)
        client = TestClient(
            _app(wrapped, engine_name="multi", provider=provider)
        )

        resp = client.post("/v1/models/pull", json={"model": "qwen3.5:2b"})

        assert resp.status_code == 202
        assert resp.json()["model"] == "qwen3.5:2b"
        assert provider.started.wait(timeout=2)
        assert provider.models == ["qwen3.5:2b"]
        assert provider.host == "http://127.0.0.1:11435"

    def test_pull_uses_custom_host_through_instrumented_engine(self):
        from openjarvis.core.events import EventBus
        from openjarvis.engine.ollama import OllamaEngine
        from openjarvis.telemetry.instrumented_engine import InstrumentedEngine
        import threading

        ollama = _make_ollama_engine(models=["qwen3.5:2b"])
        ollama._host = "http://127.0.0.1:11435"
        wrapped = InstrumentedEngine(ollama, EventBus())
        provider = OllamaEngine(host=ollama._host)
        requests = []
        request_seen = threading.Event()

        def pull_handler(request):
            requests.append(request)
            request_seen.set()
            return httpx.Response(
                200,
                content=b'{"status":"success"}\n',
                headers={"content-type": "application/x-ndjson"},
            )

        provider._async_transport = httpx.MockTransport(pull_handler)
        client = TestClient(
            _app(wrapped, engine_name="ollama", provider=provider)
        )

        try:
            resp = client.post("/v1/models/pull", json={"model": "qwen3.5:2b"})

            assert resp.status_code == 202
            assert request_seen.wait(timeout=2)
            assert requests[0].url == httpx.URL(
                "http://127.0.0.1:11435/api/pull"
            )
            assert json.loads(requests[0].content) == {
                "model": "qwen3.5:2b",
                "stream": True,
            }
        finally:
            provider.close()

    def test_pull_rejects_multi_engine_without_ollama(self):
        from openjarvis.engine.multi import MultiEngine

        vllm = _make_engine(engine_id="vllm", models=["llama"])
        nim = _make_engine(engine_id="nim", models=["meta/llama"])
        multi = MultiEngine([("vllm", vllm), ("nim", nim)])
        client = TestClient(_app(multi, engine_name="multi"))

        resp = client.post("/v1/models/pull", json={"model": "qwen3.5:2b"})
        assert resp.status_code == 503


# ---------------------------------------------------------------------------
# Model delete endpoint
# ---------------------------------------------------------------------------


class TestModelDelete:
    def test_delete_rejects_non_ollama(self):
        engine = _make_engine(engine_id="vllm")
        client = TestClient(_app(engine, engine_name="vllm"))
        resp = client.delete("/v1/models/test-model")
        assert resp.status_code == 501

    def test_delete_success(self):
        engine = _make_ollama_engine()
        client = TestClient(_app(engine, engine_name="ollama"))

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = MockClient.return_value.__aenter__.return_value
            instance.request = AsyncMock(return_value=mock_resp)

            resp = client.delete("/v1/models/qwen3:0.6b")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "deleted"
        assert data["model"] == "qwen3:0.6b"
        instance.request.assert_awaited_once_with(
            "DELETE",
            "/api/delete",
            json={"name": "qwen3:0.6b"},
        )

    def test_delete_unwraps_multi_engine_and_wrappers(self):
        from openjarvis.core.events import EventBus
        from openjarvis.engine.multi import MultiEngine
        from openjarvis.security.guardrails import GuardrailsEngine
        from openjarvis.telemetry.instrumented_engine import InstrumentedEngine

        bus = EventBus()
        ollama = _make_ollama_engine(models=["qwen3:0.6b"])
        ollama._host = "http://127.0.0.1:11435"
        nim = _make_engine(engine_id="nim", models=["meta/llama-3.1-8b"])
        multi = MultiEngine([("ollama", InstrumentedEngine(ollama, bus)), ("nim", nim)])
        wrapped = GuardrailsEngine(InstrumentedEngine(multi, bus))
        client = TestClient(_app(wrapped, engine_name="multi"))

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = MockClient.return_value.__aenter__.return_value
            instance.request = AsyncMock(return_value=mock_resp)

            resp = client.delete("/v1/models/qwen3:0.6b")

        assert resp.status_code == 200
        assert resp.json() == {"status": "deleted", "model": "qwen3:0.6b"}
        MockClient.assert_called_once_with(
            base_url="http://127.0.0.1:11435", timeout=30.0
        )
        instance.request.assert_awaited_once_with(
            "DELETE",
            "/api/delete",
            json={"name": "qwen3:0.6b"},
        )

    def test_delete_rejects_multi_engine_without_ollama(self):
        from openjarvis.engine.multi import MultiEngine

        vllm = _make_engine(engine_id="vllm", models=["llama"])
        nim = _make_engine(engine_id="nim", models=["meta/llama"])
        multi = MultiEngine([("vllm", vllm), ("nim", nim)])
        client = TestClient(_app(multi, engine_name="multi"))

        resp = client.delete("/v1/models/qwen3:0.6b")
        assert resp.status_code == 501

    def test_delete_does_not_target_ollama_when_another_engine_owns_the_model(self):
        from openjarvis.engine.multi import MultiEngine

        model = "qwen3:0.6b"
        ollama = _make_ollama_engine(models=[model])
        vllm = _make_engine(engine_id="vllm", models=[model])
        multi = MultiEngine([("ollama", ollama), ("vllm", vllm)])
        assert multi.engine_key_for(model) == "vllm"
        client = TestClient(_app(multi, engine_name="multi"))

        with patch("httpx.AsyncClient") as mock_client:
            assert client.delete(f"/v1/models/{model}").status_code == 501
            mock_client.assert_not_called()

    @pytest.mark.parametrize(
        ("other_port", "owner_known", "expected_port"),
        [(11435, False, None), (11434, False, 11434), (11435, True, 11435)],
        ids=["ambiguous-hosts", "shared-host", "known-owner"],
    )
    def test_delete_uses_only_an_unambiguous_ollama_host(
        self, other_port, owner_known, expected_port
    ):
        from openjarvis.engine.multi import MultiEngine

        model = "qwen3:0.6b"
        first = _make_ollama_engine(models=["first-model"])
        first._host = "http://127.0.0.1:11434"
        second = _make_ollama_engine(models=[model if owner_known else "second-model"])
        second._host = f"http://127.0.0.1:{other_port}"
        multi = MultiEngine([("first", first), ("second", second)])
        client = TestClient(_app(multi, engine_name="multi"))

        with patch("httpx.AsyncClient") as mock_client:
            instance = mock_client.return_value.__aenter__.return_value
            instance.request = AsyncMock(return_value=MagicMock())
            response = client.delete(f"/v1/models/{model}")

        if expected_port is None:
            assert response.status_code == 501
            mock_client.assert_not_called()
        else:
            assert response.status_code == 200
            mock_client.assert_called_once_with(
                base_url=f"http://127.0.0.1:{expected_port}", timeout=30.0
            )
            instance.request.assert_awaited_once_with(
                "DELETE", "/api/delete", json={"name": model}
            )


# ---------------------------------------------------------------------------
# Streaming resilience
# ---------------------------------------------------------------------------


class TestStreamingResilience:
    """Verify streaming handles errors gracefully."""

    def test_stream_error_returns_error_chunk(self):
        """When the engine raises during streaming, error is sent as content."""
        engine = _make_engine()

        async def failing_stream(messages, *, model, **kw):
            yield "partial"
            raise RuntimeError("model not found")

        engine.stream = failing_stream
        app = create_app(engine, "test-model")
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "bad-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )
        assert resp.status_code == 200

        # Should contain partial content + error message + [DONE]
        text = resp.text
        assert "partial" in text
        assert "model not found" in text
        assert "[DONE]" in text

    def test_stream_tokens_arrive(self):
        """Verify tokens stream through correctly (not batched)."""
        engine = _make_engine()
        app = create_app(engine, "test-model")
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )
        assert resp.status_code == 200

        # Collect tokens
        tokens = []
        for line in resp.text.strip().split("\n"):
            if line.startswith("data:") and "[DONE]" not in line:
                data = json.loads(line[5:].strip())
                content = data.get("choices", [{}])[0].get("delta", {}).get("content")
                if content:
                    tokens.append(content)

        assert tokens == ["Hello", " ", "world"]

    def test_stream_without_agent_uses_direct_engine(self):
        """When no tools in request, streaming should use engine.stream directly
        even if an agent is configured (for real token-by-token output)."""
        from openjarvis.agents._stubs import AgentResult

        engine = _make_engine()
        agent = MagicMock()
        agent.agent_id = "simple"
        agent._tools = []
        agent.run.return_value = AgentResult(
            content="agent response",
            turns=1,
        )

        app = create_app(engine, "test-model", agent=agent)
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
                # No tools — should use direct engine stream
            },
        )
        assert resp.status_code == 200

        # Should get engine tokens, not agent response
        tokens = []
        for line in resp.text.strip().split("\n"):
            if line.startswith("data:") and "[DONE]" not in line:
                data = json.loads(line[5:].strip())
                content = data.get("choices", [{}])[0].get("delta", {}).get("content")
                if content:
                    tokens.append(content)

        assert "".join(tokens) == "Hello world"
        # Agent.run should NOT have been called
        agent.run.assert_not_called()


# ---------------------------------------------------------------------------
# Models endpoint
# ---------------------------------------------------------------------------


class TestModelsEndpointExtended:
    def test_models_list_multiple(self):
        engine = _make_engine(
            models=["qwen3.5:4b", "qwen3.5:9b", "qwen3:0.6b"],
        )
        app = create_app(engine, "qwen3.5:4b")
        client = TestClient(app)
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        ids = [m["id"] for m in resp.json()["data"]]
        assert "qwen3.5:4b" in ids
        assert "qwen3.5:9b" in ids
        assert "qwen3:0.6b" in ids

    def test_models_list_filters_embedding_only_models(self):
        engine = _make_engine(
            models=["nomic-embed-text", "all-minilm:latest", "qwen3.5:4b"],
        )
        client = TestClient(create_app(engine, "qwen3.5:4b"))

        resp = client.get("/v1/models")

        assert resp.status_code == 200
        assert [m["id"] for m in resp.json()["data"]] == ["qwen3.5:4b"]

    def test_models_list_returns_empty_when_only_embedders_are_installed(self):
        engine = _make_engine(
            models=["nomic-embed-text", "hf.co/BAAI/bge-m3:latest"],
        )
        client = TestClient(create_app(engine, "nomic-embed-text"))

        resp = client.get("/v1/models")

        assert resp.status_code == 200
        assert resp.json()["data"] == []

    def test_models_empty_engine(self):
        """When engine.list_models() returns empty, endpoint still succeeds."""
        engine = _make_engine(models=[])
        app = create_app(engine, "test-model")
        client = TestClient(app)
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        # The endpoint returns whatever list_models() gives
        assert resp.json()["object"] == "list"

    def test_models_list_offloads_engine_list_models(self):
        engine = _make_engine(models=["qwen3.5:4b"])
        app = create_app(engine, "qwen3.5:4b")
        client = TestClient(app)

        with patch(
            "openjarvis.server.routes.asyncio.to_thread",
            new_callable=AsyncMock,
        ) as mock_to_thread:
            mock_to_thread.return_value = ["qwen3.5:4b"]
            resp = client.get("/v1/models")

        assert resp.status_code == 200
        assert [m["id"] for m in resp.json()["data"]] == ["qwen3.5:4b"]
        mock_to_thread.assert_awaited_once_with(engine.list_models)
