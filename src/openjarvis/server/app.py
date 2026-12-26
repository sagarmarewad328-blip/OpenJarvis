"""FastAPI application factory for the OpenJarvis API server."""

from __future__ import annotations

import logging
import math
import os
import pathlib
import threading
import time

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from openjarvis.engine.model_management import ModelPullProvider
from openjarvis.server.analytics_routes import (
    configure_analytics,
    stop_analytics,
)
from openjarvis.server.analytics_routes import (
    router as analytics_router,
)
from openjarvis.server.api_routes import include_all_routes
from openjarvis.server.auth_middleware import _is_valid_api_key
from openjarvis.server.comparison import comparison_router
from openjarvis.server.connectors_router import create_connectors_router
from openjarvis.server.dashboard import dashboard_router
from openjarvis.server.digest_routes import create_digest_router
from openjarvis.server.model_pull_manager import ModelPullManager
from openjarvis.server.research_router import router as research_router
from openjarvis.server.routes import router
from openjarvis.server.upload_router import router as upload_router

logger = logging.getLogger(__name__)
_MANAGED_SHUTDOWN_GRACE_SECONDS = 0.25
_MANAGED_SHUTDOWN_DRAIN_SECONDS = 10.0


def _restore_sendblue_bindings(app: FastAPI) -> None:
    """Restore SendBlue channel bindings from the database on startup.

    If a SendBlue binding was created via the Messaging tab and the server
    restarts, this ensures the ChannelBridge + DeepResearchAgent are wired
    up so incoming webhooks continue to work.
    """
    try:
        mgr = getattr(app.state, "agent_manager", None)
        if mgr is None:
            return

        # Check all agents for sendblue bindings
        for agent in mgr.list_agents():
            agent_id = agent.get("id", agent.get("agent_id", ""))
            bindings = mgr.list_channel_bindings(agent_id)
            for b in bindings:
                if b.get("channel_type") != "sendblue":
                    continue
                config = b.get("config", {})
                api_key_id = config.get("api_key_id", "")
                api_secret_key = config.get("api_secret_key", "")
                from_number = config.get("from_number", "")
                if not api_key_id or not api_secret_key:
                    continue

                from openjarvis.channels.sendblue import SendBlueChannel

                sb = SendBlueChannel(
                    api_key_id=api_key_id,
                    api_secret_key=api_secret_key,
                    from_number=from_number,
                )
                sb.connect()
                app.state.sendblue_channel = sb

                # Create ChannelBridge if none exists
                bridge = getattr(app.state, "channel_bridge", None)
                if bridge and hasattr(bridge, "_channels"):
                    bridge._channels["sendblue"] = sb
                else:
                    from openjarvis.server.channel_bridge import ChannelBridge
                    from openjarvis.server.session_store import SessionStore

                    session_store = SessionStore()
                    engine = getattr(app.state, "engine", None)
                    dr_agent = None
                    if engine:
                        from openjarvis.server.agent_manager_routes import (
                            _build_deep_research_tools,
                        )

                        tools = _build_deep_research_tools(engine=engine, model="")
                        if tools:
                            from openjarvis.agents.deep_research import (
                                DeepResearchAgent,
                            )

                            model_name = getattr(app.state, "model", "") or getattr(
                                engine, "_model", ""
                            )
                            dr_agent = DeepResearchAgent(
                                engine=engine,
                                model=model_name,
                                tools=tools,
                                bus=getattr(app.state, "bus", None),
                                capability_policy=getattr(
                                    app.state, "capability_policy", None
                                ),
                                rate_limiter=getattr(app.state, "rate_limiter", None),
                                agent_id=agent_id,
                            )

                    bus = getattr(app.state, "bus", None)
                    if bus is None:
                        from openjarvis.core.events import EventBus

                        bus = EventBus()

                    app.state.channel_bridge = ChannelBridge(
                        channels={"sendblue": sb},
                        session_store=session_store,
                        bus=bus,
                        agent_manager=mgr,
                        deep_research_agent=dr_agent,
                    )

                logger.info(
                    "Restored SendBlue channel binding: %s",
                    from_number,
                )
                return  # Only need one SendBlue binding
    except Exception as exc:
        logger.debug("SendBlue binding restore skipped: %s", exc)


# No-cache headers applied to static file responses
_NO_CACHE_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache",
    "Expires": "0",
}


class _NoCacheStaticFiles(StaticFiles):
    """StaticFiles subclass that adds no-cache headers to every response."""

    async def __call__(self, scope, receive, send):
        async def _send_with_headers(message):
            if message["type"] == "http.response.start":
                extra = [(k.encode(), v.encode()) for k, v in _NO_CACHE_HEADERS.items()]
                # Remove etag and last-modified
                existing = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.lower() not in (b"etag", b"last-modified")
                ]
                message = {**message, "headers": existing + extra}
            await send(message)

        await super().__call__(scope, receive, _send_with_headers)


def _build_task_service_from_config(
    tasks_cfg,
    *,
    config,
    engine,
    model: str,
    bus,
    memory_backend,
    capability_policy,
    rate_limiter,
    approval_verifier,
    approval_db_path: str = "",
):
    """Strictly validate ``TasksConfig`` and construct an owned ``TaskService``."""
    from openjarvis.agents.tool_resolver import (
        ensure_registries_populated,
        resolve_agent_tools,
    )
    from openjarvis.core.config import TasksConfig
    from openjarvis.security.boundary import BoundaryGuard
    from openjarvis.security.capabilities import CapabilityPolicy
    from openjarvis.security.rate_limiter import RateLimiter
    from openjarvis.security.scanner import PIIScanner, SecretScanner
    from openjarvis.tasks.approval import _has_control_chars, _is_strict_int
    from openjarvis.tasks.service import (
        MAX_CONCURRENT_TASKS_LIMIT,
        MAX_PENDING_PLANS_LIMIT,
        MAX_PENDING_PLAN_TTL_SECONDS,
        MAX_TASK_TIMEOUT_SECONDS,
        TaskService,
    )
    from openjarvis.tasks.store import SQLiteTaskStore
    from openjarvis.tasks.tool_catalog import build_tool_catalog
    from openjarvis.tasks.verifier import _is_valid_ident

    if not isinstance(tasks_cfg, TasksConfig):
        raise RuntimeError("Tasks configuration must be a TasksConfig")
    if type(tasks_cfg.enabled) is not bool:
        raise RuntimeError("Tasks enabled setting must be a boolean")

    db_path = tasks_cfg.db_path
    if (
        type(db_path) is not str
        or not db_path.strip()
        or db_path != db_path.strip()
        or "\x00" in db_path
        or _has_control_chars(db_path)
        or db_path == ":memory:"
    ):
        raise RuntimeError("Tasks db_path must be a valid non-memory file path")
    expanded_db_path = pathlib.Path(db_path).expanduser()
    if not expanded_db_path.is_absolute():
        raise RuntimeError("Tasks db_path must be an absolute path")
    resolved_db_path = expanded_db_path.resolve(strict=False)
    if approval_db_path:
        try:
            resolved_approval_path = (
                pathlib.Path(approval_db_path).expanduser().resolve(strict=False)
            )
        except Exception:
            resolved_approval_path = None
        if resolved_approval_path is not None and resolved_db_path == resolved_approval_path:
            raise RuntimeError("Tasks db_path must be isolated from task_approvals.db")

    raw_tools = tasks_cfg.allowed_tools
    if not isinstance(raw_tools, list) or not raw_tools:
        raise RuntimeError("Tasks requires a non-empty allowed_tools allowlist")
    clean_tools: list[str] = []
    seen_tools: set[str] = set()
    for name in raw_tools:
        if type(name) is not str or not _is_valid_ident(name):
            raise RuntimeError("Tasks allowed_tools entries must be valid identifiers")
        if "*" in name or name.startswith(("mcp:", "mcp__", "mcp_")):
            raise RuntimeError("Tasks allowed_tools must not contain wildcards or MCP tools")
        if name in seen_tools:
            raise RuntimeError("Tasks allowed_tools must not contain duplicates")
        seen_tools.add(name)
        clean_tools.append(name)

    if (
        type(tasks_cfg.default_timeout) not in (int, float)
        or not math.isfinite(tasks_cfg.default_timeout)
        or not (0.0 < float(tasks_cfg.default_timeout) <= MAX_TASK_TIMEOUT_SECONDS)
    ):
        raise RuntimeError("Tasks default_timeout is out of valid bounds")
    if (
        not _is_strict_int(tasks_cfg.max_planner_tokens)
        or tasks_cfg.max_planner_tokens <= 0
    ):
        raise RuntimeError("Tasks max_planner_tokens must be a positive integer")
    if not _is_strict_int(tasks_cfg.pending_plan_ttl_seconds) or not (
        1 <= tasks_cfg.pending_plan_ttl_seconds <= MAX_PENDING_PLAN_TTL_SECONDS
    ):
        raise RuntimeError("Tasks pending_plan_ttl_seconds is out of valid bounds")
    if not _is_strict_int(tasks_cfg.max_pending_plans) or not (
        1 <= tasks_cfg.max_pending_plans <= MAX_PENDING_PLANS_LIMIT
    ):
        raise RuntimeError("Tasks max_pending_plans is out of valid bounds")
    if not _is_strict_int(tasks_cfg.max_concurrent_tasks) or not (
        1 <= tasks_cfg.max_concurrent_tasks <= MAX_CONCURRENT_TASKS_LIMIT
    ):
        raise RuntimeError("Tasks max_concurrent_tasks is out of valid bounds")
    if (
        type(tasks_cfg.shutdown_timeout_seconds) not in (int, float)
        or not math.isfinite(tasks_cfg.shutdown_timeout_seconds)
        or float(tasks_cfg.shutdown_timeout_seconds) < 0.0
    ):
        raise RuntimeError("Tasks shutdown_timeout_seconds must be finite and >= 0")

    if not isinstance(capability_policy, CapabilityPolicy):
        raise RuntimeError("Tasks requires an enabled CapabilityPolicy")
    if capability_policy._default_deny is not True:
        raise RuntimeError("Tasks requires deny-by-default CapabilityPolicy")
    if not isinstance(rate_limiter, RateLimiter):
        raise RuntimeError("Tasks requires an enabled RateLimiter")

    # Resolve allowlisted tools once (MCP disabled) to verify existence, reject
    # MCP entries, and determine whether an outbound BoundaryGuard is required.
    ensure_registries_populated()
    resolved = resolve_agent_tools(
        {"config": {"tools": clean_tools, "mcp_tools": False}},
        engine=engine,
        model=model,
        memory_backend=memory_backend,
        app_config=config,
    )
    try:
        catalog = build_tool_catalog(resolved, allow_mcp=False)
        for name in clean_tools:
            entry = catalog.entries.get(name)
            if entry is None:
                raise RuntimeError(f"Tasks allowed tool is not available: {name}")
            if getattr(entry, "is_mcp", False):
                raise RuntimeError("Tasks must not enable MCP tools")
        has_external_tools = any(
            not getattr(tool, "is_local", True) for tool in resolved.instances
        )
    finally:
        resolved.close()

    sec_cfg = getattr(config, "security", None)
    sec_enabled = bool(getattr(sec_cfg, "enabled", False))
    sec_mode = getattr(sec_cfg, "mode", "")
    scanners = []
    if sec_enabled:
        if getattr(sec_cfg, "secret_scanner", False):
            scanners.append(SecretScanner())
        if getattr(sec_cfg, "pii_scanner", False):
            scanners.append(PIIScanner())

    boundary_guard = None
    if sec_enabled and sec_mode in {"redact", "block"} and scanners:
        boundary_guard = BoundaryGuard(
            mode=sec_mode,
            enabled=True,
            bus=bus,
            scanners=scanners,
        )
    elif has_external_tools:
        raise RuntimeError(
            "External task tools require enabled security scanners and redact or block mode"
        )

    store = SQLiteTaskStore(db_path=expanded_db_path)
    try:
        return TaskService(
            engine=engine,
            model=model,
            allowed_tools=clean_tools,
            store=store,
            capability_policy=capability_policy,
            rate_limiter=rate_limiter,
            boundary_guard=boundary_guard,
            approval_verifier=approval_verifier,
            bus=bus,
            memory_backend=memory_backend,
            app_config=config,
            default_timeout=float(tasks_cfg.default_timeout),
            max_planner_tokens=tasks_cfg.max_planner_tokens,
            pending_plan_ttl_seconds=tasks_cfg.pending_plan_ttl_seconds,
            max_pending_plans=tasks_cfg.max_pending_plans,
            max_concurrent_tasks=tasks_cfg.max_concurrent_tasks,
            owns_store=True,
        )
    except BaseException:
        store.close()
        raise


def create_app(
    engine,
    model: str,
    *,
    agent=None,
    bus=None,
    engine_name: str = "",
    agent_name: str = "",
    channel_bridge=None,
    config=None,
    memory_backend=None,
    own_memory_backend: bool = False,
    memory_service=None,
    speech_backend=None,
    agent_manager=None,
    agent_scheduler=None,
    mcp_tools=None,
    mcp_clients=None,
    capability_policy=None,
    rate_limiter=None,
    audit_logger=None,
    task_approval_verifier=None,
    task_approval_store=None,
    approval_user_resolver=None,
    task_service=None,
    model_pull_provider: ModelPullProvider | None = None,
    api_key: str = "",
    webhook_config: dict | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Parameters
    ----------
    engine:
        The inference engine to use for completions.
    model:
        Default model name.
    agent:
        Optional agent instance for agent-mode completions.
    bus:
        Optional event bus for telemetry.
    channel_bridge:
        Optional channel bridge for multi-platform messaging.
    config:
        Optional JarvisConfig for other settings.
    """
    original_engine = engine
    security_enabled = config is not None and getattr(
        getattr(config, "security", None), "enabled", False
    )
    if security_enabled:
        if bus is None:
            from openjarvis.core.events import EventBus

            bus = EventBus(record_history=False)
        if any(
            primitive is None
            for primitive in (capability_policy, rate_limiter, audit_logger)
        ):
            # Programmatic factory callers must receive the same config-driven
            # enforcement as ``jarvis serve``. Explicitly injected primitives
            # remain authoritative; only missing pieces are derived.
            from openjarvis.security import setup_security

            derived_security = setup_security(config, engine, bus)
            engine = derived_security.engine
            if capability_policy is None:
                capability_policy = derived_security.capability_policy
            if rate_limiter is None:
                rate_limiter = derived_security.rate_limiter
            if audit_logger is None:
                audit_logger = derived_security.audit_logger

    # A pre-built tool-using agent is part of the factory's remote execution
    # surface too. Fill only missing executor fields so explicit per-agent
    # wiring remains authoritative.
    if agent is not None and getattr(agent, "_engine", None) is original_engine:
        agent._engine = engine
    from openjarvis.security.runtime import wire_agent_security

    wire_agent_security(
        agent,
        bus=bus,
        capability_policy=capability_policy,
        rate_limiter=rate_limiter,
        agent_id=(
            agent_name
            or getattr(agent, "_runtime_agent_id", "")
            or getattr(agent, "agent_id", "")
        ),
        overwrite=False,
        synchronize_runtime_cache=True,
    )

    app = FastAPI(
        title="OpenJarvis API",
        description="OpenAI-compatible API server for OpenJarvis",
        version="0.1.0",
    )

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation_error(
        request: Request, exc: RequestValidationError
    ):
        # The model-pull contract uses 400 for malformed request bodies while
        # retaining the formal Pydantic request schema and OpenAPI metadata.
        if request.method == "POST" and request.url.path == "/v1/models/pull":
            return JSONResponse(
                {"detail": "Invalid model-pull request body"},
                status_code=400,
            )
        return await request_validation_exception_handler(request, exc)

    from fastapi.middleware.cors import CORSMiddleware

    # Allow deployments to pin the exact browser origins via
    # OPENJARVIS_CORS_ORIGINS (comma-separated). On an exposed server this
    # should be set to your real frontend origin(s) only — never "*", which
    # combined with allow_credentials=True would let any website call the API
    # in the user's authenticated context.
    _env_origins = os.environ.get("OPENJARVIS_CORS_ORIGINS", "").strip()
    if cors_origins is not None:
        _origins = cors_origins
    elif _env_origins:
        _origins = [o.strip() for o in _env_origins.split(",") if o.strip()]
    else:
        _origins = [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
            # Tauri 2 production webview origins:
            #   macOS / Linux / iOS  -> tauri://localhost
            #   Windows / Android    -> http://tauri.localhost (default),
            #                           https://tauri.localhost when
            #                           windows.useHttpsScheme is enabled
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ]
    # Defense in depth: a literal "*" with credentials is unsafe. Refuse it.
    _origins = [o for o in _origins if o != "*"]
    # Store dependencies in app state
    app.state.engine = engine
    app.state.model = model
    app.state.agent = agent
    app.state.bus = bus
    app.state.engine_name = engine_name
    app.state.agent_name = agent_name or (
        getattr(agent, "agent_id", None) if agent else None
    )
    app.state.channel_bridge = channel_bridge
    app.state.config = config
    app.state._memory_backend_lock = threading.Lock()
    app.state.memory_backend = memory_backend
    app.state._owns_memory_backend = bool(own_memory_backend)
    app.state.memory_service = memory_service
    app.state.speech_backend = speech_backend
    app.state.agent_manager = agent_manager
    app.state.agent_scheduler = agent_scheduler
    app.state.model_pull_manager = ModelPullManager(model_pull_provider)
    # Security primitives for the managed-agent HTTP/SSE routes
    # (agent_manager_routes.py). Previously never passed here at all, so
    # every managed agent reached over the network ran with no RBAC gate,
    # no rate limiting, and no audit trail regardless of config.
    app.state.capability_policy = capability_policy
    app.state.rate_limiter = rate_limiter
    app.state.audit_logger = audit_logger
    app.state.task_approval_verifier = None
    app.state._task_approval_lock = threading.Lock()
    app.state._task_approval_runtime = None
    app.state._owns_task_approval_runtime = False
    app.state._task_approval_store = None
    _pending_approval_cfg = None
    if task_approval_store is not None and task_approval_verifier is None:
        raise ValueError(
            "task_approval_store requires task_approval_verifier"
        )
    if task_approval_verifier is not None:
        from openjarvis.tasks.approval import ApprovalVerifier

        if (
            isinstance(task_approval_verifier, (bool, int, str, bytes, type))
            or not isinstance(task_approval_verifier, ApprovalVerifier)
            or not callable(getattr(task_approval_verifier, "verify", None))
        ):
            raise TypeError(
                "task_approval_verifier must implement callable verify()"
            )
        if task_approval_store is not None:
            from openjarvis.tasks.approval_store import SQLiteTaskApprovalStore

            if not isinstance(task_approval_store, SQLiteTaskApprovalStore):
                raise TypeError(
                    "task_approval_store must be a SQLiteTaskApprovalStore instance"
                )
        app.state.task_approval_verifier = task_approval_verifier
        app.state._task_approval_store = task_approval_store
    elif config is not None:
        from openjarvis.core.config import TaskApprovalConfig

        _sec_cfg = getattr(config, "security", None)
        _approval_cfg = getattr(_sec_cfg, "task_approval", None)
        if _approval_cfg is not None:
            if not isinstance(_approval_cfg, TaskApprovalConfig):
                raise RuntimeError(
                    "Task approval configuration must be a TaskApprovalConfig"
                )
            if type(_approval_cfg.enabled) is not bool:
                raise RuntimeError(
                    "Task approval enabled setting must be a boolean"
                )
            if _approval_cfg.enabled:
                _pending_approval_cfg = _approval_cfg
    app.state.approval_user_resolver = None
    _pending_oidc_cfg = None
    if approval_user_resolver is not None:
        if not callable(approval_user_resolver):
            raise TypeError("approval_user_resolver must be callable")
        app.state.approval_user_resolver = approval_user_resolver
    elif config is not None:
        from openjarvis.core.config import OIDCAuthConfig

        _sec_cfg_oidc = getattr(config, "security", None)
        _oidc_cfg = getattr(_sec_cfg_oidc, "oidc", None)
        if _oidc_cfg is not None:
            if not isinstance(_oidc_cfg, OIDCAuthConfig):
                raise RuntimeError("OIDC configuration must be an OIDCAuthConfig")
            if type(_oidc_cfg.enabled) is not bool:
                raise RuntimeError("OIDC enabled setting must be a boolean")
            if _oidc_cfg.enabled:
                _pending_oidc_cfg = _oidc_cfg
    app.state.task_service = None
    app.state._task_service_lock = threading.Lock()
    app.state._owns_task_service = False
    app.state._task_service_shutdown_timeout = 5.0
    _pending_tasks_cfg = None
    if task_service is not None:
        from openjarvis.tasks.service import TaskService

        if not isinstance(task_service, TaskService):
            raise TypeError("task_service must be a TaskService instance")
        app.state.task_service = task_service
    elif config is not None:
        from openjarvis.core.config import TasksConfig

        _tasks_cfg = getattr(config, "tasks", None)
        if _tasks_cfg is not None:
            if not isinstance(_tasks_cfg, TasksConfig):
                raise RuntimeError("Tasks configuration must be a TasksConfig")
            if type(_tasks_cfg.enabled) is not bool:
                raise RuntimeError("Tasks enabled setting must be a boolean")
            if _tasks_cfg.enabled:
                if not _is_valid_api_key(api_key):
                    raise RuntimeError(
                        "Tasks API requires a non-empty api_key for authentication"
                    )
                _pending_tasks_cfg = _tasks_cfg
                app.state._task_service_shutdown_timeout = float(
                    _tasks_cfg.shutdown_timeout_seconds
                )
    app.state.mcp_tools = list(mcp_tools or [])
    app.state._mcp_discovery_lock = threading.Lock()
    app.state._mcp_clients_lock = threading.Lock()
    app.state._mcp_clients = list(mcp_clients or [])
    app.state._managed_worker_lock = threading.Lock()
    app.state._managed_workers: set[threading.Thread] = set()
    app.state._managed_runtime_stopping = False
    app.state.session_start = time.time()
    # Exposed so WebSocket handlers can authenticate the handshake (the HTTP
    # AuthMiddleware never sees WS upgrade requests). Empty = auth disabled.
    app.state.api_key = api_key

    @app.on_event("shutdown")
    async def _shutdown_managed_runtime() -> None:
        await app.state.model_pull_manager.shutdown()

        # Quiesce every producer before touching the shared MCP pool. Route
        # workers are registered under this lock, so none can slip in after
        # the snapshot. The scheduler has a two-phase stop because closing an
        # MCP transport may be what releases an in-flight tick.
        with app.state._managed_worker_lock:
            app.state._managed_runtime_stopping = True
            managed_workers = list(app.state._managed_workers)

        # Stop external listener threads before draining ticks or closing the
        # shared MCP pool. Channel callbacks are wired to that same pool by
        # ``serve`` and otherwise could race teardown or survive app restart.
        channel_bridge = getattr(app.state, "channel_bridge", None)
        disconnect_channels = getattr(channel_bridge, "disconnect", None)
        if callable(disconnect_channels):
            try:
                disconnect_channels()
            except Exception:
                logger.debug("Channel bridge shutdown failed", exc_info=True)

        def _join_workers(timeout: float) -> None:
            deadline = time.monotonic() + timeout
            for thread in managed_workers:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                thread.join(timeout=remaining)

        scheduler = getattr(app.state, "agent_scheduler", None)
        scheduler_wait = None
        scheduler_drained = True
        if scheduler is not None:
            try:
                request_stop = getattr(scheduler, "request_stop", None)
                wait_stopped = getattr(scheduler, "wait_stopped", None)
                if callable(request_stop) and callable(wait_stopped):
                    request_stop()
                    scheduler_wait = wait_stopped
                    scheduler_drained = bool(
                        wait_stopped(timeout=_MANAGED_SHUTDOWN_GRACE_SECONDS)
                    )
                else:
                    scheduler.stop()
                    scheduler_drained = not bool(
                        getattr(scheduler, "is_running", False)
                    )
            except Exception:
                scheduler_drained = False
                logger.debug("Agent scheduler shutdown failed", exc_info=True)

        # Give normal work a brief chance to finish before cancellation.
        _join_workers(timeout=_MANAGED_SHUTDOWN_GRACE_SECONDS)
        with app.state._mcp_clients_lock:
            mcp_clients_to_close = list(app.state._mcp_clients)
        for client in mcp_clients_to_close:
            try:
                client.close()
            except Exception:
                logger.debug("MCP client shutdown failed", exc_info=True)

        # Transport closure interrupts blocked MCP reads. Drain the workers a
        # second time so shutdown does not return while they still own runtime
        # state. Any stragglers can no longer issue transport requests because
        # MCPClient marks itself closed before closing its transport.
        if scheduler_wait is not None:
            try:
                scheduler_drained = bool(
                    scheduler_wait(timeout=_MANAGED_SHUTDOWN_DRAIN_SECONDS)
                )
            except Exception:
                scheduler_drained = False
                logger.debug("Agent scheduler drain failed", exc_info=True)
        _join_workers(timeout=_MANAGED_SHUTDOWN_DRAIN_SECONDS)
        alive = [thread.name for thread in managed_workers if thread.is_alive()]
        if alive:
            logger.warning("Managed workers did not stop during shutdown: %s", alive)

        # Shut down TaskService BEFORE closing the task approval runtime and
        # memory backend so active submit/resume calls drain while their
        # dependencies remain open.
        owned_task_service = None
        with app.state._task_service_lock:
            if app.state._owns_task_service:
                owned_task_service = app.state.task_service
                app.state.task_service = None
                app.state._owns_task_service = False
                task_shutdown_timeout = app.state._task_service_shutdown_timeout
        close_task_service = getattr(owned_task_service, "close", None)
        if callable(close_task_service):
            try:
                close_task_service(timeout=task_shutdown_timeout)
            except Exception:
                logger.debug("Task service shutdown failed", exc_info=True)

        # A backend created by ``serve`` or lazily by a managed route belongs
        # to this app process. Close it only after every tracked consumer has
        # been drained; injected/borrowed backends remain the caller's concern.
        owned_memory_backend = None
        owned_approval_runtime = None
        runtime_drained = scheduler_drained and not alive
        if runtime_drained:
            with app.state._memory_backend_lock:
                if app.state._owns_memory_backend:
                    owned_memory_backend = app.state.memory_backend
                    app.state.memory_backend = None
                    app.state._owns_memory_backend = False
            with app.state._task_approval_lock:
                if app.state._owns_task_approval_runtime:
                    owned_approval_runtime = app.state._task_approval_runtime
                    app.state._task_approval_runtime = None
                    app.state.task_approval_verifier = None
                    app.state._owns_task_approval_runtime = False
        else:
            # A live worker may itself hold _memory_backend_lock while opening
            # the backend. Respect the bounded shutdown deadline: do not wait
            # on that lock or mutate ownership until every consumer is gone.
            logger.warning(
                "Skipping memory backend cleanup because managed runtime "
                "consumers did not stop"
            )
            if app.state._owns_task_approval_runtime:
                logger.warning(
                    "Skipping task approval runtime cleanup because managed "
                    "runtime consumers did not stop"
                )
        close_memory = getattr(owned_memory_backend, "close", None)
        if callable(close_memory):
            try:
                close_memory()
            except Exception:
                logger.debug("Memory backend shutdown failed", exc_info=True)
        close_approval = getattr(owned_approval_runtime, "close", None)
        if callable(close_approval):
            try:
                close_approval()
            except Exception:
                logger.debug("Task approval runtime shutdown failed", exc_info=True)

    # Wire up trace store if traces are enabled.
    #
    # We deliberately do NOT subscribe the trace store to the bus. The chat
    # endpoints persist through a TraceCollector that calls store.save()
    # directly (mirroring system/orchestrator.py), and the collector ALSO
    # publishes TRACE_COMPLETE. A store subscribed to that same bus would
    # therefore save every agent trace twice — the second INSERT hitting the
    # UNIQUE constraint on trace_id (a 500 on every completion). Keeping the
    # collector the single writer is what makes the dual code path safe; only
    # the telemetry store is bus-subscribed (see system/builder.py).
    app.state.trace_store = None
    try:
        from openjarvis.core.config import load_config
        from openjarvis.traces.store import TraceStore

        cfg = config if config is not None else load_config()
        if cfg.traces.enabled:
            app.state.trace_store = TraceStore(db_path=cfg.traces.db_path)
    except Exception:
        pass  # traces are optional; don't block server startup

    # Wire up external analytics if enabled (PostHog) — never block startup.
    # Note: we do NOT fire app_opened here. The frontend owns that event
    # because "server started" (this code path) is not the same as "user
    # opened the app" — the server can run headless via cron, daemons,
    # or test suites.
    app.state.analytics_client = None
    app.state.analytics_bridge = None
    try:
        from openjarvis.core.config import load_config

        _cfg = config if config is not None else load_config()
        configure_analytics(app, _cfg)
    except Exception as _exc:
        logger.debug("Analytics init skipped: %s", _exc)

    @app.on_event("shutdown")
    async def _shutdown_analytics() -> None:
        stop_analytics(app)

    # Stop the background memory service cleanly when the server shuts down.
    if memory_service is not None:

        @app.on_event("shutdown")
        async def _shutdown_memory_service() -> None:
            svc = getattr(app.state, "memory_service", None)
            if svc is not None:
                try:
                    svc.stop()
                except Exception:
                    pass

    app.include_router(router)
    app.include_router(dashboard_router)
    app.include_router(comparison_router)
    app.include_router(create_connectors_router())
    app.include_router(create_digest_router())
    app.include_router(upload_router)
    app.include_router(research_router)
    app.include_router(analytics_router)
    include_all_routes(app)

    # Restore SendBlue channel bindings from database on startup
    _restore_sendblue_bindings(app)

    # Add security headers middleware
    try:
        from openjarvis.server.middleware import create_security_middleware

        middleware_cls = create_security_middleware()
        if middleware_cls is not None:
            app.add_middleware(middleware_cls)
    except Exception as exc:
        logger.debug("Security middleware init skipped: %s", exc)

    # Per-request user time zone for prompts (X-OpenJarvis-Timezone)
    from openjarvis.server.timezone_middleware import TimezoneMiddleware

    app.add_middleware(TimezoneMiddleware)

    # API key authentication middleware
    if api_key:
        try:
            from openjarvis.server.auth_middleware import AuthMiddleware

            app.add_middleware(AuthMiddleware, api_key=api_key)
        except Exception as exc:
            if _pending_tasks_cfg is not None or _pending_oidc_cfg is not None:
                raise RuntimeError(
                    "Tasks/OIDC API requires AuthMiddleware initialization"
                ) from None
            logger.debug("Auth middleware init skipped: %s", exc)

    # Register CORS last so it is the outermost middleware. In addition to
    # handling preflights, this ensures browser clients can read 401 responses
    # produced directly by AuthMiddleware instead of seeing an opaque CORS
    # network error.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount webhook routes (always — SendBlue may be configured dynamically)
    if webhook_config:
        try:
            from openjarvis.server.webhook_routes import (
                create_webhook_router,
            )

            webhook_router = create_webhook_router(
                bridge=channel_bridge,
                twilio_auth_token=webhook_config.get("twilio_auth_token", ""),
                bluebubbles_password=webhook_config.get("bluebubbles_password", ""),
                whatsapp_verify_token=webhook_config.get("whatsapp_verify_token", ""),
                whatsapp_app_secret=webhook_config.get("whatsapp_app_secret", ""),
            )
            app.include_router(webhook_router)
        except Exception as exc:
            logger.debug("Webhook routes init skipped: %s", exc)

    # Serve static frontend assets if the static/ directory exists
    static_dir = pathlib.Path(__file__).parent / "static"
    if static_dir.is_dir():
        assets_dir = static_dir / "assets"
        if assets_dir.is_dir():
            app.mount(
                "/assets",
                _NoCacheStaticFiles(directory=assets_dir),
                name="static-assets",
            )

        @app.get("/{full_path:path}")
        async def spa_catch_all(full_path: str):
            """Serve static files directly, fall back to index.html for SPA routes."""
            if full_path:
                candidate = (static_dir / full_path).resolve()
                # Path traversal prevention
                resolved_root = static_dir.resolve()
                if candidate.is_relative_to(resolved_root) and candidate.is_file():
                    return FileResponse(candidate, headers=_NO_CACHE_HEADERS)
            return FileResponse(
                static_dir / "index.html",
                headers=_NO_CACHE_HEADERS,
            )

    # Initialize persistent task approval runtime, OIDC resolver, and
    # TaskService last so earlier setup failures cannot leak open SQLite WAL handles.
    if _pending_oidc_cfg is not None:
        from openjarvis.server.oidc_auth import build_oidc_user_resolver

        _oidc_resolver = build_oidc_user_resolver(_pending_oidc_cfg)
        if not _is_valid_api_key(api_key):
            raise RuntimeError(
                "OIDC authentication requires a non-empty api_key for authentication"
            )
        app.state.approval_user_resolver = _oidc_resolver

    _approval_db_path = ""
    if _pending_approval_cfg is not None:
        from openjarvis.tasks.approval_runtime import build_task_approval_runtime

        _approval_db_path = _pending_approval_cfg.db_path
        _approval_runtime = build_task_approval_runtime(_pending_approval_cfg)
        app.state.task_approval_verifier = _approval_runtime.verifier
        app.state._task_approval_runtime = _approval_runtime
        app.state._owns_task_approval_runtime = True

    if _pending_tasks_cfg is not None:
        try:
            _owned_service = _build_task_service_from_config(
                _pending_tasks_cfg,
                config=config,
                engine=engine,
                model=model,
                bus=bus,
                memory_backend=memory_backend,
                capability_policy=capability_policy,
                rate_limiter=rate_limiter,
                approval_verifier=app.state.task_approval_verifier,
                approval_db_path=_approval_db_path,
            )
        except BaseException:
            if app.state._owns_task_approval_runtime:
                _rt = app.state._task_approval_runtime
                app.state._task_approval_runtime = None
                app.state.task_approval_verifier = None
                app.state._owns_task_approval_runtime = False
                if _rt is not None:
                    _rt.close()
            raise
        app.state.task_service = _owned_service
        app.state._owns_task_service = True

    return app


__all__ = ["create_app"]
