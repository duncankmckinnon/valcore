"""FastAPI application factory: CORS, security guards, exception handlers, routers, static SPA."""

import importlib
import os
from importlib.resources import files as _package_files
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from valcore import secrets
from valcore.api.dtos import ErrorBody, ErrorResponse
from valcore.config import apply_gateway_key, load_config
from valcore.errors import (
    ConfigError,
    ContractError,
    DestructiveChangeError,
    FrozenVersionError,
    NotFoundError,
    ReferencedError,
    SyncConflictError,
    ValcoreError,
)
from valcore.models import VALID_CAPABILITIES
from valcore.settings import get_settings, model_catalog
from valcore.tools import tool_names
from valcore.tracing import configure_tracing, instrument_app

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
_DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "::1", "[::1]", "test", "testserver"}
)
_MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})

_STATUS_BY_ERROR: tuple[tuple[type[ValcoreError], int], ...] = (
    (NotFoundError, 404),
    (ContractError, 422),
    (ConfigError, 422),
    (FrozenVersionError, 409),
    (ReferencedError, 409),
    (DestructiveChangeError, 409),
    (SyncConflictError, 409),
    (ValcoreError, 400),
)


def _extract_hostname(host_header: str) -> str:
    """Extract lowercase hostname without port from an HTTP Host header."""
    raw = host_header.strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end != -1 else raw
    if raw.count(":") == 1:
        return raw.split(":", 1)[0]
    return raw


def _is_allowed_origin(origin: str, extra_origins: set[str]) -> bool:
    """Return True if ``Origin`` is a loopback origin or explicitly allowlisted."""
    if origin in extra_origins:
        return True
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    hostname = (parsed.hostname or "").lower()
    return (
        parsed.scheme in ("http", "https")
        and hostname in ("localhost", "127.0.0.1", "::1")
        and parsed.username is None
        and parsed.password is None
    )


class _HostAndOriginGuardMiddleware:
    """Pure-ASGI middleware defending against DNS rebinding and cross-origin mutations."""

    def __init__(self, app: ASGIApp, *, bind_host: str = "127.0.0.1") -> None:
        self.app = app
        self.bind_host = bind_host.lower()
        self.enforce_host = self.bind_host in _LOOPBACK_HOSTS
        allowed_hosts = set(_DEFAULT_ALLOWED_HOSTS)
        if self.bind_host and self.bind_host not in ("0.0.0.0", "::", "*"):
            allowed_hosts.add(self.bind_host.strip("[]"))
        for extra in os.environ.get("VALCORE_ALLOWED_HOSTS", "").split(","):
            cleaned = extra.strip().lower()
            if cleaned:
                allowed_hosts.add(cleaned)
        self.allowed_hosts = allowed_hosts
        self.allowed_origins = {
            o.strip() for o in os.environ.get("VALCORE_ALLOWED_ORIGINS", "").split(",") if o.strip()
        }

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", ())
        }
        if self.enforce_host and "host" in headers:
            hostname = _extract_hostname(headers["host"])
            if hostname not in self.allowed_hosts:
                response = _error_response(403, ContractError("Disallowed Host header."))
                await response(scope, receive, send)
                return

        method = str(scope.get("method", "GET")).upper()
        if method in _MUTATING_METHODS and "origin" in headers:
            origin = headers["origin"].strip()
            if not _is_allowed_origin(origin, self.allowed_origins):
                response = _error_response(403, ContractError("Disallowed Origin header."))
                await response(scope, receive, send)
                return

        await self.app(scope, receive, send)


def _resolve_dist_dir() -> Path | None:
    """Locate the built SPA: packaged assets first, then a repo checkout, else nothing."""
    try:
        packaged = _package_files("valcore") / "web_dist"
        if packaged.is_dir():
            return Path(str(packaged))
    except (ModuleNotFoundError, FileNotFoundError):
        pass

    for parent in Path(__file__).resolve().parents:
        candidate = parent / "web" / "dist"
        if candidate.is_dir():
            return candidate

    return None


class _Spa(StaticFiles):
    """Serve the built SPA with history routing and a revalidated shell."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        """Return the asset at ``path``, or the shell for an unresolved client route."""
        try:
            response = await super().get_response(path, scope)
            served_shell = False
        except HTTPException as exc:
            if exc.status_code != 404 or path == "api" or path.startswith("api/"):
                raise
            response = await super().get_response("index.html", scope)
            served_shell = True

        is_shell = served_shell or path in ("", ".", "index.html")
        response.headers["cache-control"] = (
            "no-cache" if is_shell else "public, max-age=31536000, immutable"
        )
        return response


def _error_response(status_code: int, exc: Exception) -> JSONResponse:
    """Render an exception into the uniform ``{"error": {type, message}}`` envelope."""
    body = ErrorResponse(
        error=ErrorBody(
            type=type(exc).__name__,
            message=secrets.redact_secrets(str(exc)),
            detail=getattr(exc, "detail", None) or None,
        )
    )
    return JSONResponse(status_code=status_code, content=body.model_dump(exclude_none=True))


def _register_exception_handlers(app: FastAPI) -> None:
    """Map each domain error to its documented HTTP status via the uniform envelope."""

    def make_handler(status_code: int):
        async def handler(_request: Request, exc: ValcoreError) -> JSONResponse:
            return _error_response(status_code, exc)

        return handler

    for error_type, status_code in _STATUS_BY_ERROR:
        app.add_exception_handler(error_type, make_handler(status_code))


def _include_routers(app: FastAPI) -> None:
    """Discover and mount resource routers, tolerating ones that do not exist yet."""
    for module_name in (
        "evaluators",
        "datasets",
        "runs",
        "overview",
        "setup",
        "projects",
        "annotations",
        "agents",
    ):
        try:
            module = importlib.import_module(f"valcore.api.routes.{module_name}")
        except ImportError:
            continue
        app.include_router(module.router)


def create_app(*, bind_host: str = "127.0.0.1") -> FastAPI:
    """Build and return the valcore FastAPI application."""
    app = FastAPI(title="valcore")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(_HostAndOriginGuardMiddleware, bind_host=bind_host)

    _register_exception_handlers(app)

    cfg = load_config()
    apply_gateway_key(cfg)
    configure_tracing(cfg)
    instrument_app(app)

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    @app.get("/api/config")
    async def config() -> dict[str, Any]:
        """Return the pickers the SPA needs: models, tools, and capabilities."""
        return {
            "models": list(model_catalog()),
            "default_model": get_settings().default_model,
            "tools": tool_names(),
            "capabilities": sorted(VALID_CAPABILITIES),
        }

    _include_routers(app)

    dist_dir = _resolve_dist_dir()
    if dist_dir:
        app.mount("/", _Spa(directory=dist_dir, html=True), name="spa")

    return app
