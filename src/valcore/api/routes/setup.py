"""Setup status and key writes.

GET reports which configuration keys are effectively set for the target/active project.
POST writes values atomically to the local config and secret backend. Secret key values
never cross a response. The dedicated frontend telemetry endpoint returns only the
restricted public browser token.
"""

from typing import Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel, Field

from valcore import logfire_links, secrets, tracing
from valcore.config import (
    DEFAULT_PROJECT,
    FileConfig,
    _ensure_mutable_project,
    effective_project_slug,
    gateway_key_present,
    get_project_config,
    is_external_env,
    load_config,
    logfire_read_key_present,
    logfire_token_present,
    logfire_write_key_present,
    migrate_legacy_logfire_api_key,
    resolve_logfire_explore_url,
    resolve_logfire_frontend,
    resolve_logfire_read_key,
    resolve_logfire_token,
    resolve_logfire_write_key,
    resolve_project_gateway_override,
    save_config,
    sync_gateway_key_env,
    validate_logfire_explore_url,
    validate_logfire_frontend_token,
    validate_logfire_frontend_trace_url,
)
from valcore.errors import ConfigError, ContractError
from valcore.settings import LOCAL_CLI_NAMES, get_settings

router = APIRouter(prefix="/api/setup", tags=["setup"])

_GATEWAY_KEY_ENV = "PYDANTIC_AI_GATEWAY_API_KEY"
_LOGFIRE_TOKEN_ENV = "LOGFIRE_TOKEN"

_CLEARABLE = (
    "gateway_api_key",
    "project_gateway_api_key",
    "logfire_token",
    "logfire_read_key",
    "logfire_write_key",
    "logfire_explore_url",
    "logfire_frontend_trace_url",
    "logfire_frontend_token",
    "local_cli_default",
)
ClearName = Literal[
    "gateway_api_key",
    "project_gateway_api_key",
    "logfire_token",
    "logfire_read_key",
    "logfire_write_key",
    "logfire_explore_url",
    "logfire_frontend_trace_url",
    "logfire_frontend_token",
    "local_cli_default",
]


class KeyStatus(BaseModel):
    """Presence and static metadata for one configuration key. Never carries its value."""

    name: str
    set: bool
    required: bool
    label: str
    command: str
    purpose: str
    explanation: str
    from_env: bool
    env_ref: str | None = None
    inherited: bool = False


class FrontendTelemetryStatus(BaseModel):
    """Browser telemetry settings safe to show without exposing the public token value."""

    trace_url: str | None = None
    token_set: bool = False
    session_replay: bool = False


class FrontendTelemetryConfig(BaseModel):
    """Runtime browser configuration; its token is restricted and intentionally public."""

    enabled: bool = False
    trace_url: str | None = None
    token: str | None = None
    session_replay: bool = False


class SetupOut(BaseModel):
    """The full setup status for a project: one entry per documented configuration key."""

    project: str = DEFAULT_PROJECT
    project_name: str = "Default"
    secret_backend: secrets.SecretBackend = "file"
    keyring_available: bool = False
    project_gateway_override: bool = False
    project_gateway_env_ref: str | None = None
    keys: list[KeyStatus]
    default_model: str
    local_cli_default: str | None = None
    local_cli_options: list[str] = Field(default_factory=list)
    logfire_explore_url: str | None = None
    logfire_traces_url: str | None = None
    logfire_datasets_url: str | None = None
    logfire_frontend: FrontendTelemetryStatus = Field(default_factory=FrontendTelemetryStatus)


class SetupKeysIn(BaseModel):
    """Values to persist atomically. Omitted fields stay unchanged; ``clear`` unsets named keys."""

    project: str | None = None
    gateway_api_key: str | None = None
    project_gateway_api_key: str | None = None
    logfire_token: str | None = None
    logfire_read_key: str | None = None
    logfire_write_key: str | None = None
    logfire_explore_url: str | None = None
    logfire_frontend_trace_url: str | None = None
    logfire_frontend_token: str | None = None
    logfire_session_replay: bool | None = None
    local_cli_default: str | None = None
    secret_backend: secrets.SecretBackend | None = None
    clear: list[ClearName] = Field(default_factory=list)


_GATEWAY_EXPLANATION = (
    "valcore reaches hosted models through the Pydantic AI Gateway — there is no "
    "direct-to-provider client. Without this key, generation and runs cannot call a "
    "gateway model. Authoring by hand, uploading a CSV, labeling, and export still work. "
    "A local model (local/claude, local/codex, or local/cursor) reuses an already logged-in CLI on "
    "this machine instead, and needs no gateway key. "
    "Create the key in the Pydantic AI Gateway. This is not a Logfire credential."
)
_TOKEN_EXPLANATION = (
    "A project write token for the Logfire project that should receive valcore's own "
    "telemetry, including experiment runs. With it configured, FastAPI requests, "
    "pydantic-ai agent activity, and each valcore.run / valcore.score_row span are "
    "sent there. It cannot query traces or push datasets. Query uses the read key "
    "(a different project you sample from). Dataset push uses the write key — an API "
    "key for this same valcore project. Create the token from that project's settings."
)
_READ_EXPLANATION = (
    "An API key for the Logfire project you are sampling from — which may be separate "
    "from the valcore project that receives traces, experiments, and hosted datasets. "
    "It runs SQL queries, pulls traces, and fetches hosted datasets into a local dataset. "
    "It needs the project:read and project:read_datasets scopes."
)
_WRITE_EXPLANATION = (
    "An API key for the same valcore Logfire project as the tracing token. It pushes "
    "datasets to that project's hosted store so they sit next to experiment runs. It "
    "needs the project:read_datasets and project:write_datasets scopes. Issue it from "
    "the valcore project's settings. Paste the same value as the read key only when "
    "you sample traces from this same project."
)


def _env_ref_if_any(value: str | None) -> str | None:
    return value if secrets.is_env_ref(value) else None


async def _status(project: str | None = None) -> SetupOut:
    """Build the current setup payload from the on-disk config and environment."""
    cfg = load_config()
    slug, proj = get_project_config(cfg, project)
    read_key = resolve_logfire_read_key(cfg, project=slug)
    write_key = resolve_logfire_write_key(cfg, project=slug)
    read_links = await logfire_links.resolve_logfire_links(read_key)
    if write_key is None:
        write_links = None
    elif write_key == read_key:
        write_links = read_links
    else:
        write_links = await logfire_links.resolve_logfire_links(write_key)

    proj_gw_override = resolve_project_gateway_override(cfg, project=slug) is not None
    gw_env_ref = _env_ref_if_any(proj.gateway_api_key) or _env_ref_if_any(cfg.gateway_api_key)
    trace_url, frontend_token, session_replay = resolve_logfire_frontend(cfg, project=slug)

    return SetupOut(
        project=slug,
        project_name=proj.name,
        secret_backend=cfg.secret_backend,
        keyring_available=secrets.keyring_available(),
        project_gateway_override=proj_gw_override,
        project_gateway_env_ref=_env_ref_if_any(proj.gateway_api_key),
        keys=[
            KeyStatus(
                name="gateway_api_key",
                set=gateway_key_present(cfg, project=slug),
                required=True,
                label="Pydantic AI Gateway key",
                command="valcore config set-key",
                purpose="Runs evaluators and generates evaluators and datasets.",
                explanation=_GATEWAY_EXPLANATION,
                from_env=not proj_gw_override and is_external_env(_GATEWAY_KEY_ENV),
                env_ref=gw_env_ref,
                inherited=not proj_gw_override
                and secrets.resolve_secret_value(cfg.gateway_api_key) is not None,
            ),
            KeyStatus(
                name="logfire_token",
                set=logfire_token_present(cfg, project=slug),
                required=False,
                label="Logfire tracing token",
                command="valcore config set-logfire-token",
                purpose=(
                    "Sends valcore's FastAPI, gateway, and run traces to your valcore "
                    "Logfire project."
                ),
                explanation=_TOKEN_EXPLANATION,
                from_env=is_external_env(_LOGFIRE_TOKEN_ENV),
                env_ref=_env_ref_if_any(proj.logfire_token),
            ),
            KeyStatus(
                name="logfire_read_key",
                set=logfire_read_key_present(cfg, project=slug),
                required=False,
                label="Logfire read key",
                command="valcore config set-logfire-read-key",
                purpose=(
                    "Queries traces and hosted datasets in the Logfire project you are "
                    "sampling from."
                ),
                explanation=_READ_EXPLANATION,
                from_env=False,
                env_ref=_env_ref_if_any(proj.logfire_read_key),
            ),
            KeyStatus(
                name="logfire_write_key",
                set=logfire_write_key_present(cfg, project=slug),
                required=False,
                label="Logfire write key",
                command="valcore config set-logfire-write-key",
                purpose="Pushes datasets to your valcore Logfire project.",
                explanation=_WRITE_EXPLANATION,
                from_env=False,
                env_ref=_env_ref_if_any(proj.logfire_write_key),
            ),
        ],
        default_model=get_settings().default_model,
        local_cli_default=cfg.local_cli_default,
        local_cli_options=sorted(LOCAL_CLI_NAMES),
        logfire_explore_url=(read_links.explore_url if read_links else None)
        or resolve_logfire_explore_url(cfg, project=slug),
        logfire_traces_url=read_links.traces_url if read_links else None,
        logfire_datasets_url=write_links.datasets_url if write_links else None,
        logfire_frontend=FrontendTelemetryStatus(
            trace_url=trace_url,
            token_set=frontend_token is not None or secrets.is_env_ref(proj.logfire_frontend_token),
            session_replay=session_replay,
        ),
    )


@router.get("", response_model=SetupOut)
async def get_setup(project: str | None = None) -> SetupOut:
    """Report effective presence for the gateway key and the three Logfire credentials."""
    return await _status(project=project)


@router.get("/frontend-telemetry", response_model=FrontendTelemetryConfig)
async def get_frontend_telemetry(
    response: Response, project: str | None = None
) -> FrontendTelemetryConfig:
    """Return the restricted public configuration needed by the browser SDK."""
    response.headers["Cache-Control"] = "no-store"
    cfg = load_config()
    slug = effective_project_slug(cfg, project)
    raw_trace_url, token, session_replay = resolve_logfire_frontend(cfg, project=slug)
    trace_url = validate_logfire_frontend_trace_url(raw_trace_url) if raw_trace_url else None
    enabled = bool(trace_url and token)
    return FrontendTelemetryConfig(
        enabled=enabled,
        trace_url=trace_url if enabled else None,
        token=token if enabled else None,
        session_replay=enabled and session_replay,
    )


def _validate_optional_secret(name: str, value: str | None) -> str | None:
    """Treat omitted as unchanged; reject blank or control chars."""
    if value is None:
        return None
    return secrets.validate_secret_input(name, value)


def _set_project_field(cfg: FileConfig, slug: str, field: str, value: object) -> None:
    if slug == DEFAULT_PROJECT and DEFAULT_PROJECT not in cfg.projects:
        setattr(cfg, field, value)
    else:
        proj = _ensure_mutable_project(cfg, slug)
        setattr(proj, field, value)


@router.post("", response_model=SetupOut)
async def post_setup(body: SetupKeysIn) -> SetupOut:
    """Atomically validate and persist keys/settings, then update in-process runtime state."""
    cfg = load_config()
    active_slug = effective_project_slug(cfg)
    target_slug = effective_project_slug(cfg, body.project)

    gw_val = _validate_optional_secret("gateway_api_key", body.gateway_api_key)
    proj_gw_val = _validate_optional_secret("project_gateway_api_key", body.project_gateway_api_key)
    lf_tok_val = _validate_optional_secret("logfire_token", body.logfire_token)
    lf_read_val = _validate_optional_secret("logfire_read_key", body.logfire_read_key)
    lf_write_val = _validate_optional_secret("logfire_write_key", body.logfire_write_key)
    explore_val = (
        validate_logfire_explore_url(body.logfire_explore_url)
        if body.logfire_explore_url is not None
        else None
    )
    fe_url_val = (
        validate_logfire_frontend_trace_url(body.logfire_frontend_trace_url)
        if body.logfire_frontend_trace_url is not None
        else None
    )

    candidate_private = [
        v
        for v in (
            gw_val,
            proj_gw_val,
            lf_tok_val,
            lf_read_val,
            lf_write_val,
            secrets.resolve_secret_value(cfg.gateway_api_key),
            resolve_project_gateway_override(cfg, project=target_slug),
            resolve_logfire_token(cfg, project=target_slug),
            resolve_logfire_read_key(cfg, project=target_slug),
            resolve_logfire_write_key(cfg, project=target_slug),
        )
        if v
    ]
    fe_tok_val = (
        validate_logfire_frontend_token(
            body.logfire_frontend_token, private_secrets=candidate_private
        )
        if body.logfire_frontend_token is not None
        else None
    )

    values = {
        "gateway_api_key": gw_val,
        "project_gateway_api_key": proj_gw_val,
        "logfire_token": lf_tok_val,
        "logfire_read_key": lf_read_val,
        "logfire_write_key": lf_write_val,
        "logfire_explore_url": explore_val,
        "logfire_frontend_trace_url": fe_url_val,
        "logfire_frontend_token": fe_tok_val,
    }
    overlapping = [name for name in body.clear if values.get(name) is not None]
    if overlapping:
        raise ContractError(f"Cannot set and clear {overlapping[0]} in the same request.")
    unknown = [name for name in body.clear if name not in _CLEARABLE]
    if unknown:
        raise ContractError(f"Unknown key to clear: {unknown[0]}.")
    if body.local_cli_default is not None and body.local_cli_default not in LOCAL_CLI_NAMES:
        raise ContractError(
            f"Unknown local CLI {body.local_cli_default!r}; valid names are "
            f"{sorted(LOCAL_CLI_NAMES)}."
        )
    if body.local_cli_default is not None and "local_cli_default" in body.clear:
        raise ContractError("Cannot set and clear local_cli_default in the same request.")

    if body.secret_backend is not None and body.secret_backend not in ("file", "keyring"):
        raise ConfigError(f"Unknown secret backend {body.secret_backend!r}.")
    if body.secret_backend == "keyring" and not secrets.keyring_available():
        raise ConfigError(
            "OS keyring backend is unavailable. Install 'valcore[keyring]' and ensure a "
            "system keychain is unlocked."
        )

    touching_split = (
        lf_read_val is not None
        or lf_write_val is not None
        or "logfire_read_key" in body.clear
        or "logfire_write_key" in body.clear
    )
    if touching_split:
        cfg = migrate_legacy_logfire_api_key(cfg, project=target_slug)

    if gw_val is not None:
        cfg.gateway_api_key = gw_val
    if proj_gw_val is not None:
        _ensure_mutable_project(cfg, target_slug).gateway_api_key = proj_gw_val
    if lf_tok_val is not None:
        _set_project_field(cfg, target_slug, "logfire_token", lf_tok_val)
    if lf_read_val is not None:
        _set_project_field(cfg, target_slug, "logfire_read_key", lf_read_val)
    if lf_write_val is not None:
        _set_project_field(cfg, target_slug, "logfire_write_key", lf_write_val)
    if explore_val is not None:
        _set_project_field(cfg, target_slug, "logfire_explore_url", explore_val)
    if fe_url_val is not None:
        _set_project_field(cfg, target_slug, "logfire_frontend_trace_url", fe_url_val)
    if fe_tok_val is not None:
        _set_project_field(cfg, target_slug, "logfire_frontend_token", fe_tok_val)
    if body.logfire_session_replay is not None:
        _set_project_field(cfg, target_slug, "logfire_session_replay", body.logfire_session_replay)
    if body.local_cli_default is not None:
        cfg.local_cli_default = body.local_cli_default

    for name in body.clear:
        if name == "gateway_api_key":
            cfg.gateway_api_key = None
        elif name == "project_gateway_api_key":
            if target_slug in cfg.projects:
                cfg.projects[target_slug].gateway_api_key = None
        elif name == "local_cli_default":
            cfg.local_cli_default = None
        elif name in (
            "logfire_token",
            "logfire_read_key",
            "logfire_write_key",
            "logfire_explore_url",
            "logfire_frontend_trace_url",
            "logfire_frontend_token",
        ):
            _set_project_field(cfg, target_slug, name, None)

    old_backend = cfg.secret_backend
    if body.secret_backend is not None:
        cfg.secret_backend = body.secret_backend

    save_config(cfg)

    if old_backend == "keyring" and cfg.secret_backend == "file" and secrets.keyring_available():
        secrets.keyring_delete(secrets.global_keyring_account("gateway_api_key"))
        for slug in {DEFAULT_PROJECT, *cfg.projects.keys()}:
            for field in secrets.PROJECT_SECRET_FIELDS:
                secrets.keyring_delete(secrets.project_keyring_account(slug, field))

    if target_slug == active_slug:
        if (
            gw_val is not None
            or proj_gw_val is not None
            or "gateway_api_key" in body.clear
            or "project_gateway_api_key" in body.clear
        ):
            sync_gateway_key_env(cfg)
        if lf_tok_val is not None or "logfire_token" in body.clear:
            tracing.reconfigure_logfire_token(cfg)
    elif gw_val is not None or "gateway_api_key" in body.clear:
        sync_gateway_key_env(cfg)

    get_settings.cache_clear()
    return await _status(project=target_slug)
