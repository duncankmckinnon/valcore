"""TOML config layer stored at ``~/.valcore/config.toml`` + private secrets storage.

``config.toml`` holds non-secret configuration, project definitions, and ``env:VAR_NAME``
references. Raw secrets live in ``~/.valcore/credentials.toml`` (mode ``0600``) or the OS
keyring when ``secret_backend = "keyring"``.

``apply_gateway_key`` / ``sync_gateway_key_env`` and ``apply_logfire_token`` /
``sync_logfire_token_env`` are the bridges between stored config and the environment
variables that ``pydantic-ai`` and ``logfire`` read.
"""

from __future__ import annotations

import os
import re
import shutil
import tomllib
import uuid
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from valcore import paths, secrets
from valcore.errors import ConfigError, ContractError, NotFoundError
from valcore.paths import (
    WINDOWS_RESERVED_NAMES,
    config_path,
    credentials_path,
    home_dir,
    warn_if_permissive,
)

DEFAULT_PROJECT = "default"
_GATEWAY_KEY_ENV = "PYDANTIC_AI_GATEWAY_API_KEY"
_LOGFIRE_TOKEN_ENV = "LOGFIRE_TOKEN"
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

# Tracks values valcore itself exported into os.environ so UI/status checks can
# distinguish an ambient user-exported env var from one valcore populated from config.
_VALCORE_MANAGED_ENV: dict[str, str] = {}


def reset_env_tracking() -> None:
    """Clear tracked valcore-exported env state (used in test fixtures)."""
    _VALCORE_MANAGED_ENV.clear()


def is_external_env(env_var: str) -> bool:
    """Return True when ``env_var`` is set in ``os.environ`` and not merely exported by valcore."""
    val = os.environ.get(env_var)
    if val is None:
        return False
    return _VALCORE_MANAGED_ENV.get(env_var) != val


def validate_project_slug(slug: str) -> str:
    """Validate and return a project slug, or raise ConfigError."""
    if not _SLUG_RE.fullmatch(slug):
        raise ConfigError(
            f"Project slug {slug!r} must be 1-64 lowercase letters, digits, '-' or '_', "
            "starting with a letter or digit."
        )
    if slug in WINDOWS_RESERVED_NAMES:
        raise ConfigError(
            f"Project slug {slug!r} is a reserved device name on Windows; "
            "choose a different name or pass an explicit slug."
        )
    return slug


def slugify_project_name(name: str) -> str:
    """Derive a valid project slug from a human-readable project name."""
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", name.strip().lower()).strip("-_")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"p-{cleaned}" if cleaned else "project"
    return cleaned[:64]


def validate_logfire_frontend_trace_url(value: str) -> str:
    """Validate and normalize a direct Logfire frontend trace endpoint."""
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        parsed = None
        port = None
    hostname = parsed.hostname.lower() if parsed and parsed.hostname else ""
    logfire_host = hostname == "logfire.pydantic.dev" or (
        hostname.startswith("logfire-") and hostname.endswith(".pydantic.dev")
    )
    valid = bool(
        parsed
        and value == value.strip()
        and parsed.scheme == "https"
        and logfire_host
        and port is None
        and parsed.username is None
        and parsed.password is None
        and parsed.path == "/v1/traces"
        and not parsed.query
        and not parsed.fragment
    )
    if not valid:
        raise ConfigError(
            "logfire frontend trace URL must be the HTTPS /v1/traces URL generated "
            "for a Logfire frontend application."
        )
    return f"https://{hostname}/v1/traces"


def validate_logfire_explore_url(value: str) -> str:
    """Validate a Logfire SQL Workbench / explore URL (HTTPS, no userinfo/control chars)."""
    stripped = value.strip()
    if not stripped:
        raise ConfigError("logfire_explore_url must not be blank.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in stripped):
        raise ConfigError("logfire_explore_url must not contain control characters.")
    try:
        parsed = urlsplit(stripped)
        _ = parsed.port
    except ValueError as exc:
        raise ConfigError(f"logfire_explore_url is not a valid URL: {exc}") from exc
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ConfigError(
            "logfire_explore_url must be an https:// URL without embedded credentials."
        )
    return stripped


def validate_logfire_frontend_token(value: str, *, private_secrets: Iterable[str] = ()) -> str:
    """Validate a restricted frontend telemetry token, rejecting private secret reuse."""
    validated = secrets.validate_secret_input("logfire_frontend_token", value)
    if secrets.is_env_ref(validated):
        return validated
    if validated.startswith(("sk-", "pylf_ak_")):
        raise ConfigError(
            "logfire_frontend_token must be the restricted browser token, not a private "
            "API key or Gateway key."
        )
    resolved_private = {s for s in private_secrets if s}
    if validated in resolved_private:
        raise ConfigError(
            "logfire_frontend_token must not match a private Logfire or Gateway secret."
        )
    return validated


class ProjectConfig(BaseModel):
    """Per-project configuration and credentials."""

    name: str
    description: str = ""
    gateway_api_key: str | None = None
    logfire_token: str | None = None
    logfire_api_key: str | None = None
    logfire_read_key: str | None = None
    logfire_write_key: str | None = None
    logfire_explore_url: str | None = None
    logfire_frontend_trace_url: str | None = None
    logfire_frontend_token: str | None = None
    logfire_session_replay: bool = False


class FileConfig(BaseModel):
    """Values persisted across ``config.toml`` and private secret storage."""

    active_project: str = DEFAULT_PROJECT
    secret_backend: secrets.SecretBackend = "file"
    projects: dict[str, ProjectConfig] = Field(default_factory=dict)

    gateway_api_key: str | None = None
    model: str | None = None
    local_cli_default: str | None = None
    port: int | None = None
    concurrency: int | None = None
    db_path: Path | None = None
    logfire_token: str | None = None
    logfire_api_key: str | None = None
    logfire_read_key: str | None = None
    logfire_write_key: str | None = None
    logfire_explore_url: str | None = None
    logfire_frontend_trace_url: str | None = None
    logfire_frontend_token: str | None = None
    logfire_session_replay: bool = False


_DEFAULT_LOGFIRE_FIELDS: tuple[str, ...] = (
    "logfire_token",
    "logfire_api_key",
    "logfire_read_key",
    "logfire_write_key",
    "logfire_explore_url",
    "logfire_frontend_trace_url",
    "logfire_frontend_token",
    "logfire_session_replay",
)


def _dump_toml(cfg: FileConfig) -> str:
    """Serialize non-secret configuration and ``env:VAR`` references to TOML text."""
    lines: list[str] = []
    if cfg.active_project != DEFAULT_PROJECT:
        lines.append(f"active_project = {secrets.toml_str(cfg.active_project)}")
    if cfg.secret_backend != "file":
        lines.append(f"secret_backend = {secrets.toml_str(cfg.secret_backend)}")

    if cfg.gateway_api_key is not None and secrets.is_env_ref(cfg.gateway_api_key):
        lines.append(f"gateway_api_key = {secrets.toml_str(cfg.gateway_api_key)}")
    if cfg.model is not None:
        lines.append(f"model = {secrets.toml_str(cfg.model)}")
    if cfg.local_cli_default is not None:
        lines.append(f"local_cli_default = {secrets.toml_str(cfg.local_cli_default)}")
    if cfg.port is not None:
        lines.append(f"port = {cfg.port}")
    if cfg.concurrency is not None:
        lines.append(f"concurrency = {cfg.concurrency}")
    if cfg.db_path is not None:
        lines.append(f"db_path = {secrets.toml_str(str(cfg.db_path))}")

    # Top-level Logfire non-secrets / env-refs are written only when "default" is not
    # explicitly materialized in cfg.projects (keeping clean round-trips for both shapes).
    if DEFAULT_PROJECT not in cfg.projects:
        for field in (
            "logfire_token",
            "logfire_api_key",
            "logfire_read_key",
            "logfire_write_key",
            "logfire_frontend_token",
        ):
            val = getattr(cfg, field)
            if val is not None and secrets.is_env_ref(val):
                lines.append(f"{field} = {secrets.toml_str(val)}")
        if cfg.logfire_explore_url is not None:
            lines.append(f"logfire_explore_url = {secrets.toml_str(cfg.logfire_explore_url)}")
        if cfg.logfire_frontend_trace_url is not None:
            lines.append(
                f"logfire_frontend_trace_url = {secrets.toml_str(cfg.logfire_frontend_trace_url)}"
            )
        if cfg.logfire_session_replay:
            lines.append("logfire_session_replay = true")

    for slug in sorted(cfg.projects):
        proj = cfg.projects[slug]
        if lines:
            lines.append("")
        lines.append(f"[projects.{slug}]")
        lines.append(f"name = {secrets.toml_str(proj.name)}")
        if proj.description:
            lines.append(f"description = {secrets.toml_str(proj.description)}")
        for field in secrets.PROJECT_SECRET_FIELDS:
            val = getattr(proj, field)
            if val is not None and secrets.is_env_ref(val):
                lines.append(f"{field} = {secrets.toml_str(val)}")
        if proj.logfire_explore_url is not None:
            lines.append(f"logfire_explore_url = {secrets.toml_str(proj.logfire_explore_url)}")
        if proj.logfire_frontend_trace_url is not None:
            lines.append(
                f"logfire_frontend_trace_url = {secrets.toml_str(proj.logfire_frontend_trace_url)}"
            )
        if proj.logfire_session_replay:
            lines.append("logfire_session_replay = true")

    return "\n".join(lines) + ("\n" if lines else "")


def _sync_default_mirrors(cfg: FileConfig) -> None:
    """Keep top-level ``logfire_*`` fields in sync with ``projects['default']`` if present."""
    if DEFAULT_PROJECT in cfg.projects:
        default_proj = cfg.projects[DEFAULT_PROJECT]
        for field in _DEFAULT_LOGFIRE_FIELDS:
            setattr(cfg, field, getattr(default_proj, field))


def load_config() -> FileConfig:
    """Load configuration from ``config.toml`` and private secret storage.

    Never raises for missing files. Emits ``UserWarning`` on POSIX when the home
    directory, ``config.toml``, or ``credentials.toml`` is group- or world-readable.
    """
    warn_if_permissive(home_dir(), 0o700)
    path = config_path()
    if path.exists():
        warn_if_permissive(path, 0o600)
        with path.open("rb") as handle:
            data = tomllib.load(handle)
        cfg = FileConfig.model_validate(data)
    else:
        cfg = FileConfig()

    if cfg.secret_backend == "file":
        global_secrets, project_secrets = secrets.load_credentials_file()
        if cfg.gateway_api_key is None and "gateway_api_key" in global_secrets:
            cfg.gateway_api_key = global_secrets["gateway_api_key"]
        for slug, entries in project_secrets.items():
            if slug == DEFAULT_PROJECT and DEFAULT_PROJECT not in cfg.projects:
                for field, val in entries.items():
                    if field != "gateway_api_key" and getattr(cfg, field) is None:
                        setattr(cfg, field, val)
                if "gateway_api_key" in entries:
                    cfg.projects[DEFAULT_PROJECT] = ProjectConfig(
                        name="Default",
                        gateway_api_key=entries["gateway_api_key"],
                    )
            else:
                proj = cfg.projects.get(slug)
                if proj is None:
                    continue
                for field, val in entries.items():
                    if getattr(proj, field) is None:
                        setattr(proj, field, val)
    else:
        if cfg.gateway_api_key is None:
            kr_val = secrets.keyring_get(secrets.global_keyring_account("gateway_api_key"))
            if kr_val is not None:
                cfg.gateway_api_key = kr_val
        slugs_to_read = {DEFAULT_PROJECT, *cfg.projects.keys()}
        for slug in slugs_to_read:
            for field in secrets.PROJECT_SECRET_FIELDS:
                if slug == DEFAULT_PROJECT and DEFAULT_PROJECT not in cfg.projects:
                    if field == "gateway_api_key":
                        kr_val = secrets.keyring_get(secrets.project_keyring_account(slug, field))
                        if kr_val is not None:
                            cfg.projects[DEFAULT_PROJECT] = ProjectConfig(
                                name="Default", gateway_api_key=kr_val
                            )
                    elif getattr(cfg, field) is None:
                        kr_val = secrets.keyring_get(secrets.project_keyring_account(slug, field))
                        if kr_val is not None:
                            setattr(cfg, field, kr_val)
                else:
                    proj = cfg.projects.get(slug)
                    if proj is not None and getattr(proj, field) is None:
                        kr_val = secrets.keyring_get(secrets.project_keyring_account(slug, field))
                        if kr_val is not None:
                            setattr(proj, field, kr_val)

    _sync_default_mirrors(cfg)
    return cfg


def _extract_secrets(cfg: FileConfig) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Collect raw (non-``env:``) secrets from ``cfg`` for private backend persistence."""
    global_secrets: dict[str, str] = {}
    if cfg.gateway_api_key is not None and not secrets.is_env_ref(cfg.gateway_api_key):
        global_secrets["gateway_api_key"] = cfg.gateway_api_key

    project_secrets: dict[str, dict[str, str]] = {}
    if DEFAULT_PROJECT not in cfg.projects:
        default_entries: dict[str, str] = {}
        for field in secrets.PROJECT_SECRET_FIELDS:
            if field == "gateway_api_key":
                continue
            val = getattr(cfg, field, None)
            if val is not None and not secrets.is_env_ref(val):
                default_entries[field] = val
        if default_entries:
            project_secrets[DEFAULT_PROJECT] = default_entries

    for slug, proj in cfg.projects.items():
        entries: dict[str, str] = {}
        for field in secrets.PROJECT_SECRET_FIELDS:
            val = getattr(proj, field, None)
            if val is not None and not secrets.is_env_ref(val):
                entries[field] = val
        if entries:
            project_secrets[slug] = entries

    return global_secrets, project_secrets


def save_config(cfg: FileConfig) -> None:
    """Persist ``cfg`` atomically: non-secrets to ``config.toml``, secrets to active backend."""
    _sync_default_mirrors(cfg)
    global_secrets, project_secrets = _extract_secrets(cfg)

    if cfg.secret_backend == "keyring":
        if "gateway_api_key" in global_secrets:
            secrets.keyring_set(
                secrets.global_keyring_account("gateway_api_key"),
                global_secrets["gateway_api_key"],
            )
        else:
            secrets.keyring_delete(secrets.global_keyring_account("gateway_api_key"))

        all_slugs = {DEFAULT_PROJECT, *cfg.projects.keys(), *project_secrets.keys()}
        for slug in all_slugs:
            entries = project_secrets.get(slug, {})
            for field in secrets.PROJECT_SECRET_FIELDS:
                account = secrets.project_keyring_account(slug, field)
                if field in entries:
                    secrets.keyring_set(account, entries[field])
                else:
                    secrets.keyring_delete(account)
        credentials_path().unlink(missing_ok=True)
    else:
        secrets.save_credentials_file(global_secrets, project_secrets)

    secrets.atomic_write_private(config_path(), _dump_toml(cfg))


# -- Project management & resolution -----------------------------------------


def effective_project_slug(cfg: FileConfig | None = None, project: str | None = None) -> str:
    """Resolve the active project slug (explicit > ``VALCORE_PROJECT`` > ``cfg.active_project``)."""
    resolved_cfg = cfg if cfg is not None else load_config()
    candidate = project or os.environ.get("VALCORE_PROJECT") or resolved_cfg.active_project
    if not candidate or candidate == DEFAULT_PROJECT:
        return DEFAULT_PROJECT
    validate_project_slug(candidate)
    if candidate not in resolved_cfg.projects:
        raise NotFoundError(f"Project {candidate!r} does not exist.")
    return candidate


def _default_project_config(cfg: FileConfig) -> ProjectConfig:
    """Build the ``ProjectConfig`` view for the built-in ``default`` project."""
    stored = cfg.projects.get(DEFAULT_PROJECT)
    if stored is not None:
        return stored
    return ProjectConfig(
        name="Default",
        description="Default local workspace.",
        logfire_token=cfg.logfire_token,
        logfire_api_key=cfg.logfire_api_key,
        logfire_read_key=cfg.logfire_read_key,
        logfire_write_key=cfg.logfire_write_key,
        logfire_explore_url=cfg.logfire_explore_url,
        logfire_frontend_trace_url=cfg.logfire_frontend_trace_url,
        logfire_frontend_token=cfg.logfire_frontend_token,
        logfire_session_replay=cfg.logfire_session_replay,
    )


def _ensure_mutable_project(cfg: FileConfig, slug: str) -> ProjectConfig:
    """Return a mutable ``ProjectConfig`` inside ``cfg.projects[slug]``."""
    if slug == DEFAULT_PROJECT:
        if DEFAULT_PROJECT not in cfg.projects:
            cfg.projects[DEFAULT_PROJECT] = _default_project_config(cfg)
        return cfg.projects[DEFAULT_PROJECT]
    validate_project_slug(slug)
    if slug not in cfg.projects:
        raise NotFoundError(f"Project {slug!r} does not exist.")
    return cfg.projects[slug]


def get_project_config(cfg: FileConfig, project: str | None = None) -> tuple[str, ProjectConfig]:
    """Return ``(slug, ProjectConfig)`` for ``project`` (or the active project)."""
    slug = effective_project_slug(cfg, project)
    if slug == DEFAULT_PROJECT:
        return slug, _default_project_config(cfg)
    return slug, cfg.projects[slug]


def list_project_configs(cfg: FileConfig | None = None) -> list[tuple[str, ProjectConfig]]:
    """Return all configured projects with ``default`` first, followed by custom projects."""
    resolved_cfg = cfg if cfg is not None else load_config()
    items: list[tuple[str, ProjectConfig]] = [
        (DEFAULT_PROJECT, _default_project_config(resolved_cfg))
    ]
    for slug in sorted(resolved_cfg.projects):
        if slug == DEFAULT_PROJECT:
            continue
        items.append((slug, resolved_cfg.projects[slug]))
    return items


def create_project(
    name: str,
    *,
    slug: str | None = None,
    description: str = "",
    activate: bool = False,
) -> tuple[str, ProjectConfig]:
    """Create a new workspace project and optionally make it active."""
    clean_name = name.strip()
    if not clean_name:
        raise ContractError("Project name must not be blank.")
    resolved_slug = validate_project_slug(
        slug if slug is not None else slugify_project_name(clean_name)
    )
    if resolved_slug == DEFAULT_PROJECT:
        raise ContractError("Project slug 'default' is reserved.")

    cfg = load_config()
    if resolved_slug in cfg.projects:
        raise ContractError(f"Project {resolved_slug!r} already exists.")

    proj = ProjectConfig(name=clean_name, description=description.strip())
    cfg.projects[resolved_slug] = proj
    if activate:
        cfg.active_project = resolved_slug
    save_config(cfg)
    return resolved_slug, proj


def update_project(
    slug: str,
    *,
    name: str | None = None,
    description: str | None = None,
) -> tuple[str, ProjectConfig]:
    """Update a project's mutable metadata (name and description)."""
    cfg = load_config()
    if slug != DEFAULT_PROJECT:
        validate_project_slug(slug)
        if slug not in cfg.projects:
            raise NotFoundError(f"Project {slug!r} does not exist.")
    proj = _ensure_mutable_project(cfg, slug)
    if name is not None:
        clean_name = name.strip()
        if not clean_name:
            raise ContractError("Project name must not be blank.")
        proj.name = clean_name
    if description is not None:
        proj.description = description.strip()
    save_config(cfg)
    return slug, proj


def set_active_project(slug: str) -> FileConfig:
    """Switch the persisted ``active_project`` to ``slug``."""
    cfg = load_config()
    if slug != DEFAULT_PROJECT:
        validate_project_slug(slug)
        if slug not in cfg.projects:
            raise NotFoundError(f"Project {slug!r} does not exist.")
    cfg.active_project = slug
    save_config(cfg)
    return cfg


def delete_project(slug: str) -> FileConfig:
    """Delete a non-default project, its credentials, and its workspace database directory."""
    if slug == DEFAULT_PROJECT:
        raise ContractError("The default project cannot be deleted.")
    validate_project_slug(slug)
    cfg = load_config()
    if slug not in cfg.projects:
        raise NotFoundError(f"Project {slug!r} does not exist.")

    proj_dir = paths.home_dir() / "projects" / slug
    tombstone: Path | None = None
    if proj_dir.exists():
        tombstone = proj_dir.parent / f".trash-{slug}-{uuid.uuid4().hex[:8]}"
        try:
            proj_dir.rename(tombstone)
        except OSError as exc:
            raise ContractError(
                f"Could not delete project {slug!r}: its workspace at {proj_dir} is in use "
                "(is another valcore process such as 'valcore serve' using it?). "
                "Close it and retry."
            ) from exc

    try:
        del cfg.projects[slug]
        if cfg.active_project == slug:
            cfg.active_project = DEFAULT_PROJECT
        if cfg.secret_backend == "keyring":
            for field in secrets.PROJECT_SECRET_FIELDS:
                secrets.keyring_delete(secrets.project_keyring_account(slug, field))
        save_config(cfg)
    except BaseException:
        if tombstone is not None and tombstone.exists():
            with suppress(OSError):
                tombstone.rename(proj_dir)
        raise

    if tombstone is not None:
        shutil.rmtree(tombstone, ignore_errors=True)
    return cfg


def switch_secret_backend(target: secrets.SecretBackend) -> FileConfig:
    """Migrate stored secrets between ``file`` and ``keyring`` backends."""
    if target not in ("file", "keyring"):
        raise ConfigError(f"Unknown secret backend {target!r}; expected 'file' or 'keyring'.")
    cfg = load_config()
    if cfg.secret_backend == target:
        return cfg
    if target == "keyring" and not secrets.keyring_available():
        raise ConfigError(
            "OS keyring backend is unavailable. Install 'valcore[keyring]' and ensure a "
            "system keychain is unlocked."
        )

    old_backend = cfg.secret_backend
    cfg.secret_backend = target
    save_config(cfg)

    # Scrub old backend after the new backend succeeded.
    if old_backend == "keyring" and secrets.keyring_available():
        secrets.keyring_delete(secrets.global_keyring_account("gateway_api_key"))
        for slug in {DEFAULT_PROJECT, *cfg.projects.keys()}:
            for field in secrets.PROJECT_SECRET_FIELDS:
                secrets.keyring_delete(secrets.project_keyring_account(slug, field))
    return cfg


# -- Credential resolution & mutation ----------------------------------------


def _raw_project_field(cfg: FileConfig, field: str, project: str | None = None) -> str | None:
    """Return the raw stored value (literal or ``env:VAR``) for a project field."""
    _, proj = get_project_config(cfg, project)
    return getattr(proj, field, None)


def resolve_project_gateway_override(cfg: FileConfig, *, project: str | None = None) -> str | None:
    """Return the resolved per-project Gateway key override, or None if inheriting global."""
    return secrets.resolve_secret_value(_raw_project_field(cfg, "gateway_api_key", project))


def resolve_gateway_key(cfg: FileConfig, *, project: str | None = None) -> str | None:
    """Resolve effective Gateway API key: project override -> global key."""
    override = resolve_project_gateway_override(cfg, project=project)
    if override is not None:
        return override
    return secrets.resolve_secret_value(cfg.gateway_api_key)


def resolve_logfire_token(cfg: FileConfig, *, project: str | None = None) -> str | None:
    """Resolve the active/target project's Logfire tracing write token."""
    return secrets.resolve_secret_value(_raw_project_field(cfg, "logfire_token", project))


def resolve_logfire_read_key(cfg: FileConfig, *, project: str | None = None) -> str | None:
    """Key used to query traces in the source project: read, then legacy combined."""
    read_raw = _raw_project_field(cfg, "logfire_read_key", project)
    resolved = secrets.resolve_secret_value(read_raw)
    if resolved is not None:
        return resolved
    return secrets.resolve_secret_value(_raw_project_field(cfg, "logfire_api_key", project))


def resolve_logfire_write_key(cfg: FileConfig, *, project: str | None = None) -> str | None:
    """Key used to push datasets to the valcore project: write, then legacy combined."""
    write_raw = _raw_project_field(cfg, "logfire_write_key", project)
    resolved = secrets.resolve_secret_value(write_raw)
    if resolved is not None:
        return resolved
    return secrets.resolve_secret_value(_raw_project_field(cfg, "logfire_api_key", project))


def resolve_logfire_explore_url(cfg: FileConfig, *, project: str | None = None) -> str | None:
    """Return the target project's fallback SQL Workbench URL."""
    _, proj = get_project_config(cfg, project)
    return proj.logfire_explore_url


def resolve_logfire_frontend(
    cfg: FileConfig, *, project: str | None = None
) -> tuple[str | None, str | None, bool]:
    """Return ``(trace_url, resolved_token, session_replay)`` for ``project``."""
    _, proj = get_project_config(cfg, project)
    return (
        proj.logfire_frontend_trace_url,
        secrets.resolve_secret_value(proj.logfire_frontend_token),
        proj.logfire_session_replay,
    )


def _private_secrets_for_project(cfg: FileConfig, project: str | None = None) -> list[str]:
    """Return resolved private secrets for checking frontend-token uniqueness."""
    candidates = [
        resolve_gateway_key(cfg, project=project),
        secrets.resolve_secret_value(cfg.gateway_api_key),
        resolve_logfire_token(cfg, project=project),
        resolve_logfire_read_key(cfg, project=project),
        resolve_logfire_write_key(cfg, project=project),
    ]
    return [c for c in candidates if c]


def apply_gateway_key(cfg: FileConfig, *, project: str | None = None) -> bool:
    """Export the resolved gateway key to the environment when not already externally set."""
    override = resolve_project_gateway_override(cfg, project=project)
    if override is None and is_external_env(_GATEWAY_KEY_ENV):
        return False
    effective = resolve_gateway_key(cfg, project=project)
    if effective is None:
        return False
    os.environ[_GATEWAY_KEY_ENV] = effective
    _VALCORE_MANAGED_ENV[_GATEWAY_KEY_ENV] = effective
    return True


def sync_gateway_key_env(cfg: FileConfig, *, project: str | None = None) -> None:
    """Force ``PYDANTIC_AI_GATEWAY_API_KEY`` in ``os.environ`` to match ``cfg`` / ``project``."""
    effective = resolve_gateway_key(cfg, project=project)
    if effective is None:
        os.environ.pop(_GATEWAY_KEY_ENV, None)
        _VALCORE_MANAGED_ENV.pop(_GATEWAY_KEY_ENV, None)
    else:
        os.environ[_GATEWAY_KEY_ENV] = effective
        _VALCORE_MANAGED_ENV[_GATEWAY_KEY_ENV] = effective


def apply_logfire_token(cfg: FileConfig, *, project: str | None = None) -> bool:
    """Export the project's Logfire token to ``os.environ`` when not externally set."""
    token = resolve_logfire_token(cfg, project=project)
    if token is None:
        return False
    if is_external_env(_LOGFIRE_TOKEN_ENV):
        return False
    os.environ[_LOGFIRE_TOKEN_ENV] = token
    _VALCORE_MANAGED_ENV[_LOGFIRE_TOKEN_ENV] = token
    return True


def sync_logfire_token_env(cfg: FileConfig, *, project: str | None = None) -> None:
    """Force ``LOGFIRE_TOKEN`` in ``os.environ`` to match ``cfg`` / ``project``."""
    token = resolve_logfire_token(cfg, project=project)
    if token is None:
        os.environ.pop(_LOGFIRE_TOKEN_ENV, None)
        _VALCORE_MANAGED_ENV.pop(_LOGFIRE_TOKEN_ENV, None)
    else:
        os.environ[_LOGFIRE_TOKEN_ENV] = token
        _VALCORE_MANAGED_ENV[_LOGFIRE_TOKEN_ENV] = token


def set_key(key: str, *, project: str | None = None) -> None:
    """Persist ``key`` as the global gateway API key (or per-project override if ``project`` set)."""
    validated = secrets.validate_secret_input("gateway_api_key", key)
    cfg = load_config()
    if project is not None:
        proj = _ensure_mutable_project(cfg, project)
        proj.gateway_api_key = validated
    else:
        cfg.gateway_api_key = validated
    save_config(cfg)


def clear_gateway_key(*, project: str | None = None) -> None:
    """Remove the stored gateway API key (global or per-project override)."""
    cfg = load_config()
    if project is not None:
        proj = _ensure_mutable_project(cfg, project)
        proj.gateway_api_key = None
    else:
        cfg.gateway_api_key = None
    save_config(cfg)


def set_local_cli_default(name: str) -> None:
    """Persist ``name`` ('claude'/'codex'/'cursor') as the default local CLI model."""
    cfg = load_config()
    cfg.local_cli_default = name
    save_config(cfg)


def clear_local_cli_default() -> None:
    """Remove the stored local-CLI default, preserving other config values."""
    cfg = load_config()
    cfg.local_cli_default = None
    save_config(cfg)


def _mutate_project_field(
    field: str,
    value: object,
    *,
    project: str | None = None,
) -> None:
    cfg = load_config()
    slug = effective_project_slug(cfg, project)
    if slug == DEFAULT_PROJECT and DEFAULT_PROJECT not in cfg.projects:
        setattr(cfg, field, value)
    else:
        proj = _ensure_mutable_project(cfg, slug)
        setattr(proj, field, value)
    save_config(cfg)


def set_logfire_token(token: str, *, project: str | None = None) -> None:
    """Persist ``token`` as the Logfire write token for ``project``."""
    validated = secrets.validate_secret_input("logfire_token", token)
    _mutate_project_field("logfire_token", validated, project=project)


def clear_logfire_token(*, project: str | None = None) -> None:
    """Remove the stored Logfire tracing token for ``project``."""
    _mutate_project_field("logfire_token", None, project=project)


def set_logfire_api_key(key: str, *, project: str | None = None) -> None:
    """Persist ``key`` as both the Logfire read and write keys for ``project``."""
    validated = secrets.validate_secret_input("logfire_api_key", key)
    cfg = load_config()
    slug = effective_project_slug(cfg, project)
    if slug == DEFAULT_PROJECT and DEFAULT_PROJECT not in cfg.projects:
        cfg.logfire_read_key = validated
        cfg.logfire_write_key = validated
        cfg.logfire_api_key = None
    else:
        proj = _ensure_mutable_project(cfg, slug)
        proj.logfire_read_key = validated
        proj.logfire_write_key = validated
        proj.logfire_api_key = None
    save_config(cfg)


def set_logfire_read_key(key: str, *, project: str | None = None) -> None:
    """Persist the Logfire read key for ``project``."""
    validated = secrets.validate_secret_input("logfire_read_key", key)
    _mutate_project_field("logfire_read_key", validated, project=project)


def clear_logfire_read_key(*, project: str | None = None) -> None:
    """Remove the stored Logfire read key for ``project``."""
    _mutate_project_field("logfire_read_key", None, project=project)


def set_logfire_write_key(key: str, *, project: str | None = None) -> None:
    """Persist the Logfire write key for ``project``."""
    validated = secrets.validate_secret_input("logfire_write_key", key)
    _mutate_project_field("logfire_write_key", validated, project=project)


def clear_logfire_write_key(*, project: str | None = None) -> None:
    """Remove the stored Logfire write key for ``project``."""
    _mutate_project_field("logfire_write_key", None, project=project)


def set_logfire_explore_url(url: str, *, project: str | None = None) -> None:
    """Persist the Logfire SQL Workbench URL for ``project``."""
    validated = validate_logfire_explore_url(url)
    _mutate_project_field("logfire_explore_url", validated, project=project)


def clear_logfire_explore_url(*, project: str | None = None) -> None:
    """Remove the stored Logfire SQL Workbench URL for ``project``."""
    _mutate_project_field("logfire_explore_url", None, project=project)


def set_logfire_frontend_trace_url(url: str, *, project: str | None = None) -> None:
    """Persist the regional trace URL generated for a Logfire frontend application."""
    validated = validate_logfire_frontend_trace_url(url)
    _mutate_project_field("logfire_frontend_trace_url", validated, project=project)


def set_logfire_frontend_token(token: str, *, project: str | None = None) -> None:
    """Persist the restricted public token generated for a Logfire frontend application."""
    cfg = load_config()
    validated = validate_logfire_frontend_token(
        token, private_secrets=_private_secrets_for_project(cfg, project)
    )
    _mutate_project_field("logfire_frontend_token", validated, project=project)


def set_logfire_session_replay(enabled: bool, *, project: str | None = None) -> None:
    """Enable or disable browser session replay for ``project``."""
    _mutate_project_field("logfire_session_replay", enabled, project=project)


def clear_logfire_frontend_trace_url(*, project: str | None = None) -> None:
    """Remove the stored frontend trace URL for ``project``."""
    _mutate_project_field("logfire_frontend_trace_url", None, project=project)


def clear_logfire_frontend_token(*, project: str | None = None) -> None:
    """Remove the stored restricted frontend token for ``project``."""
    _mutate_project_field("logfire_frontend_token", None, project=project)


def gateway_key_present(cfg: FileConfig, *, project: str | None = None) -> bool:
    """Report whether the gateway key is effectively present for ``project``."""
    if resolve_gateway_key(cfg, project=project) is not None:
        return True
    return _GATEWAY_KEY_ENV in os.environ


def logfire_token_present(cfg: FileConfig, *, project: str | None = None) -> bool:
    """Report whether the Logfire token is effectively present for ``project``."""
    if resolve_logfire_token(cfg, project=project) is not None:
        return True
    return _LOGFIRE_TOKEN_ENV in os.environ


def logfire_api_key_present(cfg: FileConfig, *, project: str | None = None) -> bool:
    """Report whether a combined/legacy Logfire API key or either split key is present."""
    if (
        secrets.resolve_secret_value(_raw_project_field(cfg, "logfire_api_key", project))
        is not None
    ):
        return True
    return logfire_read_key_present(cfg, project=project) or logfire_write_key_present(
        cfg, project=project
    )


def logfire_read_key_present(cfg: FileConfig, *, project: str | None = None) -> bool:
    """Report whether a stored read key (or legacy combined key) is present for ``project``."""
    return resolve_logfire_read_key(cfg, project=project) is not None


def logfire_write_key_present(cfg: FileConfig, *, project: str | None = None) -> bool:
    """Report whether a stored write key (or legacy combined key) is present for ``project``."""
    return resolve_logfire_write_key(cfg, project=project) is not None


def migrate_legacy_logfire_api_key(cfg: FileConfig, *, project: str | None = None) -> FileConfig:
    """Copy a combined legacy key into the split fields, then drop the legacy field."""
    slug = effective_project_slug(cfg, project)
    if slug == DEFAULT_PROJECT and DEFAULT_PROJECT not in cfg.projects:
        if cfg.logfire_api_key is None:
            return cfg
        if cfg.logfire_read_key is None:
            cfg.logfire_read_key = cfg.logfire_api_key
        if cfg.logfire_write_key is None:
            cfg.logfire_write_key = cfg.logfire_api_key
        cfg.logfire_api_key = None
        return cfg

    proj = _ensure_mutable_project(cfg, slug)
    if proj.logfire_api_key is None:
        return cfg
    if proj.logfire_read_key is None:
        proj.logfire_read_key = proj.logfire_api_key
    if proj.logfire_write_key is None:
        proj.logfire_write_key = proj.logfire_api_key
    proj.logfire_api_key = None
    if slug == DEFAULT_PROJECT:
        _sync_default_mirrors(cfg)
    return cfg


def require_gateway_key(*, project: str | None = None) -> None:
    """Raise :class:`ConfigError` unless the gateway key is effectively present."""
    if not gateway_key_present(load_config(), project=project):
        raise ConfigError(
            "No gateway API key configured. Run 'valcore config set-key' or export "
            f"{_GATEWAY_KEY_ENV}."
        )
