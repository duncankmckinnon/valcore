"""Secret storage, TOML string escaping, env-var references, redaction, and sanitization.

Raw secrets are kept out of ``config.toml``: they live either in ``~/.valcore/credentials.toml``
(mode ``0600``) or in the OS keyring when ``secret_backend == "keyring"``, or as ``env:VAR``
references that resolve dynamically from the process environment.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import tempfile
import tomllib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

from valcore.errors import ConfigError
from valcore.paths import credentials_path, home_dir, warn_if_permissive

GLOBAL_SECRET_FIELDS: tuple[str, ...] = ("gateway_api_key",)
PROJECT_SECRET_FIELDS: tuple[str, ...] = (
    "gateway_api_key",
    "logfire_token",
    "logfire_api_key",
    "logfire_read_key",
    "logfire_write_key",
    "logfire_frontend_token",
)
SecretBackend = Literal["file", "keyring"]

_ENV_PREFIX = "env:"
_ENV_VAR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CONTROL_ESCAPE = {
    "\\": "\\\\",
    '"': '\\"',
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}
_SECRET_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"pylf_v\d+_[A-Za-z0-9_-]+"),
    re.compile(r"pylf_ak_[A-Za-z0-9_-]+"),
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)(Authorization[\"':=\s]+(?:Bearer|Basic|Token)\s+)[A-Za-z0-9._~+/=-]{6,}"),
)
_MIN_EXACT_REDACT_LEN = 6


def toml_str(value: str) -> str:
    """Quote ``value`` as a TOML basic string, escaping quotes, backslashes, and control chars."""
    out: list[str] = ['"']
    for ch in value:
        mapped = _CONTROL_ESCAPE.get(ch)
        if mapped is not None:
            out.append(mapped)
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def parse_env_ref(value: str | None) -> str | None:
    """Return the referenced environment variable name if ``value`` is ``env:VAR``, else None."""
    if value is None or not value.startswith(_ENV_PREFIX):
        return None
    var_name = value[len(_ENV_PREFIX) :]
    return var_name if _ENV_VAR_RE.fullmatch(var_name) else None


def is_env_ref(value: str | None) -> bool:
    """Return True if ``value`` is a valid ``env:VAR_NAME`` reference."""
    return parse_env_ref(value) is not None


def validate_secret_input(name: str, value: str) -> str:
    """Validate and normalize a secret or ``env:VAR_NAME`` input value."""
    stripped = value.strip()
    if not stripped:
        raise ConfigError(f"{name} must not be blank.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in stripped):
        raise ConfigError(f"{name} must not contain control characters.")
    if stripped.startswith(_ENV_PREFIX):
        var_name = stripped[len(_ENV_PREFIX) :]
        if not _ENV_VAR_RE.fullmatch(var_name):
            raise ConfigError(
                f"{name} env reference must have the form 'env:VAR_NAME' with a valid identifier."
            )
    return stripped


def resolve_secret_value(raw: str | None) -> str | None:
    """Resolve a stored secret or ``env:VAR`` reference to its runtime string value."""
    if raw is None:
        return None
    var_name = parse_env_ref(raw)
    if var_name is not None:
        val = os.environ.get(var_name)
        return val if val else None
    return raw


def atomic_write_private(path: Path, content: str) -> None:
    """Write ``content`` to ``path`` atomically with mode ``0600`` on POSIX."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        path.parent.chmod(0o700)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=path.suffix)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        if os.name != "nt":
            tmp.chmod(0o600)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_credentials_file() -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Load global and per-project raw secrets from ``credentials.toml``."""
    path = credentials_path()
    if not path.exists():
        return {}, {}
    warn_if_permissive(path, 0o600)
    with path.open("rb") as handle:
        data = tomllib.load(handle)

    global_secrets: dict[str, str] = {}
    for field in GLOBAL_SECRET_FIELDS:
        val = data.get(field)
        if isinstance(val, str):
            global_secrets[field] = val

    project_secrets: dict[str, dict[str, str]] = {}
    raw_projects = data.get("projects")
    if isinstance(raw_projects, dict):
        for slug, table in raw_projects.items():
            if not isinstance(slug, str) or not isinstance(table, dict):
                continue
            entries: dict[str, str] = {}
            for field in PROJECT_SECRET_FIELDS:
                val = table.get(field)
                if isinstance(val, str):
                    entries[field] = val
            if entries:
                project_secrets[slug] = entries

    return global_secrets, project_secrets


def save_credentials_file(
    global_secrets: dict[str, str],
    project_secrets: dict[str, dict[str, str]],
) -> None:
    """Persist global and per-project raw secrets to ``credentials.toml`` with mode ``0600``."""
    path = credentials_path()
    cleaned_global = {
        k: v for k, v in global_secrets.items() if k in GLOBAL_SECRET_FIELDS and v is not None
    }
    cleaned_projects: dict[str, dict[str, str]] = {}
    for slug, entries in project_secrets.items():
        filtered = {
            k: v for k, v in entries.items() if k in PROJECT_SECRET_FIELDS and v is not None
        }
        if filtered:
            cleaned_projects[slug] = filtered

    if not cleaned_global and not cleaned_projects:
        path.unlink(missing_ok=True)
        return

    lines: list[str] = []
    for field in GLOBAL_SECRET_FIELDS:
        if field in cleaned_global:
            lines.append(f"{field} = {toml_str(cleaned_global[field])}")
    for slug in sorted(cleaned_projects):
        if lines:
            lines.append("")
        lines.append(f"[projects.{slug}]")
        entries = cleaned_projects[slug]
        for field in PROJECT_SECRET_FIELDS:
            if field in entries:
                lines.append(f"{field} = {toml_str(entries[field])}")

    content = "\n".join(lines) + "\n"
    atomic_write_private(path, content)


def _keyring_service_name() -> str:
    """Return a service name isolated to ``$VALCORE_HOME`` when overridden."""
    env = os.environ.get("VALCORE_HOME")
    if env:
        digest = hashlib.sha256(str(home_dir().resolve()).encode("utf-8")).hexdigest()[:12]
        return f"valcore-{digest}"
    return "valcore"


def _get_keyring() -> Any:
    """Return the ``keyring`` module after checking that a usable backend is active."""
    if importlib.util.find_spec("keyring") is None:
        raise ConfigError(
            "The 'keyring' package is required for the keyring secret backend. "
            "Install it with: uv pip install 'valcore[keyring]'"
        )
    import keyring

    try:
        backend = keyring.get_keyring()
        module_name = type(backend).__module__
        if module_name.startswith(("keyring.backends.fail", "keyring.backends.null")):
            raise ConfigError(
                "No usable OS keychain backend is available in this environment. "
                "Use the 'file' secret backend or 'env:VAR_NAME' references instead."
            )
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f"OS keychain backend could not be initialized: {exc}") from exc
    return keyring


def keyring_available() -> bool:
    """Return True if the keyring package and a usable OS keychain backend are available."""
    try:
        _get_keyring()
        return True
    except Exception:  # noqa: BLE001
        return False


def keyring_get(account: str) -> str | None:
    """Read a secret from the OS keyring for ``account``, or None if absent."""
    kr = _get_keyring()
    try:
        return kr.get_password(_keyring_service_name(), account)
    except Exception as exc:
        raise ConfigError(f"Failed to read secret {account!r} from OS keyring: {exc}") from exc


def keyring_set(account: str, value: str) -> None:
    """Store ``value`` in the OS keyring under ``account``."""
    kr = _get_keyring()
    try:
        kr.set_password(_keyring_service_name(), account, value)
    except Exception as exc:
        raise ConfigError(f"Failed to store secret {account!r} in OS keyring: {exc}") from exc


def keyring_delete(account: str) -> None:
    """Delete ``account`` from the OS keyring, ignoring missing entries."""
    kr = _get_keyring()
    try:
        kr.delete_password(_keyring_service_name(), account)
    except Exception as exc:
        if type(exc).__name__ == "PasswordDeleteError":
            return
        raise ConfigError(f"Failed to delete secret {account!r} from OS keyring: {exc}") from exc


def global_keyring_account(field: str) -> str:
    """Return the keyring account key for a global secret field."""
    return f"global:{field}"


def project_keyring_account(slug: str, field: str) -> str:
    """Return the keyring account key for a project-scoped secret field."""
    return f"project:{slug}:{field}"


def _collect_known_secrets(extra_secrets: Iterable[str] = ()) -> list[str]:
    """Gather configured, environment, and caller-supplied secrets for redaction."""
    found: set[str] = set()
    for val in extra_secrets:
        if isinstance(val, str) and len(val) >= _MIN_EXACT_REDACT_LEN:
            found.add(val)

    for env_name in ("PYDANTIC_AI_GATEWAY_API_KEY", "LOGFIRE_TOKEN"):
        val = os.environ.get(env_name)
        if val and len(val) >= _MIN_EXACT_REDACT_LEN:
            found.add(val)

    try:
        global_secrets, project_secrets = load_credentials_file()
        for val in global_secrets.values():
            if len(val) >= _MIN_EXACT_REDACT_LEN:
                found.add(val)
        for entries in project_secrets.values():
            for val in entries.values():
                if len(val) >= _MIN_EXACT_REDACT_LEN:
                    found.add(val)
    except Exception:  # noqa: BLE001, S110 — redaction must never raise
        pass

    try:
        from valcore.config import load_config

        cfg = load_config()
        for raw in (
            cfg.gateway_api_key,
            cfg.logfire_token,
            cfg.logfire_api_key,
            cfg.logfire_read_key,
            cfg.logfire_write_key,
            cfg.logfire_frontend_token,
        ):
            resolved = resolve_secret_value(raw)
            if resolved and len(resolved) >= _MIN_EXACT_REDACT_LEN:
                found.add(resolved)
        for proj in cfg.projects.values():
            for field in PROJECT_SECRET_FIELDS:
                resolved = resolve_secret_value(getattr(proj, field, None))
                if resolved and len(resolved) >= _MIN_EXACT_REDACT_LEN:
                    found.add(resolved)
    except Exception:  # noqa: BLE001, S110 — redaction must never raise
        pass

    return sorted(found, key=len, reverse=True)


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Replace known secrets and recognizable API-token patterns in ``text``."""
    if not text:
        return text
    redacted = text
    for secret in _collect_known_secrets(extra_secrets):
        redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _SECRET_TOKEN_PATTERNS[0].sub("[REDACTED]", redacted)
    redacted = _SECRET_TOKEN_PATTERNS[1].sub("[REDACTED]", redacted)
    redacted = _SECRET_TOKEN_PATTERNS[2].sub("[REDACTED]", redacted)
    redacted = _SECRET_TOKEN_PATTERNS[3].sub(r"\1[REDACTED]", redacted)
    redacted = _SECRET_TOKEN_PATTERNS[4].sub(r"\1[REDACTED]", redacted)
    return redacted


def _filter_env(
    environ: Mapping[str, str], strip_vars: Iterable[str], *, case_insensitive: bool
) -> dict[str, str]:
    """Return ``environ`` without ``strip_vars``; Windows env names are case-insensitive."""
    if case_insensitive:
        blocked = {name.upper() for name in strip_vars}
        return {k: v for k, v in environ.items() if k.upper() not in blocked}
    blocked = set(strip_vars)
    return {k: v for k, v in environ.items() if k not in blocked}


def sanitized_subprocess_env(extra_strip: Iterable[str] = ()) -> dict[str, str]:
    """Return a copy of ``os.environ`` stripped of valcore-managed and referenced secrets."""
    strip_vars: set[str] = {
        "PYDANTIC_AI_GATEWAY_API_KEY",
        "LOGFIRE_TOKEN",
        *extra_strip,
    }
    try:
        from valcore.config import load_config

        cfg = load_config()
        for raw in (
            cfg.gateway_api_key,
            cfg.logfire_token,
            cfg.logfire_api_key,
            cfg.logfire_read_key,
            cfg.logfire_write_key,
            cfg.logfire_frontend_token,
        ):
            var_name = parse_env_ref(raw)
            if var_name:
                strip_vars.add(var_name)
        for proj in cfg.projects.values():
            for field in PROJECT_SECRET_FIELDS:
                var_name = parse_env_ref(getattr(proj, field, None))
                if var_name:
                    strip_vars.add(var_name)
    except Exception:  # noqa: BLE001, S110 — subprocess env fallback must never raise
        pass

    return _filter_env(os.environ, strip_vars, case_insensitive=os.name == "nt")
