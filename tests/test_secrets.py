"""Tests for secret storage, TOML escaping, env references, keyring, and redaction."""

import os
import stat
import tomllib
from pathlib import Path

import pytest

from valcore import secrets
from valcore.errors import ConfigError
from valcore.paths import credentials_path


@pytest.fixture(autouse=True)
def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "home"
    monkeypatch.setenv("VALCORE_HOME", str(root))
    return root


def test_toml_str_escapes_quotes_backslashes_and_control_characters() -> None:
    raw = 'a\\b"c\nd\re\tf\x00g\x7fh'
    dumped = f"key = {secrets.toml_str(raw)}\n"
    parsed = tomllib.loads(dumped)
    assert parsed["key"] == raw
    assert "\n" not in secrets.toml_str(raw)


def test_validate_secret_input_accepts_env_refs_and_rejects_control_chars() -> None:
    assert secrets.validate_secret_input("k", "  sk-abc123  ") == "sk-abc123"
    assert secrets.validate_secret_input("k", "env:MY_SECRET_1") == "env:MY_SECRET_1"
    assert secrets.is_env_ref("env:MY_SECRET_1") is True
    assert secrets.parse_env_ref("env:MY_SECRET_1") == "MY_SECRET_1"
    assert secrets.is_env_ref("sk-raw") is False

    for bad in ("", "   ", "line1\nline2", "bad\x00key", "env:", "env:123bad", "env:BAD-NAME"):
        with pytest.raises(ConfigError):
            secrets.validate_secret_input("k", bad)


def test_resolve_secret_value_resolves_env_ref(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_TEST_SECRET", "resolved-secret-val")
    assert secrets.resolve_secret_value("env:MY_TEST_SECRET") == "resolved-secret-val"
    assert secrets.resolve_secret_value("raw-secret") == "raw-secret"
    assert secrets.resolve_secret_value(None) is None

    monkeypatch.delenv("MY_TEST_SECRET")
    assert secrets.resolve_secret_value("env:MY_TEST_SECRET") is None


def test_credentials_file_round_trip_and_permissions() -> None:
    secrets.save_credentials_file(
        {"gateway_api_key": "sk-global-1"},
        {
            "default": {"logfire_token": "pylf_v1_us_def"},
            "prod-app": {"logfire_read_key": "pylf_ak_prod", "gateway_api_key": "sk-prod"},
        },
    )
    path = credentials_path()
    assert path.exists()
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    g, p = secrets.load_credentials_file()
    assert g == {"gateway_api_key": "sk-global-1"}
    assert p == {
        "default": {"logfire_token": "pylf_v1_us_def"},
        "prod-app": {"logfire_read_key": "pylf_ak_prod", "gateway_api_key": "sk-prod"},
    }

    if os.name != "nt":
        path.chmod(0o644)
        with pytest.warns(UserWarning, match="chmod 600"):
            secrets.load_credentials_file()

    # Empty credentials removes the file.
    secrets.save_credentials_file({}, {})
    assert not path.exists()


class _FakeKeyring:
    def __init__(self) -> None:
        self.data: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, account: str) -> str | None:
        return self.data.get((service, account))

    def set_password(self, service: str, account: str, value: str) -> None:
        self.data[(service, account)] = value

    def delete_password(self, service: str, account: str) -> None:
        if (service, account) not in self.data:
            exc_cls = type("PasswordDeleteError", (Exception,), {})
            raise exc_cls("missing")
        del self.data[(service, account)]


def test_keyring_crud_and_availability(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeKeyring()
    monkeypatch.setattr(secrets, "_get_keyring", lambda: fake)

    assert secrets.keyring_available() is True
    assert secrets.keyring_get("global:gateway_api_key") is None

    secrets.keyring_set("global:gateway_api_key", "sk-kr-1")
    assert secrets.keyring_get("global:gateway_api_key") == "sk-kr-1"

    secrets.keyring_delete("global:gateway_api_key")
    assert secrets.keyring_get("global:gateway_api_key") is None
    # Deleting absent entry is a no-op.
    secrets.keyring_delete("global:gateway_api_key")


def test_keyring_unavailable_reports_false(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom() -> None:
        raise ConfigError("no keyring")

    monkeypatch.setattr(secrets, "_get_keyring", _boom)
    assert secrets.keyring_available() is False
    with pytest.raises(ConfigError, match="no keyring"):
        secrets.keyring_get("global:gateway_api_key")


def test_redact_secrets_masks_env_file_and_token_patterns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYDANTIC_AI_GATEWAY_API_KEY", "sk-env-secret-12345")
    monkeypatch.setenv("LOGFIRE_TOKEN", "pylf_v1_us_envtoken999")
    secrets.save_credentials_file({}, {"default": {"logfire_read_key": "custom-secret-value"}})

    msg = (
        "Failed with Authorization: Bearer topsecretbearer123 "
        "and sk-env-secret-12345 and pylf_v1_us_envtoken999 "
        "and pylf_ak_other999 and custom-secret-value"
    )
    redacted = secrets.redact_secrets(msg, extra_secrets=["extra-key-abc"])
    assert "sk-env-secret-12345" not in redacted
    assert "pylf_v1_us_envtoken999" not in redacted
    assert "pylf_ak_other999" not in redacted
    assert "custom-secret-value" not in redacted
    assert "topsecretbearer123" not in redacted
    assert "[REDACTED]" in redacted


def test_sanitized_subprocess_env_strips_valcore_and_referenced_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYDANTIC_AI_GATEWAY_API_KEY", "sk-secret")
    monkeypatch.setenv("LOGFIRE_TOKEN", "pylf_v1_us_secret")
    monkeypatch.setenv("KEEP_ME", "safe-value")

    env = secrets.sanitized_subprocess_env(extra_strip=["EXTRA_SECRET"])
    assert "PYDANTIC_AI_GATEWAY_API_KEY" not in env
    assert "LOGFIRE_TOKEN" not in env
    assert env["KEEP_ME"] == "safe-value"


def test_filter_env_case_sensitivity() -> None:
    environ = {"MY_TOKEN": "x", "Path": "p", "KEEP": "k"}
    assert secrets._filter_env(environ, {"my_token", "PATH"}, case_insensitive=True) == {
        "KEEP": "k"
    }
    assert secrets._filter_env(environ, {"my_token", "PATH"}, case_insensitive=False) == {
        "MY_TOKEN": "x",
        "Path": "p",
        "KEEP": "k",
    }


def test_sanitized_subprocess_env_strips_lowercase_env_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from valcore.config import set_key

    set_key("env:my_gw_token")
    monkeypatch.setenv("my_gw_token", "sk-lower")
    env = secrets.sanitized_subprocess_env()
    assert not any(k.lower() == "my_gw_token" for k in env)
