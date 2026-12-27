"""Tests for the home directory, TOML config layer, and settings precedence."""

import importlib.util
import os
import stat
import warnings
from pathlib import Path

import pytest

from valcore import config as config_module
from valcore import secrets, settings
from valcore.config import (
    DEFAULT_PROJECT,
    FileConfig,
    apply_gateway_key,
    apply_logfire_token,
    clear_gateway_key,
    clear_local_cli_default,
    clear_logfire_read_key,
    clear_logfire_token,
    clear_logfire_write_key,
    create_project,
    delete_project,
    effective_project_slug,
    gateway_key_present,
    list_project_configs,
    load_config,
    logfire_api_key_present,
    logfire_read_key_present,
    logfire_token_present,
    logfire_write_key_present,
    require_gateway_key,
    resolve_gateway_key,
    resolve_logfire_read_key,
    resolve_logfire_token,
    resolve_logfire_write_key,
    save_config,
    set_active_project,
    set_key,
    set_local_cli_default,
    set_logfire_api_key,
    set_logfire_explore_url,
    set_logfire_frontend_trace_url,
    set_logfire_read_key,
    set_logfire_token,
    set_logfire_write_key,
    switch_secret_backend,
    sync_gateway_key_env,
    sync_logfire_token_env,
    update_project,
    validate_logfire_explore_url,
    validate_logfire_frontend_token,
)
from valcore.errors import ConfigError, ContractError, NotFoundError
from valcore.paths import (
    config_path,
    credentials_path,
    default_db_path,
    home_dir,
    project_db_path,
    project_dir,
    warn_if_permissive,
)


@pytest.fixture(autouse=True)
def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point VALCORE_HOME at a tmp dir and clear the settings cache."""
    root = tmp_path / "home"
    monkeypatch.setenv("VALCORE_HOME", str(root))
    settings.get_settings.cache_clear()
    yield root
    settings.get_settings.cache_clear()


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_home_dir_creates_state_directory_and_is_idempotent(_home: Path) -> None:
    created = home_dir()
    assert created == _home
    assert created.is_dir()
    if os.name != "nt":
        assert _mode(created) == 0o700

    # A second call must not fail or change anything.
    again = home_dir()
    assert again == created
    if os.name != "nt":
        assert _mode(again) == 0o700


def test_project_paths_and_permission_warnings(_home: Path) -> None:
    assert credentials_path() == _home / "credentials.toml"
    assert project_db_path("default") == default_db_path()
    assert project_db_path("prod-app") == _home / "projects" / "prod-app" / "valcore.db"
    if os.name != "nt":
        assert _mode(_home / "projects" / "prod-app") == 0o700
        _home.chmod(0o755)
        with pytest.warns(UserWarning, match="chmod 700"):
            warn_if_permissive(_home, 0o700)
        _home.chmod(0o700)

    for bad_slug in ("", "../etc", "a/b", "a\\b", "BadSlug", ".hidden"):
        with pytest.raises(ValueError, match="Invalid project slug"):
            project_dir(bad_slug)


def test_load_config_missing_returns_all_none(_home: Path) -> None:
    cfg = load_config()
    assert cfg == FileConfig()
    assert cfg.gateway_api_key is None
    assert cfg.model is None
    assert cfg.port is None
    assert cfg.concurrency is None
    assert cfg.db_path is None
    assert cfg.logfire_token is None
    assert cfg.logfire_api_key is None
    assert cfg.logfire_read_key is None
    assert cfg.logfire_write_key is None
    assert cfg.logfire_explore_url is None
    assert cfg.logfire_frontend_trace_url is None
    assert cfg.logfire_frontend_token is None
    assert cfg.logfire_session_replay is False
    assert cfg.local_cli_default is None


def test_save_load_round_trips_every_field() -> None:
    cfg = FileConfig(
        gateway_api_key="sk-secret",
        model="gateway/openai:gpt-5",
        port=9123,
        concurrency=4,
        db_path=Path("/tmp/custom.db"),
        logfire_token="lf-write-token",
        logfire_api_key="lf-api-key",
        logfire_read_key="lf-read-key",
        logfire_write_key="lf-write-key",
        logfire_explore_url="https://logfire-us.pydantic.dev/duncan/agent-tracing/explore",
        logfire_frontend_trace_url="https://logfire-us.pydantic.dev/v1/traces",
        logfire_frontend_token="lf-frontend-token",
        logfire_session_replay=True,
        local_cli_default="claude",
    )
    save_config(cfg)
    loaded = load_config()
    assert loaded == cfg


def test_set_local_cli_default_preserves_other_fields() -> None:
    save_config(FileConfig(model="gateway/openai:gpt-5", concurrency=3))
    set_local_cli_default("claude")
    loaded = load_config()
    assert loaded.local_cli_default == "claude"
    assert loaded.model == "gateway/openai:gpt-5"
    assert loaded.concurrency == 3


def test_clear_local_cli_default_preserves_other_fields() -> None:
    save_config(FileConfig(local_cli_default="codex", model="gateway/openai:gpt-5"))
    clear_local_cli_default()
    loaded = load_config()
    assert loaded.local_cli_default is None
    assert loaded.model == "gateway/openai:gpt-5"


def test_save_load_round_trips_logfire_fields_only() -> None:
    """Raw secrets go to credentials.toml (0600), not config.toml."""
    cfg = FileConfig(logfire_token="lf-write-token", logfire_api_key="lf-api-key")
    save_config(cfg)

    config_content = config_path().read_text()
    assert "lf-write-token" not in config_content
    assert "lf-api-key" not in config_content

    creds_content = credentials_path().read_text()
    assert 'logfire_token = "lf-write-token"' in creds_content
    assert 'logfire_api_key = "lf-api-key"' in creds_content
    if os.name != "nt":
        assert _mode(credentials_path()) == 0o600

    loaded = load_config()
    assert loaded == cfg


def test_dump_toml_omits_unset_logfire_fields() -> None:
    """Raw gateway secret goes to credentials.toml; config.toml stays secret-free."""
    save_config(FileConfig(gateway_api_key="sk-secret"))
    config_content = config_path().read_text()
    assert "sk-secret" not in config_content
    assert "logfire_token" not in config_content
    assert "logfire_api_key" not in config_content
    assert "logfire_read_key" not in config_content
    assert "logfire_write_key" not in config_content
    assert "logfire_explore_url" not in config_content
    creds_content = credentials_path().read_text()
    assert 'gateway_api_key = "sk-secret"' in creds_content


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission modes do not apply on Windows")
def test_saved_file_mode_is_0600() -> None:
    save_config(FileConfig(model="gateway/openai:gpt-5"))
    assert _mode(config_path()) == 0o600


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission modes do not apply on Windows")
def test_loose_permissions_warn_and_still_load() -> None:
    save_config(FileConfig(model="gateway/openai:gpt-5"))
    path = config_path()
    path.chmod(0o644)

    with pytest.warns(UserWarning, match=str(path)):
        loaded = load_config()
    assert loaded.model == "gateway/openai:gpt-5"


def test_apply_gateway_key_sets_when_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYDANTIC_AI_GATEWAY_API_KEY", raising=False)
    cfg = FileConfig(gateway_api_key="sk-from-config")

    assert apply_gateway_key(cfg) is True
    assert os.environ["PYDANTIC_AI_GATEWAY_API_KEY"] == "sk-from-config"


def test_apply_gateway_key_respects_existing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYDANTIC_AI_GATEWAY_API_KEY", "sk-from-env")
    cfg = FileConfig(gateway_api_key="sk-from-config")

    assert apply_gateway_key(cfg) is False
    assert os.environ["PYDANTIC_AI_GATEWAY_API_KEY"] == "sk-from-env"


def test_apply_logfire_token_sets_when_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOGFIRE_TOKEN", raising=False)
    cfg = FileConfig(logfire_token="lf-from-config")

    assert apply_logfire_token(cfg) is True
    assert os.environ["LOGFIRE_TOKEN"] == "lf-from-config"


def test_apply_logfire_token_respects_existing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOGFIRE_TOKEN", "lf-from-env")
    cfg = FileConfig(logfire_token="lf-from-config")

    assert apply_logfire_token(cfg) is False
    assert os.environ["LOGFIRE_TOKEN"] == "lf-from-env"


def test_apply_logfire_token_returns_false_with_no_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LOGFIRE_TOKEN", raising=False)
    cfg = FileConfig()

    assert apply_logfire_token(cfg) is False
    assert "LOGFIRE_TOKEN" not in os.environ


def test_sync_logfire_token_env_overwrites_an_existing_env_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOGFIRE_TOKEN", "lf-stale")
    cfg = FileConfig(logfire_token="lf-fresh")

    sync_logfire_token_env(cfg)

    assert os.environ["LOGFIRE_TOKEN"] == "lf-fresh"


def test_sync_logfire_token_env_clears_env_when_config_has_no_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOGFIRE_TOKEN", "lf-stale")
    cfg = FileConfig()

    sync_logfire_token_env(cfg)

    assert "LOGFIRE_TOKEN" not in os.environ


def test_set_key_preserves_other_fields() -> None:
    save_config(FileConfig(model="gateway/openai:gpt-5", concurrency=3))
    set_key("sk-added")
    loaded = load_config()
    assert loaded.gateway_api_key == "sk-added"
    assert loaded.model == "gateway/openai:gpt-5"
    assert loaded.concurrency == 3


def test_set_logfire_token_preserves_other_fields() -> None:
    save_config(
        FileConfig(
            gateway_api_key="sk-existing",
            model="gateway/openai:gpt-5",
            concurrency=3,
            logfire_api_key="lf-existing-api-key",
        )
    )
    set_logfire_token("lf-added-token")
    loaded = load_config()
    assert loaded.logfire_token == "lf-added-token"
    assert loaded.gateway_api_key == "sk-existing"
    assert loaded.model == "gateway/openai:gpt-5"
    assert loaded.concurrency == 3
    assert loaded.logfire_api_key == "lf-existing-api-key"


def test_set_logfire_api_key_preserves_other_fields() -> None:
    save_config(
        FileConfig(
            gateway_api_key="sk-existing",
            model="gateway/openai:gpt-5",
            concurrency=3,
            logfire_token="lf-existing-token",
        )
    )
    set_logfire_api_key("lf-added-api-key")
    loaded = load_config()
    assert loaded.logfire_read_key == "lf-added-api-key"
    assert loaded.logfire_write_key == "lf-added-api-key"
    assert loaded.logfire_api_key is None
    assert loaded.gateway_api_key == "sk-existing"
    assert loaded.model == "gateway/openai:gpt-5"
    assert loaded.concurrency == 3
    assert loaded.logfire_token == "lf-existing-token"


def test_set_logfire_explore_url_preserves_other_fields() -> None:
    save_config(FileConfig(logfire_api_key="lf-existing-api-key"))
    set_logfire_explore_url("https://logfire-us.pydantic.dev/duncan/agent-tracing/explore")
    loaded = load_config()
    assert (
        loaded.logfire_explore_url == "https://logfire-us.pydantic.dev/duncan/agent-tracing/explore"
    )
    assert loaded.logfire_api_key == "lf-existing-api-key"


def test_db_path_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    # default: no env, no config -> default_db_path()
    settings.get_settings.cache_clear()
    assert settings.Settings().db_path == default_db_path()

    # TOML beats default.
    save_config(FileConfig(db_path=Path("/tmp/from-toml.db")))
    settings.get_settings.cache_clear()
    assert settings.Settings().db_path == Path("/tmp/from-toml.db")

    # env beats TOML.
    monkeypatch.setenv("VALCORE_DB_PATH", "/tmp/from-env.db")
    settings.get_settings.cache_clear()
    assert settings.Settings().db_path == Path("/tmp/from-env.db")

    # explicit argument beats env.
    assert settings.Settings(db_path=Path("/tmp/from-arg.db")).db_path == Path("/tmp/from-arg.db")


def test_model_and_concurrency_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    save_config(FileConfig(model="gateway/openai:gpt-5", concurrency=2))
    settings.get_settings.cache_clear()
    resolved = settings.Settings()
    assert resolved.default_model == "gateway/openai:gpt-5"
    assert resolved.default_concurrency == 2

    # env beats TOML.
    monkeypatch.setenv("VALCORE_DEFAULT_MODEL", "gateway/google:gemini-2.5-pro")
    monkeypatch.setenv("VALCORE_DEFAULT_CONCURRENCY", "16")
    settings.get_settings.cache_clear()
    from_env = settings.Settings()
    assert from_env.default_model == "gateway/google:gemini-2.5-pro"
    assert from_env.default_concurrency == 16

    # explicit argument beats env.
    explicit = settings.Settings(default_model="gateway/anthropic:claude-opus-4-5")
    assert explicit.default_model == "gateway/anthropic:claude-opus-4-5"


def test_local_cli_default_in_toml_becomes_the_local_route_and_beats_model() -> None:
    save_config(FileConfig(local_cli_default="codex", model="gateway/openai:gpt-5"))
    settings.get_settings.cache_clear()
    assert settings.Settings().default_model == "local/codex"


def test_hand_edited_bad_local_cli_default_raises_config_error() -> None:
    # A typo in a hand-edited config.toml must fail here, naming the file and the valid names,
    # rather than surfacing later as an "Unknown model" from deep inside pydantic-ai.
    save_config(FileConfig(local_cli_default="claud"))
    settings.get_settings.cache_clear()
    with pytest.raises(ConfigError, match="local_cli_default 'claud' is not a known local CLI"):
        settings.Settings()


def test_interrupted_save_leaves_previous_file_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_config(FileConfig(model="gateway/openai:gpt-5"))
    original = config_path().read_text()

    def _boom(src: str, dst: str) -> None:
        raise OSError("simulated interruption")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="simulated interruption"):
        save_config(FileConfig(model="gateway/anthropic:claude-opus-4-5"))

    # Previous file is untouched and readable; no stray temp files remain.
    assert config_path().read_text() == original
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert load_config().model == "gateway/openai:gpt-5"
    leftovers = list(config_path().parent.glob(".config-*.toml"))
    assert leftovers == []


# --- Effective-presence helpers -------------------------------------------------
#
# A key is "present" when either its env var is exported or the file config
# carries it. gateway_key_present and logfire_token_present each have an env
# source, so four cases apiece; logfire_api_key_present is file-only, so three.


def test_gateway_key_present_false_from_neither(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYDANTIC_AI_GATEWAY_API_KEY", raising=False)
    assert gateway_key_present(FileConfig()) is False


def test_gateway_key_present_true_from_env_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYDANTIC_AI_GATEWAY_API_KEY", "sk-from-env")
    assert gateway_key_present(FileConfig()) is True


def test_gateway_key_present_true_from_file_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYDANTIC_AI_GATEWAY_API_KEY", raising=False)
    assert gateway_key_present(FileConfig(gateway_api_key="sk-from-file")) is True


def test_gateway_key_present_true_from_both(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYDANTIC_AI_GATEWAY_API_KEY", "sk-from-env")
    assert gateway_key_present(FileConfig(gateway_api_key="sk-from-file")) is True


def test_logfire_token_present_false_from_neither(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOGFIRE_TOKEN", raising=False)
    assert logfire_token_present(FileConfig()) is False


def test_logfire_token_present_true_from_env_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOGFIRE_TOKEN", "lf-from-env")
    assert logfire_token_present(FileConfig()) is True


def test_logfire_token_present_true_from_file_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOGFIRE_TOKEN", raising=False)
    assert logfire_token_present(FileConfig(logfire_token="lf-from-file")) is True


def test_logfire_token_present_true_from_both(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOGFIRE_TOKEN", "lf-from-env")
    assert logfire_token_present(FileConfig(logfire_token="lf-from-file")) is True


def test_logfire_api_key_present_false_with_none() -> None:
    assert logfire_api_key_present(FileConfig()) is False


def test_logfire_api_key_present_true_from_file() -> None:
    assert logfire_api_key_present(FileConfig(logfire_api_key="lf-api-key")) is True


def test_logfire_api_key_present_ignores_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The API key has no env var; even a same-named env var must not count."""
    monkeypatch.setenv("LOGFIRE_API_KEY", "lf-from-env")
    assert logfire_api_key_present(FileConfig()) is False


def test_save_load_round_trips_read_and_write_keys() -> None:
    cfg = FileConfig(logfire_read_key="lf-read", logfire_write_key="lf-write")
    save_config(cfg)
    assert "lf-read" not in config_path().read_text()
    assert "lf-write" not in config_path().read_text()
    creds_content = credentials_path().read_text()
    assert 'logfire_read_key = "lf-read"' in creds_content
    assert 'logfire_write_key = "lf-write"' in creds_content
    assert load_config() == cfg


@pytest.mark.parametrize(
    "url",
    [
        "http://logfire-us.pydantic.dev/v1/traces",
        "https://example.com/v1/traces",
        "https://user:password@logfire-us.pydantic.dev/v1/traces",
        "https://logfire-us.pydantic.dev/v1/traces?token=secret",
        "https://logfire-us.pydantic.dev/v1/traces#fragment",
        "https://logfire-us.pydantic.dev/wrong-path",
    ],
)
def test_set_logfire_frontend_trace_url_rejects_unsafe_urls(url: str) -> None:
    with pytest.raises(ConfigError, match="frontend trace URL"):
        set_logfire_frontend_trace_url(url)


def test_set_logfire_read_key_preserves_other_fields() -> None:
    save_config(
        FileConfig(
            gateway_api_key="sk-existing",
            logfire_token="lf-existing-token",
            logfire_write_key="lf-existing-write",
        )
    )
    set_logfire_read_key("lf-added-read")
    loaded = load_config()
    assert loaded.logfire_read_key == "lf-added-read"
    assert loaded.gateway_api_key == "sk-existing"
    assert loaded.logfire_token == "lf-existing-token"
    assert loaded.logfire_write_key == "lf-existing-write"


def test_set_logfire_write_key_preserves_other_fields() -> None:
    save_config(
        FileConfig(
            gateway_api_key="sk-existing",
            logfire_token="lf-existing-token",
            logfire_read_key="lf-existing-read",
        )
    )
    set_logfire_write_key("lf-added-write")
    loaded = load_config()
    assert loaded.logfire_write_key == "lf-added-write"
    assert loaded.gateway_api_key == "sk-existing"
    assert loaded.logfire_token == "lf-existing-token"
    assert loaded.logfire_read_key == "lf-existing-read"


def test_resolve_logfire_read_key_prefers_read_then_legacy_and_ignores_write() -> None:
    """The write key targets the valcore project; it must not stand in for query/pull."""
    assert resolve_logfire_read_key(FileConfig()) is None
    assert resolve_logfire_read_key(FileConfig(logfire_write_key="lf-write")) is None
    assert (
        resolve_logfire_read_key(
            FileConfig(logfire_api_key="lf-legacy", logfire_write_key="lf-write")
        )
        == "lf-legacy"
    )
    assert (
        resolve_logfire_read_key(
            FileConfig(
                logfire_read_key="lf-read",
                logfire_api_key="lf-legacy",
                logfire_write_key="lf-write",
            )
        )
        == "lf-read"
    )


def test_resolve_logfire_write_key_prefers_write_then_legacy_and_ignores_read() -> None:
    """The read key targets the source-trace project; it must not stand in for dataset push."""
    assert resolve_logfire_write_key(FileConfig()) is None
    assert resolve_logfire_write_key(FileConfig(logfire_read_key="lf-read")) is None
    assert (
        resolve_logfire_write_key(
            FileConfig(logfire_api_key="lf-legacy", logfire_read_key="lf-read")
        )
        == "lf-legacy"
    )
    assert (
        resolve_logfire_write_key(
            FileConfig(
                logfire_write_key="lf-write",
                logfire_api_key="lf-legacy",
                logfire_read_key="lf-read",
            )
        )
        == "lf-write"
    )


def test_logfire_read_key_present_from_own_field_or_legacy() -> None:
    assert logfire_read_key_present(FileConfig()) is False
    assert logfire_read_key_present(FileConfig(logfire_read_key="lf-read")) is True
    assert logfire_read_key_present(FileConfig(logfire_api_key="lf-legacy")) is True
    assert logfire_read_key_present(FileConfig(logfire_write_key="lf-write")) is False


def test_logfire_write_key_present_from_own_field_or_legacy() -> None:
    assert logfire_write_key_present(FileConfig()) is False
    assert logfire_write_key_present(FileConfig(logfire_write_key="lf-write")) is True
    assert logfire_write_key_present(FileConfig(logfire_api_key="lf-legacy")) is True
    assert logfire_write_key_present(FileConfig(logfire_read_key="lf-read")) is False


def test_clear_helpers_unset_only_the_named_field() -> None:
    save_config(
        FileConfig(
            gateway_api_key="sk-secret",
            logfire_token="lf-token",
            logfire_read_key="lf-read",
            logfire_write_key="lf-write",
        )
    )
    clear_gateway_key()
    loaded = load_config()
    assert loaded.gateway_api_key is None
    assert loaded.logfire_token == "lf-token"
    assert loaded.logfire_read_key == "lf-read"
    assert loaded.logfire_write_key == "lf-write"

    clear_logfire_token()
    loaded = load_config()
    assert loaded.logfire_token is None
    assert loaded.logfire_read_key == "lf-read"

    clear_logfire_read_key()
    loaded = load_config()
    assert loaded.logfire_read_key is None
    assert loaded.logfire_write_key == "lf-write"

    clear_logfire_write_key()
    assert load_config().logfire_write_key is None


# --- require_gateway_key ---------------------------------------------------------


def test_require_gateway_key_passes_with_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYDANTIC_AI_GATEWAY_API_KEY", "sk-from-env")
    require_gateway_key()  # must not raise


def test_require_gateway_key_passes_with_file_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYDANTIC_AI_GATEWAY_API_KEY", raising=False)
    save_config(FileConfig(gateway_api_key="sk-from-file"))
    require_gateway_key()  # must not raise


def test_require_gateway_key_raises_with_neither(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYDANTIC_AI_GATEWAY_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="valcore config set-key"):
        require_gateway_key()


# --- dev-group extra guard ---------------------------------------------------------


def test_logfire_extra_is_present_in_dev_environment() -> None:
    """Guards the pyproject.toml dev-group entry.

    Without this, a dropped `logfire` dev-group line would silently skip the
    span tests in test_tracing.py and test_runner.py forever instead of
    failing loudly here.
    """
    assert importlib.util.find_spec("logfire") is not None


# --- model catalog -----------------------------------------------------------------


def test_model_catalog_is_derived_and_covers_every_gateway_route() -> None:
    """The catalog comes from pydantic-ai, not a hand-maintained literal.

    The old five-entry list went stale silently. Asserting a floor well above it,
    plus coverage of every route, means a future pydantic-ai bump that drops a
    provider fails here instead of quietly shrinking the picker.
    """
    catalog = settings.model_catalog()

    assert len(catalog) > 100
    routes_seen = {name.split(":", 1)[0] for name in catalog}
    assert routes_seen == set(settings.GATEWAY_ROUTES)


def test_every_catalog_entry_passes_model_validation() -> None:
    """The catalog and the validator cannot drift apart.

    `model_catalog` filters through GATEWAY_ROUTES precisely so that suggesting a
    model the validator would then reject is impossible.
    """
    for name in settings.model_catalog():
        settings.validate_model_string(name)


def test_default_model_is_in_the_catalog() -> None:
    assert settings.Settings().default_model in settings.model_catalog()


def test_validate_model_string_accepts_names_absent_from_the_catalog() -> None:
    """Shape is the only gate; the Gateway is the authority on what exists.

    The Gateway serves more models than any pinned pydantic-ai knows about, so an
    unrecognised-but-well-formed name must pass rather than block the user.
    """
    unknown = "gateway/anthropic:some-model-released-tomorrow"
    assert unknown not in settings.model_catalog()
    settings.validate_model_string(unknown)  # must not raise


def test_validate_model_string_still_rejects_malformed_names() -> None:
    for bad in ("claude-sonnet-5", "gateway/nope:x", "gateway/anthropic:"):
        with pytest.raises(ConfigError):
            settings.validate_model_string(bad)


def test_validate_model_string_accepts_local_cli_routes() -> None:
    for name in ("local/claude", "local/codex", "local/cursor"):
        settings.validate_model_string(name)  # must not raise


def test_validate_model_string_rejects_malformed_local_cli_names() -> None:
    for bad in ("local/claude:sonnet", "local/claude:", "local/unknown-cli"):
        with pytest.raises(ConfigError):
            settings.validate_model_string(bad)


def test_is_local_cli_model_distinguishes_routes() -> None:
    assert settings.is_local_cli_model("local/claude") is True
    assert settings.is_local_cli_model("gateway/anthropic:claude-sonnet-5") is False


def test_model_catalog_still_only_covers_gateway_routes() -> None:
    """Local routes are validated but not suggested -- there is no fixed name list for them."""
    catalog = settings.model_catalog()
    routes_seen = {name.split(":", 1)[0] for name in catalog}
    assert routes_seen == set(settings.GATEWAY_ROUTES)


# --- Multi-project config, secret migration, env:VAR, and validations -----------


def test_legacy_config_toml_secrets_load_and_migrate_to_credentials_toml() -> None:
    config_path().write_text(
        'gateway_api_key = "sk-legacy"\n'
        'logfire_token = "pylf_v1_us_legacy"\n'
        'model = "gateway/openai:gpt-5"\n',
        encoding="utf-8",
    )
    if os.name != "nt":
        config_path().chmod(0o600)

    loaded = load_config()
    assert loaded.gateway_api_key == "sk-legacy"
    assert loaded.logfire_token == "pylf_v1_us_legacy"
    assert loaded.model == "gateway/openai:gpt-5"

    save_config(loaded)
    new_cfg_text = config_path().read_text()
    assert "sk-legacy" not in new_cfg_text
    assert "pylf_v1_us_legacy" not in new_cfg_text
    assert 'model = "gateway/openai:gpt-5"' in new_cfg_text
    assert "sk-legacy" in credentials_path().read_text()
    assert "pylf_v1_us_legacy" in credentials_path().read_text()


def test_projects_crud_isolation_and_settings_db_path() -> None:
    assert effective_project_slug() == DEFAULT_PROJECT
    slug, proj = create_project("Prod App", description="Production evaluations")
    assert slug == "prod-app"
    assert proj.name == "Prod App"

    with pytest.raises(ContractError, match="already exists"):
        create_project("Prod App")
    with pytest.raises(ContractError, match="reserved"):
        create_project("Default", slug="default")
    with pytest.raises(ContractError, match="cannot be deleted"):
        delete_project("default")

    set_key("sk-global")
    set_key("sk-prod-override", project="prod-app")
    set_logfire_token("lf-default-tok", project="default")
    set_logfire_token("lf-prod-tok", project="prod-app")
    set_logfire_read_key("lf-prod-read", project="prod-app")
    set_logfire_write_key("lf-prod-write", project="prod-app")

    cfg = load_config()
    assert resolve_gateway_key(cfg, project="default") == "sk-global"
    assert resolve_gateway_key(cfg, project="prod-app") == "sk-prod-override"
    assert resolve_logfire_token(cfg, project="default") == "lf-default-tok"
    assert resolve_logfire_token(cfg, project="prod-app") == "lf-prod-tok"
    assert resolve_logfire_read_key(cfg, project="default") is None
    assert resolve_logfire_read_key(cfg, project="prod-app") == "lf-prod-read"
    assert resolve_logfire_write_key(cfg, project="prod-app") == "lf-prod-write"

    # Switching active project updates Settings.db_path
    set_active_project("prod-app")
    settings.get_settings.cache_clear()
    assert settings.Settings().db_path == project_db_path("prod-app")

    update_project("prod-app", name="Prod Renamed", description="New desc")
    listed = dict(list_project_configs())
    assert listed["prod-app"].name == "Prod Renamed"
    assert listed["prod-app"].description == "New desc"

    # Create a third project inheriting the global gateway key
    create_project("Staging")
    cfg = load_config()
    assert resolve_gateway_key(cfg, project="staging") == "sk-global"

    delete_project("prod-app")
    assert effective_project_slug() == DEFAULT_PROJECT
    with pytest.raises(NotFoundError):
        effective_project_slug(project="prod-app")


def test_env_ref_stored_in_config_toml_and_resolved_at_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CORP_GW_KEY", "sk-from-corp-env")
    set_key("env:CORP_GW_KEY")

    assert "env:CORP_GW_KEY" in config_path().read_text()
    assert not credentials_path().exists()

    cfg = load_config()
    assert resolve_gateway_key(cfg) == "sk-from-corp-env"
    assert gateway_key_present(cfg) is True

    monkeypatch.delenv("CORP_GW_KEY")
    assert resolve_gateway_key(load_config()) is None


def test_sync_gateway_key_env_updates_and_clears(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYDANTIC_AI_GATEWAY_API_KEY", "sk-stale")
    sync_gateway_key_env(FileConfig())
    assert "PYDANTIC_AI_GATEWAY_API_KEY" not in os.environ

    sync_gateway_key_env(FileConfig(gateway_api_key="sk-fresh"))
    assert os.environ["PYDANTIC_AI_GATEWAY_API_KEY"] == "sk-fresh"
    assert config_module.is_external_env("PYDANTIC_AI_GATEWAY_API_KEY") is False


def test_validate_logfire_explore_url_and_frontend_token() -> None:
    assert (
        validate_logfire_explore_url(" https://logfire-us.pydantic.dev/org/proj/explore ")
        == "https://logfire-us.pydantic.dev/org/proj/explore"
    )
    for bad in (
        "",
        "http://logfire-us.pydantic.dev/org/proj/explore",
        "javascript:alert(1)",
        "https://user:pass@logfire-us.pydantic.dev/org/proj/explore",
        "https://logfire-us.pydantic.dev/org\n/proj",
    ):
        with pytest.raises(ConfigError):
            validate_logfire_explore_url(bad)

    with pytest.raises(ConfigError, match="restricted browser token"):
        validate_logfire_frontend_token("sk-private-key")
    with pytest.raises(ConfigError, match="restricted browser token"):
        validate_logfire_frontend_token("pylf_ak_private")
    with pytest.raises(ConfigError, match="private"):
        validate_logfire_frontend_token("my-write-tok", private_secrets=["my-write-tok"])
    assert validate_logfire_frontend_token("pub_frontend_tok") == "pub_frontend_tok"


def test_switch_secret_backend_migrates_between_file_and_keyring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kr_store: dict[tuple[str, str], str] = {}

    class FakeKeyring:
        def get_password(self, service: str, account: str) -> str | None:
            return kr_store.get((service, account))

        def set_password(self, service: str, account: str, value: str) -> None:
            kr_store[(service, account)] = value

        def delete_password(self, service: str, account: str) -> None:
            kr_store.pop((service, account), None)

    monkeypatch.setattr(secrets, "_get_keyring", lambda: FakeKeyring())

    set_key("sk-global-mig")
    create_project("Alpha")
    set_logfire_token("lf-alpha-mig", project="alpha")
    assert credentials_path().exists()

    switch_secret_backend("keyring")
    assert not credentials_path().exists()
    assert load_config().secret_backend == "keyring"
    assert resolve_gateway_key(load_config()) == "sk-global-mig"
    assert resolve_logfire_token(load_config(), project="alpha") == "lf-alpha-mig"
    assert kr_store

    switch_secret_backend("file")
    assert credentials_path().exists()
    assert not kr_store
    assert load_config().secret_backend == "file"
    assert resolve_gateway_key(load_config()) == "sk-global-mig"
    assert resolve_logfire_token(load_config(), project="alpha") == "lf-alpha-mig"


def test_windows_reserved_device_names_rejected_as_project_slugs() -> None:
    with pytest.raises(ConfigError, match="reserved device name"):
        create_project("Con")
    with pytest.raises(ConfigError, match="reserved device name"):
        create_project("My App", slug="nul")
    with pytest.raises(ConfigError, match="reserved device name"):
        create_project("Printer", slug="lpt1")

    slug_ok, _ = create_project("Console")
    assert slug_ok == "console"
    slug_com0, _ = create_project("Com Zero", slug="com0")
    assert slug_com0 == "com0"

    with pytest.raises(ValueError, match="Invalid project slug"):
        project_db_path("aux")


def test_delete_project_aborts_when_workspace_dir_is_locked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create_project("Locked App")
    db = project_db_path("locked-app")
    db.touch()

    def _raise_perm(_self: Path, _target: Path) -> Path:
        raise PermissionError("file in use")

    with monkeypatch.context() as m:
        m.setattr(Path, "rename", _raise_perm)
        with pytest.raises(ContractError, match="in use"):
            delete_project("locked-app")

    assert "locked-app" in load_config().projects
    assert db.exists()


def test_delete_project_rolls_back_workspace_dir_on_save_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create_project("Rollback App")
    db = project_db_path("rollback-app")
    db.touch()

    def _raise_save(_cfg: FileConfig) -> None:
        raise RuntimeError("save failed")

    monkeypatch.setattr("valcore.config.save_config", _raise_save)
    with pytest.raises(RuntimeError, match="save failed"):
        delete_project("rollback-app")

    assert db.exists()
    assert not list((home_dir() / "projects").glob(".trash-*"))


def test_delete_project_removes_workspace_and_tombstones_on_success() -> None:
    create_project("Clean App")
    db = project_db_path("clean-app")
    db.touch()

    delete_project("clean-app")

    assert not (home_dir() / "projects" / "clean-app").exists()
    assert not list((home_dir() / "projects").glob(".trash-*"))
