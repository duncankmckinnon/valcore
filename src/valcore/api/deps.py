"""FastAPI dependencies shared across resource routers."""

from pathlib import Path
from typing import Annotated

from fastapi import Depends

from valcore import config
from valcore.agent_prompt_sync import AgentPromptSync
from valcore.logfire_prompt_variables import PromptVariableAdapter
from valcore.settings import get_settings, is_local_cli_model
from valcore.store import Store, create_engine, init_db

_stores: dict[Path, Store] = {}


def get_store() -> Store:
    """Return the Store for the active project's database path, creating it on first use.

    Keyed by resolved DB path so switching active projects takes effect immediately
    without restarting the server. Tests override this via
    ``app.dependency_overrides[get_store]``.
    """
    db_path = get_settings().db_path
    store = _stores.get(db_path)
    if store is None:
        engine = create_engine(db_path)
        init_db(engine)
        store = Store(engine)
        _stores[db_path] = store
    return store


def dispose_store_for_path(db_path: Path) -> None:
    """Dispose and evict any cached Store/engine for ``db_path``."""
    store = _stores.pop(db_path, None)
    if store is not None:
        store.engine.dispose()


def clear_store_cache() -> None:
    """Dispose and clear all cached Stores (used on shutdown and between tests)."""
    for db_path in list(_stores):
        dispose_store_for_path(db_path)


def require_gateway_key_unless_local() -> None:
    """Require the gateway key unless generation resolves to a local CLI model.

    Generation routes pass no explicit model, so they resolve to
    ``get_settings().default_model``. A ``local/<cli>`` default reaches an
    already-logged-in CLI on this machine, never the gateway, so demanding a gateway
    key there would block the exact keyless setup local CLI models exist for.
    """
    if not is_local_cli_model(get_settings().default_model):
        config.require_gateway_key()


def get_prompt_sync(store: Annotated[Store, Depends(get_store)]) -> AgentPromptSync:
    """Build the request's explicit prompt-sync service with the configured key."""
    adapter = PromptVariableAdapter()
    return AgentPromptSync(store, adapter, adapter.key_fingerprint)
