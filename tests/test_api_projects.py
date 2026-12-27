"""Tests for ``/api/projects`` and workspace/credential isolation across projects."""

import os

import httpx
import pytest

from valcore.api.main import create_app
from valcore.config import (
    FileConfig,
    resolve_logfire_token,
    save_config,
    set_key,
    set_logfire_token,
)
from valcore.paths import home_dir


def _client(app) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.anyio
async def test_projects_crud_and_activation_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    reconfigured: list[str | None] = []
    monkeypatch.setattr(
        "valcore.tracing.reconfigure_logfire_token",
        lambda cfg: reconfigured.append(resolve_logfire_token(cfg)),
    )

    set_key("sk-global-base")
    app = create_app()

    async with _client(app) as client:
        resp = await client.get("/api/projects")
        assert resp.status_code == 200
        body = resp.json()
        assert body["active_project"] == "default"
        assert [p["slug"] for p in body["projects"]] == ["default"]

        # Create without activating
        created = await client.post(
            "/api/projects",
            json={"name": "Staging App", "description": "Staging workspace"},
        )
        assert created.status_code == 200, created.text
        assert created.json()["slug"] == "staging-app"
        assert created.json()["active"] is False

        # Create with activate=True
        created_active = await client.post(
            "/api/projects",
            json={"name": "Prod App", "activate": True},
        )
        assert created_active.status_code == 200
        assert created_active.json()["slug"] == "prod-app"
        assert created_active.json()["active"] is True

        # Update metadata
        patched = await client.patch(
            "/api/projects/prod-app",
            json={"name": "Production", "description": "Prod evals"},
        )
        assert patched.status_code == 200
        assert patched.json()["name"] == "Production"
        assert patched.json()["description"] == "Prod evals"

        # Configure per-project credentials on staging-app and activate it
        set_key("sk-staging-override", project="staging-app")
        set_logfire_token("pylf_v1_us_staging", project="staging-app")

        activated = await client.post("/api/projects/staging-app/activate")
        assert activated.status_code == 200
        assert activated.json()["active"] is True
        assert os.environ["PYDANTIC_AI_GATEWAY_API_KEY"] == "sk-staging-override"
        assert reconfigured[-1] == "pylf_v1_us_staging"

        # Deleting default is refused
        del_default = await client.delete("/api/projects/default")
        assert del_default.status_code == 422

        # Deleting nonexistent returns 404 without creating directories
        del_missing = await client.delete("/api/projects/nonexistent")
        assert del_missing.status_code == 404
        assert not (home_dir() / "projects" / "nonexistent").exists()

        # Deleting active project switches back to default and restores env
        del_active = await client.delete("/api/projects/staging-app")
        assert del_active.status_code == 200
        assert del_active.json()["active_project"] == "default"
        assert os.environ["PYDANTIC_AI_GATEWAY_API_KEY"] == "sk-global-base"
        assert reconfigured[-1] is None


@pytest.mark.anyio
async def test_projects_isolate_datasets_and_evaluators_in_separate_databases() -> None:
    save_config(FileConfig())
    app = create_app()

    async with _client(app) as client:
        ds_default = await client.post(
            "/api/datasets",
            json={"name": "default-ds", "columns": ["q"]},
        )
        assert ds_default.status_code == 200

        created = await client.post(
            "/api/projects",
            json={"name": "Workspace B", "activate": True},
        )
        assert created.status_code == 200

        # New project has an empty dataset list
        list_b = await client.get("/api/datasets")
        assert list_b.status_code == 200
        assert list_b.json() == []

        ds_b = await client.post(
            "/api/datasets",
            json={"name": "b-ds", "columns": ["q"]},
        )
        assert ds_b.status_code == 200
        assert [d["name"] for d in (await client.get("/api/datasets")).json()] == ["b-ds"]

        # Switch back to default: only default-ds is visible
        await client.post("/api/projects/default/activate")
        assert [d["name"] for d in (await client.get("/api/datasets")).json()] == ["default-ds"]
