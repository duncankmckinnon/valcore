"""Project lifecycle routes: list, inspect, create, update, activate, and delete projects."""

from fastapi import APIRouter
from pydantic import BaseModel

from valcore import tracing
from valcore.api.deps import dispose_store_for_path
from valcore.config import (
    FileConfig,
    ProjectConfig,
    create_project,
    delete_project,
    effective_project_slug,
    list_project_configs,
    load_config,
    logfire_read_key_present,
    logfire_token_present,
    logfire_write_key_present,
    resolve_project_gateway_override,
    set_active_project,
    sync_gateway_key_env,
    update_project,
)
from valcore.errors import NotFoundError
from valcore.paths import project_db_path
from valcore.settings import get_settings

router = APIRouter(prefix="/api/projects", tags=["projects"])


class ProjectSummaryOut(BaseModel):
    """Non-secret metadata and credential status for one project."""

    slug: str
    name: str
    description: str
    active: bool
    db_path: str
    gateway_override: bool
    logfire_token_set: bool
    logfire_read_key_set: bool
    logfire_write_key_set: bool
    logfire_explore_url: str | None = None
    logfire_frontend_trace_url: str | None = None
    logfire_frontend_token_set: bool = False
    logfire_session_replay: bool = False


class ProjectsListOut(BaseModel):
    """All configured projects and the currently active project slug."""

    active_project: str
    projects: list[ProjectSummaryOut]


class ProjectCreateIn(BaseModel):
    """Payload to create a new workspace project."""

    name: str
    slug: str | None = None
    description: str = ""
    activate: bool = False


class ProjectUpdateIn(BaseModel):
    """Partial update for a project's name or description."""

    name: str | None = None
    description: str | None = None


def _to_summary(
    cfg: FileConfig, slug: str, proj: ProjectConfig, *, active_slug: str
) -> ProjectSummaryOut:
    return ProjectSummaryOut(
        slug=slug,
        name=proj.name,
        description=proj.description,
        active=slug == active_slug,
        db_path=str(project_db_path(slug, create=False)),
        gateway_override=resolve_project_gateway_override(cfg, project=slug) is not None,
        logfire_token_set=logfire_token_present(cfg, project=slug),
        logfire_read_key_set=logfire_read_key_present(cfg, project=slug),
        logfire_write_key_set=logfire_write_key_present(cfg, project=slug),
        logfire_explore_url=proj.logfire_explore_url,
        logfire_frontend_trace_url=proj.logfire_frontend_trace_url,
        logfire_frontend_token_set=proj.logfire_frontend_token is not None,
        logfire_session_replay=proj.logfire_session_replay,
    )


def _apply_active_project_runtime(cfg: FileConfig) -> None:
    """Sync process env, tracing, and settings cache to the newly active project."""
    sync_gateway_key_env(cfg)
    tracing.reconfigure_logfire_token(cfg)
    get_settings.cache_clear()


@router.get("", response_model=ProjectsListOut)
async def list_projects() -> ProjectsListOut:
    """List every project and mark the active one."""
    cfg = load_config()
    active_slug = effective_project_slug(cfg)
    return ProjectsListOut(
        active_project=active_slug,
        projects=[
            _to_summary(cfg, slug, proj, active_slug=active_slug)
            for slug, proj in list_project_configs(cfg)
        ],
    )


@router.post("", response_model=ProjectSummaryOut)
async def create_project_route(body: ProjectCreateIn) -> ProjectSummaryOut:
    """Create a new workspace project and optionally activate it."""
    slug, proj = create_project(
        body.name,
        slug=body.slug,
        description=body.description,
        activate=body.activate,
    )
    cfg = load_config()
    if body.activate:
        _apply_active_project_runtime(cfg)
    active_slug = effective_project_slug(cfg)
    return _to_summary(cfg, slug, proj, active_slug=active_slug)


@router.get("/{slug}", response_model=ProjectSummaryOut)
async def get_project(slug: str) -> ProjectSummaryOut:
    """Return metadata and credential status for a single project."""
    cfg = load_config()
    active_slug = effective_project_slug(cfg)
    for item_slug, proj in list_project_configs(cfg):
        if item_slug == slug:
            return _to_summary(cfg, item_slug, proj, active_slug=active_slug)
    raise NotFoundError(f"Project {slug!r} does not exist.")


@router.patch("/{slug}", response_model=ProjectSummaryOut)
async def update_project_route(slug: str, body: ProjectUpdateIn) -> ProjectSummaryOut:
    """Update a project's display name or description."""
    updated_slug, proj = update_project(slug, name=body.name, description=body.description)
    cfg = load_config()
    active_slug = effective_project_slug(cfg)
    return _to_summary(cfg, updated_slug, proj, active_slug=active_slug)


@router.post("/{slug}/activate", response_model=ProjectSummaryOut)
async def activate_project_route(slug: str) -> ProjectSummaryOut:
    """Switch the active project and apply its workspace DB and credentials."""
    cfg = set_active_project(slug)
    _apply_active_project_runtime(cfg)
    for item_slug, proj in list_project_configs(cfg):
        if item_slug == slug:
            return _to_summary(cfg, item_slug, proj, active_slug=slug)
    raise NotFoundError(f"Project {slug!r} does not exist.")


@router.delete("/{slug}")
async def delete_project_route(slug: str) -> dict[str, str]:
    """Delete a non-default project, disposing any open DB connection first."""
    cfg = load_config()
    was_active = effective_project_slug(cfg) == slug
    if slug != "default" and slug in cfg.projects:
        dispose_store_for_path(project_db_path(slug, create=False))
    updated = delete_project(slug)
    if was_active:
        _apply_active_project_runtime(updated)
    return {"status": "deleted", "active_project": effective_project_slug(updated)}
