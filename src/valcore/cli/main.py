"""The ``valcore`` command: a thin click shell over the existing library.

Every command resolves state through :class:`~valcore.store.Store` directly; the
CLI never talks to the API over HTTP, so ``run`` works whether or not ``serve`` is
up. Domain failures (:class:`~valcore.errors.ValcoreError`) are caught at the
group boundary and printed as ``error: <message>`` to stderr with exit code 1;
unexpected exceptions traceback normally so bugs stay reportable.
"""

import asyncio
import difflib
import os
import re
import sys
import threading
import webbrowser
from collections.abc import Callable
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from time import perf_counter
from typing import Any

import click
import yaml

from valcore import config as config_module
from valcore import experiment, logfire_io, logfire_pull, secrets, tracing
from valcore.agent_generator import output_schema as derive_output_schema
from valcore.agent_prompt_sync import KEYS, AgentPromptSync, SyncStatus
from valcore.agent_spec import (
    AgentSpec,
    build_deps,
    output_column_names,
    parse_spec,
    render_agent_prompt,
)
from valcore.cli.output import emit
from valcore.cli.resolve import (
    resolve_agent,
    resolve_agent_version,
    resolve_dataset,
    resolve_derivation,
    resolve_evaluator,
    resolve_version,
)
from valcore.cli.skills import skills
from valcore.config import apply_gateway_key, load_config, save_config, set_key
from valcore.config_io import EvalPackage
from valcore.errors import ConfigError, ContractError, SyncConflictError, ValcoreError
from valcore.export import render_dataset_module, render_judge_module, render_script
from valcore.factory import agent_response_data, build_agent_from_version
from valcore.logfire_prompt_variables import PromptVariableAdapter
from valcore.models import (
    AgentVersion,
    Annotation,
    Dataset,
    DatasetDerivation,
    DatasetRow,
    DerivationRole,
    DerivationState,
    Evaluator,
    EvaluatorVersion,
    LabelSchema,
    LabelSet,
    OutputField,
    Run,
    RunKind,
    RunStatus,
    ScoreKind,
    check_agent_dataset_compatibility,
    check_dataset_compatibility,
    label_set_fields_from_schema,
    validate_agent_version,
    validate_version,
)
from valcore.paths import config_path, project_db_path
from valcore.pipeline import create_pipeline, prepare_evaluators
from valcore.runner import RunEvent, execute_run
from valcore.settings import (
    LOCAL_CLI_NAMES,
    get_settings,
    is_local_cli_model,
    validate_model_string,
)
from valcore.store import Store, create_engine, init_db

_LOCAL_DB = Path("valcore.db")


def _resolve_version() -> str:
    """Report the running version, tolerating a source checkout with no install.

    ``importlib.metadata`` only knows about installed distributions, so running
    straight out of a clone raises. Fall back to the file hatch-vcs bakes in at
    build time, and finally to a placeholder, so ``--version`` never crashes.
    """
    try:
        return package_version("valcore")
    except PackageNotFoundError:
        try:
            from valcore._version import __version__
        except ImportError:
            return "unknown"
        return str(__version__)


class _ValcoreGroup(click.Group):
    """Group that renders domain errors uniformly and exits 1."""

    def invoke(self, ctx: click.Context) -> object:
        try:
            return super().invoke(ctx)
        except ValcoreError as exc:
            click.echo(f"error: {exc}", err=True)
            ctx.exit(1)


def _store(ctx: click.Context) -> Store:
    """Open (creating tables if needed) the store at the resolved db path."""
    db_path = Path(ctx.obj["db_path"])
    if not db_path.parent.exists():
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            db_path.parent.chmod(0o700)
    engine = create_engine(db_path)
    init_db(engine)
    # A one-shot process would drop this on exit, but a host that invokes many commands
    # in-process (the test suite, an embedding caller) would otherwise hold one live
    # SQLite connection per invocation until the garbage collector finalised it.
    ctx.call_on_close(engine.dispose)
    return Store(engine)


@click.group(cls=_ValcoreGroup)
@click.version_option(_resolve_version(), "--version", message="%(version)s")
@click.option(
    "--db",
    "db",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Override the SQLite database path.",
)
@click.option(
    "-p",
    "--project",
    "project",
    envvar="VALCORE_PROJECT",
    default=None,
    help="Select the active workspace project for this command.",
)
@click.pass_context
def cli(ctx: click.Context, db: Path | None, project: str | None) -> None:
    """Develop, run, and export agentic evaluations from the command line."""
    cfg = load_config()
    project_slug = config_module.effective_project_slug(cfg, project)
    if project is not None:
        apply_gateway_key(cfg, project=project_slug)
        tracing.configure_tracing(cfg, project=project_slug)
    else:
        apply_gateway_key(cfg)
        tracing.configure_tracing(cfg)

    if db is not None:
        db_path = db
    elif os.environ.get("VALCORE_DB_PATH") or cfg.db_path is not None:
        db_path = get_settings().db_path
    else:
        db_path = project_db_path(project_slug, create=False)

    if _LOCAL_DB.exists() and not Path(db_path).exists():
        click.echo(
            f"note: {_LOCAL_DB} exists in this directory but is not the active database; "
            f"pass --db {_LOCAL_DB} to use it.",
            err=True,
        )
    ctx.obj = {"db_path": db_path, "project": project_slug, "project_override": project}


# -- version ------------------------------------------------------------------


@cli.command()
def version() -> None:
    """Print the installed valcore version."""
    click.echo(_resolve_version())


cli.add_command(skills)


# -- serve --------------------------------------------------------------------


@cli.command()
@click.option("--port", type=int, default=None, help="Port to bind (default 8000).")
@click.option("--host", default="127.0.0.1", help="Host to bind.")
@click.option("--no-browser", is_flag=True, help="Do not open a browser.")
def serve(port: int | None, host: str, no_browser: bool) -> None:
    """Serve the valcore web app and API."""
    import uvicorn

    from valcore.api.main import create_app

    if host.lower() not in ("127.0.0.1", "localhost", "::1", "[::1]"):
        click.echo(
            f"WARNING: Binding valcore to {host!r} exposes an unauthenticated local API "
            "(including setup and evaluator execution) on the network.",
            err=True,
        )

    resolved_port = port if port is not None else (load_config().port or 8000)
    url = f"http://{host}:{resolved_port}"
    click.echo(f"Serving valcore at {url}", err=True)

    if not no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(create_app(bind_host=host), host=host, port=resolved_port)


# -- list ---------------------------------------------------------------------


@cli.command(name="list")
@click.argument(
    "kind", type=click.Choice(["evaluators", "datasets", "runs", "agents", "derivations"])
)
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table.")
@click.pass_context
def list_(ctx: click.Context, kind: str, as_json: bool) -> None:
    """List evaluators, datasets, runs, agents, or saved derivations."""
    store = _store(ctx)
    if kind == "evaluators":
        rows = [e.model_dump() for e in store.list_evaluators()]
        emit(rows, as_json, columns=["id", "name", "active_version_id", "description"])
    elif kind == "datasets":
        rows = [d.model_dump() for d in store.list_datasets()]
        emit(rows, as_json, columns=["id", "name", "description", "columns"])
    elif kind == "agents":
        rows = []
        for agent in store.list_agents():
            active = (
                store.get_agent_version(agent.active_version_id)
                if agent.active_version_id is not None
                else None
            )
            rows.append(
                {
                    "id": agent.id[:8],
                    "name": agent.name,
                    "version_count": len(store.list_agent_versions(agent.id)),
                    "active_version": active.version_name if active is not None else None,
                }
            )
        emit(rows, as_json, columns=["id", "name", "version_count", "active_version"])
    elif kind == "derivations":
        rows = []
        for derivation in store.list_derivations():
            version = store.get_agent_version(derivation.agent_version_id)
            agent = store.get_agent(version.agent_id)
            rows.append(
                {
                    "id": derivation.id[:8],
                    "agent": agent.name,
                    "version": version.version_name,
                    "ordinal": derivation.ordinal,
                    "rows": len(store.list_agent_responses(derivation.id)),
                    "response_columns": derivation.response_columns,
                }
            )
        emit(
            rows, as_json, columns=["id", "agent", "version", "ordinal", "rows", "response_columns"]
        )
    else:
        rows = []
        for run in store.list_runs():
            row = run.model_dump()
            parent_id, child_ids = store.run_dependencies(run.id)
            link = store.get_run_derivation(run.id)
            row.update(
                parent_run_id=parent_id,
                evaluator_run_ids=child_ids,
                derivation_id=link.derivation_id if link else None,
            )
            row["accuracy"] = run.metrics.get("accuracy") if run.metrics else None
            rows.append(row)
        emit(
            rows, as_json, columns=["id", "kind", "status", "version_id", "dataset_id", "accuracy"]
        )


# -- export -------------------------------------------------------------------


def _slug(name: str) -> str:
    """Turn an entity name into a filesystem-friendly stem for stdout exports."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return cleaned or "package"


def _write_artifact(path: Path, content: str, named: Path | None) -> None:
    """Write one export artifact, refusing to clobber a file the user did not name via ``-o``.

    The ``-o`` path itself may be overwritten — the user chose it — but sibling files a
    multi-file export derives (the split halves, the companion module) must never silently
    replace something already there.
    """
    if path != named and path.exists():
        raise ContractError(
            f"Refusing to overwrite existing file {path}, which was not named via -o."
        )
    path.write_text(content)
    click.echo(f"Wrote {path}", err=True)


@cli.command()
@click.argument("evaluator", required=False)
@click.option("--version", "version_name", default=None, help="Version name (default: active).")
@click.option(
    "-o",
    "--output",
    "output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write output to this file (or its stem's siblings) instead of stdout.",
)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["code", "json"]),
    default="code",
    help="Emit runnable Python (default) or an eval-package JSON document.",
)
@click.option("--dataset", "dataset", default=None, help="Include this dataset in the export.")
@click.option("--split", is_flag=True, help="Write two JSON config files instead of one bundle.")
@click.pass_context
def export(
    ctx: click.Context,
    evaluator: str | None,
    version_name: str | None,
    output: Path | None,
    fmt: str,
    dataset: str | None,
    split: bool,
) -> None:
    """Export an evaluator and/or dataset as Python code or an eval-package JSON document.

    With no new flags this is unchanged: ``export <evaluator>`` renders exactly the standalone
    Python script it always has. ``--format json`` emits the portable eval-package instead, and
    ``--dataset`` folds a dataset into either form.
    """
    if evaluator is None and dataset is None:
        raise ContractError("Nothing to export: name an evaluator or pass --dataset.")
    if split and fmt == "code":
        raise click.UsageError("--split has no meaning for --format code; code has no bundle.")
    if split and output is None:
        raise click.UsageError("--split needs -o to name the two files it writes.")

    store = _store(ctx)
    ev = ver = None
    if evaluator is not None:
        ev = resolve_evaluator(store, evaluator)
        ver = resolve_version(store, ev, version_name)
    ds = rows = label_set = annotations = None
    if dataset is not None:
        ds = resolve_dataset(store, dataset)
        rows = store.list_rows(ds.id)
        label_set, annotations = _primary_ground_truth(store, ds.id, rows)

    if fmt == "code":
        _export_code(ver, ds, rows, output, label_set=label_set, annotations=annotations)
    else:
        _export_json(ev, ver, ds, rows, output, split, label_set=label_set, annotations=annotations)


def _primary_ground_truth(
    store: Store, dataset_id: str, rows: list[DatasetRow]
) -> tuple[LabelSet | None, list[Annotation] | None]:
    """Return (label_set, annotations) for a dataset's primary label set, or (None, None).

    Ground truth now lives on ``LabelSet``/``Annotation``, not on ``DatasetRow``, so export
    must fetch it explicitly rather than reading it off the row -- mirroring the identical
    helper in ``routes/datasets.py``.
    """
    label_set = store.primary_label_set(dataset_id)
    if label_set is None:
        return None, None
    annotations = store.list_annotations_for_rows(label_set.id, [row.id for row in rows])
    return label_set, annotations


def _export_code(
    ver: EvaluatorVersion | None,
    ds: Dataset | None,
    rows: list[DatasetRow] | None,
    output: Path | None,
    *,
    label_set: LabelSet | None = None,
    annotations: list[Annotation] | None = None,
) -> None:
    """Emit the Python-code form: a standalone script and/or a dataset module."""
    if ver is not None and ds is not None:
        if output is None:
            raise click.UsageError("A script and a dataset module cannot share stdout; pass -o.")
        _write_artifact(output, render_script(ver), output)
        _write_artifact(
            output.parent / f"{output.stem}.dataset.py",
            render_dataset_module(ds, rows, label_set=label_set, annotations=annotations),
            output,
        )
        return

    content = (
        render_script(ver)
        if ver is not None
        else render_dataset_module(ds, rows, label_set=label_set, annotations=annotations)
    )
    if output is None:
        click.echo(content, nl=False)
    else:
        _write_artifact(output, content, output)


def _export_json(
    ev: Evaluator | None,
    ver: EvaluatorVersion | None,
    ds: Dataset | None,
    rows: list[DatasetRow] | None,
    output: Path | None,
    split: bool,
    *,
    label_set: LabelSet | None = None,
    annotations: list[Annotation] | None = None,
) -> None:
    """Emit the JSON eval-package form, writing the companion judge module beside a config file."""
    pkg = None
    if ver is not None:
        pkg = EvalPackage.from_version(ver)
    if ds is not None:
        ds_pkg = EvalPackage.from_dataset(ds, rows, label_set=label_set, annotations=annotations)
        pkg = ds_pkg if pkg is None else pkg.merge(ds_pkg)

    mode = "split" if split else "bundled"
    # Slugify the evaluator (not version) name, or the dataset name, for a stdout stem.
    stem = output.stem if output is not None else _slug(ev.name if ev is not None else ds.name)
    files = pkg.to_text(stem, mode)

    if output is None:
        # Bundled JSON is a single document, so stdout can hold it. The companion judge module
        # has nowhere to go without -o; note its omission on stderr and keep stdout pure JSON.
        click.echo(next(iter(files.values())), nl=False)
        if ver is not None:
            click.echo("note: companion module valcore_judge.py omitted (no -o).", err=True)
        return

    for filename, content in files.items():
        _write_artifact(output.parent / filename, content, output)
    if ver is not None:
        package_filename = f"{stem}.agent.json" if split else f"{stem}.json"
        _write_artifact(
            output.parent / "valcore_judge.py", render_judge_module(ver, package_filename), output
        )


@cli.command(name="import")
@click.argument("path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--name", "name", default=None, help="Override the imported dataset's name.")
@click.pass_context
def import_(ctx: click.Context, path: Path, name: str | None) -> None:
    """Import an eval-package JSON document, creating its dataset and/or evaluator."""
    if path.suffix == ".py":
        raise ContractError("Cannot import a Python script; the importable package format is JSON.")

    store = _store(ctx)
    pkg = EvalPackage.from_text(path.read_text())

    # Validate the reconstructed version up front, before any store write, so a package whose
    # agent fails validation persists nothing at all — not even its dataset half.
    version_fields = None
    if pkg.spec is not None:
        version_fields = pkg.to_version_fields()
        # ``to_version_fields`` carries ``score_kind`` as its raw string; a table-backed
        # ``EvaluatorVersion`` does not coerce it on construction, so validation's enum identity
        # check would misread a categorical field as numeric. Coerce once, for validate and store.
        version_fields["score_kind"] = ScoreKind(version_fields["score_kind"])
        validate_version(EvaluatorVersion(evaluator_id="", **version_fields))

    if pkg.dataset is not None:
        ds_name, columns, label_schema, prepared_rows, row_annotations = pkg.to_dataset_fields()
        # A bare case array (Logfire's export shape) carries no dataset name, so fall back to the
        # filename the way the evaluator branch below already does.
        ds_name = name or ds_name or path.stem
        created = store.create_dataset(ds_name, "", columns)
        rows = store.add_prepared_rows(created.id, prepared_rows)
        if label_schema:
            label_set = store.create_label_set(
                created.id,
                name="Imported labels",
                description="",
                **label_set_fields_from_schema(LabelSchema.model_validate(label_schema)),
            )
            for row, fields in zip(rows, row_annotations):
                if fields is not None:
                    store.set_annotation(label_set.id, row.id, **fields)
        click.echo(f"dataset {created.id} {created.name}")

    if version_fields is not None:
        ev_name = pkg.spec.name or path.stem
        evaluator = store.create_evaluator(ev_name)
        # create_version already makes the new version the evaluator's active one (store.py).
        version = store.create_version(evaluator.id, **version_fields)
        click.echo(f"evaluator {evaluator.id} {evaluator.name} (version {version.id})")


# -- agent -------------------------------------------------------------------


def _parse_agent_inputs(values: tuple[str, ...]) -> dict[str, str]:
    """Parse repeated ``KEY=VALUE`` command-line inputs without guessing value types."""
    parsed: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ContractError(f"--input must be KEY=VALUE, not {value!r}.")
        key, item = value.split("=", 1)
        if not key:
            raise ContractError(f"--input must name a key, not {value!r}.")
        parsed[key] = item
    return parsed


def _usage_data(usage: object) -> dict[str, Any]:
    """Turn Pydantic AI's usage value into JSON-safe persisted telemetry."""
    return dict(vars(usage))


@cli.group(name="agent")
def agent_group() -> None:
    """Import, export, and manage versioned agents under test."""


def _prompt_sync_service(store: Store, *, project: str | None = None) -> AgentPromptSync:
    """Build prompt sync with the configured, server-side Logfire key."""
    adapter = PromptVariableAdapter(project=project)
    return AgentPromptSync(store, adapter, adapter.key_fingerprint)


def _sync_inspection(
    ctx: click.Context, agent_ref: str, *, allow_rebind_error: bool = False
) -> tuple[str, AgentPromptSync, SyncStatus]:
    """Resolve an agent and inspect its local and remote prompt heads."""
    store = _store(ctx)
    agent = resolve_agent(store, agent_ref)
    project_override = (ctx.obj or {}).get("project_override")
    service = (
        main._prompt_sync_service(store, project=project_override)
        if project_override is not None
        else main._prompt_sync_service(store)
    )
    status = service.inspect(agent.id)
    if status.error and not (allow_rebind_error and status.linked):
        raise ConfigError(status.error)
    return agent.id, service, status


def _sync_output(status: SyncStatus, as_json: bool) -> None:
    """Print only the browser-safe sync status and template records."""
    data = asdict(status)
    if as_json:
        emit(data, True)
        return
    click.echo(f"linked: {status.linked}  local version: {status.local_version_id or '-'}")
    emit(
        [
            {
                "field": key,
                "variable_name": record.variable_name,
                "state": record.state,
                "remote_version": record.remote_version,
                "base_remote_version": record.base_remote_version,
                "error": record.error,
            }
            for key, record in status.templates.items()
        ],
        False,
        columns=[
            "field",
            "variable_name",
            "state",
            "remote_version",
            "base_remote_version",
            "error",
        ],
    )


def _sync_revision(service: AgentPromptSync, status: SyncStatus) -> str:
    """Use the revision supplied by the immediate inspection."""
    return getattr(service, "last_revision", status.revision)


def _sync_confirmed_revision(
    service: AgentPromptSync, agent_id: str, preview: SyncStatus, *, unlink: bool = False
) -> str:
    """Reinspect after a confirmation so a changed preview cannot be applied."""
    current = service.inspect(agent_id)
    if current.error and not (unlink and current.linked):
        raise ConfigError(current.error)
    if current.revision != preview.revision:
        raise SyncConflictError("Prompt sync state changed; inspect sync again.")
    return _sync_revision(service, current)


def _sync_fields(fields: tuple[str, ...]) -> tuple[str, ...] | None:
    """Preserve explicit field selections; None means all eligible fields."""
    return fields or None


def _sync_conflict_error(status: SyncStatus, fields: list[str]) -> SyncConflictError:
    """Describe conflicts with both version identifiers for the chosen fields."""
    details = ", ".join(
        f"{key} (local version {status.local_version_id}, "
        f"remote version {status.templates[key].remote_version})"
        for key in fields
    )
    return SyncConflictError(f"Conflict in {details}; use prompt-sync resolve.")


def _sync_unsupported_error(status: SyncStatus, key: str) -> ConfigError:
    """Explain why a template cannot be synchronized."""
    record = status.templates[key]
    return ConfigError(f"{key} is unsupported: {record.error or 'fix the template first.'}")


def _sync_diff(base: str | None, other: str | None, side: str) -> str:
    """Render line changes, including a missing final newline, from the baseline."""
    lines = difflib.unified_diff(
        (base or "").splitlines(keepends=True),
        (other or "").splitlines(keepends=True),
        fromfile="base" if base is not None else "base (missing)",
        tofile=side if other is not None else f"{side} (missing)",
        lineterm="\n",
    )
    rendered = "".join(
        line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n" for line in lines
    )
    return rendered.rstrip("\n") or "(no line changes)"


def _sync_confirm(prompt: str, as_json: bool) -> None:
    """Keep Click's echoed Windows confirmation input off JSON stdout."""
    if as_json:
        # On Windows Click writes the final prompt character and input to stdout
        # even with err=True; redirect those writes while the prompt is active.
        with redirect_stdout(sys.stderr):
            click.confirm(prompt, abort=True, err=True)
    else:
        click.confirm(prompt, abort=True)


@agent_group.group("prompt-sync")
def agent_prompt_sync_group() -> None:
    """Explicitly synchronize agent text templates with Logfire variables."""


@agent_prompt_sync_group.command("status")
@click.argument("agent_ref")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table.")
@click.pass_context
def agent_prompt_sync_status(ctx: click.Context, agent_ref: str, as_json: bool) -> None:
    """Inspect the configured project's latest saved variable versions."""
    _, _, status = _sync_inspection(ctx, agent_ref)
    _sync_output(status, as_json)


@agent_prompt_sync_group.command("link")
@click.argument("agent_ref")
@click.option("--initial", type=click.Choice(["local", "remote"]), required=True)
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table.")
@click.pass_context
def agent_prompt_sync_link(ctx: click.Context, agent_ref: str, initial: str, as_json: bool) -> None:
    """Link an agent, choosing its local or remote starting text."""
    agent_id, service, status = _sync_inspection(ctx, agent_ref)
    _sync_output(service.link(agent_id, initial, _sync_revision(service, status)), as_json)


def _sync_change(
    ctx: click.Context,
    agent_ref: str,
    operation: str,
    fields: tuple[str, ...],
    yes: bool,
    as_json: bool,
) -> None:
    """Preview and confirm a pull or push using the inspected revision."""
    agent_id, service, status = _sync_inspection(ctx, agent_ref)
    selected = _sync_fields(fields)
    considered = selected or KEYS
    eligible_state = "remote_changed" if operation == "pull" else "local_changed"
    eligible = [
        key
        for key in considered
        if status.templates[key].state == eligible_state
        or (
            status.templates[key].state == "in_sync"
            and status.templates[key].local_text == status.templates[key].remote_text
            and (
                status.templates[key].base_text != status.templates[key].local_text
                or status.templates[key].base_remote_version != status.templates[key].remote_version
            )
        )
    ]
    if selected:
        conflicts = [key for key in selected if status.templates[key].state == "conflict"]
        if conflicts:
            raise _sync_conflict_error(status, conflicts)
        unsupported = [key for key in selected if status.templates[key].state == "unsupported"]
        if unsupported:
            raise _sync_unsupported_error(status, unsupported[0])
        ineligible = [key for key in selected if key not in eligible]
        if ineligible:
            key = ineligible[0]
            raise ConfigError(
                f"{key} is {status.templates[key].state} and cannot be {operation}ed."
            )
    if not eligible:
        conflicts = [key for key in considered if status.templates[key].state == "conflict"]
        if conflicts:
            raise _sync_conflict_error(status, conflicts)
        unsupported = [key for key in considered if status.templates[key].state == "unsupported"]
        if unsupported:
            raise _sync_unsupported_error(status, unsupported[0])
        if as_json:
            _sync_output(status, True)
        else:
            click.echo(f"No templates eligible to {operation}.")
        return
    for key in eligible:
        record = status.templates[key]
        destination = (
            "new local agent version" if operation == "pull" else "new Logfire variable version"
        )
        source = record.remote_text if operation == "pull" else record.local_text
        click.echo(
            f"{operation} {key}: local version {status.local_version_id or '-'}, "
            f"remote version {record.remote_version or '-'} -> {destination}\n{source}",
            err=as_json,
        )
    if not yes:
        _sync_confirm(f"{operation.capitalize()} these templates?", as_json)
    result = (service.pull if operation == "pull" else service.push)(
        agent_id, selected, _sync_confirmed_revision(service, agent_id, status)
    )
    _sync_output(result, as_json)


@agent_prompt_sync_group.command("pull")
@click.argument("agent_ref")
@click.option("--field", "fields", multiple=True, type=click.Choice(KEYS))
@click.option("--yes", is_flag=True, help="Apply without an interactive confirmation.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON status after applying.")
@click.pass_context
def agent_prompt_sync_pull(
    ctx: click.Context, agent_ref: str, fields: tuple[str, ...], yes: bool, as_json: bool
) -> None:
    """Copy remote changes into a new active local agent version."""
    _sync_change(ctx, agent_ref, "pull", fields, yes, as_json)


@agent_prompt_sync_group.command("push")
@click.argument("agent_ref")
@click.option("--field", "fields", multiple=True, type=click.Choice(KEYS))
@click.option("--yes", is_flag=True, help="Apply without an interactive confirmation.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON status after applying.")
@click.pass_context
def agent_prompt_sync_push(
    ctx: click.Context, agent_ref: str, fields: tuple[str, ...], yes: bool, as_json: bool
) -> None:
    """Publish local changes as new Logfire variable versions."""
    _sync_change(ctx, agent_ref, "push", fields, yes, as_json)


@agent_prompt_sync_group.command("resolve")
@click.argument("agent_ref")
@click.option("--choice", type=click.Choice(["local", "remote"]), required=True)
@click.option("--field", "fields", multiple=True, required=True, type=click.Choice(KEYS))
@click.option("--yes", is_flag=True, help="Apply without an interactive confirmation.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON status after applying.")
@click.pass_context
def agent_prompt_sync_resolve(
    ctx: click.Context,
    agent_ref: str,
    choice: str,
    fields: tuple[str, ...],
    yes: bool,
    as_json: bool,
) -> None:
    """Choose a winner for selected conflicts after showing all three texts."""
    agent_id, service, status = _sync_inspection(ctx, agent_ref)
    for key in fields:
        record = status.templates[key]
        if record.state not in ("conflict", "remote_missing") or (
            record.state == "remote_missing" and choice == "remote"
        ):
            raise ConfigError(f"{key} is {record.state} and cannot be resolved with {choice}.")
        click.echo(
            f"{key} (local version {status.local_version_id or '-'}, "
            f"remote version {record.remote_version or '-'}):\n"
            f"base -> local:\n{_sync_diff(record.base_text, record.local_text, 'local')}\n"
            f"base -> remote:\n{_sync_diff(record.base_text, record.remote_text, 'remote')}",
            err=as_json,
        )
    if not yes:
        _sync_confirm(f"Resolve these templates with {choice} text?", as_json)
    _sync_output(
        service.resolve(
            agent_id, fields, choice, _sync_confirmed_revision(service, agent_id, status)
        ),
        as_json,
    )


@agent_prompt_sync_group.command("unlink")
@click.argument("agent_ref")
@click.option("--yes", is_flag=True, help="Unlink without an interactive confirmation.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON status after unlinking.")
@click.pass_context
def agent_prompt_sync_unlink(ctx: click.Context, agent_ref: str, yes: bool, as_json: bool) -> None:
    """Remove only the local sync cursor, leaving Logfire variables intact."""
    agent_id, service, status = _sync_inspection(ctx, agent_ref, allow_rebind_error=True)
    if not yes:
        _sync_confirm(f"Unlink prompt sync for {agent_ref}?", as_json)
    _sync_output(
        service.unlink(agent_id, _sync_confirmed_revision(service, agent_id, status, unlink=True)),
        as_json,
    )


@agent_group.group("derivation")
def agent_derivation_group() -> None:
    """List, accept, and discard agent-response derivations."""


@agent_derivation_group.command("list")
@click.option("--dataset", "dataset_ref", default=None, help="Limit to one dataset.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table.")
@click.pass_context
def agent_derivation_list(ctx: click.Context, dataset_ref: str | None, as_json: bool) -> None:
    """List saved and staged derivations, marking entries awaiting acceptance."""
    store = _store(ctx)
    dataset = resolve_dataset(store, dataset_ref) if dataset_ref is not None else None
    rows = []
    for derivation in store.list_derivations(
        dataset_id=dataset.id if dataset is not None else None, include_staged=True
    ):
        version = store.get_agent_version(derivation.agent_version_id)
        agent = store.get_agent(version.agent_id)
        rows.append(
            {
                "id": derivation.id[:8],
                "agent": agent.name,
                "version": version.version_name,
                "ordinal": derivation.ordinal,
                "state": store.derivation_state(derivation.id).value,
                "rows": len(store.list_agent_responses(derivation.id)),
            }
        )
    emit(rows, as_json, columns=["id", "agent", "version", "ordinal", "state", "rows"])


@agent_derivation_group.command("save")
@click.argument("ref")
@click.pass_context
def agent_derivation_save(ctx: click.Context, ref: str) -> None:
    """Accept a staged derivation, assigning its saved ordinal."""
    store = _store(ctx)
    derivation = (
        resolve_derivation(store, ref) if "/" in ref else _resolve_staged_derivation(store, ref)
    )
    saved = store.save_staged_derivation(derivation.id)
    click.echo(f"saved derivation {saved.id[:8]} (ordinal {saved.ordinal})")


@agent_derivation_group.command("discard")
@click.argument("ref")
@click.pass_context
def agent_derivation_discard(ctx: click.Context, ref: str) -> None:
    """Discard a derivation and its staged responses."""
    store = _store(ctx)
    derivation = _resolve_staged_derivation(store, ref)
    store.delete_derivation(derivation.id)
    click.echo(f"discarded derivation {derivation.id[:8]}")


def _resolve_staged_derivation(store: Store, ref: str) -> DatasetDerivation:
    """Resolve a staged derivation reference for acceptance or discard."""
    derivations = [
        derivation
        for derivation in store.list_derivations(include_staged=True)
        if store.derivation_state(derivation.id) is DerivationState.STAGED
    ]
    from valcore.cli.resolve import _resolve

    return _resolve(
        derivations, ref, "derivation", id_of=lambda item: item.id, name_of=lambda item: item.id
    )


@cli.group(name="run")
def run_group() -> None:
    """Run an agent, evaluator, or experiment over a dataset."""


@run_group.command("agent")
@click.argument("agent_ref")
@click.option("--version", "version_name", default=None, help="Version name (default: active).")
@click.option("--dataset", "dataset_ref", default=None, help="Dataset containing the input row.")
@click.option("--row", "row_idx", type=int, default=None, help="Dataset row index to run.")
@click.option("--input", "inputs", multiple=True, help="Ad-hoc input as KEY=VALUE (repeatable).")
@click.option("-p", "--prompt", "prompt_text", default=None, help="Send literal text to the agent.")
@click.option("--save", "save", is_flag=True, help="Save the response as a dataset derivation.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table.")
@click.option("--concurrency", type=int, default=None, help="Max concurrent rows.")
@click.option("--watch", is_flag=True, help="Print one line per completed row.")
@click.pass_context
def run_agent(
    ctx: click.Context,
    agent_ref: str,
    version_name: str | None,
    dataset_ref: str | None,
    row_idx: int | None,
    inputs: tuple[str, ...],
    prompt_text: str | None,
    save: bool,
    as_json: bool,
    concurrency: int | None,
    watch: bool,
) -> None:
    """Run an agent over a dataset, row, inputs, or literal liveness prompt."""
    if row_idx is not None and dataset_ref is None:
        raise ContractError("--row requires --dataset.")
    if row_idx is not None and inputs:
        raise ContractError("--row cannot be combined with --input.")
    if prompt_text is not None and dataset_ref is not None:
        raise ContractError("--prompt cannot be combined with --dataset.")
    if prompt_text is not None and inputs:
        raise ContractError("--prompt cannot be combined with --input.")
    if prompt_text is not None and save:
        raise ContractError("--save cannot be used with --prompt.")
    if save and dataset_ref is None:
        raise ContractError("--save requires --dataset.")

    store = _store(ctx)
    agent = resolve_agent(store, agent_ref)
    version = resolve_agent_version(store, agent, version_name)
    dataset = resolve_dataset(store, dataset_ref) if dataset_ref is not None else None
    if dataset is not None and row_idx is None and not inputs:
        check_agent_dataset_compatibility(version, store.get_dataset(dataset.id))
        derivation = store.create_staged_derivation(
            dataset_id=dataset.id,
            agent_version_id=version.id,
            response_columns=output_column_names(
                parse_spec(version.spec), output_fields=version.output_fields
            ),
        )
        workers = concurrency if concurrency is not None else get_settings().default_concurrency
        created = store.create_run(RunKind.DERIVE, version.id, dataset.id, workers)
        store.link_run_derivation(created.id, derivation.id, DerivationRole.FILLS)
        finished = asyncio.run(_drive_run(store, created.id, watch))
        if finished.status is RunStatus.FAILED:
            raise ValcoreError(finished.error or "Run failed.")
        if save:
            derivation = store.save_staged_derivation(derivation.id)
        derivation_data = {
            "id": derivation.id,
            "ref": derivation.id[:8],
            "state": store.derivation_state(derivation.id).value,
        }
        if not as_json:
            click.echo(f"derivation {derivation_data['ref']} ({derivation_data['state']})")
        _emit_run(store, finished, as_json, derivation=derivation_data)
        return
    source_row: DatasetRow | None = None
    if prompt_text is not None:
        row_data = {}
        prompt = prompt_text
    elif row_idx is not None:
        assert dataset is not None
        source_row = next((row for row in store.list_rows(dataset.id) if row.idx == row_idx), None)
        if source_row is None:
            raise ContractError(f"Dataset {dataset.name!r} has no row with idx {row_idx}.")
        row_data: dict[str, Any] = source_row.data
    else:
        row_data = _parse_agent_inputs(inputs)

    if prompt_text is None:
        prompt = render_agent_prompt(version.prompt_template, row_data)
    # A literal liveness prompt has no dataset contract from which dependency values can be
    # mapped. The configured agent still runs normally, but receives an empty dependency object.
    deps = {} if prompt_text is not None else build_deps(version.deps_mapping, row_data)
    spec = parse_spec(version.spec)
    started = perf_counter()
    try:
        result = asyncio.run(build_agent_from_version(version).run(prompt, deps=deps))
    except ValcoreError:
        raise
    except Exception as exc:
        raise ContractError(str(exc)) from exc
    latency_ms = round((perf_counter() - started) * 1000)
    output = agent_response_data(spec, result.output, output_fields=version.output_fields)
    usage = _usage_data(result.usage)
    payload = {
        "prompt": prompt,
        "deps": deps,
        "output": output,
        "latency_ms": latency_ms,
        "usage": usage,
        "error": None,
    }

    if save:
        assert dataset is not None
        if source_row is None:
            source_row = store.add_rows(dataset.id, [row_data])[0]
        derivation = store.save_derivation(
            dataset_id=dataset.id,
            agent_version_id=version.id,
            response_columns=output_column_names(spec, output_fields=version.output_fields),
            responses=[
                {
                    "row_id": source_row.id,
                    "data": output,
                    "latency_ms": latency_ms,
                    "usage": usage,
                    "error": None,
                }
            ],
        )
        if not as_json:
            click.echo(f"saved derivation {derivation.id[:8]} (ordinal {derivation.ordinal})")

    if as_json:
        emit(payload, True)
    else:
        click.echo(f"prompt: {prompt}")
        emit(output, False, columns=list(output))
        click.echo(f"latency_ms: {latency_ms}")


@agent_group.command("import")
@click.argument("path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--name", "name", default=None, help="Override the imported agent's name.")
@click.pass_context
def agent_import(ctx: click.Context, path: Path, name: str | None) -> None:
    """Import a YAML or JSON AgentSpec artifact and its valcore binding."""
    try:
        spec = AgentSpec.from_file(path)
    except Exception as exc:
        raise ContractError(f"Could not read agent spec {path}: {exc}") from exc
    metadata = spec.metadata if isinstance(spec.metadata, dict) else {}
    binding = metadata.get("valcore")
    required = ("model",)
    missing = [field for field in required if not isinstance(binding, dict) or field not in binding]
    if missing:
        raise ContractError(f"Agent spec is missing valcore binding fields: {', '.join(missing)}.")

    stored_spec = spec.model_dump(mode="json", context={"use_short_form": True})
    stored_metadata = dict(stored_spec.get("metadata") or {})
    stored_metadata.pop("valcore", None)
    stored_spec["metadata"] = stored_metadata or None
    version_fields = {
        "version_name": "v1",
        "model": binding["model"],
        "spec": stored_spec,
        "prompt_template": binding.get("prompt_template", ""),
        "required_columns": binding.get("required_columns", []),
        "deps_mapping": binding.get("deps_mapping", {}),
        "output_fields": binding.get("output_fields", []),
    }
    try:
        validate_agent_version(AgentVersion(agent_id="", **version_fields))
    except Exception as exc:
        raise ContractError(f"Invalid valcore binding: {exc}") from exc

    # Store methods commit independently, so validate the complete version before creating its
    # parent. Invalid artifacts must never leave a permanently empty agent behind.
    store = _store(ctx)
    agent = store.create_agent(name or spec.name or path.stem)
    version = store.create_agent_version(
        agent.id,
        **version_fields,
    )
    click.echo(f"agent {agent.id} {agent.name} (version {version.id})")


@agent_group.command("export")
@click.argument("agent_ref")
@click.option("--version", "version_name", default=None, help="Version name (default: active).")
@click.option("--out", "output", type=click.Path(dir_okay=False, path_type=Path), default=None)
@click.pass_context
def agent_export(
    ctx: click.Context, agent_ref: str, version_name: str | None, output: Path | None
) -> None:
    """Export an agent version as YAML with valcore's binding in its metadata."""
    store = _store(ctx)
    agent = resolve_agent(store, agent_ref)
    version = resolve_agent_version(store, agent, version_name)
    spec_data = version.spec.copy()
    metadata = dict(spec_data.get("metadata") or {})
    metadata["valcore"] = {
        "model": version.model,
        "prompt_template": version.prompt_template,
        "required_columns": version.required_columns,
        "deps_mapping": version.deps_mapping,
        "output_fields": version.output_fields,
    }
    spec_data["metadata"] = metadata
    if version.output_fields:
        spec_data["output_schema"] = derive_output_schema(
            [OutputField.model_validate(field) for field in version.output_fields]
        )
    spec = AgentSpec.from_dict(spec_data)
    destination = output or Path(f"{_slug(agent.name)}-{version.version_name}.yaml")
    content = yaml.safe_dump(
        spec.model_dump(mode="json", by_alias=True, context={"use_short_form": True}),
        sort_keys=False,
        allow_unicode=True,
    )
    _write_artifact(destination, content, output)


# -- run ----------------------------------------------------------------------


def _emit_run(
    store: Store, run: Run, as_json: bool, *, derivation: dict[str, Any] | None = None
) -> None:
    """Write a finished run's outcome to stdout, as JSON or a summary table."""
    results = store.list_results(run.id)
    if as_json:
        payload = {
            "run_id": run.id,
            "kind": run.kind.value,
            "status": run.status.value,
            "metrics": run.metrics,
            "results": [r.model_dump() for r in results],
        }
        if derivation is not None:
            payload["derivation"] = derivation
        emit(payload, as_json=True)
        return

    click.echo(f"run {run.id} {run.status.value}")
    if run.metrics is not None:
        emit(run.metrics, as_json=False, columns=list(run.metrics.keys()))


async def _drive_run(store: Store, run_id: str, watch: bool) -> Run:
    """Drive ``execute_run``, streaming progress to stderr as it goes."""
    state = {"done": 0, "total": 0}

    async def on_event(event: RunEvent) -> None:
        if event.type == "started":
            state["total"] = event.payload["total"]
        elif event.type == "row":
            state["done"] += 1
            if watch:
                status = "ok" if event.payload["success"] else "error"
                click.echo(
                    f"[{state['done']}/{state['total']}] {event.payload['row_id']} {status} "
                    f"score={event.payload.get('score_value')}",
                    err=True,
                )
            else:
                click.echo(f"\r{state['done']}/{state['total']}", nl=False, err=True)

    run = await execute_run(store, run_id, on_event=on_event)
    if not watch and state["total"]:
        click.echo("", err=True)
    return run


def _invocation_mapping(input_column, output_column, metadata):
    mapping = {}
    if input_column is not None:
        mapping["input"] = input_column
    if output_column is not None:
        mapping["output"] = output_column
    if metadata:
        if len(dict(metadata)) != len(metadata):
            raise ContractError("Map each metadata name only once.")
        mapping["metadata"] = dict(metadata)
    return mapping


@run_group.command("pipeline")
@click.argument("agent_ref")
@click.option("--dataset", "dataset_ref", required=True, help="Dataset to run the agent over.")
@click.option("--version", "version_name", default=None, help="Agent version (default: active).")
@click.option(
    "--evaluator",
    "evaluator_refs",
    multiple=True,
    required=True,
    help="Evaluator name or id prefix; repeat for multiple evaluators.",
)
@click.option(
    "--evaluator-version",
    "version_overrides",
    type=(str, str),
    multiple=True,
    metavar="EVALUATOR VERSION",
    help="Override a selected evaluator's active version.",
)
@click.option(
    "--concurrency", type=click.IntRange(1, 64), default=None, help="Max concurrent rows per run."
)
@click.option("--json", "as_json", is_flag=True, help="Emit one JSON workflow summary.")
@click.option("--watch", is_flag=True, help="Print per-row progress with run ids to stderr.")
@click.option(
    "--metadata",
    type=(str, str),
    multiple=True,
    metavar="NAME COLUMN",
    help="Bind evaluator metadata to a dataset column; repeat as needed.",
)
@click.pass_context
def run_pipeline(
    ctx: click.Context,
    agent_ref: str,
    dataset_ref: str,
    version_name: str | None,
    evaluator_refs: tuple[str, ...],
    version_overrides: tuple[tuple[str, str], ...],
    concurrency: int | None,
    as_json: bool,
    watch: bool,
    metadata: tuple[tuple[str, str], ...],
) -> None:
    """Run an agent, save its responses, then evaluate them concurrently."""
    store = _store(ctx)
    agent = resolve_agent(store, agent_ref)
    version = resolve_agent_version(store, agent, version_name)
    dataset = resolve_dataset(store, dataset_ref)
    evaluators = [resolve_evaluator(store, ref) for ref in evaluator_refs]
    overrides = {}
    for ref, name in version_overrides:
        evaluator = resolve_evaluator(store, ref)
        if evaluator.id not in {item.id for item in evaluators}:
            raise ContractError(f"Version override {ref!r} must also be selected with --evaluator.")
        if evaluator.id in overrides:
            raise ContractError(f"Multiple version overrides for {ref!r}.")
        overrides[evaluator.id] = name
    versions = [resolve_version(store, item, overrides.get(item.id)) for item in evaluators]
    workers = concurrency if concurrency is not None else get_settings().default_concurrency
    parent = create_pipeline(
        store,
        version.id,
        dataset.id,
        [item.id for item in versions],
        workers,
        invocation_mapping=_invocation_mapping(None, None, metadata),
    )

    async def drive(run_id: str) -> Run:
        async def on_event(event: RunEvent) -> None:
            if watch and event.type == "row":
                payload = event.payload
                click.echo(
                    f"{run_id} {payload['row_id']} "
                    f"{'ok' if payload['success'] else 'error'} "
                    f"score={payload.get('score_value')}",
                    err=True,
                )

        try:
            return await execute_run(store, run_id, on_event=on_event)
        except Exception as exc:  # noqa: BLE001 — isolate failures between evaluator runs
            return store.update_run_status(
                run_id,
                RunStatus.FAILED,
                error=str(exc),
                finished_at=datetime.now(UTC),
            )

    async def workflow() -> list[Run]:
        finished = await drive(parent.id)
        children = await asyncio.to_thread(prepare_evaluators, store, parent.id)
        completed = await asyncio.gather(
            *[
                drive(child.id)
                for child in children
                if child.status is RunStatus.PENDING and not child.cancel_requested
            ]
        )
        by_id = {child.id: child for child in completed}
        return [finished, *[by_id.get(child.id, child) for child in children]]

    finished = asyncio.run(workflow())
    link = store.get_run_derivation(parent.id)
    derivation = {
        "id": link.derivation_id,
        "state": store.derivation_state(link.derivation_id).value,
    }

    def summary(run: Run) -> dict:
        return {
            "run_id": run.id,
            "version_id": run.version_id,
            "kind": run.kind.value,
            "status": run.status.value,
            "error": run.error,
            "metrics": run.metrics,
            "results": [result.model_dump(mode="json") for result in store.list_results(run.id)],
        }

    if as_json:
        emit(
            {
                "agent_run": summary(finished[0]),
                "evaluator_runs": [summary(run) for run in finished[1:]],
                "derivation": derivation,
            },
            True,
        )
    else:
        click.echo(f"derivation {derivation['id']} ({derivation['state']})")
        for run in finished:
            _emit_run(store, run, False)
            if run.error:
                click.echo(run.error, err=True)
    if any(run.status is not RunStatus.COMPLETED for run in finished):
        ctx.exit(1)


@run_group.command("evaluator")
@click.argument("evaluator")
@click.option("--dataset", required=True, help="Dataset to score.")
@click.option("--version", "version_name", default=None, help="Version name (default: active).")
@click.option(
    "--kind",
    type=click.Choice([RunKind.VALIDATION.value, RunKind.EVAL.value]),
    default=RunKind.VALIDATION.value,
    help="Whether to validate against labels or score a dataset.",
)
@click.option("--concurrency", type=int, default=None, help="Max concurrent rows.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON results to stdout.")
@click.option("--watch", is_flag=True, help="Print one line per completed row.")
@click.option("--min-accuracy", type=float, default=None, help="Fail with exit 2 below this.")
@click.option(
    "--derivation", "derivation_ref", default=None, help="Saved response derivation to read."
)
@click.option("--input-column", default=None, help="Column containing invocation input.")
@click.option("--output-column", default=None, help="Column containing invocation output.")
@click.option(
    "--metadata",
    type=(str, str),
    multiple=True,
    metavar="NAME COLUMN",
    help="Bind metadata to a column; repeat as needed.",
)
@click.pass_context
def run(
    ctx: click.Context,
    evaluator: str,
    dataset: str,
    version_name: str | None,
    kind: str,
    concurrency: int | None,
    as_json: bool,
    watch: bool,
    min_accuracy: float | None,
    derivation_ref: str | None,
    input_column: str | None,
    output_column: str | None,
    metadata: tuple[tuple[str, str], ...],
) -> None:
    """Run an evaluator version over a dataset.

    Resolving the version first lets the gateway-key guard stand down for a
    ``local/<cli>`` model, which reaches an already-logged-in CLI on this machine
    rather than the gateway. Resolution only reads, so nothing is created ahead of the guard.
    """
    store = _store(ctx)
    ev = resolve_evaluator(store, evaluator)
    ver = resolve_version(store, ev, version_name)
    ds = resolve_dataset(store, dataset)
    if derivation_ref is not None and kind == RunKind.VALIDATION.value:
        raise ContractError(
            "A derivation cannot be used for validation because ground truth is declared "
            "against a contract and derivation-scoped label sets do not exist yet."
        )
    derivation = (
        resolve_derivation(store, derivation_ref, dataset_id=ds.id)
        if derivation_ref is not None
        else None
    )
    if not is_local_cli_model(ver.model):
        config_module.require_gateway_key(project=ctx.obj.get("project_override"))

    mapping = _invocation_mapping(input_column, output_column, metadata)
    check_dataset_compatibility(
        ver,
        ds,
        store.list_label_sets(ds.id),
        kind=RunKind(kind),
        derivation=derivation,
        invocation_mapping=mapping,
    )
    workers = concurrency if concurrency is not None else get_settings().default_concurrency
    created = store.create_run(RunKind(kind), ver.id, ds.id, workers, invocation_mapping=mapping)
    if derivation is not None:
        store.link_run_derivation(created.id, derivation.id, DerivationRole.READS)

    finished = asyncio.run(_drive_run(store, created.id, watch))
    if finished.status is RunStatus.FAILED:
        raise ValcoreError(finished.error or "Run failed.")

    _emit_run(store, finished, as_json)

    if min_accuracy is not None:
        accuracy = (finished.metrics or {}).get("accuracy")
        if accuracy is None:
            raise ContractError(
                "--min-accuracy needs a categorical accuracy metric, which this run did "
                "not produce (numeric or unlabeled runs have no accuracy)."
            )
        if accuracy < min_accuracy:
            click.echo(
                f"accuracy {accuracy:.4f} is below the required {min_accuracy}",
                err=True,
            )
            sys.exit(2)


# -- experiment -----------------------------------------------------------------


async def _drive_experiment(store: Store, run_id: str) -> Run:
    """Drive ``experiment.execute_experiment``, streaming progress to stderr as it goes.

    Mirrors ``_drive_run``'s non-``--watch`` progress line; there is no ``--watch`` mode
    here because ``Dataset.evaluate`` has no cancellation to make one meaningful.
    """
    state = {"done": 0, "total": 0}

    async def on_event(event: RunEvent) -> None:
        if event.type == "started":
            state["total"] = event.payload["total"]
        elif event.type == "row":
            state["done"] += 1
            click.echo(f"\r{state['done']}/{state['total']}", nl=False, err=True)

    run = await experiment.execute_experiment(store, run_id, on_event=on_event)
    if state["total"]:
        click.echo("", err=True)
    return run


@run_group.command(name="experiment")
@click.argument("evaluator")
@click.option("--dataset", required=True, help="Dataset to score.")
@click.option("--version", "version_name", default=None, help="Version name (default: active).")
@click.option(
    "--kind",
    type=click.Choice(["validation", "eval"]),
    default="validation",
    help="Validate against labels or score rows (default: validation).",
)
@click.option("--derivation", "derivation_ref", default=None, help="Saved responses to score.")
@click.option("--concurrency", type=int, default=None, help="Max concurrent rows.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON results to stdout.")
@click.option("--input-column", default=None, help="Column containing invocation input.")
@click.option("--output-column", default=None, help="Column containing invocation output.")
@click.option(
    "--metadata",
    type=(str, str),
    multiple=True,
    metavar="NAME COLUMN",
    help="Bind metadata to a column; repeat as needed.",
)
@click.pass_context
def experiment_cmd(
    ctx: click.Context,
    evaluator: str,
    dataset: str,
    version_name: str | None,
    concurrency: int | None,
    as_json: bool,
    kind: str,
    derivation_ref: str | None,
    input_column: str | None,
    output_column: str | None,
    metadata: tuple[tuple[str, str], ...],
) -> None:
    """Run an evaluator version over a dataset via ``pydantic_evals.Dataset.evaluate``.

    A second engine over the same data as ``run``, interchangeable with it at the CLI
    level. It has no ``--watch`` and no cancellation, because ``Dataset.evaluate`` offers
    neither.

    Resolving the version first lets the gateway-key guard stand down for a
    ``local/<cli>`` model, which reaches an already-logged-in CLI on this machine
    rather than the gateway. Resolution only reads, so nothing is created ahead of the guard.
    """
    store = _store(ctx)
    ev = resolve_evaluator(store, evaluator)
    ver = resolve_version(store, ev, version_name)
    if not is_local_cli_model(ver.model):
        config_module.require_gateway_key(project=ctx.obj.get("project_override"))
    ds = resolve_dataset(store, dataset)

    derivation = (
        resolve_derivation(store, derivation_ref, dataset_id=ds.id)
        if derivation_ref is not None
        else None
    )
    mapping = _invocation_mapping(input_column, output_column, metadata)
    check_dataset_compatibility(
        ver,
        ds,
        store.list_label_sets(ds.id),
        kind=RunKind(kind),
        derivation=derivation,
        invocation_mapping=mapping,
    )
    workers = concurrency if concurrency is not None else get_settings().default_concurrency
    created = store.create_run(RunKind(kind), ver.id, ds.id, workers, invocation_mapping=mapping)
    if derivation is not None:
        store.link_run_derivation(created.id, derivation.id, DerivationRole.READS)

    finished = asyncio.run(_drive_experiment(store, created.id))
    if finished.status is RunStatus.FAILED:
        raise ValcoreError(finished.error or "Experiment failed.")

    _emit_run(store, finished, as_json)


# -- project ------------------------------------------------------------------


def _project_row(
    cfg: config_module.FileConfig, slug: str, proj: config_module.ProjectConfig, active_slug: str
) -> dict[str, Any]:
    return {
        "slug": slug,
        "name": proj.name,
        "active": slug == active_slug,
        "db_path": str(project_db_path(slug, create=False)),
        "gateway_override": config_module.resolve_project_gateway_override(cfg, project=slug)
        is not None,
        "logfire_token": config_module.logfire_token_present(cfg, project=slug),
        "logfire_read_key": config_module.logfire_read_key_present(cfg, project=slug),
        "logfire_write_key": config_module.logfire_write_key_present(cfg, project=slug),
        "description": proj.description,
    }


@cli.group(name="project")
def project_group() -> None:
    """Create, inspect, switch, and delete isolated workspace projects."""


@project_group.command("list")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table.")
def project_list(as_json: bool) -> None:
    """List every workspace project and mark the active one."""
    cfg = load_config()
    active_slug = config_module.effective_project_slug(cfg)
    rows = [
        _project_row(cfg, slug, proj, active_slug)
        for slug, proj in config_module.list_project_configs(cfg)
    ]
    emit(
        rows,
        as_json,
        columns=[
            "slug",
            "name",
            "active",
            "gateway_override",
            "logfire_token",
            "logfire_read_key",
            "logfire_write_key",
        ],
    )


@project_group.command("create")
@click.argument("name")
@click.option("--slug", default=None, help="Explicit slug (default: derived from name).")
@click.option("--description", default="", help="Optional project description.")
@click.option("--use", "activate", is_flag=True, help="Switch the active project to the new one.")
def project_create(name: str, slug: str | None, description: str, activate: bool) -> None:
    """Create a new workspace project."""
    created_slug, proj = config_module.create_project(
        name, slug=slug, description=description, activate=activate
    )
    click.echo(
        f"Created project {created_slug} ({proj.name})" + (" [active]" if activate else ""),
        err=True,
    )


@project_group.command("use")
@click.argument("slug")
def project_use(slug: str) -> None:
    """Set SLUG as the active workspace project."""
    config_module.set_active_project(slug)
    click.echo(f"Active project is now {slug}", err=True)


@project_group.command("show")
@click.argument("slug", required=False)
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table.")
@click.pass_context
def project_show(ctx: click.Context, slug: str | None, as_json: bool) -> None:
    """Show metadata and credential status for a project (default: active)."""
    cfg = load_config()
    target_slug, proj = config_module.get_project_config(cfg, slug or ctx.obj["project"])
    active_slug = config_module.effective_project_slug(cfg)
    emit(_project_row(cfg, target_slug, proj, active_slug), as_json)


@project_group.command("update")
@click.argument("slug")
@click.option("--name", default=None, help="New display name.")
@click.option("--description", default=None, help="New description.")
def project_update(slug: str, name: str | None, description: str | None) -> None:
    """Update a project's name or description."""
    updated_slug, proj = config_module.update_project(slug, name=name, description=description)
    click.echo(f"Updated project {updated_slug} ({proj.name})", err=True)


@project_group.command("delete")
@click.argument("slug")
@click.option("--yes", is_flag=True, help="Delete without confirmation.")
def project_delete(slug: str, yes: bool) -> None:
    """Delete a non-default project, its credentials, and its workspace database."""
    if not yes:
        click.confirm(f"Delete project {slug!r} and its local workspace database?", abort=True)
    config_module.delete_project(slug)
    click.echo(f"Deleted project {slug}", err=True)


# -- config -------------------------------------------------------------------


def _warn_positional_secret(value: str) -> None:
    if not secrets.is_env_ref(value):
        click.echo(
            "note: passing secrets as CLI arguments exposes them in shell history and process "
            "listings; prefer omitting the argument (hidden prompt), --stdin, or 'env:VAR'.",
            err=True,
        )


def _resolve_secret_cli_input(value: str | None, use_stdin: bool, prompt_label: str) -> str:
    if use_stdin:
        if value is not None:
            raise click.UsageError("Cannot pass both a positional secret value and --stdin.")
        raw = sys.stdin.read()
        return secrets.validate_secret_input(prompt_label, raw)
    if value is None:
        return click.prompt(prompt_label, hide_input=True)
    _warn_positional_secret(value)
    return value


@cli.group()
def config() -> None:
    """Read and write the valcore config file."""


@config.command("set-key")
@click.argument("key", required=False)
@click.option("--stdin", "use_stdin", is_flag=True, help="Read the key from stdin.")
@click.option("--project", default=None, help="Set as a per-project override instead of global.")
def config_set_key(key: str | None, use_stdin: bool, project: str | None) -> None:
    """Store the gateway API key (global default or per-project override)."""
    resolved = _resolve_secret_cli_input(key, use_stdin, "Gateway API key")
    set_key(resolved, project=project)
    target = f"project {project}" if project else "global config"
    click.echo(f"Saved gateway API key for {target} in {config_path()}", err=True)


def _parse_local_cli_default(value: str) -> str:
    """Return `value` if it names a supported local CLI, else raise ConfigError."""
    if value not in LOCAL_CLI_NAMES:
        raise ConfigError(
            f"{value!r} is not a known local CLI; valid names are {sorted(LOCAL_CLI_NAMES)}."
        )
    return value


def _parse_positive_int(field: str) -> Callable[[str], int]:
    """Return a parser turning a string into a positive int for `field`."""

    def parse(value: str) -> int:
        try:
            number = int(value)
        except ValueError:
            raise ConfigError(f"{field} must be a whole number, not {value!r}.") from None
        if number < 1:
            raise ConfigError(f"{field} must be at least 1, not {number}.")
        return number

    return parse


def _parse_model(value: str) -> str:
    """Return `value` if it is a valid model string; validate_model_string raises otherwise."""
    validate_model_string(value)
    return value


def _parse_bool(field: str) -> Callable[[str], bool]:
    """Return a strict true/false parser for ``field``."""

    def parse(value: str) -> bool:
        normalized = value.lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
        raise ConfigError(f"{field} must be 'true' or 'false', not {value!r}.")

    return parse


@dataclass(frozen=True)
class _ConfigField:
    """One settable config.toml key: how to parse its value, and whether it is a secret.

    ``settable`` is False for ``logfire_api_key``: it is the legacy combined key that
    ``set_logfire_api_key`` migrates away from by writing the split read/write fields, so
    ``set`` would reintroduce what the migration removes. ``unset`` still clears it, which
    is the only thing a user with a legacy config actually wants to do to it.
    """

    parse: Callable[[str], object] = str
    secret: bool = False
    settable: bool = True


def _parse_secret_backend(value: str) -> str:
    if value not in ("file", "keyring"):
        raise ConfigError(f"secret_backend must be 'file' or 'keyring', not {value!r}.")
    return value


_PROJECT_SCOPED_FIELDS: frozenset[str] = frozenset(
    {
        "logfire_token",
        "logfire_api_key",
        "logfire_read_key",
        "logfire_write_key",
        "logfire_explore_url",
        "logfire_frontend_trace_url",
        "logfire_frontend_token",
        "logfire_session_replay",
    }
)


_CONFIG_FIELDS: dict[str, _ConfigField] = {
    "gateway_api_key": _ConfigField(secret=True),
    "model": _ConfigField(parse=_parse_model),
    "local_cli_default": _ConfigField(parse=_parse_local_cli_default),
    "port": _ConfigField(parse=_parse_positive_int("port")),
    "concurrency": _ConfigField(parse=_parse_positive_int("concurrency")),
    "db_path": _ConfigField(parse=Path),
    "secret_backend": _ConfigField(parse=_parse_secret_backend),
    "logfire_token": _ConfigField(secret=True),
    "logfire_api_key": _ConfigField(secret=True, settable=False),
    "logfire_read_key": _ConfigField(secret=True),
    "logfire_write_key": _ConfigField(secret=True),
    "logfire_explore_url": _ConfigField(parse=config_module.validate_logfire_explore_url),
    "logfire_frontend_trace_url": _ConfigField(
        parse=config_module.validate_logfire_frontend_trace_url
    ),
    "logfire_frontend_token": _ConfigField(secret=True),
    "logfire_session_replay": _ConfigField(parse=_parse_bool("logfire_session_replay")),
}


def _config_field(key: str, *, for_set: bool) -> _ConfigField:
    """Look up `key`, raising ConfigError naming the valid alternatives when it is unknown."""
    field = _CONFIG_FIELDS.get(key)
    if field is None:
        raise ConfigError(f"Unknown config key {key!r}; valid keys are {sorted(_CONFIG_FIELDS)}.")
    if for_set and not field.settable:
        raise ConfigError(
            f"{key!r} is the legacy combined Logfire key and cannot be set directly. Use "
            "'valcore config set-logfire-key' to store one key as both, or set "
            "logfire_read_key and logfire_write_key separately."
        )
    return field


@config.command("set")
@click.argument("key")
@click.argument("value", required=False)
@click.option("--stdin", "use_stdin", is_flag=True, help="Read value from stdin.")
@click.option("--project", default=None, help="Target project for project-scoped keys.")
@click.pass_context
def config_set(
    ctx: click.Context, key: str, value: str | None, use_stdin: bool, project: str | None
) -> None:
    """Set any config KEY to VALUE, leaving every other key untouched."""
    field = _config_field(key, for_set=True)
    if field.secret:
        raw_value = _resolve_secret_cli_input(value, use_stdin, key)
    elif use_stdin:
        if value is not None:
            raise click.UsageError("Cannot pass both a positional value and --stdin.")
        raw_value = sys.stdin.read().strip()
    elif value is None:
        raise click.UsageError(f"Missing argument 'VALUE' for config key {key!r}.")
    else:
        raw_value = value

    target_project = project or ctx.obj.get("project_override")
    if key == "secret_backend":
        backend = _parse_secret_backend(raw_value)
        config_module.switch_secret_backend(backend)  # type: ignore[arg-type]
    elif key == "gateway_api_key":
        set_key(raw_value, project=target_project)
    elif key == "logfire_frontend_token":
        config_module.set_logfire_frontend_token(raw_value, project=target_project)
    elif key in _PROJECT_SCOPED_FIELDS:
        parsed = (
            secrets.validate_secret_input(key, raw_value)
            if field.secret
            else field.parse(raw_value)
        )
        cfg = load_config()
        slug = config_module.effective_project_slug(cfg, target_project)
        if (
            slug == config_module.DEFAULT_PROJECT
            and config_module.DEFAULT_PROJECT not in cfg.projects
        ):
            setattr(cfg, key, parsed)
        else:
            proj = config_module._ensure_mutable_project(cfg, slug)
            setattr(proj, key, parsed)
        save_config(cfg)
    else:
        cfg = load_config()
        setattr(cfg, key, field.parse(raw_value))
        save_config(cfg)

    shown = "(hidden)" if field.secret else raw_value
    click.echo(f"Set {key} = {shown} in {config_path()}", err=True)


@config.command("unset")
@click.argument("key")
@click.option("--project", default=None, help="Target project for project-scoped keys.")
@click.pass_context
def config_unset(ctx: click.Context, key: str, project: str | None) -> None:
    """Remove any config KEY, leaving every other key untouched."""
    _config_field(key, for_set=False)
    target_project = project or ctx.obj.get("project_override")
    if key == "gateway_api_key":
        config_module.clear_gateway_key(project=target_project)
    elif key in _PROJECT_SCOPED_FIELDS:
        cfg = load_config()
        slug = config_module.effective_project_slug(cfg, target_project)
        default_val = False if key == "logfire_session_replay" else None
        if (
            slug == config_module.DEFAULT_PROJECT
            and config_module.DEFAULT_PROJECT not in cfg.projects
        ):
            setattr(cfg, key, default_val)
        else:
            proj = config_module._ensure_mutable_project(cfg, slug)
            setattr(proj, key, default_val)
        save_config(cfg)
    else:
        cfg = load_config()
        setattr(cfg, key, None)
        save_config(cfg)
    click.echo(f"Unset {key} in {config_path()}", err=True)


@config.command("set-secret-backend")
@click.argument("backend", type=click.Choice(["file", "keyring"]))
def config_set_secret_backend(backend: str) -> None:
    """Switch secret storage between 'file' (credentials.toml) and 'keyring'."""
    config_module.switch_secret_backend(backend)  # type: ignore[arg-type]
    click.echo(f"Secret backend set to {backend}", err=True)


@config.command("get")
@click.option("--show-key", is_flag=True, help="Reveal the full gateway API key.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table.")
@click.option("--project", default=None, help="Inspect config for a specific project.")
@click.pass_context
def config_get(ctx: click.Context, show_key: bool, as_json: bool, project: str | None) -> None:
    """Show the current config, masking secrets by default."""
    cfg = load_config()
    target_project = project or ctx.obj["project"]
    slug, proj = config_module.get_project_config(cfg, target_project)
    resolved_gw = config_module.resolve_gateway_key(cfg, project=slug)
    raw_gw = proj.gateway_api_key if proj.gateway_api_key is not None else cfg.gateway_api_key

    data: dict[str, Any] = {
        "active_project": config_module.effective_project_slug(cfg),
        "project": slug,
        "secret_backend": cfg.secret_backend,
        "gateway_api_key": None,
        "model": cfg.model,
        "local_cli_default": cfg.local_cli_default,
        "port": cfg.port,
        "concurrency": cfg.concurrency,
        "db_path": str(cfg.db_path) if cfg.db_path is not None else None,
        "logfire_token": config_module.logfire_token_present(cfg, project=slug),
        "logfire_api_key": config_module.logfire_api_key_present(cfg, project=slug),
        "logfire_read_key": config_module.logfire_read_key_present(cfg, project=slug),
        "logfire_write_key": config_module.logfire_write_key_present(cfg, project=slug),
        "logfire_explore_url": proj.logfire_explore_url,
        "logfire_frontend_trace_url": proj.logfire_frontend_trace_url,
        "logfire_frontend_token": proj.logfire_frontend_token is not None,
        "logfire_session_replay": proj.logfire_session_replay,
    }
    if show_key:
        data["gateway_api_key"] = resolved_gw
    elif config_module.gateway_key_present(cfg, project=slug):
        if secrets.is_env_ref(raw_gw):
            data["gateway_api_key"] = raw_gw
        elif resolved_gw and config_module.resolve_gateway_key(cfg, project=slug) == resolved_gw:
            data["gateway_api_key"] = (
                f"sk-…{resolved_gw[-4:]}"
                if (proj.gateway_api_key is not None or cfg.gateway_api_key is not None)
                else True
            )
        else:
            data["gateway_api_key"] = True
    emit(data, as_json, columns=list(data.keys()))


@config.command("path")
def config_path_cmd() -> None:
    """Print the path to the config file."""
    click.echo(config_path())


@config.command("edit")
def config_edit() -> None:
    """Open the non-secret config.toml file in $EDITOR."""
    path = config_path()
    if not path.exists():
        save_config(load_config())
    click.edit(filename=str(path))


@config.command("set-logfire-token")
@click.argument("token", required=False)
@click.option("--stdin", "use_stdin", is_flag=True, help="Read the token from stdin.")
@click.option("--project", default=None, help="Target project (default: active project).")
@click.pass_context
def config_set_logfire_token(
    ctx: click.Context, token: str | None, use_stdin: bool, project: str | None
) -> None:
    """Store the Logfire write token (for tracing) in private credential storage."""
    resolved = _resolve_secret_cli_input(token, use_stdin, "Logfire token")
    config_module.set_logfire_token(resolved, project=project or ctx.obj.get("project_override"))
    click.echo(f"Saved Logfire token to {config_path()}", err=True)


@config.command("set-logfire-key")
@click.argument("key", required=False)
@click.option("--stdin", "use_stdin", is_flag=True, help="Read the key from stdin.")
@click.option("--project", default=None, help="Target project (default: active project).")
@click.pass_context
def config_set_logfire_key(
    ctx: click.Context, key: str | None, use_stdin: bool, project: str | None
) -> None:
    """Store one Logfire API key as both the read and write keys."""
    resolved = _resolve_secret_cli_input(key, use_stdin, "Logfire API key")
    config_module.set_logfire_api_key(resolved, project=project or ctx.obj.get("project_override"))
    click.echo(f"Saved Logfire API key to {config_path()}", err=True)


@config.command("set-logfire-read-key")
@click.argument("key", required=False)
@click.option("--stdin", "use_stdin", is_flag=True, help="Read the key from stdin.")
@click.option("--project", default=None, help="Target project (default: active project).")
@click.pass_context
def config_set_logfire_read_key(
    ctx: click.Context, key: str | None, use_stdin: bool, project: str | None
) -> None:
    """Store the Logfire read key (query traces and hosted datasets in the source project)."""
    resolved = _resolve_secret_cli_input(key, use_stdin, "Logfire read key")
    config_module.set_logfire_read_key(resolved, project=project or ctx.obj.get("project_override"))
    click.echo(f"Saved Logfire read key to {config_path()}", err=True)


@config.command("set-logfire-write-key")
@click.argument("key", required=False)
@click.option("--stdin", "use_stdin", is_flag=True, help="Read the key from stdin.")
@click.option("--project", default=None, help="Target project (default: active project).")
@click.pass_context
def config_set_logfire_write_key(
    ctx: click.Context, key: str | None, use_stdin: bool, project: str | None
) -> None:
    """Store the Logfire write key (push datasets to the valcore project)."""
    resolved = _resolve_secret_cli_input(key, use_stdin, "Logfire write key")
    config_module.set_logfire_write_key(
        resolved, project=project or ctx.obj.get("project_override")
    )
    click.echo(f"Saved Logfire write key to {config_path()}", err=True)


@config.command("set-logfire-explore-url")
@click.argument("url", required=False)
@click.option("--project", default=None, help="Target project (default: active project).")
@click.pass_context
def config_set_logfire_explore_url(
    ctx: click.Context, url: str | None, project: str | None
) -> None:
    """Store a fallback Logfire SQL Workbench URL if the read key cannot resolve the project."""
    if url is None:
        url = click.prompt("Logfire SQL Workbench URL")
    config_module.set_logfire_explore_url(url, project=project or ctx.obj.get("project_override"))
    click.echo(f"Saved Logfire SQL Workbench URL to {config_path()}", err=True)


# -- logfire --------------------------------------------------------------------


@cli.group(name="logfire")
def logfire_group() -> None:
    """Pull datasets from Logfire queries or hosted datasets, or push them to the hosted store."""


@logfire_group.command("push")
@click.argument("dataset")
@click.option(
    "--name", "name", default=None, help="Name for the pushed dataset (default: its own)."
)
@click.option(
    "--description", "description", default=None, help="Description for the pushed dataset."
)
@click.option(
    "--on-conflict",
    "on_conflict",
    type=click.Choice(["update", "error"]),
    default="update",
    help="How to handle a case ID that already exists on the hosted dataset.",
)
@click.pass_context
def logfire_push(
    ctx: click.Context,
    dataset: str,
    name: str | None,
    description: str | None,
    on_conflict: str,
) -> None:
    """Push a dataset to Logfire's hosted dataset store."""
    store = _store(ctx)
    ds = resolve_dataset(store, dataset)
    rows = store.list_rows(ds.id)
    label_set, annotations = _primary_ground_truth(store, ds.id, rows)

    project_override = (ctx.obj or {}).get("project_override")
    project_kwargs = {"project": project_override} if project_override is not None else {}
    result = asyncio.run(
        logfire_io.push_dataset(
            ds,
            rows,
            label_set=label_set,
            annotations=annotations,
            name=name,
            description=description,
            on_conflict=on_conflict,
            **project_kwargs,
        )
    )
    emit(result, as_json=False, columns=["id", "name", "case_count"])


@logfire_group.command("pull")
@click.option("--sql", "sql_text", default=None, help="SQL to run against Logfire.")
@click.option(
    "--sql-file",
    "sql_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Read SQL from a file instead of --sql.",
)
@click.option("--name", required=True, help="Name for the created dataset.")
@click.option("--description", default="", help="Description stored on the dataset.")
@click.option(
    "--count",
    "sample_n",
    required=True,
    type=int,
    help="Number of top-level entries to sample.",
)
@click.option("--seed", type=int, default=None, help="RNG seed; generated and stored when omitted.")
@click.option("--min-timestamp", default=None, help="ISO-8601 lower bound (default: 24 hours ago).")
@click.option("--max-timestamp", default=None, help="ISO-8601 upper bound.")
@click.option("--label-column", default=None, help="SQL column to lift into the dataset label.")
@click.option(
    "--label-schema",
    "label_schema_json",
    default=None,
    help="JSON label schema; required when --label-column is set.",
)
@click.pass_context
def logfire_pull_cmd(
    ctx: click.Context,
    sql_text: str | None,
    sql_file: Path | None,
    name: str,
    description: str,
    sample_n: int,
    seed: int | None,
    min_timestamp: str | None,
    max_timestamp: str | None,
    label_column: str | None,
    label_schema_json: str | None,
) -> None:
    """Create a local dataset from a Logfire SQL query."""
    if (sql_text is None) == (sql_file is None):
        raise click.UsageError("Provide exactly one of --sql or --sql-file.")
    sql = (sql_file.read_text() if sql_file is not None else sql_text) or ""
    schema = None
    if label_schema_json is not None:
        schema = LabelSchema.model_validate_json(label_schema_json).model_dump(mode="json")
    if label_column is not None and schema is None:
        raise click.UsageError("--label-column requires --label-schema.")

    def parse_ts(value: str | None) -> datetime | None:
        if value is None:
            return None
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)

    project_override = (ctx.obj or {}).get("project_override")
    project_kwargs = {"project": project_override} if project_override is not None else {}
    result = asyncio.run(
        logfire_pull.pull_records(
            sql,
            sample_n,
            seed=seed,
            min_timestamp=parse_ts(min_timestamp),
            max_timestamp=parse_ts(max_timestamp),
            label_column=label_column,
            **project_kwargs,
        )
    )
    store = _store(ctx)
    dataset = store.create_dataset(
        name=name,
        description=description,
        columns=result.columns,
    )
    rows = store.add_prepared_rows(dataset.id, result.prepared)
    if schema:
        label_set = store.create_label_set(
            dataset.id,
            name="Imported labels",
            description="",
            **label_set_fields_from_schema(LabelSchema.model_validate(schema)),
        )
        for row, fields in zip(rows, result.row_annotations):
            if fields is not None:
                store.set_annotation(label_set.id, row.id, **fields)
    store.set_logfire_pull(
        dataset.id,
        sql=result.sql,
        sample_n=result.sample_n,
        seed=result.seed,
        min_timestamp=result.min_timestamp,
        max_timestamp=result.max_timestamp,
        label_column=result.label_column,
    )
    emit(
        {"id": dataset.id, "name": dataset.name, "row_count": len(rows), "seed": result.seed},
        as_json=False,
        columns=["id", "name", "row_count", "seed"],
    )


@logfire_group.command("list")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table.")
@click.pass_context
def logfire_list(ctx: click.Context, as_json: bool) -> None:
    """List hosted datasets in the Logfire project the read key is scoped to."""
    project_override = (ctx.obj or {}).get("project_override")
    project_kwargs = {"project": project_override} if project_override is not None else {}
    rows = asyncio.run(logfire_io.list_hosted_datasets(**project_kwargs))
    emit(rows, as_json, columns=["name", "case_count", "description"])


@logfire_group.command("fetch")
@click.argument("source_name")
@click.option(
    "--name",
    default=None,
    help="Name for the local dataset (default: the hosted dataset's name).",
)
@click.option("--description", default="", help="Description stored on the local dataset.")
@click.pass_context
def logfire_fetch(ctx: click.Context, source_name: str, name: str | None, description: str) -> None:
    """Create a local dataset from a hosted Logfire dataset."""
    project_override = (ctx.obj or {}).get("project_override")
    project_kwargs = {"project": project_override} if project_override is not None else {}
    result = asyncio.run(logfire_io.fetch_hosted_dataset(source_name, **project_kwargs))
    store = _store(ctx)
    dataset = store.create_dataset(
        name=(name or "").strip() or result.name,
        description=description,
        columns=result.columns,
    )
    rows = store.add_prepared_rows(dataset.id, result.prepared)
    if result.label_schema:
        label_set = store.create_label_set(
            dataset.id,
            name="Imported labels",
            description="",
            **label_set_fields_from_schema(LabelSchema.model_validate(result.label_schema)),
        )
        for row, fields in zip(rows, result.row_annotations):
            if fields is not None:
                store.set_annotation(label_set.id, row.id, **fields)
    emit(
        {"id": dataset.id, "name": dataset.name, "row_count": len(rows)},
        as_json=False,
        columns=["id", "name", "row_count"],
    )


def main() -> None:
    """Console-script entry point."""
    cli()


# ``valcore.cli`` exports ``main`` as the console entry point. Its attribute is
# also an injectable seam for callers that resolve ``valcore.cli.main`` via the
# package, as opposed to importing the implementation module directly.
main._prompt_sync_service = _prompt_sync_service  # type: ignore[attr-defined]


if __name__ == "__main__":
    main()
