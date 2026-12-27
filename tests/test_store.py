"""Tests for the SQLite store layer against a real tmp_path database file."""

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from valcore.errors import (
    ConfigError,
    ContractError,
    FrozenVersionError,
    NotFoundError,
    ReferencedError,
    SyncConflictError,
)
from valcore.models import (
    AgentPromptSyncLink,
    AgentResponse,
    DatasetDerivation,
    DatasetGeneration,
    DatasetLogfirePull,
    DatasetRow,
    DerivationRole,
    DerivationState,
    DerivationStatus,
    EvaluatorVersion,
    ExperimentRun,
    LabelSet,
    LabelSource,
    Run,
    RunKind,
    RunResult,
    RunStatus,
    ScoreKind,
)
from valcore.store import Store, create_engine, init_db, session_scope


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    """A Store backed by a real on-disk SQLite file (never in-memory)."""
    engine = create_engine(tmp_path / "eval.db")
    init_db(engine)
    try:
        yield Store(engine)
    finally:
        engine.dispose()


VERSION_FIELDS: dict[str, object] = {
    "version_name": "v1",
    "model": "gateway/anthropic:claude-sonnet-5",
    "instructions": "You are an evaluator.",
    "prompt_template": "Rate the answer to {question}.",
    "required_columns": ["question"],
    "output_fields": [
        {
            "name": "verdict",
            "type": "enum",
            "description": "The verdict.",
            "enum_values": ["pass", "fail"],
        }
    ],
    "score_field": "verdict",
    "score_kind": ScoreKind.CATEGORICAL,
    "score_labels": ["pass", "fail"],
    "capabilities": [],
    "tools": [],
}

AGENT_VERSION_FIELDS: dict[str, object] = {
    "version_name": "v1",
    "model": "gateway/anthropic:claude-sonnet-5",
    "spec": {"instructions": "You are a helpful assistant."},
    "prompt_template": "Answer {question}.",
    "required_columns": ["question"],
    "deps_mapping": {},
}

LABEL_SCHEMA: dict[str, object] = {"kind": "categorical", "labels": ["pass", "fail"]}


def version_fields(**overrides: object) -> dict[str, object]:
    """Return a copy of the valid version fields with overrides applied."""
    fields = dict(VERSION_FIELDS)
    fields["output_fields"] = [dict(f) for f in VERSION_FIELDS["output_fields"]]  # type: ignore[union-attr]
    fields.update(overrides)
    return fields


def agent_version_fields(**overrides: object) -> dict[str, object]:
    """Return a copy of valid agent-version fields with overrides applied."""
    fields = dict(AGENT_VERSION_FIELDS)
    fields["spec"] = dict(AGENT_VERSION_FIELDS["spec"])  # type: ignore[arg-type]
    fields.update(overrides)
    return fields


# -- Engine / schema ---------------------------------------------------------


def test_create_engine_enables_pragmas(tmp_path: Path, make_engine) -> None:
    engine = make_engine(tmp_path / "pragma.db")
    init_db(engine)
    with engine.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
        assert conn.exec_driver_sql("PRAGMA journal_mode").scalar().lower() == "wal"


def test_create_engine_uses_settings_db_path_when_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_engine
) -> None:
    monkeypatch.setenv("VALCORE_HOME", str(tmp_path / "home"))
    from valcore import settings

    settings.get_settings.cache_clear()
    engine = make_engine(None)
    assert "valcore.db" in str(engine.url)


def test_session_scope_rolls_back_on_error(store: Store) -> None:
    evaluator = store.create_evaluator("keep")
    with pytest.raises(RuntimeError), session_scope(store.engine) as session:
        ev = session.get(type(evaluator), evaluator.id)
        ev.name = "changed"
        session.add(ev)
        raise RuntimeError("boom")
    # The change must not have persisted.
    assert store.get_evaluator(evaluator.id).name == "keep"


# -- Evaluators --------------------------------------------------------------


def test_evaluator_crud(store: Store) -> None:
    created = store.create_evaluator("my-eval", "a description")
    assert created.name == "my-eval"
    assert created.description == "a description"
    assert created.id

    fetched = store.get_evaluator(created.id)
    assert fetched.id == created.id
    assert fetched.name == "my-eval"

    listed = store.list_evaluators()
    assert [e.id for e in listed] == [created.id]

    store.delete_evaluator(created.id)
    assert store.list_evaluators() == []
    with pytest.raises(NotFoundError):
        store.get_evaluator(created.id)


def test_get_evaluator_missing_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.get_evaluator("nope")


def test_delete_evaluator_missing_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.delete_evaluator("nope")


# -- Versions ----------------------------------------------------------------


def test_create_version_sets_active_version_id(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    version = store.create_version(evaluator.id, **version_fields())
    assert version.evaluator_id == evaluator.id
    assert store.get_evaluator(evaluator.id).active_version_id == version.id


def test_create_version_advances_active_pointer(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    v1 = store.create_version(evaluator.id, **version_fields(version_name="v1"))
    v2 = store.create_version(evaluator.id, **version_fields(version_name="v2"))
    assert v1.id != v2.id
    assert store.get_evaluator(evaluator.id).active_version_id == v2.id
    listed = store.list_versions(evaluator.id)
    assert {v.id for v in listed} == {v1.id, v2.id}


def test_create_version_invalid_config_raises(store: Store) -> None:
    from valcore.errors import ConfigError

    evaluator = store.create_evaluator("e")
    with pytest.raises(ConfigError):
        store.create_version(evaluator.id, **version_fields(output_fields=[]))
    # Nothing should have been persisted, and the pointer stays unset.
    assert store.list_versions(evaluator.id) == []
    assert store.get_evaluator(evaluator.id).active_version_id is None


def test_create_version_missing_evaluator_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.create_version("nope", **version_fields())


def test_get_version_missing_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.get_version("nope")


def test_update_version_mutates_fields(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    version = store.create_version(evaluator.id, **version_fields())
    updated = store.update_version(version.id, notes="edited", version_name="renamed")
    assert updated.notes == "edited"
    assert updated.version_name == "renamed"
    assert store.get_version(version.id).notes == "edited"


def test_update_version_frozen_raises(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    version = store.create_version(evaluator.id, **version_fields())
    store.freeze_version(version.id)
    with pytest.raises(FrozenVersionError):
        store.update_version(version.id, notes="cannot")
    assert store.get_version(version.id).notes == ""


def test_freeze_version_sets_flag(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    version = store.create_version(evaluator.id, **version_fields())
    assert version.frozen is False
    frozen = store.freeze_version(version.id)
    assert frozen.frozen is True
    assert store.get_version(version.id).frozen is True


def test_freeze_version_missing_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.freeze_version("nope")


# -- Agents ------------------------------------------------------------------


def test_agent_create_get_list_and_update_round_trip(store: Store) -> None:
    first = store.create_agent("first", "first description")
    second = store.create_agent("second")

    assert store.get_agent(first.id).name == "first"
    assert [agent.id for agent in store.list_agents()] == [first.id, second.id]

    updated = store.update_agent(first.id, name="renamed", description="new description")
    assert updated.name == "renamed"
    assert updated.description == "new description"
    assert store.get_agent(first.id).description == "new description"


def test_get_agent_missing_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.get_agent("nope")


def test_create_agent_version_advances_active_pointer(store: Store) -> None:
    agent = store.create_agent("subject")
    first = store.create_agent_version(agent.id, **agent_version_fields(version_name="v1"))
    second = store.create_agent_version(agent.id, **agent_version_fields(version_name="v2"))

    assert store.get_agent(agent.id).active_version_id == second.id
    assert [version.id for version in store.list_agent_versions(agent.id)] == [first.id, second.id]


def test_create_agent_version_invalid_binding_rolls_back(store: Store) -> None:
    agent = store.create_agent("subject")

    with pytest.raises(ConfigError):
        store.create_agent_version(
            agent.id,
            **agent_version_fields(
                prompt_template="Answer {missing}.", required_columns=["question"]
            ),
        )

    assert store.list_agent_versions(agent.id) == []
    assert store.get_agent(agent.id).active_version_id is None


def test_update_agent_version_frozen_raises(store: Store) -> None:
    agent = store.create_agent("subject")
    version = store.create_agent_version(agent.id, **agent_version_fields())
    store.freeze_agent_version(version.id)

    with pytest.raises(FrozenVersionError):
        store.update_agent_version(version.id, notes="cannot edit")

    assert store.get_agent_version(version.id).notes == ""


def test_update_agent_version_invalid_binding_rolls_back(store: Store) -> None:
    agent = store.create_agent("subject")
    version = store.create_agent_version(agent.id, **agent_version_fields())

    with pytest.raises(ConfigError):
        store.update_agent_version(version.id, prompt_template="Answer {unknown}.")

    assert store.get_agent_version(version.id).prompt_template == "Answer {question}."


def test_copy_agent_version_copies_binding_unfrozen_and_makes_copy_active(store: Store) -> None:
    agent = store.create_agent("subject")
    original = store.create_agent_version(
        agent.id,
        **agent_version_fields(notes="source notes", spec={"instructions": "specific"}),
    )
    store.freeze_agent_version(original.id)

    copied = store.copy_agent_version(original.id, "v2")

    assert copied.id != original.id
    assert copied.agent_id == original.agent_id
    assert copied.version_name == "v2"
    assert copied.frozen is False
    assert copied.notes == original.notes
    assert copied.spec == original.spec
    assert copied.prompt_template == original.prompt_template
    assert copied.required_columns == original.required_columns
    assert copied.deps_mapping == original.deps_mapping
    assert store.get_agent(agent.id).active_version_id == copied.id


def test_copy_agent_version_preserves_output_fields(store: Store) -> None:
    fields = [{"name": "verdict", "type": "str", "description": "The verdict."}]
    agent = store.create_agent("subject")
    original = store.create_agent_version(agent.id, **agent_version_fields(output_fields=fields))

    copied = store.copy_agent_version(original.id, "v2")

    assert copied.output_fields == fields
    assert store.get_agent_version(original.id).output_fields == fields
    assert store.get_agent_version(copied.id).output_fields == fields


def test_delete_agent_version_repoints_active_pointer(store: Store) -> None:
    agent = store.create_agent("subject")
    first = store.create_agent_version(agent.id, **agent_version_fields(version_name="v1"))
    second = store.create_agent_version(agent.id, **agent_version_fields(version_name="v2"))

    store.delete_agent_version(second.id)

    assert store.get_agent(agent.id).active_version_id == first.id
    with pytest.raises(NotFoundError):
        store.get_agent_version(second.id)


def test_delete_agent_version_referenced_by_derivation_raises(store: Store) -> None:
    dataset = store.create_dataset("inputs", "", ["question"])
    row = store.add_rows(dataset.id, [{"question": "q"}])[0]
    agent = store.create_agent("subject")
    version = store.create_agent_version(agent.id, **agent_version_fields())
    derivation = store.save_derivation(
        dataset_id=dataset.id,
        agent_version_id=version.id,
        response_columns=["response"],
        responses=[{"row_id": row.id, "data": {"response": "a"}}],
    )

    with pytest.raises(ReferencedError) as exc:
        store.delete_agent_version(version.id)

    assert exc.value.detail == {"derivation_count": 1, "derivation_ids": [derivation.id]}
    assert store.get_agent_version(version.id).id == version.id


def test_delete_agent_version_referenced_by_derive_run_raises(store: Store) -> None:
    """A derive run keeps its polymorphic agent-version reference valid."""
    dataset = store.create_dataset("inputs", "", ["question"])
    agent = store.create_agent("subject")
    version = store.create_agent_version(agent.id, **agent_version_fields())
    run = store.create_run(RunKind.DERIVE, version.id, dataset.id, concurrency=1)

    with pytest.raises(ReferencedError) as exc:
        store.delete_agent_version(version.id)

    assert exc.value.detail == {"run_count": 1, "run_ids": [run.id]}
    assert store.get_agent_version(version.id).id == version.id


def test_delete_agent_referenced_by_derivation_is_blocked(store: Store) -> None:
    dataset = store.create_dataset("inputs", "", ["question"])
    row = store.add_rows(dataset.id, [{"question": "q"}])[0]
    agent = store.create_agent("subject")
    version = store.create_agent_version(agent.id, **agent_version_fields())
    derivation = store.save_derivation(
        dataset_id=dataset.id,
        agent_version_id=version.id,
        response_columns=["response"],
        responses=[{"row_id": row.id, "data": {"response": "a"}}],
    )

    with pytest.raises(ReferencedError) as exc:
        store.delete_agent(agent.id)

    assert exc.value.detail == {"derivation_count": 1, "derivation_ids": [derivation.id]}
    assert store.get_agent(agent.id).id == agent.id
    assert store.get_agent_version(version.id).id == version.id


def test_delete_agent_referenced_by_derive_run_is_blocked(store: Store) -> None:
    """Deleting an agent cannot orphan a derive run's version reference."""
    dataset = store.create_dataset("inputs", "", ["question"])
    agent = store.create_agent("subject")
    version = store.create_agent_version(agent.id, **agent_version_fields())
    run = store.create_run(RunKind.DERIVE, version.id, dataset.id, concurrency=1)

    with pytest.raises(ReferencedError) as exc:
        store.delete_agent(agent.id)

    assert exc.value.detail == {"run_count": 1, "run_ids": [run.id]}
    assert store.get_agent(agent.id).id == agent.id


def test_delete_agent_cascades_unreferenced_versions(store: Store) -> None:
    agent = store.create_agent("subject")
    first = store.create_agent_version(agent.id, **agent_version_fields(version_name="v1"))
    second = store.create_agent_version(agent.id, **agent_version_fields(version_name="v2"))

    store.delete_agent(agent.id)

    with pytest.raises(NotFoundError):
        store.get_agent(agent.id)
    with pytest.raises(NotFoundError):
        store.get_agent_version(first.id)
    with pytest.raises(NotFoundError):
        store.get_agent_version(second.id)


# -- Derivations -------------------------------------------------------------


def _agent_version_and_dataset(store: Store) -> tuple[str, str, list[DatasetRow]]:
    """Create one agent version and a two-row dataset for derivation tests."""
    dataset = store.create_dataset("inputs", "", ["question", "shared"])
    rows = store.add_rows(
        dataset.id,
        [{"question": "first", "shared": "input-1"}, {"question": "second", "shared": "input-2"}],
    )
    agent = store.create_agent("subject")
    version = store.create_agent_version(
        agent.id,
        **agent_version_fields(required_columns=["question", "shared"]),
    )
    return dataset.id, version.id, rows


def _response(row_id: str, text: str = "answer") -> dict:
    """Build the minimal saved response payload for one source row."""
    return {"row_id": row_id, "data": {"response": text}}


def test_save_derivation_allocates_contiguous_ordinals_per_dataset(
    store: Store,
) -> None:
    dataset_id, version_id, rows = _agent_version_and_dataset(store)

    saved = [
        store.save_derivation(
            dataset_id=dataset_id,
            agent_version_id=version_id,
            response_columns=["response"],
            responses=[_response(rows[0].id, str(ordinal))],
        )
        for ordinal in range(3)
    ]

    agent = store.get_agent_version(version_id).agent_id
    other_version = store.create_agent_version(agent, **agent_version_fields(version_name="v2"))
    other = store.save_derivation(
        dataset_id=dataset_id,
        agent_version_id=other_version.id,
        response_columns=["response"],
        responses=[_response(rows[0].id)],
    )

    assert [derivation.ordinal for derivation in saved] == [0, 1, 2]
    assert other.ordinal == 3


def test_save_derivation_empty_responses_raises_without_persisting(store: Store) -> None:
    dataset_id, version_id, _ = _agent_version_and_dataset(store)

    with pytest.raises(ContractError):
        store.save_derivation(
            dataset_id=dataset_id,
            agent_version_id=version_id,
            response_columns=["response"],
            responses=[],
        )

    assert store.list_derivations(dataset_id=dataset_id) == []


@pytest.mark.parametrize(
    ("response", "missing_key"),
    [({"data": {}}, "row_id"), ({"row_id": "row"}, "data")],
)
def test_save_derivation_requires_row_id_and_data(
    store: Store, response: dict, missing_key: str
) -> None:
    dataset_id, version_id, _ = _agent_version_and_dataset(store)

    with pytest.raises(ContractError, match=missing_key):
        store.save_derivation(
            dataset_id=dataset_id,
            agent_version_id=version_id,
            response_columns=["response"],
            responses=[response],
        )

    assert store.list_derivations(dataset_id=dataset_id) == []


@pytest.mark.parametrize(
    ("response", "invalid_value"),
    [({"row_id": 1, "data": {}}, "row_id"), ({"row_id": "row", "data": "answer"}, "data")],
)
def test_save_derivation_requires_typed_response_values(
    store: Store, response: dict, invalid_value: str
) -> None:
    """Reject payload values that cannot represent the persisted response contract."""
    dataset_id, version_id, _ = _agent_version_and_dataset(store)

    with pytest.raises(ContractError, match=invalid_value):
        store.save_derivation(
            dataset_id=dataset_id,
            agent_version_id=version_id,
            response_columns=["response"],
            responses=[response],
        )

    assert store.list_derivations(dataset_id=dataset_id) == []


def test_save_derivation_rolls_back_when_a_later_response_is_invalid(store: Store) -> None:
    """Keep the derivation and earlier responses atomic when later payload validation fails."""
    dataset_id, version_id, rows = _agent_version_and_dataset(store)

    with pytest.raises(ContractError, match="data"):
        store.save_derivation(
            dataset_id=dataset_id,
            agent_version_id=version_id,
            response_columns=["response"],
            responses=[_response(rows[0].id), {"row_id": rows[1].id}],
        )

    assert store.list_derivations(dataset_id=dataset_id) == []


def test_save_derivation_rejects_missing_dataset_row(store: Store) -> None:
    """Prevent responses from pointing at rows that cannot participate in the joined view."""
    dataset_id, version_id, _ = _agent_version_and_dataset(store)

    with pytest.raises(ContractError, match="missing-row"):
        store.save_derivation(
            dataset_id=dataset_id,
            agent_version_id=version_id,
            response_columns=["response"],
            responses=[_response("missing-row")],
        )

    assert store.list_derivations(dataset_id=dataset_id) == []


def test_save_derivation_rejects_row_from_another_dataset(store: Store) -> None:
    """Keep each response overlay bound to rows from its declared source dataset."""
    dataset_id, version_id, _ = _agent_version_and_dataset(store)
    other_dataset = store.create_dataset("other", "", ["question"])
    other_row = store.add_rows(other_dataset.id, [{"question": "other"}])[0]

    with pytest.raises(ContractError, match=other_row.id):
        store.save_derivation(
            dataset_id=dataset_id,
            agent_version_id=version_id,
            response_columns=["response"],
            responses=[_response(other_row.id)],
        )

    assert store.list_derivations(dataset_id=dataset_id) == []


def test_save_derivation_rejects_duplicate_row_ids(store: Store) -> None:
    """Report duplicate responses as a domain error before the unique constraint is reached."""
    dataset_id, version_id, rows = _agent_version_and_dataset(store)

    with pytest.raises(ContractError, match=rows[0].id):
        store.save_derivation(
            dataset_id=dataset_id,
            agent_version_id=version_id,
            response_columns=["response"],
            responses=[_response(rows[0].id, "first"), _response(rows[0].id, "second")],
        )

    assert store.list_derivations(dataset_id=dataset_id) == []


def test_derived_rows_joins_response_overlay_in_dataset_order(store: Store) -> None:
    dataset_id, version_id, rows = _agent_version_and_dataset(store)
    derivation = store.save_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response", "shared"],
        responses=[
            {
                "row_id": rows[1].id,
                "data": {"response": "second response", "shared": "response-2"},
                "latency_ms": 42,
                "usage": {"input_tokens": 12, "output_tokens": 4},
                "error": "partial failure",
            },
            {"row_id": rows[0].id, "data": {"response": "first response"}},
        ],
    )

    derived = store.derived_rows(derivation.id)

    assert [row.row_id for row in derived] == [rows[0].id, rows[1].id]
    assert derived[0].data == {
        "question": "first",
        "shared": "input-1",
        "response": "first response",
    }
    assert derived[1].data == {
        "question": "second",
        "shared": "response-2",
        "response": "second response",
    }
    assert derived[1].latency_ms == 42
    assert derived[1].error == "partial failure"
    assert derived[1].model_dump()["row_id"] == rows[1].id

    assert store.get_derivation(derivation.id).id == derivation.id
    assert store.get_derivation(derivation.id).response_columns == ["response", "shared"]
    responses = store.list_agent_responses(derivation.id)
    assert {response.dataset_row_id for response in responses} == {rows[0].id, rows[1].id}
    assert next(
        response for response in responses if response.dataset_row_id == rows[1].id
    ).usage == {
        "input_tokens": 12,
        "output_tokens": 4,
    }


def test_list_derivations_filters_by_dataset_and_agent_version(store: Store) -> None:
    first_dataset_id, version_id, first_rows = _agent_version_and_dataset(store)
    second_dataset = store.create_dataset("other", "", ["question"])
    second_row = store.add_rows(second_dataset.id, [{"question": "other"}])[0]
    first = store.save_derivation(
        dataset_id=first_dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
        responses=[_response(first_rows[0].id)],
    )
    second = store.save_derivation(
        dataset_id=second_dataset.id,
        agent_version_id=version_id,
        response_columns=["response"],
        responses=[_response(second_row.id)],
    )

    assert [
        derivation.id for derivation in store.list_derivations(dataset_id=first_dataset_id)
    ] == [first.id]
    assert [
        derivation.id for derivation in store.list_derivations(agent_version_id=version_id)
    ] == [
        first.id,
        second.id,
    ]


def test_staged_derivation_is_hidden_until_explicitly_included(store: Store) -> None:
    """Keep incomplete agent passes out of all ordinary derivation selection flows."""
    dataset_id, version_id, _ = _agent_version_and_dataset(store)

    staged = store.create_staged_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
    )

    assert staged.ordinal == 0
    assert store.derivation_state(staged.id) is DerivationState.STAGED
    assert store.list_derivations(dataset_id=dataset_id) == []
    assert [derivation.id for derivation in store.list_derivations(include_staged=True)] == [
        staged.id
    ]


def test_staged_derivations_do_not_consume_ordinals_when_discarded(store: Store) -> None:
    """Allocate derivation history positions only for accepted passes."""
    dataset_id, version_id, rows = _agent_version_and_dataset(store)
    first = store.save_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
        responses=[_response(rows[0].id, "first")],
    )
    discarded = store.create_staged_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
    )

    store.delete_derivation(discarded.id)
    third = store.save_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
        responses=[_response(rows[1].id, "third")],
    )

    assert first.ordinal == 0
    assert third.ordinal == 1
    assert store.derivation_state(third.id) is DerivationState.SAVED


def test_save_derivation_persists_saved_state_and_ignores_a_staged_ordinal(
    store: Store,
) -> None:
    """Trial saves have explicit state and never treat staged ordinal zero as allocated."""
    dataset_id, version_id, rows = _agent_version_and_dataset(store)
    staged = store.create_staged_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
    )

    saved = store.save_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
        responses=[_response(rows[0].id)],
    )

    assert staged.ordinal == 0
    assert saved.ordinal == 0
    with session_scope(store.engine) as session:
        status = session.exec(
            select(DerivationStatus).where(DerivationStatus.derivation_id == saved.id)
        ).one()
    assert status.state is DerivationState.SAVED


def test_saving_staged_derivations_in_any_order_allocates_contiguous_ordinals(store: Store) -> None:
    """Saving, not staging order, determines an accepted pass's ordinal."""
    dataset_id, version_id, _ = _agent_version_and_dataset(store)
    first_staged = store.create_staged_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
    )
    second_staged = store.create_staged_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
    )

    second_saved = store.save_staged_derivation(second_staged.id)
    first_saved = store.save_staged_derivation(first_staged.id)

    assert (second_saved.ordinal, first_saved.ordinal) == (0, 1)


def test_saving_a_staged_derivation_twice_raises(store: Store) -> None:
    """A saved derivation cannot be accepted again and receive a new ordinal."""
    dataset_id, version_id, _ = _agent_version_and_dataset(store)
    staged = store.create_staged_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
    )

    store.save_staged_derivation(staged.id)

    with pytest.raises(ContractError):
        store.save_staged_derivation(staged.id)


def test_add_agent_response_is_safe_for_concurrent_derivation_workers(store: Store) -> None:
    """Workers may stage independent row responses without sharing a database session."""
    dataset_id, version_id, rows = _agent_version_and_dataset(store)
    staged = store.create_staged_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
    )
    barrier = threading.Barrier(3)
    errors: list[Exception] = []

    def add_response(row_id: str) -> None:
        try:
            barrier.wait()
            store.add_agent_response(staged.id, _response(row_id, row_id))
        except Exception as exc:  # noqa: BLE001 - retain worker failures for the assertion below
            errors.append(exc)

    workers = [threading.Thread(target=add_response, args=(row.id,)) for row in rows]
    for worker in workers:
        worker.start()
    barrier.wait()
    for worker in workers:
        worker.join()

    assert errors == []
    assert {response.dataset_row_id for response in store.list_agent_responses(staged.id)} == {
        row.id for row in rows
    }


def test_add_agent_response_rejects_explicitly_saved_derivation(store: Store) -> None:
    """Accepted derivations are immutable evaluator inputs."""
    dataset_id, version_id, rows = _agent_version_and_dataset(store)
    staged = store.create_staged_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
    )
    store.save_staged_derivation(staged.id)

    with pytest.raises(ContractError):
        store.add_agent_response(staged.id, _response(rows[0].id))


def test_add_agent_response_rejects_legacy_saved_derivation(store: Store) -> None:
    """A missing status retains its legacy saved meaning for mutation checks."""
    dataset_id, version_id, rows = _agent_version_and_dataset(store)
    derivation = store.save_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
        responses=[_response(rows[0].id)],
    )
    with session_scope(store.engine) as session:
        status = session.exec(
            select(DerivationStatus).where(DerivationStatus.derivation_id == derivation.id)
        ).one()
        session.delete(status)

    with pytest.raises(ContractError):
        store.add_agent_response(derivation.id, _response(rows[1].id))


def test_delete_derivation_removes_its_responses_and_status(store: Store) -> None:
    """Discarding a staged pass removes every record that made its overlay visible."""
    dataset_id, version_id, rows = _agent_version_and_dataset(store)
    staged = store.create_staged_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
    )
    store.add_agent_response(staged.id, _response(rows[0].id))

    store.delete_derivation(staged.id)

    with pytest.raises(NotFoundError):
        store.get_derivation(staged.id)
    with session_scope(store.engine) as session:
        assert (
            session.exec(
                select(AgentResponse).where(AgentResponse.derivation_id == staged.id)
            ).first()
            is None
        )
        assert (
            session.exec(
                select(DerivationStatus).where(DerivationStatus.derivation_id == staged.id)
            ).first()
            is None
        )
        assert (
            session.exec(select(DatasetDerivation).where(DatasetDerivation.id == staged.id)).first()
            is None
        )


def test_delete_derivation_allows_its_filling_run_but_not_a_reading_run(store: Store) -> None:
    """An evaluator's recorded input remains immutable while an abandoned fill may disappear."""
    dataset_id, version_id, rows = _agent_version_and_dataset(store)
    fills_derivation = store.create_staged_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
    )
    fill_run = store.create_run(RunKind.DERIVE, version_id, dataset_id, concurrency=1)
    store.link_run_derivation(fill_run.id, fills_derivation.id, DerivationRole.FILLS)

    store.delete_derivation(fills_derivation.id)
    assert store.get_run_derivation(fill_run.id) is None

    reads_derivation = store.save_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
        responses=[_response(rows[1].id)],
    )
    evaluator_version_id, _ = _make_run_prereqs(store)
    read_run = store.create_run(RunKind.EVAL, evaluator_version_id, dataset_id, concurrency=1)
    store.link_run_derivation(read_run.id, reads_derivation.id, DerivationRole.READS)

    with pytest.raises(ReferencedError):
        store.delete_derivation(reads_derivation.id)
    assert store.get_derivation(reads_derivation.id).id == reads_derivation.id


def test_derivation_without_a_status_row_reads_as_saved(store: Store) -> None:
    """Pre-staging derivations retain their historical saved meaning after migration."""
    dataset_id, version_id, rows = _agent_version_and_dataset(store)
    derivation = store.save_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
        responses=[_response(rows[0].id)],
    )
    with session_scope(store.engine) as session:
        status = session.exec(
            select(DerivationStatus).where(DerivationStatus.derivation_id == derivation.id)
        ).one()
        session.delete(status)

    assert store.derivation_state(derivation.id) is DerivationState.SAVED


def test_run_derivation_links_enforce_the_role_implied_by_run_kind(store: Store) -> None:
    """A run cannot claim a derivation relationship that contradicts its execution mode."""
    dataset_id, agent_version_id, rows = _agent_version_and_dataset(store)
    derivation = store.save_derivation(
        dataset_id=dataset_id,
        agent_version_id=agent_version_id,
        response_columns=["response"],
        responses=[_response(rows[0].id)],
    )
    derive_run = store.create_run(RunKind.DERIVE, agent_version_id, dataset_id, concurrency=1)
    evaluator_version_id, _ = _make_run_prereqs(store)
    eval_run = store.create_run(RunKind.EVAL, evaluator_version_id, dataset_id, concurrency=1)

    with pytest.raises(ContractError):
        store.link_run_derivation(derive_run.id, derivation.id, DerivationRole.READS)
    with pytest.raises(ContractError):
        store.link_run_derivation(eval_run.id, derivation.id, DerivationRole.FILLS)

    link = store.link_run_derivation(eval_run.id, derivation.id, DerivationRole.READS)
    assert store.get_run_derivation(eval_run.id) == link
    assert store.get_run_derivation(derive_run.id) is None


def test_validation_run_cannot_link_a_derivation(store: Store) -> None:
    """Validation remains grounded on the base dataset contract."""
    dataset_id, agent_version_id, rows = _agent_version_and_dataset(store)
    derivation = store.save_derivation(
        dataset_id=dataset_id,
        agent_version_id=agent_version_id,
        response_columns=["response"],
        responses=[_response(rows[0].id)],
    )
    evaluator_version_id, _ = _make_run_prereqs(store)
    run = store.create_run(RunKind.VALIDATION, evaluator_version_id, dataset_id, concurrency=1)

    with pytest.raises(ContractError):
        store.link_run_derivation(run.id, derivation.id, DerivationRole.READS)


def test_run_derivation_link_requires_matching_dataset(store: Store) -> None:
    """A run can only consume an overlay of its own base dataset."""
    dataset_id, agent_version_id, rows = _agent_version_and_dataset(store)
    derivation = store.save_derivation(
        dataset_id=dataset_id,
        agent_version_id=agent_version_id,
        response_columns=["response"],
        responses=[_response(rows[0].id)],
    )
    other_dataset = store.create_dataset("other", "", ["question"])
    evaluator_version_id, _ = _make_run_prereqs(store)
    run = store.create_run(RunKind.EVAL, evaluator_version_id, other_dataset.id, concurrency=1)

    with pytest.raises(ContractError):
        store.link_run_derivation(run.id, derivation.id, DerivationRole.READS)


def test_derive_run_must_fill_staged_derivation_from_its_agent_version(store: Store) -> None:
    """A derive run cannot claim another agent's pass or an accepted pass."""
    dataset_id, agent_version_id, _ = _agent_version_and_dataset(store)
    agent = store.create_agent("other subject")
    other_version = store.create_agent_version(agent.id, **agent_version_fields())
    wrong_version = store.create_staged_derivation(
        dataset_id=dataset_id,
        agent_version_id=other_version.id,
        response_columns=["response"],
    )
    saved = store.create_staged_derivation(
        dataset_id=dataset_id,
        agent_version_id=agent_version_id,
        response_columns=["response"],
    )
    store.save_staged_derivation(saved.id)
    run = store.create_run(RunKind.DERIVE, agent_version_id, dataset_id, concurrency=1)

    with pytest.raises(ContractError):
        store.link_run_derivation(run.id, wrong_version.id, DerivationRole.FILLS)
    with pytest.raises(ContractError):
        store.link_run_derivation(run.id, saved.id, DerivationRole.FILLS)


def test_eval_run_must_read_saved_derivation(store: Store) -> None:
    """Evaluator runs cannot observe a pass while workers are still staging it."""
    dataset_id, agent_version_id, _ = _agent_version_and_dataset(store)
    staged = store.create_staged_derivation(
        dataset_id=dataset_id,
        agent_version_id=agent_version_id,
        response_columns=["response"],
    )
    evaluator_version_id, _ = _make_run_prereqs(store)
    run = store.create_run(RunKind.EVAL, evaluator_version_id, dataset_id, concurrency=1)

    with pytest.raises(ContractError):
        store.link_run_derivation(run.id, staged.id, DerivationRole.READS)


def test_run_derivation_link_is_singular(store: Store) -> None:
    """A run cannot acquire duplicate or competing derivation associations."""
    dataset_id, agent_version_id, rows = _agent_version_and_dataset(store)
    derivations = [
        store.save_derivation(
            dataset_id=dataset_id,
            agent_version_id=agent_version_id,
            response_columns=["response"],
            responses=[_response(rows[0].id, str(index))],
        )
        for index in range(2)
    ]
    evaluator_version_id, _ = _make_run_prereqs(store)
    run = store.create_run(RunKind.EVAL, evaluator_version_id, dataset_id, concurrency=1)
    store.link_run_derivation(run.id, derivations[0].id, DerivationRole.READS)

    with pytest.raises(ContractError):
        store.link_run_derivation(run.id, derivations[0].id, DerivationRole.READS)
    with pytest.raises(ContractError):
        store.link_run_derivation(run.id, derivations[1].id, DerivationRole.READS)


def test_derive_run_freezes_an_agent_version_not_an_evaluator_version(store: Store) -> None:
    """Run kind disambiguates the polymorphic version id before it is frozen."""
    dataset_id, agent_version_id, _ = _agent_version_and_dataset(store)
    evaluator_version_id, _ = _make_run_prereqs(store)

    run = store.create_run(RunKind.DERIVE, agent_version_id, dataset_id, concurrency=2)

    assert run.kind is RunKind.DERIVE
    assert store.get_agent_version(agent_version_id).frozen is True
    with pytest.raises(NotFoundError):
        store.create_run(RunKind.DERIVE, evaluator_version_id, dataset_id, concurrency=1)


def test_derived_rows_can_exclude_errored_responses_in_dataset_order(store: Store) -> None:
    """Runners can score only usable responses without changing the inspectable default view."""
    dataset_id, version_id, rows = _agent_version_and_dataset(store)
    derivation = store.save_derivation(
        dataset_id=dataset_id,
        agent_version_id=version_id,
        response_columns=["response"],
        responses=[
            {**_response(rows[1].id, "errored"), "error": "model failed"},
            _response(rows[0].id, "usable"),
        ],
    )

    assert [row.row_id for row in store.derived_rows(derivation.id)] == [rows[0].id, rows[1].id]
    assert [row.row_id for row in store.derived_rows(derivation.id, include_errors=False)] == [
        rows[0].id
    ]


# -- Datasets ----------------------------------------------------------------


def test_dataset_crud(store: Store) -> None:
    ds = store.create_dataset("d", "desc", ["question", "answer"])
    assert ds.columns == ["question", "answer"]

    assert store.get_dataset(ds.id).id == ds.id
    assert [d.id for d in store.list_datasets()] == [ds.id]

    store.delete_dataset(ds.id)
    assert store.list_datasets() == []
    with pytest.raises(NotFoundError):
        store.get_dataset(ds.id)


def test_get_dataset_missing_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.get_dataset("nope")


def test_add_rows_assigns_sequential_idx_across_calls(store: Store) -> None:
    ds = store.create_dataset("d", "", ["question"])
    first = store.add_rows(ds.id, [{"question": "a"}, {"question": "b"}])
    assert [r.idx for r in first] == [0, 1]

    second = store.add_rows(ds.id, [{"question": "c"}, {"question": "d"}, {"question": "e"}])
    assert [r.idx for r in second] == [2, 3, 4]

    rows = store.list_rows(ds.id)
    assert [r.idx for r in rows] == [0, 1, 2, 3, 4]
    assert [r.data["question"] for r in rows] == ["a", "b", "c", "d", "e"]


def test_add_rows_empty_first_call_starts_at_zero(store: Store) -> None:
    ds = store.create_dataset("d", "", ["question"])
    assert store.add_rows(ds.id, []) == []
    rows = store.add_rows(ds.id, [{"question": "a"}])
    assert [r.idx for r in rows] == [0]


def test_add_rows_missing_dataset_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.add_rows("nope", [{"question": "a"}])


# -- Label sets ----------------------------------------------------------


def test_create_and_get_label_set(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    created = store.create_label_set(
        dataset.id,
        name="quality",
        description="human review",
        kind=ScoreKind.CATEGORICAL,
        labels=[{"name": "good", "description": "meets the bar"}],
    )
    assert created.id
    assert created.dataset_id == dataset.id
    assert created.kind is ScoreKind.CATEGORICAL

    fetched = store.get_label_set(created.id)
    assert fetched.name == "quality"
    assert fetched.labels == [{"name": "good", "description": "meets the bar"}]


def test_create_label_set_rejects_invalid_shape(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    with pytest.raises(ContractError):
        store.create_label_set(
            dataset.id, name="bad", description="", kind=ScoreKind.CATEGORICAL, labels=None
        )


def test_list_label_sets_ordered_by_creation(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    first = store.create_label_set(
        dataset.id,
        name="a",
        description="",
        kind=ScoreKind.CATEGORICAL,
        labels=[{"name": "x", "description": "d"}],
    )
    second = store.create_label_set(
        dataset.id,
        name="b",
        description="",
        kind=ScoreKind.NUMERIC,
        minimum=0.0,
        maximum=1.0,
    )
    listed = store.list_label_sets(dataset.id)
    assert [ls.id for ls in listed] == [first.id, second.id]


def test_update_label_set_renames(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    created = store.create_label_set(
        dataset.id,
        name="a",
        description="",
        kind=ScoreKind.CATEGORICAL,
        labels=[{"name": "x", "description": "d"}],
    )
    updated = store.update_label_set(created.id, name="renamed", description="new desc")
    assert updated.name == "renamed"
    assert updated.description == "new desc"


def test_delete_label_set_removes_it(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    label_set = store.create_label_set(
        dataset.id,
        name="a",
        description="",
        kind=ScoreKind.CATEGORICAL,
        labels=[{"name": "x", "description": "d"}],
    )
    store.delete_label_set(label_set.id)
    with pytest.raises(NotFoundError):
        store.get_label_set(label_set.id)


def test_primary_label_set_returns_oldest(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    first = store.create_label_set(
        dataset.id,
        name="a",
        description="",
        kind=ScoreKind.CATEGORICAL,
        labels=[{"name": "x", "description": "d"}],
    )
    store.create_label_set(
        dataset.id,
        name="b",
        description="",
        kind=ScoreKind.NUMERIC,
        minimum=0.0,
        maximum=1.0,
    )
    assert store.primary_label_set(dataset.id).id == first.id


def test_primary_label_set_none_when_dataset_has_none(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    assert store.primary_label_set(dataset.id) is None


# -- Annotations ---------------------------------------------------------


def _categorical_label_set(store: Store, dataset_id: str) -> LabelSet:
    return store.create_label_set(
        dataset_id,
        name="quality",
        description="",
        kind=ScoreKind.CATEGORICAL,
        labels=[{"name": "good", "description": "d"}, {"name": "bad", "description": "d"}],
    )


def test_set_annotation_creates_then_updates_in_place(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}])
    label_set = _categorical_label_set(store, dataset.id)

    created = store.set_annotation(
        label_set.id,
        rows[0].id,
        labels=["good"],
        description="looks right",
        source=LabelSource.MANUAL,
    )
    assert created.labels == ["good"]
    assert created.description == "looks right"
    assert created.source is LabelSource.MANUAL

    updated = store.set_annotation(
        label_set.id, rows[0].id, labels=["good", "bad"], description="revised"
    )
    assert updated.id == created.id
    assert updated.labels == ["good", "bad"]
    assert updated.description == "revised"

    all_annotations = store.list_annotations_for_rows(label_set.id, [rows[0].id])
    assert len(all_annotations) == 1


def test_set_annotation_rejects_invalid_labels(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}])
    label_set = _categorical_label_set(store, dataset.id)
    with pytest.raises(ContractError):
        store.set_annotation(label_set.id, rows[0].id, labels=["unknown"])


def test_get_annotation_returns_none_when_absent(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}])
    label_set = _categorical_label_set(store, dataset.id)
    assert store.get_annotation(label_set.id, rows[0].id) is None


def test_clear_annotation_removes_it(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}])
    label_set = _categorical_label_set(store, dataset.id)
    store.set_annotation(label_set.id, rows[0].id, labels=["good"])
    store.clear_annotation(label_set.id, rows[0].id)
    assert store.get_annotation(label_set.id, rows[0].id) is None


def test_set_annotation_writes_suggested_fields_without_confirming(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}])
    label_set = _categorical_label_set(store, dataset.id)

    annotation = store.set_annotation(
        label_set.id,
        rows[0].id,
        suggested_labels=["good"],
        reasoning="looks right",
        source=LabelSource.GENERATED,
    )
    assert annotation.suggested_labels == ["good"]
    assert annotation.reasoning == "looks right"
    assert annotation.source is LabelSource.GENERATED
    # Confirmed fields are untouched by a suggestion-only call.
    assert annotation.labels == []
    assert annotation.value is None


def test_set_annotation_suggested_value_for_numeric(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}])
    label_set = store.create_label_set(
        dataset.id,
        name="score",
        description="",
        kind=ScoreKind.NUMERIC,
        minimum=0.0,
        maximum=1.0,
    )
    annotation = store.set_annotation(label_set.id, rows[0].id, suggested_value=0.7)
    assert annotation.suggested_value == 0.7
    assert annotation.value is None


def test_set_annotation_confirming_a_suggestion_is_a_separate_call(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}])
    label_set = _categorical_label_set(store, dataset.id)

    store.set_annotation(
        label_set.id, rows[0].id, suggested_labels=["good"], source=LabelSource.GENERATED
    )
    confirmed = store.set_annotation(
        label_set.id, rows[0].id, labels=["good"], source=LabelSource.ACCEPTED
    )
    assert confirmed.labels == ["good"]
    assert confirmed.suggested_labels == ["good"]  # untouched by the confirming call
    assert confirmed.source is LabelSource.ACCEPTED


def test_list_annotations_for_rows_filters_by_row_ids(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}, {"q": "2"}])
    label_set = _categorical_label_set(store, dataset.id)
    store.set_annotation(label_set.id, rows[0].id, labels=["good"])
    store.set_annotation(label_set.id, rows[1].id, labels=["bad"])
    only_first = store.list_annotations_for_rows(label_set.id, [rows[0].id])
    assert [a.dataset_row_id for a in only_first] == [rows[0].id]


def test_list_annotations_for_rows_empty_ids_returns_empty(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    label_set = _categorical_label_set(store, dataset.id)
    assert store.list_annotations_for_rows(label_set.id, []) == []


def test_accept_annotation_suggestion_categorical(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}])
    label_set = _categorical_label_set(store, dataset.id)
    store.set_annotation(
        label_set.id, rows[0].id, suggested_labels=["good"], source=LabelSource.GENERATED
    )

    accepted = store.accept_annotation_suggestion(label_set.id, rows[0].id)
    assert accepted.labels == ["good"]
    assert accepted.source is LabelSource.ACCEPTED
    assert accepted.suggested_labels == ["good"]  # the suggestion itself is preserved, not cleared


def test_accept_annotation_suggestion_numeric(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}])
    label_set = store.create_label_set(
        dataset.id,
        name="score",
        description="",
        kind=ScoreKind.NUMERIC,
        minimum=0.0,
        maximum=1.0,
    )
    store.set_annotation(
        label_set.id, rows[0].id, suggested_value=0.7, source=LabelSource.GENERATED
    )

    accepted = store.accept_annotation_suggestion(label_set.id, rows[0].id)
    assert accepted.value == 0.7
    assert accepted.source is LabelSource.ACCEPTED


def test_accept_annotation_suggestion_raises_when_no_annotation(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}])
    label_set = _categorical_label_set(store, dataset.id)
    with pytest.raises(ContractError, match="no suggested"):
        store.accept_annotation_suggestion(label_set.id, rows[0].id)


def test_accept_annotation_suggestion_raises_when_annotation_has_no_suggestion(
    store: Store,
) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}])
    label_set = _categorical_label_set(store, dataset.id)
    store.set_annotation(label_set.id, rows[0].id, labels=["good"], source=LabelSource.MANUAL)
    with pytest.raises(ContractError, match="no suggested"):
        store.accept_annotation_suggestion(label_set.id, rows[0].id)


def test_annotation_progress_counts_annotated_and_total(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}, {"q": "2"}, {"q": "3"}])
    label_set = _categorical_label_set(store, dataset.id)
    store.set_annotation(label_set.id, rows[0].id, labels=["good"])
    annotated, total = store.annotation_progress(label_set.id)
    assert (annotated, total) == (1, 3)


def test_delete_label_set_cascades_annotations(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}])
    label_set = _categorical_label_set(store, dataset.id)
    store.set_annotation(label_set.id, rows[0].id, labels=["good"])
    store.delete_label_set(label_set.id)
    with pytest.raises(NotFoundError):
        store.get_label_set(label_set.id)
    assert store.get_annotation(label_set.id, rows[0].id) is None


# -- Runs --------------------------------------------------------------------


def _make_run_prereqs(store: Store) -> tuple[str, str]:
    """Create an evaluator+version and a dataset, returning (version_id, dataset_id)."""
    evaluator = store.create_evaluator("e")
    version = store.create_version(evaluator.id, **version_fields())
    ds = store.create_dataset("d", "", ["question"])
    return version.id, ds.id


def test_create_run_freezes_version(store: Store) -> None:
    version_id, dataset_id = _make_run_prereqs(store)
    assert store.get_version(version_id).frozen is False

    run = store.create_run(RunKind.EVAL, version_id, dataset_id, concurrency=4)
    assert run.status is RunStatus.PENDING
    assert run.concurrency == 4
    assert run.kind is RunKind.EVAL
    assert store.get_version(version_id).frozen is True


def test_create_run_missing_version_raises(store: Store) -> None:
    _, dataset_id = _make_run_prereqs(store)
    with pytest.raises(NotFoundError):
        store.create_run(RunKind.EVAL, "nope", dataset_id, concurrency=1)


def test_create_run_missing_dataset_raises(store: Store) -> None:
    version_id, _ = _make_run_prereqs(store)
    with pytest.raises(NotFoundError):
        store.create_run(RunKind.EVAL, version_id, "nope", concurrency=1)
    # The version must not have been frozen by the failed transaction.
    assert store.get_version(version_id).frozen is False


def test_run_status_and_cancel(store: Store) -> None:
    version_id, dataset_id = _make_run_prereqs(store)
    run = store.create_run(RunKind.VALIDATION, version_id, dataset_id, concurrency=2)

    updated = store.update_run_status(run.id, RunStatus.RUNNING)
    assert updated.status is RunStatus.RUNNING

    finished = store.update_run_status(
        run.id, RunStatus.COMPLETED, metrics={"agreement": 0.9}, error=None
    )
    assert finished.status is RunStatus.COMPLETED
    assert finished.metrics == {"agreement": 0.9}

    cancelled = store.request_cancel(run.id)
    assert cancelled.cancel_requested is True
    assert store.get_run(run.id).cancel_requested is True


def test_update_run_status_missing_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.update_run_status("nope", RunStatus.RUNNING)


def test_get_run_missing_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.get_run("nope")


def test_list_runs_filters(store: Store) -> None:
    version_id, dataset_id = _make_run_prereqs(store)
    other_version, other_dataset = _make_run_prereqs(store)

    r1 = store.create_run(RunKind.EVAL, version_id, dataset_id, concurrency=1)
    r2 = store.create_run(RunKind.EVAL, other_version, other_dataset, concurrency=1)

    assert {r.id for r in store.list_runs()} == {r1.id, r2.id}
    assert [r.id for r in store.list_runs(version_id=version_id)] == [r1.id]
    assert [r.id for r in store.list_runs(dataset_id=other_dataset)] == [r2.id]
    assert store.list_runs(version_id=version_id, dataset_id=other_dataset) == []


def test_results_crud_and_failed_row_ids(store: Store) -> None:
    version_id, dataset_id = _make_run_prereqs(store)
    run = store.create_run(RunKind.EVAL, version_id, dataset_id, concurrency=1)

    ok = store.add_result(
        run.id, row_id="row-ok", output={"verdict": "pass"}, score_value="pass", error=None
    )
    assert isinstance(ok, RunResult)
    store.add_result(run.id, row_id="row-bad", error="boom")

    results = store.list_results(run.id)
    assert {r.row_id for r in results} == {"row-ok", "row-bad"}

    assert store.failed_result_row_ids(run.id) == ["row-bad"]


def test_add_result_missing_run_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.add_result("nope", row_id="r")


# -- Cascade deletes ---------------------------------------------------------


def test_delete_evaluator_cascades_versions(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    v1 = store.create_version(evaluator.id, **version_fields(version_name="v1"))
    v2 = store.create_version(evaluator.id, **version_fields(version_name="v2"))

    store.delete_evaluator(evaluator.id)

    assert store.list_versions(evaluator.id) == []
    for vid in (v1.id, v2.id):
        with pytest.raises(NotFoundError):
            store.get_version(vid)
    # No orphan version rows anywhere.
    with session_scope(store.engine) as session:
        from sqlmodel import select

        assert session.exec(select(EvaluatorVersion)).all() == []


def test_delete_dataset_cascades_rows(store: Store) -> None:
    ds = store.create_dataset("d", "", ["question"])
    store.add_rows(ds.id, [{"question": "a"}, {"question": "b"}])

    store.delete_dataset(ds.id)

    assert store.list_rows(ds.id) == []
    with session_scope(store.engine) as session:
        from sqlmodel import select

        assert session.exec(select(DatasetRow)).all() == []


def test_delete_row_cascades_annotations(store: Store) -> None:
    dataset = store.create_dataset("ds", "", ["q"])
    rows = store.add_rows(dataset.id, [{"q": "1"}, {"q": "2"}])
    label_set = _categorical_label_set(store, dataset.id)
    store.set_annotation(label_set.id, rows[0].id, labels=["good"])
    store.set_annotation(label_set.id, rows[1].id, labels=["bad"])

    store.delete_row(rows[0].id)

    assert store.get_annotation(label_set.id, rows[0].id) is None
    annotated, total = store.annotation_progress(label_set.id)
    assert (annotated, total) == (1, 1)
    # Verify the other row's annotation still exists
    assert store.get_annotation(label_set.id, rows[1].id) is not None


def test_delete_dataset_cascades_label_sets_and_annotations(store: Store) -> None:
    ds = store.create_dataset("d", "", ["question"])
    rows = store.add_rows(ds.id, [{"question": "a"}])
    label_set = _categorical_label_set(store, ds.id)
    store.set_annotation(label_set.id, rows[0].id, labels=["good"])

    store.delete_dataset(ds.id)

    with pytest.raises(NotFoundError):
        store.get_label_set(label_set.id)
    assert store.get_annotation(label_set.id, rows[0].id) is None


# -- Cross-thread access (WAL / check_same_thread=False) ---------------------


def test_engine_is_usable_across_threads(store: Store) -> None:
    evaluator = store.create_evaluator("threaded")
    results: list[str] = []
    errors: list[Exception] = []

    def worker() -> None:
        try:
            results.append(store.get_evaluator(evaluator.id).name)
        except Exception as exc:  # noqa: BLE001 - recorded for the assertion below
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()

    assert errors == []
    assert results == ["threaded"]


# -- Manual authoring: update_evaluator --------------------------------------


def test_update_evaluator_changes_name_and_description(store: Store) -> None:
    evaluator = store.create_evaluator("old", "old desc")
    updated = store.update_evaluator(evaluator.id, name="new", description="new desc")
    assert updated.name == "new"
    assert updated.description == "new desc"
    reloaded = store.get_evaluator(evaluator.id)
    assert reloaded.name == "new"
    assert reloaded.description == "new desc"


def test_update_evaluator_missing_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.update_evaluator("nope", name="x")


# -- Manual authoring: delete_version ----------------------------------------


def _run_referencing_version(store: Store, version_id: str, dataset_id: str) -> Run:
    """Create a run against ``version_id``/``dataset_id`` and return it."""
    return store.create_run(RunKind.EVAL, version_id, dataset_id, concurrency=1)


def test_delete_version_non_active_leaves_pointer(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    v1 = store.create_version(evaluator.id, **version_fields(version_name="v1"))
    v2 = store.create_version(evaluator.id, **version_fields(version_name="v2"))
    # v2 is active; deleting the non-active v1 must not move the pointer.
    store.delete_version(v1.id)
    assert store.get_evaluator(evaluator.id).active_version_id == v2.id
    with pytest.raises(NotFoundError):
        store.get_version(v1.id)


def test_delete_version_active_repoints_to_newest_survivor(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    store.create_version(evaluator.id, **version_fields(version_name="v1"))
    v2 = store.create_version(evaluator.id, **version_fields(version_name="v2"))
    v3 = store.create_version(evaluator.id, **version_fields(version_name="v3"))
    assert store.get_evaluator(evaluator.id).active_version_id == v3.id
    store.delete_version(v3.id)
    assert store.get_evaluator(evaluator.id).active_version_id == v2.id


def test_delete_version_only_version_clears_pointer(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    v1 = store.create_version(evaluator.id, **version_fields())
    assert store.get_evaluator(evaluator.id).active_version_id == v1.id
    store.delete_version(v1.id)
    assert store.get_evaluator(evaluator.id).active_version_id is None
    assert store.list_versions(evaluator.id) == []


def test_delete_version_frozen_succeeds(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    v1 = store.create_version(evaluator.id, **version_fields())
    store.freeze_version(v1.id)
    store.delete_version(v1.id)
    with pytest.raises(NotFoundError):
        store.get_version(v1.id)


def test_delete_version_missing_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.delete_version("nope")


def test_delete_version_referenced_by_run_raises(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    version = store.create_version(evaluator.id, **version_fields())
    ds = store.create_dataset("d", "", ["question"])
    run = _run_referencing_version(store, version.id, ds.id)

    with pytest.raises(ReferencedError) as exc:
        store.delete_version(version.id)
    assert exc.value.detail["run_count"] == 1
    assert run.id in exc.value.detail["run_ids"]
    # The version must still exist after the blocked delete.
    assert store.get_version(version.id).id == version.id


# -- Manual authoring: delete_evaluator / delete_dataset reference checks -----


def test_delete_evaluator_referenced_by_run_raises(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    version = store.create_version(evaluator.id, **version_fields())
    ds = store.create_dataset("d", "", ["question"])
    run = _run_referencing_version(store, version.id, ds.id)

    with pytest.raises(ReferencedError) as exc:
        store.delete_evaluator(evaluator.id)
    assert exc.value.detail["run_count"] == 1
    assert run.id in exc.value.detail["run_ids"]
    # Blocked, not cascaded: the evaluator and its version survive.
    assert store.get_evaluator(evaluator.id).id == evaluator.id
    assert store.get_version(version.id).id == version.id


def test_delete_dataset_referenced_by_run_raises(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    version = store.create_version(evaluator.id, **version_fields())
    ds = store.create_dataset("d", "", ["question"])
    run = _run_referencing_version(store, version.id, ds.id)

    with pytest.raises(ReferencedError) as exc:
        store.delete_dataset(ds.id)
    assert exc.value.detail["run_count"] == 1
    assert run.id in exc.value.detail["run_ids"]
    assert store.get_dataset(ds.id).id == ds.id


# -- Manual authoring: runs_for_versions / runs_for_dataset ------------------


def test_runs_for_versions_returns_matching_runs(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    version = store.create_version(evaluator.id, **version_fields())
    ds = store.create_dataset("d", "", ["question"])
    run = _run_referencing_version(store, version.id, ds.id)

    assert [r.id for r in store.runs_for_versions([version.id])] == [run.id]
    assert store.runs_for_versions(["other"]) == []
    assert store.runs_for_versions([]) == []


def test_runs_for_dataset_returns_matching_runs(store: Store) -> None:
    evaluator = store.create_evaluator("e")
    version = store.create_version(evaluator.id, **version_fields())
    ds = store.create_dataset("d", "", ["question"])
    run = _run_referencing_version(store, version.id, ds.id)

    assert [r.id for r in store.runs_for_dataset(ds.id)] == [run.id]
    assert store.runs_for_dataset("other") == []


# -- Manual authoring: update_dataset shape migration ------------------------


def _dataset_with_rows(store: Store) -> tuple[str, list[DatasetRow]]:
    """A two-column dataset with three rows carrying data for both columns."""
    ds = store.create_dataset("d", "", ["question", "answer"])
    rows = store.add_rows(
        ds.id,
        [
            {"question": "q1", "answer": "a1"},
            {"question": "q2", "answer": "a2"},
            {"question": "q3", "answer": "a3"},
        ],
    )
    return ds.id, rows


def test_update_dataset_all_none_is_noop(store: Store) -> None:
    ds_id, _ = _dataset_with_rows(store)
    result = store.update_dataset(ds_id)
    assert result.columns == ["question", "answer"]
    rows = store.list_rows(ds_id)
    assert [set(r.data) for r in rows] == [{"question", "answer"}] * 3


def test_update_dataset_name_and_description(store: Store) -> None:
    ds_id, _ = _dataset_with_rows(store)
    result = store.update_dataset(ds_id, name="renamed", description="new")
    assert result.name == "renamed"
    assert result.description == "new"
    reloaded = store.get_dataset(ds_id)
    assert reloaded.name == "renamed"
    assert reloaded.description == "new"


def test_update_dataset_rename_column_rewrites_row_data(store: Store) -> None:
    ds_id, _ = _dataset_with_rows(store)
    result = store.update_dataset(ds_id, column_renames={"question": "prompt"})
    assert result.columns == ["prompt", "answer"]
    rows = store.list_rows(ds_id)
    for row in rows:
        assert "question" not in row.data
        assert set(row.data) == {"prompt", "answer"}
    assert [r.data["prompt"] for r in rows] == ["q1", "q2", "q3"]


def test_update_dataset_add_column_backfills_none(store: Store) -> None:
    ds_id, _ = _dataset_with_rows(store)
    result = store.update_dataset(ds_id, columns=["question", "answer", "context"])
    assert result.columns == ["question", "answer", "context"]
    for row in store.list_rows(ds_id):
        assert row.data["context"] is None


def test_update_dataset_remove_column_drops_key(store: Store) -> None:
    ds_id, _ = _dataset_with_rows(store)
    result = store.update_dataset(ds_id, columns=["question"])
    assert result.columns == ["question"]
    for row in store.list_rows(ds_id):
        assert set(row.data) == {"question"}


def test_update_dataset_unknown_rename_key_raises(store: Store) -> None:
    ds_id, _ = _dataset_with_rows(store)
    with pytest.raises(ContractError):
        store.update_dataset(ds_id, column_renames={"nonexistent": "x"})
    # Nothing changed.
    assert store.get_dataset(ds_id).columns == ["question", "answer"]


def test_update_dataset_missing_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.update_dataset("nope", name="x")


# -- Manual authoring: delete_row --------------------------------------------


def test_delete_row_removes_one_leaves_rest(store: Store) -> None:
    ds_id, rows = _dataset_with_rows(store)
    store.delete_row(rows[1].id)
    remaining = store.list_rows(ds_id)
    assert [r.id for r in remaining] == [rows[0].id, rows[2].id]
    with pytest.raises(NotFoundError):
        store.get_row(rows[1].id)


def test_delete_row_missing_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.delete_row("nope")


# -- Manual authoring: additional interaction coverage -----------------------


def test_update_dataset_columns_and_renames_together(store: Store) -> None:
    """When both are given, renames apply, then rows are pruned to the final columns."""
    ds_id, _ = _dataset_with_rows(store)
    result = store.update_dataset(
        ds_id,
        columns=["prompt", "context"],
        column_renames={"question": "prompt"},
    )
    assert result.columns == ["prompt", "context"]
    rows = store.list_rows(ds_id)
    assert [r.data["prompt"] for r in rows] == ["q1", "q2", "q3"]
    for row in rows:
        assert set(row.data) == {"prompt", "context"}
        assert row.data["context"] is None
        assert "question" not in row.data
        assert "answer" not in row.data


def test_delete_version_referenced_leaves_active_pointer(store: Store) -> None:
    """A blocked version delete must not disturb the active pointer."""
    evaluator = store.create_evaluator("e")
    v1 = store.create_version(evaluator.id, **version_fields(version_name="v1"))
    v2 = store.create_version(evaluator.id, **version_fields(version_name="v2"))
    ds = store.create_dataset("d", "", ["question"])
    _run_referencing_version(store, v2.id, ds.id)

    with pytest.raises(ReferencedError):
        store.delete_version(v2.id)
    assert store.get_version(v1.id).id == v1.id
    assert store.get_evaluator(evaluator.id).active_version_id == v2.id


# -- Generation settings ------------------------------------------------------


def test_generation_absent_for_a_dataset_that_was_never_generated(store: Store) -> None:
    dataset = store.create_dataset(name="uploaded", description="", columns=["a"])

    assert store.get_generation(dataset.id) is None


def test_set_generation_round_trips_every_field(store: Store) -> None:
    dataset = store.create_dataset(name="gen", description="", columns=["a"])

    store.set_generation(
        dataset.id,
        count=7,
        instructions="be subtle",
        column_notes={"a": "a prompt"},
        label_mix={"pass": 0.5, "fail": 0.5},
        label_guidance="partial is fail",
        include_labels=True,
        source_version_id="v1",
    )

    stored = store.get_generation(dataset.id)
    assert stored is not None
    assert stored.count == 7
    assert stored.instructions == "be subtle"
    assert stored.column_notes == {"a": "a prompt"}
    assert stored.label_mix == {"pass": 0.5, "fail": 0.5}
    assert stored.label_guidance == "partial is fail"
    assert stored.include_labels is True
    assert stored.source_version_id == "v1"


def test_set_generation_replaces_rather_than_accumulates(store: Store) -> None:
    # The settings describe the most recent ask, which is what a form repopulates from.
    dataset = store.create_dataset(name="gen", description="", columns=["a"])

    store.set_generation(dataset.id, count=5, instructions="first")
    store.set_generation(dataset.id, count=9, instructions="second")

    stored = store.get_generation(dataset.id)
    assert stored is not None
    assert stored.count == 9
    assert stored.instructions == "second"


def test_get_generation_raises_for_a_missing_dataset(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.get_generation("nope")


def test_deleting_a_dataset_removes_its_generation_record(store: Store) -> None:
    dataset = store.create_dataset(name="gen", description="", columns=["a"])
    store.set_generation(dataset.id, count=3)

    store.delete_dataset(dataset.id)

    with pytest.raises(NotFoundError):
        store.get_generation(dataset.id)


def test_init_db_adds_the_generation_table_to_an_existing_database(tmp_path, make_engine) -> None:
    """A database written before ``DatasetGeneration`` existed gains it on the next start.

    This is why the settings live in their own table: ``init_db`` is a bare ``create_all``,
    which creates missing tables but never missing columns. Extra fields on ``Dataset``
    would leave an existing database raising ``no such column`` on every dataset query.
    """
    engine = make_engine(tmp_path / "existing.db")
    init_db(engine)
    store = Store(engine)
    dataset = store.create_dataset(name="from-before", description="d", columns=["a"])
    store.add_rows(dataset.id, [{"a": "1"}])

    # Simulate the older schema: the table simply is not there.
    DatasetGeneration.__table__.drop(engine)

    init_db(engine)

    # Existing data is untouched, and the new table is usable.
    assert store.get_dataset(dataset.id).name == "from-before"
    assert len(store.list_rows(dataset.id)) == 1
    assert store.get_generation(dataset.id) is None
    store.set_generation(dataset.id, count=4, instructions="works")
    assert store.get_generation(dataset.id).count == 4


# -- Experiment runs -----------------------------------------------------------


def test_init_db_adds_the_experiment_run_table_to_an_existing_database(
    tmp_path, make_engine
) -> None:
    """A database written before ``ExperimentRun`` existed gains it on the next start.

    ``ExperimentRun`` is a separate table rather than a ``Run`` column precisely because
    ``init_db`` is a bare ``create_all``: it adds missing tables but never missing columns,
    so a new table reaches an existing database while a new ``Run`` field would not.
    """
    engine = make_engine(tmp_path / "existing.db")
    init_db(engine)
    store = Store(engine)
    version_id, dataset_id = _make_run_prereqs(store)
    run = store.create_run(RunKind.EVAL, version_id, dataset_id, concurrency=1)

    # Simulate the older schema: the table simply is not there.
    ExperimentRun.__table__.drop(engine)

    init_db(engine)

    # Existing data is untouched, and the new table is usable.
    assert store.get_run(run.id).id == run.id
    assert store.get_experiment(run.id) is None
    store.set_experiment(run.id, experiment_name="exp1", case_count=2)
    assert store.get_experiment(run.id).experiment_name == "exp1"


def test_experiment_absent_for_a_run_with_no_row(store: Store) -> None:
    version_id, dataset_id = _make_run_prereqs(store)
    run = store.create_run(RunKind.EVAL, version_id, dataset_id, concurrency=1)

    assert store.get_experiment(run.id) is None


def test_set_experiment_then_get_experiment_round_trips(store: Store) -> None:
    version_id, dataset_id = _make_run_prereqs(store)
    run = store.create_run(RunKind.EVAL, version_id, dataset_id, concurrency=1)

    store.set_experiment(run.id, experiment_name="nightly-eval", case_count=42)

    stored = store.get_experiment(run.id)
    assert stored is not None
    assert stored.run_id == run.id
    assert stored.experiment_name == "nightly-eval"
    assert stored.case_count == 42


def test_set_experiment_replaces_rather_than_accumulates(store: Store) -> None:
    """A second ``set_experiment`` call replaces the row rather than adding a second one."""
    version_id, dataset_id = _make_run_prereqs(store)
    run = store.create_run(RunKind.EVAL, version_id, dataset_id, concurrency=1)

    store.set_experiment(run.id, experiment_name="exp1", case_count=1)
    store.set_experiment(run.id, experiment_name="exp2", case_count=2)

    stored = store.get_experiment(run.id)
    assert stored.experiment_name == "exp2"
    assert stored.case_count == 2

    with session_scope(store.engine) as session:
        rows = session.exec(select(ExperimentRun).where(ExperimentRun.run_id == run.id)).all()
        assert len(rows) == 1


def test_get_experiment_missing_run_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.get_experiment("nope")


def test_set_experiment_missing_run_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.set_experiment("nope", experiment_name="exp1", case_count=1)


def test_request_cancel_works_for_a_run_with_no_experiment_row(store: Store) -> None:
    version_id, dataset_id = _make_run_prereqs(store)
    run = store.create_run(RunKind.EVAL, version_id, dataset_id, concurrency=1)

    cancelled = store.request_cancel(run.id)

    assert cancelled.cancel_requested is True
    assert store.get_run(run.id).cancel_requested is True


def test_request_cancel_raises_for_an_experiment_run(store: Store) -> None:
    version_id, dataset_id = _make_run_prereqs(store)
    run = store.create_run(RunKind.EVAL, version_id, dataset_id, concurrency=1)
    store.set_experiment(run.id, experiment_name="exp1", case_count=5)

    with pytest.raises(ContractError) as excinfo:
        store.request_cancel(run.id)

    message = str(excinfo.value).lower()
    assert "experiment" in message
    assert "cannot be cancelled" in message
    # Cancellation must not have been flagged despite the raised error.
    assert store.get_run(run.id).cancel_requested is False


def test_logfire_pull_round_trips_and_is_removed_with_dataset(store: Store) -> None:
    dataset = store.create_dataset(name="pulled", description="", columns=["span_id"])
    stored = store.set_logfire_pull(
        dataset.id,
        sql="SELECT span_id FROM records",
        sample_n=5,
        seed=7,
        min_timestamp=None,
        max_timestamp=None,
        label_column=None,
    )
    assert stored.sql == "SELECT span_id FROM records"
    assert store.get_logfire_pull(dataset.id).seed == 7

    store.delete_dataset(dataset.id)
    with pytest.raises(NotFoundError):
        store.get_logfire_pull(dataset.id)


def test_init_db_adds_the_logfire_pull_table_to_an_existing_database(tmp_path, make_engine) -> None:
    engine = make_engine(tmp_path / "existing.db")
    init_db(engine)
    store = Store(engine)
    dataset = store.create_dataset(name="from-before", description="", columns=["a"])
    DatasetLogfirePull.__table__.drop(engine)
    init_db(engine)
    store.set_logfire_pull(dataset.id, sql="SELECT 1", sample_n=1, seed=1)
    assert store.get_logfire_pull(dataset.id).sql == "SELECT 1"


# -- Agent prompt sync links ---------------------------------------------------
#
# Cursor shape used by these tests: ``field_updates`` maps a template key
# (``"instructions"`` / ``"input_template"``) to a dict that may carry ``base_text`` and/or
# ``remote_version``. ``expected_local_texts`` maps the same keys to the current local text.
# The link stores ``agent_version_id`` (no foreign key) plus ``<key>_base_text``,
# ``<key>_remote_version`` and ``<key>_variable_name`` columns.

LINK_KWARGS: dict[str, object] = {
    "key_fingerprint": "fp-1",
    "instructions_variable_name": "valcore_agent_x_instructions",
    "input_template_variable_name": "valcore_agent_x_input_template",
    "instructions_remote_version": 4,
    "input_template_remote_version": 2,
    "instructions_base_text": "You are a helpful assistant.",
    "input_template_base_text": "Answer {question}.",
}

LOCAL_TEXTS: dict[str, str] = {
    "instructions": "You are a helpful assistant.",
    "input_template": "Answer {question}.",
}


def _linked_agent(store: Store, **link_overrides: object):
    """Create an agent with one version and a sync link; return (agent, version, link)."""
    agent = store.create_agent("subject")
    version = store.create_agent_version(agent.id, **agent_version_fields())
    link = store.create_agent_prompt_sync_link(
        agent.id,
        expected_active_version_id=version.id,
        expected_local_texts=dict(LOCAL_TEXTS),
        **{**LINK_KWARGS, **link_overrides},
    )
    return agent, version, link


def _sync_link_id(store: Store, agent_id: str) -> str:
    """Return the current link ID, or a stale ID for missing-link error tests."""
    link = store.get_agent_prompt_sync_link(agent_id)
    return link.id if link is not None else "missing-link"


def test_get_agent_prompt_sync_link_absent_returns_none(store: Store) -> None:
    agent = store.create_agent("subject")

    assert store.get_agent_prompt_sync_link(agent.id) is None


def test_create_agent_prompt_sync_link_persists_cursor(store: Store) -> None:
    agent, version, link = _linked_agent(store)

    assert isinstance(link, AgentPromptSyncLink)
    assert link.agent_id == agent.id
    assert link.agent_version_id == version.id
    assert link.key_fingerprint == "fp-1"
    assert link.instructions_variable_name == "valcore_agent_x_instructions"
    assert link.input_template_variable_name == "valcore_agent_x_input_template"
    assert link.instructions_remote_version == 4
    assert link.input_template_remote_version == 2
    assert link.instructions_base_text == "You are a helpful assistant."
    assert link.input_template_base_text == "Answer {question}."
    assert link.generation == 0

    stored = store.get_agent_prompt_sync_link(agent.id)
    assert stored is not None
    assert stored.id == link.id
    assert stored.generation == 0
    # No new local version is created for a local-initial link.
    assert [v.id for v in store.list_agent_versions(agent.id)] == [version.id]


def test_create_agent_prompt_sync_link_allows_missing_remote_versions(store: Store) -> None:
    _, _, link = _linked_agent(
        store, instructions_remote_version=None, input_template_remote_version=None
    )

    assert link.instructions_remote_version is None
    assert link.input_template_remote_version is None


def test_create_agent_prompt_sync_link_unknown_agent_raises(store: Store) -> None:
    with pytest.raises(NotFoundError):
        store.create_agent_prompt_sync_link(
            "nope",
            expected_active_version_id=None,
            expected_local_texts=dict(LOCAL_TEXTS),
            **LINK_KWARGS,
        )


def test_create_agent_prompt_sync_link_is_unique_per_agent(store: Store) -> None:
    agent, version, first = _linked_agent(store)

    with pytest.raises(SyncConflictError):
        store.create_agent_prompt_sync_link(
            agent.id,
            expected_active_version_id=version.id,
            expected_local_texts=dict(LOCAL_TEXTS),
            **{**LINK_KWARGS, "key_fingerprint": "other"},
        )

    stored = store.get_agent_prompt_sync_link(agent.id)
    assert stored is not None
    assert stored.id == first.id
    assert stored.key_fingerprint == "fp-1"


def test_create_agent_prompt_sync_link_rejects_stale_active_version(store: Store) -> None:
    agent = store.create_agent("subject")
    first = store.create_agent_version(agent.id, **agent_version_fields(version_name="v1"))
    store.create_agent_version(agent.id, **agent_version_fields(version_name="v2"))

    with pytest.raises(SyncConflictError):
        store.create_agent_prompt_sync_link(
            agent.id,
            expected_active_version_id=first.id,
            expected_local_texts=dict(LOCAL_TEXTS),
            **LINK_KWARGS,
        )

    assert store.get_agent_prompt_sync_link(agent.id) is None


@pytest.mark.parametrize("stale_key", ["instructions", "input_template"])
def test_create_agent_prompt_sync_link_rejects_stale_local_text_on_same_version(
    store: Store, stale_key: str
) -> None:
    agent = store.create_agent("subject")
    version = store.create_agent_version(agent.id, **agent_version_fields())
    # An unfrozen version can be edited in place without changing its ID.
    store.update_agent_version(
        version.id,
        spec={"instructions": "Edited instructions."},
        prompt_template="Edited {question}.",
    )

    with pytest.raises(SyncConflictError):
        store.create_agent_prompt_sync_link(
            agent.id,
            expected_active_version_id=version.id,
            expected_local_texts={
                "instructions": "Edited instructions.",
                "input_template": "Edited {question}.",
                stale_key: LOCAL_TEXTS[stale_key],
            },
            **LINK_KWARGS,
        )

    assert store.get_agent_prompt_sync_link(agent.id) is None


def test_create_agent_prompt_sync_link_with_initial_version_creates_and_activates_it(
    store: Store,
) -> None:
    agent = store.create_agent("subject")
    original = store.create_agent_version(agent.id, **agent_version_fields())

    link = store.create_agent_prompt_sync_link(
        agent.id,
        expected_active_version_id=original.id,
        expected_local_texts=dict(LOCAL_TEXTS),
        initial_version_fields=agent_version_fields(
            version_name="from-logfire",
            spec={"instructions": "Remote instructions."},
            prompt_template="Remote {question}.",
        ),
        **{
            **LINK_KWARGS,
            "instructions_base_text": "Remote instructions.",
            "input_template_base_text": "Remote {question}.",
        },
    )

    versions = store.list_agent_versions(agent.id)
    assert len(versions) == 2
    created = versions[-1]
    assert created.id != original.id
    assert created.spec == {"instructions": "Remote instructions."}
    assert created.prompt_template == "Remote {question}."
    assert store.get_agent(agent.id).active_version_id == created.id
    # The cursor points at the pulled version, and the original stays untouched.
    assert link.agent_version_id == created.id
    assert store.get_agent_version(original.id).prompt_template == "Answer {question}."


def test_create_agent_prompt_sync_link_invalid_initial_version_leaves_neither(
    store: Store,
) -> None:
    """A first-link remote failure leaves neither link nor version."""
    agent = store.create_agent("subject")
    original = store.create_agent_version(agent.id, **agent_version_fields())

    with pytest.raises(ConfigError):
        store.create_agent_prompt_sync_link(
            agent.id,
            expected_active_version_id=original.id,
            expected_local_texts=dict(LOCAL_TEXTS),
            initial_version_fields=agent_version_fields(
                version_name="bad", prompt_template="Answer {missing}."
            ),
            **LINK_KWARGS,
        )

    assert store.get_agent_prompt_sync_link(agent.id) is None
    assert [v.id for v in store.list_agent_versions(agent.id)] == [original.id]
    assert store.get_agent(agent.id).active_version_id == original.id


def test_create_agent_prompt_sync_link_stale_with_initial_version_creates_nothing(
    store: Store,
) -> None:
    agent = store.create_agent("subject")
    version = store.create_agent_version(agent.id, **agent_version_fields())

    with pytest.raises(SyncConflictError):
        store.create_agent_prompt_sync_link(
            agent.id,
            expected_active_version_id=version.id,
            expected_local_texts={**LOCAL_TEXTS, "instructions": "not current"},
            initial_version_fields=agent_version_fields(version_name="pulled"),
            **LINK_KWARGS,
        )

    assert store.get_agent_prompt_sync_link(agent.id) is None
    assert len(store.list_agent_versions(agent.id)) == 1
    assert store.get_agent(agent.id).active_version_id == version.id


def test_advance_agent_prompt_sync_link_updates_only_selected_template(store: Store) -> None:
    agent, version, link = _linked_agent(store)

    advanced = store.advance_agent_prompt_sync_link(
        agent.id,
        expected_link_id=_sync_link_id(store, agent.id),
        expected_generation=0,
        field_updates={"instructions": {"base_text": "New instructions.", "remote_version": 5}},
    )

    assert advanced.generation == 1
    assert advanced.instructions_base_text == "New instructions."
    assert advanced.instructions_remote_version == 5
    # The other template's cursor fields and every non-template field stay intact.
    assert advanced.input_template_base_text == "Answer {question}."
    assert advanced.input_template_remote_version == 2
    assert advanced.key_fingerprint == "fp-1"
    assert advanced.agent_version_id == version.id
    assert advanced.instructions_variable_name == link.instructions_variable_name
    assert advanced.input_template_variable_name == link.input_template_variable_name

    stored = store.get_agent_prompt_sync_link(agent.id)
    assert stored is not None
    assert stored.generation == 1
    assert stored.instructions_base_text == "New instructions."
    assert stored.input_template_remote_version == 2


def test_advance_agent_prompt_sync_link_can_set_remote_version_without_touching_text(
    store: Store,
) -> None:
    agent, _, _ = _linked_agent(store)

    advanced = store.advance_agent_prompt_sync_link(
        agent.id,
        expected_link_id=_sync_link_id(store, agent.id),
        expected_generation=0,
        field_updates={"input_template": {"remote_version": 9}},
    )

    assert advanced.input_template_remote_version == 9
    assert advanced.input_template_base_text == "Answer {question}."
    assert advanced.instructions_remote_version == 4


def test_advance_agent_prompt_sync_link_can_record_recreated_remote(store: Store) -> None:
    """A missing remote (version ``None``) can be recreated with an empty baseline."""
    agent, _, _ = _linked_agent(store, input_template_remote_version=None)

    advanced = store.advance_agent_prompt_sync_link(
        agent.id,
        expected_link_id=_sync_link_id(store, agent.id),
        expected_generation=0,
        field_updates={"input_template": {"base_text": "", "remote_version": 1}},
    )

    assert advanced.input_template_remote_version == 1
    assert advanced.input_template_base_text == ""


def test_advance_agent_prompt_sync_link_increments_generation_each_time(store: Store) -> None:
    agent, _, _ = _linked_agent(store)

    store.advance_agent_prompt_sync_link(
        agent.id,
        expected_link_id=_sync_link_id(store, agent.id),
        expected_generation=0,
        field_updates={"instructions": {"remote_version": 5}},
    )
    second = store.advance_agent_prompt_sync_link(
        agent.id,
        expected_link_id=_sync_link_id(store, agent.id),
        expected_generation=1,
        field_updates={"instructions": {"remote_version": 6}},
    )

    assert second.generation == 2
    assert second.instructions_remote_version == 6


def test_advance_agent_prompt_sync_link_rejects_stale_generation(store: Store) -> None:
    agent, _, _ = _linked_agent(store)
    store.advance_agent_prompt_sync_link(
        agent.id,
        expected_link_id=_sync_link_id(store, agent.id),
        expected_generation=0,
        field_updates={"instructions": {"remote_version": 5}},
    )

    with pytest.raises(SyncConflictError):
        store.advance_agent_prompt_sync_link(
            agent.id,
            expected_link_id=_sync_link_id(store, agent.id),
            expected_generation=0,
            field_updates={"instructions": {"base_text": "lost update", "remote_version": 99}},
        )

    stored = store.get_agent_prompt_sync_link(agent.id)
    assert stored is not None
    assert stored.generation == 1
    assert stored.instructions_remote_version == 5
    assert stored.instructions_base_text == "You are a helpful assistant."


def test_advance_agent_prompt_sync_link_without_link_raises(store: Store) -> None:
    agent = store.create_agent("subject")

    with pytest.raises(SyncConflictError):
        store.advance_agent_prompt_sync_link(
            agent.id,
            expected_link_id=_sync_link_id(store, agent.id),
            expected_generation=0,
            field_updates={"instructions": {"remote_version": 1}},
        )


def test_advance_agent_prompt_sync_link_concurrent_calls_only_one_wins(store: Store) -> None:
    """The generation-conditioned update is atomic, so exactly one racer succeeds."""
    agent, _, _ = _linked_agent(store)
    barrier = threading.Barrier(4)
    outcomes: list[str] = []

    def worker(n: int) -> None:
        barrier.wait()
        try:
            store.advance_agent_prompt_sync_link(
                agent.id,
                expected_link_id=_sync_link_id(store, agent.id),
                expected_generation=0,
                field_updates={"instructions": {"remote_version": 100 + n}},
            )
            outcomes.append("ok")
        except SyncConflictError:
            outcomes.append("conflict")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == ["conflict", "conflict", "conflict", "ok"]
    stored = store.get_agent_prompt_sync_link(agent.id)
    assert stored is not None
    assert stored.generation == 1


def test_create_agent_version_and_advance_prompt_sync_link_pulls_atomically(
    store: Store,
) -> None:
    agent, original, _ = _linked_agent(store)

    created = store.create_agent_version_and_advance_prompt_sync_link(
        agent.id,
        expected_link_id=_sync_link_id(store, agent.id),
        expected_active_version_id=original.id,
        expected_local_texts=dict(LOCAL_TEXTS),
        expected_generation=0,
        version_fields=agent_version_fields(
            version_name="pulled", spec={"instructions": "Pulled instructions."}
        ),
        field_updates={"instructions": {"base_text": "Pulled instructions.", "remote_version": 7}},
    )

    assert created.id != original.id
    assert created.spec == {"instructions": "Pulled instructions."}
    assert store.get_agent(agent.id).active_version_id == created.id
    assert store.get_agent_version(original.id).spec == {
        "instructions": "You are a helpful assistant."
    }
    link = store.get_agent_prompt_sync_link(agent.id)
    assert link is not None
    assert link.generation == 1
    assert link.agent_version_id == created.id
    assert link.instructions_base_text == "Pulled instructions."
    assert link.instructions_remote_version == 7
    # The unselected template's baseline and remote version stay untouched.
    assert link.input_template_base_text == "Answer {question}."
    assert link.input_template_remote_version == 2


def test_combined_pull_rolls_back_when_active_version_changed(store: Store) -> None:
    agent, original, _ = _linked_agent(store)
    newer = store.create_agent_version(agent.id, **agent_version_fields(version_name="v2"))

    with pytest.raises(SyncConflictError):
        store.create_agent_version_and_advance_prompt_sync_link(
            agent.id,
            expected_link_id=_sync_link_id(store, agent.id),
            expected_active_version_id=original.id,
            expected_local_texts=dict(LOCAL_TEXTS),
            expected_generation=0,
            version_fields=agent_version_fields(version_name="pulled"),
            field_updates={"instructions": {"remote_version": 7}},
        )

    assert [v.id for v in store.list_agent_versions(agent.id)] == [original.id, newer.id]
    assert store.get_agent(agent.id).active_version_id == newer.id
    link = store.get_agent_prompt_sync_link(agent.id)
    assert link is not None and link.generation == 0


@pytest.mark.parametrize("edited", ["instructions", "input_template"])
def test_combined_pull_rolls_back_when_same_version_text_was_edited(
    store: Store, edited: str
) -> None:
    """A same-ID edit to an unfrozen version must still invalidate a pending Pull."""
    agent, original, _ = _linked_agent(store)
    if edited == "instructions":
        store.update_agent_version(original.id, spec={"instructions": "Edited meanwhile."})
    else:
        store.update_agent_version(original.id, prompt_template="Edited {question}.")

    with pytest.raises(SyncConflictError):
        store.create_agent_version_and_advance_prompt_sync_link(
            agent.id,
            expected_link_id=_sync_link_id(store, agent.id),
            expected_active_version_id=original.id,
            expected_local_texts=dict(LOCAL_TEXTS),
            expected_generation=0,
            version_fields=agent_version_fields(version_name="pulled"),
            field_updates={"instructions": {"remote_version": 7}},
        )

    assert [v.id for v in store.list_agent_versions(agent.id)] == [original.id]
    assert store.get_agent(agent.id).active_version_id == original.id
    link = store.get_agent_prompt_sync_link(agent.id)
    assert link is not None
    assert link.generation == 0
    assert link.instructions_remote_version == 4


def test_combined_pull_rolls_back_when_generation_is_stale(store: Store) -> None:
    agent, original, _ = _linked_agent(store)
    store.advance_agent_prompt_sync_link(
        agent.id,
        expected_link_id=_sync_link_id(store, agent.id),
        expected_generation=0,
        field_updates={"input_template": {"remote_version": 3}},
    )

    with pytest.raises(SyncConflictError):
        store.create_agent_version_and_advance_prompt_sync_link(
            agent.id,
            expected_link_id=_sync_link_id(store, agent.id),
            expected_active_version_id=original.id,
            expected_local_texts=dict(LOCAL_TEXTS),
            expected_generation=0,
            version_fields=agent_version_fields(version_name="pulled"),
            field_updates={"instructions": {"remote_version": 7}},
        )

    assert [v.id for v in store.list_agent_versions(agent.id)] == [original.id]
    assert store.get_agent(agent.id).active_version_id == original.id
    link = store.get_agent_prompt_sync_link(agent.id)
    assert link is not None
    assert link.generation == 1
    assert link.instructions_remote_version == 4


def test_combined_pull_invalid_version_rolls_back_version_and_cursor(store: Store) -> None:
    agent, original, _ = _linked_agent(store)

    with pytest.raises(ConfigError):
        store.create_agent_version_and_advance_prompt_sync_link(
            agent.id,
            expected_link_id=_sync_link_id(store, agent.id),
            expected_active_version_id=original.id,
            expected_local_texts=dict(LOCAL_TEXTS),
            expected_generation=0,
            version_fields=agent_version_fields(
                version_name="bad", prompt_template="Answer {missing}."
            ),
            field_updates={
                "input_template": {"base_text": "Answer {missing}.", "remote_version": 8}
            },
        )

    assert [v.id for v in store.list_agent_versions(agent.id)] == [original.id]
    assert store.get_agent(agent.id).active_version_id == original.id
    link = store.get_agent_prompt_sync_link(agent.id)
    assert link is not None
    assert link.generation == 0
    assert link.input_template_base_text == "Answer {question}."
    assert link.input_template_remote_version == 2


def test_combined_pull_without_link_raises_and_creates_nothing(store: Store) -> None:
    agent = store.create_agent("subject")
    version = store.create_agent_version(agent.id, **agent_version_fields())

    with pytest.raises(SyncConflictError):
        store.create_agent_version_and_advance_prompt_sync_link(
            agent.id,
            expected_link_id=_sync_link_id(store, agent.id),
            expected_active_version_id=version.id,
            expected_local_texts=dict(LOCAL_TEXTS),
            expected_generation=0,
            version_fields=agent_version_fields(version_name="pulled"),
            field_updates={"instructions": {"remote_version": 7}},
        )

    assert [v.id for v in store.list_agent_versions(agent.id)] == [version.id]


def test_delete_agent_prompt_sync_link_removes_only_the_local_cursor(store: Store) -> None:
    agent, version, _ = _linked_agent(store)

    store.delete_agent_prompt_sync_link(
        agent.id, expected_link_id=_sync_link_id(store, agent.id), expected_generation=0
    )

    assert store.get_agent_prompt_sync_link(agent.id) is None
    assert store.get_agent(agent.id).active_version_id == version.id
    assert [v.id for v in store.list_agent_versions(agent.id)] == [version.id]


def test_delete_agent_prompt_sync_link_rejects_stale_generation(store: Store) -> None:
    agent, _, _ = _linked_agent(store)
    store.advance_agent_prompt_sync_link(
        agent.id,
        expected_link_id=_sync_link_id(store, agent.id),
        expected_generation=0,
        field_updates={"instructions": {"remote_version": 5}},
    )

    with pytest.raises(SyncConflictError):
        store.delete_agent_prompt_sync_link(
            agent.id, expected_link_id=_sync_link_id(store, agent.id), expected_generation=0
        )

    link = store.get_agent_prompt_sync_link(agent.id)
    assert link is not None
    assert link.generation == 1
    assert link.instructions_remote_version == 5


def test_delete_agent_prompt_sync_link_without_link_raises(store: Store) -> None:
    agent = store.create_agent("subject")

    with pytest.raises(SyncConflictError):
        store.delete_agent_prompt_sync_link(
            agent.id, expected_link_id=_sync_link_id(store, agent.id), expected_generation=0
        )


def test_agent_can_be_relinked_after_unlink(store: Store) -> None:
    agent, version, _ = _linked_agent(store)
    store.delete_agent_prompt_sync_link(
        agent.id, expected_link_id=_sync_link_id(store, agent.id), expected_generation=0
    )

    link = store.create_agent_prompt_sync_link(
        agent.id,
        expected_active_version_id=version.id,
        expected_local_texts=dict(LOCAL_TEXTS),
        **{**LINK_KWARGS, "key_fingerprint": "rotated"},
    )

    assert link.key_fingerprint == "rotated"
    assert link.generation == 0


def test_delete_agent_removes_its_sync_link(store: Store) -> None:
    agent, _, _ = _linked_agent(store)

    store.delete_agent(agent.id)

    assert store.get_agent_prompt_sync_link(agent.id) is None
    with session_scope(store.engine) as session:
        assert session.exec(select(AgentPromptSyncLink)).all() == []


def test_delete_agent_leaves_other_agents_links(store: Store) -> None:
    keep, _, keep_link = _linked_agent(store)
    other, _, _ = _linked_agent(store)

    store.delete_agent(other.id)

    stored = store.get_agent_prompt_sync_link(keep.id)
    assert stored is not None
    assert stored.id == keep_link.id


def test_blocked_agent_delete_keeps_the_sync_link(store: Store) -> None:
    """A delete refused for referencing derivations rolls back, so the cursor survives."""
    agent, version, _ = _linked_agent(store)
    dataset = store.create_dataset("inputs", "", ["question"])
    row = store.add_rows(dataset.id, [{"question": "q"}])[0]
    store.save_derivation(
        dataset_id=dataset.id,
        agent_version_id=version.id,
        response_columns=["response"],
        responses=[{"row_id": row.id, "data": {"response": "a"}}],
    )

    with pytest.raises(ReferencedError):
        store.delete_agent(agent.id)

    assert store.get_agent_prompt_sync_link(agent.id) is not None


def test_deleting_the_last_synced_version_does_not_strand_the_link(store: Store) -> None:
    agent, synced, _ = _linked_agent(store)
    newer = store.create_agent_version(agent.id, **agent_version_fields(version_name="v2"))

    store.delete_agent_version(synced.id)

    link = store.get_agent_prompt_sync_link(agent.id)
    assert link is not None
    assert link.agent_version_id == synced.id
    assert link.generation == 0
    # The link is still advanceable and deletable.
    advanced = store.advance_agent_prompt_sync_link(
        agent.id,
        expected_link_id=_sync_link_id(store, agent.id),
        expected_generation=0,
        field_updates={"instructions": {"remote_version": 5}},
    )
    assert advanced.generation == 1
    assert store.get_agent(agent.id).active_version_id == newer.id
    store.delete_agent_prompt_sync_link(
        agent.id, expected_link_id=_sync_link_id(store, agent.id), expected_generation=1
    )
    assert store.get_agent_prompt_sync_link(agent.id) is None


def test_init_db_adds_output_fields_to_an_existing_agent_version_table(
    tmp_path, make_engine
) -> None:
    """A database written before ``output_fields`` existed gains the column on the next start.

    ``create_all`` adds missing tables but never missing columns, so ``init_db`` alters
    ``agentversion`` itself. Existing rows backfill to ``[]`` — free text, same as before
    the column existed — and a second call is a no-op.
    """
    engine = make_engine(tmp_path / "existing.db")
    init_db(engine)
    store = Store(engine)
    agent = store.create_agent("from-before")
    version = store.create_agent_version(agent.id, **agent_version_fields())

    with engine.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE agentversion DROP COLUMN output_fields")

    init_db(engine)

    restored = store.get_agent_version(version.id)
    assert restored.output_fields == []
    assert store.list_agent_versions(agent.id)[0].output_fields == []

    init_db(engine)
    assert store.get_agent_version(version.id).output_fields == []


def test_init_db_adds_the_prompt_sync_link_table_to_an_existing_database(
    tmp_path, make_engine
) -> None:
    """A database written before the sync link existed gains its table on the next start.

    The link is a new table because ``create_all`` creates missing tables but never adds
    columns. ``AgentVersion.output_fields`` is the one column ``init_db`` adds explicitly.
    """
    engine = make_engine(tmp_path / "existing.db")
    init_db(engine)
    store = Store(engine)
    agent = store.create_agent("from-before")
    version = store.create_agent_version(agent.id, **agent_version_fields())

    AgentPromptSyncLink.__table__.drop(engine)

    init_db(engine)

    assert store.get_agent(agent.id).name == "from-before"
    assert store.get_agent_version(version.id).prompt_template == "Answer {question}."
    assert store.get_agent_prompt_sync_link(agent.id) is None
    store.create_agent_prompt_sync_link(
        agent.id,
        expected_active_version_id=version.id,
        expected_local_texts=dict(LOCAL_TEXTS),
        **LINK_KWARGS,
    )
    assert store.get_agent_prompt_sync_link(agent.id) is not None


def test_advance_agent_prompt_sync_link_rejects_unknown_template_key(store: Store) -> None:
    agent, _, _ = _linked_agent(store)

    with pytest.raises(ValueError):
        store.advance_agent_prompt_sync_link(
            agent.id,
            expected_link_id=_sync_link_id(store, agent.id),
            expected_generation=0,
            field_updates={"bogus": {"remote_version": 1}},
        )
    with pytest.raises(ValueError):
        store.advance_agent_prompt_sync_link(
            agent.id,
            expected_link_id=_sync_link_id(store, agent.id),
            expected_generation=0,
            field_updates={"instructions": {"variable_name": "x"}},
        )

    stored = store.get_agent_prompt_sync_link(agent.id)
    assert stored is not None and stored.generation == 0


def test_create_agent_prompt_sync_link_requires_an_active_version(store: Store) -> None:
    agent = store.create_agent("subject")

    with pytest.raises(SyncConflictError):
        store.create_agent_prompt_sync_link(
            agent.id,
            expected_active_version_id=None,
            expected_local_texts=dict(LOCAL_TEXTS),
            **LINK_KWARGS,
        )
    assert store.get_agent_prompt_sync_link(agent.id) is None


def test_stale_advance_cannot_change_replacement_link(store: Store) -> None:
    """A relink may restart generation, but an old request still targets the old link ID."""
    agent, version, old = _linked_agent(store)
    store.delete_agent_prompt_sync_link(
        agent.id, expected_link_id=old.id, expected_generation=old.generation
    )
    replacement = store.create_agent_prompt_sync_link(
        agent.id,
        expected_active_version_id=version.id,
        expected_local_texts=dict(LOCAL_TEXTS),
        **{**LINK_KWARGS, "key_fingerprint": "rotated"},
    )

    with pytest.raises(SyncConflictError):
        store.advance_agent_prompt_sync_link(
            agent.id,
            expected_link_id=old.id,
            expected_generation=old.generation,
            field_updates={"instructions": {"base_text": "stale", "remote_version": 99}},
        )

    stored = store.get_agent_prompt_sync_link(agent.id)
    assert stored is not None
    assert stored.id == replacement.id
    assert stored.key_fingerprint == "rotated"
    assert stored.generation == 0
    assert stored.instructions_base_text == LOCAL_TEXTS["instructions"]


def test_stale_pull_cannot_create_version_on_replacement_link(store: Store) -> None:
    agent, version, old = _linked_agent(store)
    store.delete_agent_prompt_sync_link(
        agent.id, expected_link_id=old.id, expected_generation=old.generation
    )
    replacement = store.create_agent_prompt_sync_link(
        agent.id,
        expected_active_version_id=version.id,
        expected_local_texts=dict(LOCAL_TEXTS),
        **{**LINK_KWARGS, "key_fingerprint": "rotated"},
    )

    with pytest.raises(SyncConflictError):
        store.create_agent_version_and_advance_prompt_sync_link(
            agent.id,
            expected_link_id=old.id,
            expected_active_version_id=version.id,
            expected_local_texts=dict(LOCAL_TEXTS),
            expected_generation=old.generation,
            version_fields=agent_version_fields(version_name="stale pull"),
            field_updates={"instructions": {"remote_version": 99}},
        )

    assert [v.id for v in store.list_agent_versions(agent.id)] == [version.id]
    assert store.get_agent(agent.id).active_version_id == version.id
    stored = store.get_agent_prompt_sync_link(agent.id)
    assert stored is not None
    assert stored.id == replacement.id
    assert stored.generation == 0


def test_stale_unlink_cannot_delete_replacement_link(store: Store) -> None:
    agent, version, old = _linked_agent(store)
    store.delete_agent_prompt_sync_link(
        agent.id, expected_link_id=old.id, expected_generation=old.generation
    )
    replacement = store.create_agent_prompt_sync_link(
        agent.id,
        expected_active_version_id=version.id,
        expected_local_texts=dict(LOCAL_TEXTS),
        **{**LINK_KWARGS, "key_fingerprint": "rotated"},
    )

    with pytest.raises(SyncConflictError):
        store.delete_agent_prompt_sync_link(
            agent.id, expected_link_id=old.id, expected_generation=old.generation
        )

    assert store.get_agent_prompt_sync_link(agent.id).id == replacement.id


def test_advance_after_unlink_reports_stale_cursor(store: Store) -> None:
    agent, _, old = _linked_agent(store)
    store.delete_agent_prompt_sync_link(
        agent.id, expected_link_id=old.id, expected_generation=old.generation
    )

    with pytest.raises(SyncConflictError):
        store.advance_agent_prompt_sync_link(
            agent.id,
            expected_link_id=old.id,
            expected_generation=old.generation,
            field_updates={"instructions": {"remote_version": 5}},
        )
    with pytest.raises(SyncConflictError):
        store.delete_agent_prompt_sync_link(
            agent.id, expected_link_id=old.id, expected_generation=old.generation
        )


def test_push_advance_records_current_active_version(store: Store) -> None:
    agent, original, link = _linked_agent(store)
    newer = store.create_agent_version(agent.id, **agent_version_fields(version_name="v2"))

    advanced = store.advance_agent_prompt_sync_link(
        agent.id,
        expected_link_id=link.id,
        expected_generation=link.generation,
        expected_active_version_id=newer.id,
        expected_local_texts=dict(LOCAL_TEXTS),
        field_updates={"instructions": {"remote_version": 5}},
    )

    assert original.id != newer.id
    assert advanced.agent_version_id == newer.id
    assert store.get_agent_prompt_sync_link(agent.id).agent_version_id == newer.id


@pytest.mark.parametrize("edited", ["instructions", "input_template"])
def test_push_advance_rejects_same_id_local_edit(store: Store, edited: str) -> None:
    """A Push cannot record a version whose text changed after inspection."""
    agent, version, link = _linked_agent(store)
    if edited == "instructions":
        store.update_agent_version(version.id, spec={"instructions": "Changed."})
    else:
        store.update_agent_version(version.id, prompt_template="Changed {question}.")

    with pytest.raises(SyncConflictError):
        store.advance_agent_prompt_sync_link(
            agent.id,
            expected_link_id=link.id,
            expected_generation=link.generation,
            expected_active_version_id=version.id,
            expected_local_texts=dict(LOCAL_TEXTS),
            field_updates={"instructions": {"base_text": "Changed.", "remote_version": 5}},
        )

    stored = store.get_agent_prompt_sync_link(agent.id)
    assert stored is not None
    assert stored.generation == 0
    assert stored.instructions_remote_version == 4


def test_push_advance_rejects_changed_active_version(store: Store) -> None:
    agent, version, link = _linked_agent(store)
    store.create_agent_version(agent.id, **agent_version_fields(version_name="v2"))

    with pytest.raises(SyncConflictError):
        store.advance_agent_prompt_sync_link(
            agent.id,
            expected_link_id=link.id,
            expected_generation=link.generation,
            expected_active_version_id=version.id,
            expected_local_texts=dict(LOCAL_TEXTS),
            field_updates={"instructions": {"remote_version": 5}},
        )

    stored = store.get_agent_prompt_sync_link(agent.id)
    assert stored is not None
    assert stored.generation == 0
    assert stored.agent_version_id == version.id


@pytest.mark.parametrize("operation", ["link", "advance", "pull"])
def test_prompt_sync_checks_local_state_after_competing_write(
    store: Store, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """A committed edit or activation must be visible before a sync mutation checks state."""
    agent = store.create_agent("subject")
    original = store.create_agent_version(agent.id, **agent_version_fields())
    link = None
    if operation != "link":
        link = store.create_agent_prompt_sync_link(
            agent.id,
            expected_active_version_id=original.id,
            expected_local_texts=dict(LOCAL_TEXTS),
            **LINK_KWARGS,
        )

    import valcore.store as store_module

    checked = threading.Event()
    started = threading.Event()
    original_check = store_module._check_prompt_sync_local_state

    def observed_check(*args, **kwargs):
        original_check(*args, **kwargs)
        checked.set()

    monkeypatch.setattr(store_module, "_check_prompt_sync_local_state", observed_check)

    def sync_mutation() -> None:
        started.set()
        if operation == "link":
            store.create_agent_prompt_sync_link(
                agent.id,
                expected_active_version_id=original.id,
                expected_local_texts=dict(LOCAL_TEXTS),
                **LINK_KWARGS,
            )
        elif operation == "advance":
            store.advance_agent_prompt_sync_link(
                agent.id,
                expected_link_id=link.id,
                expected_generation=0,
                expected_active_version_id=original.id,
                expected_local_texts=dict(LOCAL_TEXTS),
                field_updates={"instructions": {"base_text": "stale", "remote_version": 5}},
            )
        else:
            store.create_agent_version_and_advance_prompt_sync_link(
                agent.id,
                expected_link_id=link.id,
                expected_active_version_id=original.id,
                expected_local_texts=dict(LOCAL_TEXTS),
                expected_generation=0,
                version_fields=agent_version_fields(version_name="pulled"),
                field_updates={"instructions": {"remote_version": 5}},
            )

    with ThreadPoolExecutor(max_workers=1) as executor:
        with session_scope(store.engine) as session:
            session.connection().exec_driver_sql("BEGIN IMMEDIATE")
            if operation == "pull":
                replacement = store_module.AgentVersion(
                    agent_id=agent.id, **agent_version_fields(version_name="concurrent")
                )
                session.add(replacement)
                session.flush()
                current = session.get(store_module.Agent, agent.id)
                current.active_version_id = replacement.id
            else:
                current = session.get(store_module.AgentVersion, original.id)
                current.spec = {"instructions": "Edited concurrently."}
            session.flush()
            future = executor.submit(sync_mutation)
            assert started.wait(5)
            # The old implementation checks the pre-commit state here. The fixed
            # implementation waits until this write commits before checking.
            assert not checked.wait(0.25)
        with pytest.raises(SyncConflictError):
            future.result(timeout=5)
    if operation == "link":
        assert store.get_agent_prompt_sync_link(agent.id) is None
    else:
        stored = store.get_agent_prompt_sync_link(agent.id)
        assert stored.generation == 0
        assert stored.instructions_remote_version == 4
    if operation == "pull":
        assert len(store.list_agent_versions(agent.id)) == 2
        assert store.get_agent(agent.id).active_version_id != original.id


def test_link_preserves_unrelated_integrity_error(store: Store) -> None:
    """A duplicate first-pulled version ID is not an already-linked conflict."""
    agent = store.create_agent("subject")
    original = store.create_agent_version(agent.id, **agent_version_fields())

    with pytest.raises(IntegrityError):
        store.create_agent_prompt_sync_link(
            agent.id,
            expected_active_version_id=original.id,
            expected_local_texts=dict(LOCAL_TEXTS),
            initial_version_fields={**agent_version_fields(), "id": original.id},
            **LINK_KWARGS,
        )

    assert store.get_agent_prompt_sync_link(agent.id) is None
    assert [version.id for version in store.list_agent_versions(agent.id)] == [original.id]
    assert store.get_agent(agent.id).active_version_id == original.id


def test_init_db_restricts_database_file_permissions(tmp_path: Path) -> None:
    """SQLite database and WAL/SHM siblings are restricted to 0600 on POSIX."""
    import os
    import stat

    db_file = tmp_path / "private.db"
    engine = create_engine(db_file)
    try:
        init_db(engine)
        if os.name != "nt":
            assert stat.S_IMODE(db_file.stat().st_mode) == 0o600
    finally:
        engine.dispose()


def test_agent_pipeline_creation_is_atomic_and_dependencies_persist(store: Store) -> None:
    agent = store.create_agent("pipeline agent")
    agent_version = store.create_agent_version(agent.id, **agent_version_fields())
    evaluator = store.create_evaluator("pipeline evaluator")
    version = store.create_version(evaluator.id, **version_fields())
    dataset = store.create_dataset("pipeline data", "", ["input"])
    with pytest.raises(NotFoundError):
        store.create_agent_pipeline(agent_version.id, dataset.id, [version.id, "missing"], 2)
    assert store.list_runs() == []
    assert not store.get_agent_version(agent_version.id).frozen
    assert not store.get_version(version.id).frozen

    parent = store.create_agent_pipeline(agent_version.id, dataset.id, [version.id], 2)
    reopened = Store(store.engine)
    upstream, children = reopened.run_dependencies(parent.id)
    assert upstream is None
    assert len(children) == 1
    assert reopened.run_dependencies(children[0]) == (parent.id, [])
    assert reopened.get_run(children[0]).status is RunStatus.PENDING
    assert reopened.get_agent_version(agent_version.id).frozen
    assert reopened.get_version(version.id).frozen


def test_invocation_contract_additive_upgrade_preserves_legacy_versions(tmp_path, make_engine):
    engine = make_engine(tmp_path / "legacy-invocation.db")
    init_db(engine)
    store = Store(engine)
    evaluator = store.create_evaluator("legacy")
    version = store.create_version(evaluator.id, **version_fields())
    with engine.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE evaluatorversion DROP COLUMN input_contract")
        conn.exec_driver_sql("ALTER TABLE evaluatorversion DROP COLUMN input_mode")
        conn.exec_driver_sql("ALTER TABLE agentresponse DROP COLUMN invocation")
    init_db(engine)
    init_db(engine)
    restored = store.get_version(version.id)
    assert restored.input_contract == "columns"
    assert restored.input_mode == "input_output"
    assert restored.prompt_template == version.prompt_template
