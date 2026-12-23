"""Comprehensive regression tests for the PR #56 follow-up review items."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from dte_backend import app_driver, runner
from dte_backend.adapter import validate_adapter_output
from dte_backend.cache import EmbeddingCacheNamespace, transition_embedding_cache_key
from dte_backend.embedding import HashEmbeddingProvider
from dte_backend.episode_adapter import build_executor_episode_request
from dte_backend.episode_commit import EpisodeGraph, commit_episode_result
from dte_backend.episode_models import (
    EpisodeResult,
    ExecutorEpisodeOutput,
    ExecutorNodeCandidate,
    RuntimeDiagnostics,
    compute_output_hash,
)
from dte_backend.file_cache import FileDTECache
from dte_backend.models import BudgetSpec, DTERunSpec, SearchNode
from dte_backend.novelty import _CachedTransitionProvider, estimate_frontier_kde_state
from dte_backend.transition_state import (
    audit_node_content,
    audit_node_content_sufficiency,
    canonical_transition_text,
    is_unambiguous_placeholder,
)
from tests.helpers import completed_node


def _spec(*, dim: int = 128, max_iterations: int = 2) -> DTERunSpec:
    return DTERunSpec(
        problem="Determine whether a symmetric operator admits a finite invariant subspace.",
        goal="Separate constructive routes from boundary counterexamples.",
        constraints=["preserve unitarity", "finite dimension", "no hidden gauge choice", "explicit domain"],
        budget=BudgetSpec(
            max_iterations=max_iterations,
            allocation_mass_per_iteration=2,
            max_children_per_iteration=2,
            max_relation_enrichment_pairs=0,
        ),
        embedding_provider="hash",
        embedding_dimension=dim,
    )


def _linked_initial_nodes() -> list[SearchNode]:
    return [
        completed_node(
            node_id=node_id,
            claim=f"Consequence {node_id}",
            rationale=f"Derived step {node_id} from explicit assumptions.",
            parent_ids=parents,
            retrospective_method=f"Bound via case {node_id}",
            epistemic_change_kind="sharper_unknown",
            epistemic_change=f"Isolated the remaining inequality in case {node_id}",
        )
        for node_id, parents in [("R0", []), ("R1", []), ("F0", ["R0"]), ("F1", ["R1"])]
    ]


def _parentless_initial_nodes() -> list[SearchNode]:
    return [
        completed_node(
            node_id=node_id,
            claim=f"Initial claim {node_id}",
            rationale=f"Initial derivation for {node_id}.",
            retrospective_method=f"Initial method for {node_id}",
            epistemic_change_kind="sharper_unknown",
            epistemic_change=f"Isolated open premise for {node_id}",
        )
        for node_id in ("A", "B", "C")
    ]


def _build_episode_result(request, candidate: ExecutorNodeCandidate) -> EpisodeResult:
    output = ExecutorEpisodeOutput(nodes=[candidate])
    return EpisodeResult(
        episode_id=request.episode_id,
        attempt_id=request.attempt_id,
        run_id=request.run_id,
        role="executor",
        input_graph_revision=request.input_graph_revision,
        selected_node_revisions=request.selected_node_revisions,
        status="completed",
        structured_output=output,
        runtime_diagnostics=RuntimeDiagnostics(
            adapter_name="test",
            transport_name="test",
            profile="native-autonomous",
        ),
        output_hash=compute_output_hash(output, request.output_schema_version),
        schema_version=request.output_schema_version,
    )


# ---------------------------------------------------------------------------
# Issue 1: Initial reference atlas alignment across App and standalone runner
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "nodes_factory",
    [_linked_initial_nodes, _parentless_initial_nodes],
    ids=["linked_initial_frontier", "parentless_initial_frontier"],
)
def test_app_and_runner_produce_identical_scores_and_allocations(tmp_path: Path, nodes_factory) -> None:
    nodes = nodes_factory()
    spec = _spec(dim=128, max_iterations=1)
    run_dir = tmp_path / "app-run"
    state = app_driver.create_app_run(run_dir, spec, nodes)

    captured: dict[str, dict[str, object]] = {}

    def record_app(*args, **kwargs):
        frontier, kde_state = estimate_frontier_kde_state(*args, **kwargs)
        captured["app"] = {
            "node_ids": kde_state.node_ids,
            "values": kde_state.values.copy(),
            "standard_deviations": kde_state.standard_deviations.copy(),
            "ucb_scores": kde_state.ucb_scores.copy(),
        }
        return frontier, kde_state

    def record_runner(*args, **kwargs):
        frontier, kde_state = estimate_frontier_kde_state(*args, **kwargs)
        captured["runner"] = {
            "node_ids": kde_state.node_ids,
            "values": kde_state.values.copy(),
            "standard_deviations": kde_state.standard_deviations.copy(),
            "ucb_scores": kde_state.ucb_scores.copy(),
        }
        return frontier, kde_state

    with patch.object(app_driver, "estimate_frontier_kde_state", record_app):
        app_driver._progress_controller(
            run_dir,
            state,
            embedding_provider=HashEmbeddingProvider(dim=128),
        )
    runner_result = None
    with patch.object(runner, "estimate_frontier_kde_state", record_runner):
        runner_result = runner.run_frontier_search(
            spec,
            initial_nodes=nodes,
            run_id=state.run_id,
        )

    assert captured["app"]["node_ids"] == captured["runner"]["node_ids"]
    np.testing.assert_allclose(captured["app"]["values"], captured["runner"]["values"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        captured["app"]["standard_deviations"],
        captured["runner"]["standard_deviations"],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        captured["app"]["ucb_scores"],
        captured["runner"]["ucb_scores"],
        rtol=0,
        atol=1e-12,
    )
    app_allocations = state.controller_iteration_records[0].allocations
    runner_allocations = {
        allocation.node_id: allocation.expansion_budget
        for allocation in runner_result.traces[0].allocations
    }
    assert app_allocations == runner_allocations


def test_runner_pins_initial_reference_roots_across_merges_and_iterations() -> None:
    initial = [
        completed_node(
            node_id="r0",
            claim="Shared duplicate claim",
            rationale="First derivation of shared claim.",
            retrospective_method="Method r0",
            epistemic_change_kind="sharper_unknown",
            epistemic_change="Change r0",
        ),
        completed_node(
            node_id="r1",
            claim="Shared duplicate claim",
            rationale="Second derivation of shared claim.",
            retrospective_method="Method r1",
            epistemic_change_kind="sharper_unknown",
            epistemic_change="Change r1",
        ),
        completed_node(
            node_id="r2",
            claim="Distinct route r2",
            rationale="Independent derivation for r2.",
            parent_ids=["r0"],
            retrospective_method="Method r2",
            epistemic_change_kind="new_understanding",
            epistemic_change="Change r2",
        ),
    ]
    expected_snapshot = [
        (node.node_id, node.status, list(node.parent_ids), canonical_transition_text(node))
        for node in initial
    ]
    observed_snapshots: list[list[tuple[str, str, list[str], str]]] = []

    def spy_estimate(*args, **kwargs):
        roots = kwargs["reference_roots"]
        observed_snapshots.append(
            [
                (node.node_id, node.status, list(node.parent_ids), canonical_transition_text(node))
                for node in roots
            ]
        )
        return estimate_frontier_kde_state(*args, **kwargs)

    spec = _spec(dim=64, max_iterations=2)
    with patch.object(runner, "estimate_frontier_kde_state", spy_estimate):
        result = runner.run_frontier_search(spec, initial_nodes=initial)

    assert len(observed_snapshots) == 2
    assert any(node.status == "merged" for node in result.nodes)
    assert any(node.status == "closed" for node in result.nodes)
    for snapshot in observed_snapshots:
        assert snapshot == expected_snapshot


# ---------------------------------------------------------------------------
# Issue 2: Local SQLite transaction rollback without whole-file snapshots
# ---------------------------------------------------------------------------


def test_interleaved_writer_and_json_edits_survive_failed_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "cache.json"
    cache = FileDTECache(path)
    first = _CachedTransitionProvider(HashEmbeddingProvider(dim=8), cache)
    second = _CachedTransitionProvider(HashEmbeddingProvider(dim=8), FileDTECache(path))
    first.embed_texts(["existing"])
    path.write_text(json.dumps({"vectors": {"unrelated": [1.0]}}), encoding="utf-8")

    def read_second():
        return FileDTECache(path).get_transition_embedding("second", namespace=second._namespace)

    def interleave(*args, **kwargs):
        second.embed_texts(["second"])
        assert read_second() is not None
        path.write_text(json.dumps({"vectors": {"unrelated": [1.0], "concurrent": [2.0]}}), encoding="utf-8")
        raise OSError("first writer failed before SQLite insert")

    monkeypatch.setattr(cache, "set_transition_embeddings", interleave)
    with pytest.raises(OSError, match="first writer failed"):
        first.embed_texts(["first"])

    assert read_second() is not None
    assert json.loads(path.read_text(encoding="utf-8"))["vectors"] == {
        "unrelated": [1.0],
        "concurrent": [2.0],
    }


def test_mid_transaction_error_rolls_back_only_failing_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "cache.json"
    cache = FileDTECache(path)
    ns = EmbeddingCacheNamespace("hash", "hash-v1", 8, "transition-embedding-v1")
    cache.set_transition_embeddings({"kept": [0.5] * 8}, namespace=ns)
    before_json = json.dumps({"vectors": {"other": [9.0]}})
    path.write_text(before_json, encoding="utf-8")

    orig_write = cache._write_transition_rows

    def fail_after_first(conn, rows):
        orig_write(conn, rows[:1])
        raise RuntimeError("injected mid-transaction failure")

    monkeypatch.setattr(cache, "_write_transition_rows", fail_after_first)
    with pytest.raises(RuntimeError, match="injected mid-transaction failure"):
        cache.set_transition_embeddings({"rolled_back_a": [1.0] * 8, "rolled_back_b": [2.0] * 8}, namespace=ns)

    reopened = FileDTECache(path)
    assert reopened.get_transition_embedding("kept", namespace=ns) == [0.5] * 8
    assert reopened.get_transition_embedding("rolled_back_a", namespace=ns) is None
    assert reopened.get_transition_embedding("rolled_back_b", namespace=ns) is None
    assert path.read_text(encoding="utf-8") == before_json


def test_concurrent_threads_preserve_successful_commits_alongside_failure(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    ns = EmbeddingCacheNamespace("hash", "hash-v1", 8, "transition-embedding-v1")
    seed_cache = FileDTECache(path)
    seed_cache.set_transition_embeddings({"seed": [0.25] * 8}, namespace=ns)

    fail_key = transition_embedding_cache_key("bad-row-2", namespace=ns)
    conn = sqlite3.connect(str(seed_cache.transition_db_path))
    try:
        conn.execute(
            f"CREATE TRIGGER fail_bad_row BEFORE INSERT ON transition_vectors "
            f"WHEN NEW.cache_key = '{fail_key}' "
            "BEGIN SELECT RAISE(ABORT, 'concurrent trigger failure'); END"
        )
        conn.commit()
    finally:
        conn.close()

    barrier = threading.Barrier(5)
    errors: list[BaseException] = []
    failing_errors: list[BaseException] = []

    def good_writer(index: int) -> None:
        local_cache = FileDTECache(path)
        barrier.wait()
        try:
            for j in range(5):
                local_cache.set_transition_embeddings({f"ok-{index}-{j}": [float(index), float(j)] + [0.0] * 6}, namespace=ns)
        except BaseException as exc:  # pragma: no cover - surfaced by assertion below
            errors.append(exc)

    def failing_writer() -> None:
        local_cache = FileDTECache(path)
        barrier.wait()
        try:
            local_cache.set_transition_embeddings(
                {"bad-row-1": [1.0] * 8, "bad-row-2": [2.0] * 8},
                namespace=ns,
            )
        except sqlite3.IntegrityError as exc:
            failing_errors.append(exc)

    threads = [threading.Thread(target=good_writer, args=(i,)) for i in range(4)]
    threads.append(threading.Thread(target=failing_writer))
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive()

    assert errors == []
    assert len(failing_errors) == 1
    reopened = FileDTECache(path)
    assert reopened.get_transition_embedding("seed", namespace=ns) == [0.25] * 8
    assert reopened.get_transition_embedding("bad-row-1", namespace=ns) is None
    assert reopened.get_transition_embedding("bad-row-2", namespace=ns) is None
    for i in range(4):
        for j in range(5):
            assert reopened.get_transition_embedding(f"ok-{i}-{j}", namespace=ns) == [float(i), float(j)] + [0.0] * 6


# ---------------------------------------------------------------------------
# Issue 3: Enforceable content checks at submission boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_value",
    [
        "TODO",
        "[TBD]",
        "N/A",
        "...",
        "TODO: fill later",
        "placeholder text",
        "fixture method for x",
        "   ",
    ],
)
def test_fatal_rejection_of_hollow_or_placeholder_fields(tmp_path: Path, bad_value: str) -> None:
    parent = completed_node(node_id="parent", claim="parent claim")
    good_fields = dict(
        node_id="child",
        parent_ids=["parent"],
        claim="Eigenvalue spacing bounds the invariant-subspace dimension above 2.",
        rationale="Applied the determinant identity on the 3x3 boundary block and obtained a strict inequality.",
        retrospective_method="3x3 boundary block determinant check",
        epistemic_change_kind="sharper_unknown",
        epistemic_change="Narrowed the open case to even dimensions with degenerate trace.",
    )
    bad_fields = {**good_fields, "rationale": bad_value}
    with pytest.raises(ValueError, match="content validation"):
        validate_adapter_output(parent, 1, {"nodes": [bad_fields]})

    graph = EpisodeGraph(nodes=[parent])
    before = graph.snapshot()
    request = build_executor_episode_request(
        graph, parent, run_id="r1", iteration=1, max_returned_children=1, objective="expand parent"
    )
    outcome = commit_episode_result(graph, request, _build_episode_result(request, ExecutorNodeCandidate(**bad_fields)))
    assert not outcome.accepted
    assert graph.snapshot() == before

    # Also verify submit_app_episode_result rejects without mutating graph state.
    run_dir = tmp_path / "app-reject"
    spec = _spec(dim=8, max_iterations=1)
    app_driver.create_app_run(run_dir, spec, [parent])
    stepped = app_driver.next_app_episode(run_dir, embedding_provider=HashEmbeddingProvider(dim=8))
    assert stepped.request is not None and stepped.request.role == "executor"
    before_state = app_driver.app_run_status(run_dir)
    app_outcome = app_driver.submit_app_episode_result(
        run_dir,
        _build_episode_result(stepped.request, ExecutorNodeCandidate(**bad_fields)),
    )
    assert not app_outcome.commit_outcome.accepted
    after_state = app_driver.app_run_status(run_dir)
    assert after_state.graph_revision == before_state.graph_revision
    assert [n.node_id for n in after_state.nodes] == [n.node_id for n in before_state.nodes]


@pytest.mark.parametrize(
    "field_name",
    ["claim", "rationale", "retrospective_method", "epistemic_change"],
)
def test_each_required_field_rejects_placeholder_only_boilerplate(field_name: str) -> None:
    parent = completed_node(node_id="parent", claim="parent claim")
    payload = dict(
        node_id="child",
        parent_ids=["parent"],
        claim="Valid falsifiable claim about the trace bound.",
        rationale="Derived by expanding the characteristic polynomial on the finite block.",
        retrospective_method="characteristic polynomial trace expansion",
        epistemic_change_kind="sharper_unknown",
        epistemic_change="Isolated the missing non-degeneracy hypothesis.",
    )
    payload[field_name] = "TODO"
    with pytest.raises(ValueError, match=f"placeholder_{field_name}"):
        validate_adapter_output(parent, 1, {"nodes": [payload]})


def test_technical_terms_negative_results_and_no_material_change_accepted() -> None:
    parent = completed_node(node_id="parent", claim="parent claim")
    cases = [
        dict(
            node_id="tech-terms",
            parent_ids=["parent"],
            claim="Placeholder variables decouple the null-space block from the N/A gauge sector.",
            rationale="Replaced the placeholder variable x_0 with the invariant norm and audited the TODO marker in section 4.",
            retrospective_method="placeholder-variable substitution and TODO-marker audit",
            epistemic_change_kind="sharper_unknown",
            epistemic_change="Confirmed that null-space terms separate cleanly once the placeholder variable is eliminated.",
        ),
        dict(
            node_id="neg-result",
            parent_ids=["parent"],
            node_type="counterexample",
            claim="The proposed trace inequality fails for the skew-perturbed 2x2 block.",
            rationale="Substituted epsilon=0.1 into the 2x2 matrix and observed a negative diagonal discriminant.",
            retrospective_method="2x2 perturbation counterexample check",
            epistemic_change_kind="sharper_unknown",
            epistemic_change="Refuted the unperturbed inequality outside the strictly symmetric regime.",
        ),
        dict(
            node_id="honest-nmc",
            parent_ids=["parent"],
            claim="Re-parameterizing the boundary condition leaves the invariant subspace obstruction unchanged.",
            rationale="Computed the Jacobian of the coordinate swap and verified it preserves the zero-mode kernel.",
            retrospective_method="coordinate-swap kernel invariance check",
            epistemic_change_kind="no_material_change",
            epistemic_change="Confirmed no material epistemic shift under the tested re-parameterization.",
        ),
    ]
    for case in cases:
        candidate = ExecutorNodeCandidate(**case)
        audit = audit_node_content(candidate)
        assert audit.errors == ()
        assert audit.warnings == ()
        assert audit_node_content_sufficiency(candidate) == []
        validated = validate_adapter_output(parent, 1, {"nodes": [case]})
        assert [n.node_id for n in validated] == [case["node_id"]]

        graph = EpisodeGraph(nodes=[parent])
        request = build_executor_episode_request(
            graph, parent, run_id="r1", iteration=1, max_returned_children=1, objective="expand parent"
        )
        outcome = commit_episode_result(graph, request, _build_episode_result(request, candidate))
        assert outcome.accepted


def test_advisory_warnings_do_not_block_submission() -> None:
    parent = completed_node(node_id="parent", claim="parent claim")
    ungrounded_payload = dict(
        node_id="warn-only",
        parent_ids=["parent"],
        claim="Block-diagonalization isolates the rank-1 mode cleanly.",
        rationale="Applied an orthogonal similarity transform that zeros the off-diagonal block.",
        retrospective_method="orthogonal similarity block-diagonalization",
        epistemic_change_kind="new_understanding",
        epistemic_change="Block-diagonalization isolates the rank-1 mode cleanly.",
        assumptions=[],
        evidence=[],
        risks=[],
    )
    ungrounded = ExecutorNodeCandidate(**ungrounded_payload)
    ungrounded_audit = audit_node_content(ungrounded)
    assert ungrounded_audit.errors == ()
    assert {item.split(":", 1)[0] for item in ungrounded_audit.warnings} == {
        "epistemic_change_copies_claim",
        "ungrounded_new_understanding",
    }
    assert validate_adapter_output(parent, 1, {"nodes": [ungrounded_payload]})
    graph = EpisodeGraph(nodes=[parent])
    request = build_executor_episode_request(
        graph, parent, run_id="r1", iteration=1, max_returned_children=1, objective="expand parent"
    )
    assert commit_episode_result(graph, request, _build_episode_result(request, ungrounded)).accepted

    list_placeholder_payload = {
        **ungrounded_payload,
        "node_id": "warn-list-placeholder",
        "epistemic_change": "Isolated the rank-1 mode by removing off-diagonal coupling.",
        "evidence": ["TODO"],
    }
    list_placeholder = ExecutorNodeCandidate(**list_placeholder_payload)
    list_audit = audit_node_content(list_placeholder)
    assert list_audit.errors == ()
    assert {item.split(":", 1)[0] for item in list_audit.warnings} == {"placeholder_evidence"}
    assert validate_adapter_output(parent, 1, {"nodes": [list_placeholder_payload]})
    graph2 = EpisodeGraph(nodes=[parent])
    request2 = build_executor_episode_request(
        graph2, parent, run_id="r2", iteration=1, max_returned_children=1, objective="expand parent"
    )
    assert commit_episode_result(graph2, request2, _build_episode_result(request2, list_placeholder)).accepted


def test_is_unambiguous_placeholder_distinguishes_boilerplate_from_prose() -> None:
    assert is_unambiguous_placeholder("TODO")
    assert is_unambiguous_placeholder("[TBD]")
    assert is_unambiguous_placeholder("<placeholder>")
    assert is_unambiguous_placeholder("TODO: prove later")
    assert is_unambiguous_placeholder("placeholder text")
    assert is_unambiguous_placeholder("fixture method for smoke")
    assert is_unambiguous_placeholder("...")
    assert not is_unambiguous_placeholder("Placeholder variables allow separating boundary terms.")
    assert not is_unambiguous_placeholder("Audited the TODO marker in section 4 and confirmed no gap.")
    assert not is_unambiguous_placeholder("No material change after testing the null-space bound.")


def test_historical_persisted_run_with_empty_rationale_remains_loadable(tmp_path: Path) -> None:
    run_dir = tmp_path / "historical"
    spec = _spec(dim=8, max_iterations=1)
    parent = completed_node(node_id="parent", claim="parent claim")
    app_driver.create_app_run(run_dir, spec, [parent])
    stepped = app_driver.next_app_episode(run_dir, embedding_provider=HashEmbeddingProvider(dim=8))
    assert stepped.request is not None

    valid_child = ExecutorNodeCandidate(
        node_id="hist-child",
        parent_ids=["parent"],
        claim="Historical child claim",
        rationale="Initial rationale before historical rewrite simulation.",
        retrospective_method="historical derivation step",
        epistemic_change_kind="sharper_unknown",
        epistemic_change="Recorded historical narrowing of the premise.",
    )
    outcome = app_driver.submit_app_episode_result(
        run_dir,
        _build_episode_result(stepped.request, valid_child),
    )
    assert outcome.commit_outcome.accepted

    # Simulate a pre-patch persisted state whose committed child had rationale="".
    state_path = app_driver._state_path(run_dir)
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    for node in raw["nodes"]:
        if node["node_id"] == "hist-child":
            node["rationale"] = ""
    for ep in raw["episodes"]:
        for att in ep["attempts"]:
            if att.get("committed_result") is not None:
                att["committed_result"]["structured_output"]["nodes"][0]["rationale"] = ""
                parsed_output = ExecutorEpisodeOutput.model_validate(
                    att["committed_result"]["structured_output"]
                )
                new_hash = compute_output_hash(parsed_output, att["committed_result"]["schema_version"])
                att["committed_result"]["output_hash"] = new_hash
                att["result_hash"] = new_hash
                for record in raw.get("execution_transitions", []):
                    if record.get("attempt_id") == att.get("attempt_id"):
                        record["output_hash"] = new_hash
    state_path.write_text(json.dumps(raw), encoding="utf-8")

    reloaded = app_driver.load_app_run(run_dir)
    hist_node = next(n for n in reloaded.nodes if n.node_id == "hist-child")
    assert hist_node.rationale == ""
