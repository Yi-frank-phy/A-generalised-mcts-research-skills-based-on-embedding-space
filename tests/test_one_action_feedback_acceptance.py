"""Acceptance tests for one-action Boltzmann feedback and execution history provenance."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from dte_backend import app_driver as app
from dte_backend.bundle_manifest import verify_bundle_manifest
from dte_backend.controller_atlas import freeze_reference_atlas, prepared_atlas_geometry
from dte_backend.controller_value import (
    _collect_valid_history_edges,
    remeasure_execution_transitions,
)
from dte_backend.embedding import HashEmbeddingProvider
from dte_backend.entropy import evaluate_entropy_state, temperature_for_target_entropy
from dte_backend.episode_models import (
    EpisodeResult,
    ExecutorEpisodeOutput,
    RuntimeDiagnostics,
    compute_output_hash,
)
from dte_backend.hook_driver import HookDriverReceipt, HookRequestChunk, HookRequestReference
from dte_backend.math_engine import (
    allocate_one_action_frontier,
    boltzmann_allocation,
    derive_selection_quantile,
)
from dte_backend.merge import apply_relation_equivalent_merge
from dte_backend.models import BudgetSpec, DTERunSpec
from dte_backend.novelty import estimate_frontier_kde_state
from dte_backend.observability import build_run_observability_summary
from dte_backend.reference_atlas import combined_reference_nodes, packaged_reference_nodes
from dte_backend.relation_models import RelationEpisodeOutput, RelationObservation
from dte_backend.space_distribution import _node_reward_sd_from_volumes
from dte_backend.space_geometry import _linf_distance_matrix
from dte_backend.space_measure import _evaluate_volume_profile
from dte_backend.transition_state import (
    canonical_transition_text,
    canonical_transition_text_from_snapshot,
)
from tests.helpers import completed_candidate, completed_node


ROOT = Path(__file__).resolve().parents[1]


class _LookupEmbeddingProvider:
    """Deterministic test embedding provider with explicit overrides for controlled geometry."""

    name = "acceptance-lookup-provider"

    def __init__(self, dim: int, overrides: dict[str, list[float]]) -> None:
        self.dim = dim
        self._overrides = overrides
        self._fallback = HashEmbeddingProvider(dim=dim)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        fallback = self._fallback.embed_texts(texts)
        return [
            list(self._overrides[text]) if text in self._overrides else vec
            for text, vec in zip(texts, fallback)
        ]


def _base_spec(**budget_overrides) -> DTERunSpec:
    budget_kwargs = {
        "max_committed_search_nodes": 10,
        "max_iterations": 5,
        "allocation_mass_per_iteration": 3,
        "max_children_per_iteration": 5,
        "max_relation_pairs_per_episode": 3,
        "max_relation_enrichment_pairs": 0,
        "min_iterations_before_synthesis": 2,
        "controller_graph_k": 2,
        "volume_bandwidth": 1.0,
    }
    budget_kwargs.update(budget_overrides)
    return DTERunSpec(
        problem="one-action Boltzmann feedback acceptance",
        goal="verify exact quantile selection and execution-transition returns",
        budget=BudgetSpec(**budget_kwargs),
        embedding_provider="hash",
        embedding_dimension=8,
        role_isolation_mode="shared_context_single_agent",
    )


def _diagnostics() -> RuntimeDiagnostics:
    return RuntimeDiagnostics(
        adapter_name="acceptance-test",
        transport_name="in-process",
        profile="native-autonomous",
        usage_source="unavailable",
    )


def _executor_result(req, candidates):
    output = ExecutorEpisodeOutput(nodes=candidates)
    return EpisodeResult(
        episode_id=req.episode_id,
        attempt_id=req.attempt_id,
        run_id=req.run_id,
        role="executor",
        input_graph_revision=req.input_graph_revision,
        selected_node_revisions=req.selected_node_revisions,
        status="completed",
        structured_output=output,
        runtime_diagnostics=_diagnostics(),
        output_hash=compute_output_hash(output, req.output_schema_version),
        schema_version=req.output_schema_version,
    )


def _relation_result(req, relation_type: str = "equivalent"):
    observations = []
    for pair in req.relation_payload.candidate_pairs:
        fields = dict(
            candidate_id=pair.candidate_id,
            left_node_id=pair.left.node_id,
            right_node_id=pair.right.node_id,
            relation_type=relation_type,
            confidence=0.9,
            rationale=f"acceptance {relation_type}",
            evidence_refs=[],
            materiality_assessment="material",
        )
        if relation_type == "equivalent":
            fields.update(merge_recommended=True)
        elif relation_type == "conflict":
            fields.update(conflict_summary="disagreement", disclosure_required=True)
        elif relation_type == "complementary":
            fields.update(complementarity_summary="complementary")
        else:
            fields.update(independence_summary="independent")
        observations.append(RelationObservation(**fields))
    output = RelationEpisodeOutput(observations=observations)
    return EpisodeResult(
        episode_id=req.episode_id,
        attempt_id=req.attempt_id,
        run_id=req.run_id,
        role="relation",
        input_graph_revision=req.input_graph_revision,
        selected_node_revisions=req.selected_node_revisions,
        status="completed",
        structured_output=output,
        runtime_diagnostics=_diagnostics(),
        output_hash=compute_output_hash(output, req.output_schema_version),
        schema_version=req.output_schema_version,
    )


def _independent_reference_step(state, provider, quantile: float | None = None):
    """Independent inline reference for atlas volume returns, V, SD, U, T, p, and quantile pick."""
    atlas = freeze_reference_atlas(
        list(combined_reference_nodes(state.initial_nodes)),
        provider=provider,
        graph_k=state.spec.budget.controller_graph_k,
    )
    prepared = prepared_atlas_geometry(atlas)
    frontier = [node for node in state.nodes if node.status == "frontier"]
    frontier_texts = [canonical_transition_text(node) for node in frontier]
    frontier_emb = np.asarray(provider.embed_texts(frontier_texts), dtype=float)
    frontier_sparse, frontier_profiles = prepared.project_queries(frontier_emb)

    bandwidth = float(state.spec.budget.volume_bandwidth)
    committed = [
        record
        for record in state.execution_transitions
        if record.provenance_status == "committed_execution"
    ]
    realized_by_tid: dict[str, float] = {}
    if not committed:
        values = np.zeros(len(frontier), dtype=float)
    else:
        parent_texts = [
            canonical_transition_text_from_snapshot(record.parent_transition)
            for record in committed
        ]
        child_texts = [
            canonical_transition_text_from_snapshot(record.child_transition)
            for record in committed
        ]
        parent_emb = np.asarray(provider.embed_texts(parent_texts), dtype=float)
        child_emb = np.asarray(provider.embed_texts(child_texts), dtype=float)
        parent_sparse, parent_profiles = prepared.project_queries(parent_emb)
        _, child_profiles = prepared.project_queries(child_emb)

        realized_list: list[float] = []
        for idx, record in enumerate(committed):
            radius = float(np.max(np.abs(parent_profiles[idx] - child_profiles[idx])))
            active_indices, active_weights = parent_sparse[idx]
            val = 0.0
            for ref_idx, weight in zip(active_indices, active_weights):
                prof_r, prof_v = prepared.volume_profile(int(ref_idx))
                val += float(weight) * float(_evaluate_volume_profile(prof_r, prof_v, np.asarray([radius]))[0])
            realized_list.append(val)
            realized_by_tid[record.transition_id] = val
        realized_arr = np.asarray(realized_list, dtype=float)

        radii_lh = _linf_distance_matrix(frontier_profiles, parent_profiles)
        dist_lh = np.zeros_like(radii_lh, dtype=float)
        for row_idx, (active_indices, active_weights) in enumerate(frontier_sparse):
            for ref_idx, weight in zip(active_indices, active_weights):
                prof_r, prof_v = prepared.volume_profile(int(ref_idx))
                dist_lh[row_idx] += float(weight) * _evaluate_volume_profile(
                    prof_r, prof_v, radii_lh[row_idx]
                )
        reg_w = np.exp(-dist_lh / bandwidth)
        mass = np.sum(reg_w, axis=1)
        values = np.divide(
            reg_w @ realized_arr,
            mass,
            out=np.zeros(len(frontier), dtype=float),
            where=mass > np.finfo(float).tiny,
        )

    live_radii = _linf_distance_matrix(frontier_profiles, frontier_profiles)
    live_dist = np.zeros_like(live_radii, dtype=float)
    for row_idx, (active_indices, active_weights) in enumerate(frontier_sparse):
        for ref_idx, weight in zip(active_indices, active_weights):
            prof_r, prof_v = prepared.volume_profile(int(ref_idx))
            live_dist[row_idx] += float(weight) * _evaluate_volume_profile(
                prof_r, prof_v, live_radii[row_idx]
            )
    np.fill_diagonal(live_dist, 0.0)
    occupancy = np.clip(
        np.mean(np.exp(-live_dist / bandwidth), axis=1),
        np.finfo(float).tiny,
        1.0,
    )
    reward_vals = np.zeros_like(frontier_profiles, dtype=float)
    for row_idx, (active_indices, active_weights) in enumerate(frontier_sparse):
        for ref_idx, weight in zip(active_indices, active_weights):
            prof_r, prof_v = prepared.volume_profile(int(ref_idx))
            reward_vals[row_idx] += float(weight) * _evaluate_volume_profile(
                prof_r, prof_v, frontier_profiles[row_idx]
            )
    stats = [
        _node_reward_sd_from_volumes(
            frontier_profiles[i],
            prepared.cell_volumes,
            float(occupancy[i]),
            reward_values=reward_vals[i],
        )
        for i in range(len(frontier))
    ]
    sd = np.asarray([float(item["volume_reward_sd"]) for item in stats], dtype=float)
    h_frontier = float(np.mean([float(item["target_entropy"]) for item in stats]))
    ucb = values + sd
    temp = float(temperature_for_target_entropy(ucb, h_frontier))
    if temp <= 0.0:
        winners = ucb == np.max(ucb)
        probs = winners.astype(float) / float(np.sum(winners))
    else:
        weights = np.exp((ucb - np.max(ucb)) / temp)
        probs = weights / np.sum(weights)

    selected_id = None
    if quantile is not None:
        cumulative = np.cumsum(probs / np.sum(probs))
        idx = min(int(np.searchsorted(cumulative, float(quantile), side="right")), len(probs) - 1)
        selected_id = frontier[idx].node_id

    return {
        "atlas_identity": atlas.identity,
        "frontier_node_ids": [node.node_id for node in frontier],
        "realized_returns": realized_by_tid,
        "values": {node.node_id: float(v) for node, v in zip(frontier, values)},
        "uncertainties": {node.node_id: float(s) for node, s in zip(frontier, sd)},
        "ucb_scores": {node.node_id: float(u) for node, u in zip(frontier, ucb)},
        "effective_temperature": temp,
        "selection_probabilities": {node.node_id: float(p) for node, p in zip(frontier, probs)},
        "selected_parent_node_id": selected_id,
    }


def _non_argmax_quantile(probs_by_id: dict[str, float], frontier_ids: list[str]) -> tuple[float, str, str]:
    probs = np.asarray([probs_by_id[nid] for nid in frontier_ids], dtype=float)
    probs = probs / np.sum(probs)
    argmax_idx = int(np.argmax(probs))
    candidate_indices = [i for i in range(len(frontier_ids)) if i != argmax_idx and probs[i] > 0.0]
    assert candidate_indices, f"Expected a non-argmax parent with positive probability, got {probs_by_id}"
    target_idx = candidate_indices[-1]
    cumulative = np.cumsum(probs)
    lower = 0.0 if target_idx == 0 else float(cumulative[target_idx - 1])
    upper = float(cumulative[target_idx])
    q = lower + 0.5 * (upper - lower)
    return q, frontier_ids[target_idx], frontier_ids[argmax_idx]


def _assert_record_matches_reference(record, ref, q: float, *, expected_frontier: list[str]) -> None:
    assert record.atlas_identity == ref["atlas_identity"]
    assert record.allocation_policy == "one_action_boltzmann_v1"
    assert record.frontier_node_ids == expected_frontier == ref["frontier_node_ids"]
    assert record.selection_quantile == pytest.approx(q)
    assert record.selection_quantile_source == "explicit"
    assert record.selected_parent_node_id == ref["selected_parent_node_id"]
    assert record.effective_temperature == pytest.approx(ref["effective_temperature"])
    assert set(record.realized_returns) == set(ref["realized_returns"])
    for tid, val in ref["realized_returns"].items():
        assert record.realized_returns[tid] == pytest.approx(val)
    for nid in expected_frontier:
        assert record.values[nid] == pytest.approx(ref["values"][nid])
        assert record.uncertainties[nid] == pytest.approx(ref["uncertainties"][nid])
        assert record.ucb_scores[nid] == pytest.approx(ref["ucb_scores"][nid])
        assert record.selection_probabilities[nid] == pytest.approx(ref["selection_probabilities"][nid])
    expected_alloc = {
        nid: (1 if nid == ref["selected_parent_node_id"] else 0)
        for nid in expected_frontier
    }
    assert record.allocations == expected_alloc


def test_multi_step_one_action_matches_independent_reference_and_picks_non_argmax(tmp_path):
    roots = [
        completed_node(
            node_id="r0",
            claim="subspace invariant A",
            retrospective_method="spectral decomposition",
            epistemic_change_kind="sharper_unknown",
            epistemic_change="narrowed to rank-one projections",
        ),
        completed_node(
            node_id="r1",
            claim="subspace invariant B",
            retrospective_method="duality transformation",
            epistemic_change_kind="new_understanding",
            epistemic_change="mapped problem to dual invariant cone",
        ),
        completed_node(
            node_id="r2",
            claim="subspace invariant C",
            retrospective_method="counterexample probe",
            epistemic_change_kind="no_material_change",
            epistemic_change="checked nilpotent case without separating branches",
        ),
    ]
    c1 = completed_candidate(
        node_id="c1",
        claim="child one after first step",
        retrospective_method="explicit block construction",
        epistemic_change_kind="new_understanding",
        epistemic_change="constructed nontrivial invariant block from parent",
    )
    c2 = completed_candidate(
        node_id="c2",
        claim="child two after second step",
        retrospective_method="boundary degeneration test",
        epistemic_change_kind="sharper_unknown",
        epistemic_change="isolated singular boundary condition on frontier",
    )
    # Place roots and children at well-separated unit vectors so probabilities and
    # realized returns are strictly positive and non-degenerate.
    overrides = {
        canonical_transition_text(roots[0]): [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        canonical_transition_text(roots[1]): [0.85, 0.52, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        canonical_transition_text(roots[2]): [0.2, 0.1, 0.97, 0.0, 0.0, 0.0, 0.0, 0.0],
        canonical_transition_text(c1): [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        canonical_transition_text(c2): [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    }
    provider = _LookupEmbeddingProvider(dim=8, overrides=overrides)
    run_dir = tmp_path / "run"
    app.create_app_run(run_dir, _base_spec(), roots)

    # Step 1: pick a deliberate non-argmax parent via explicit quantile.
    state0 = app.load_app_run(run_dir)
    probe1 = _independent_reference_step(state0, provider)
    q1, non_argmax_parent, argmax_parent = _non_argmax_quantile(
        probe1["selection_probabilities"], probe1["frontier_node_ids"]
    )
    assert non_argmax_parent != argmax_parent
    ref1 = _independent_reference_step(state0, provider, q1)
    assert ref1["selected_parent_node_id"] == non_argmax_parent

    req1 = app.next_app_episode(
        run_dir, embedding_provider=provider, selection_quantile=q1
    ).request
    assert req1 is not None and req1.role == "executor"
    assert req1.parent_node_id == non_argmax_parent
    assert req1.max_returned_children == 1

    state1 = app.load_app_run(run_dir)
    assert len(state1.execution_transitions) == 0
    _assert_record_matches_reference(
        state1.controller_iteration_records[-1],
        ref1,
        q1,
        expected_frontier=["r0", "r1", "r2"],
    )

    c1.parent_ids = [req1.parent_node_id]
    outcome1 = app.submit_app_episode_result(run_dir, _executor_result(req1, [c1])).commit_outcome
    assert outcome1.accepted is True

    # Step 2: replaced frontier contains c1 and excludes step-1 parent; non-zero R and V.
    state1_after = app.load_app_run(run_dir)
    assert len(state1_after.execution_transitions) == 1
    expected_frontier_2 = [nid for nid in ["r0", "r1", "r2"] if nid != req1.parent_node_id] + ["c1"]
    probe2 = _independent_reference_step(state1_after, provider)
    q2, p2_target, p2_argmax = _non_argmax_quantile(
        probe2["selection_probabilities"], probe2["frontier_node_ids"]
    )
    ref2 = _independent_reference_step(state1_after, provider, q2)
    assert ref2["selected_parent_node_id"] == p2_target
    assert p2_target != p2_argmax
    assert len(ref2["realized_returns"]) == 1
    assert next(iter(ref2["realized_returns"].values())) > 0.0
    assert any(val > 0.0 for val in ref2["values"].values())

    req2 = app.next_app_episode(
        run_dir, embedding_provider=provider, selection_quantile=q2
    ).request
    assert req2 is not None and req2.role == "executor"
    assert req2.parent_node_id == p2_target
    state2 = app.load_app_run(run_dir)
    _assert_record_matches_reference(
        state2.controller_iteration_records[-1],
        ref2,
        q2,
        expected_frontier=expected_frontier_2,
    )

    c2.parent_ids = [req2.parent_node_id]
    outcome2 = app.submit_app_episode_result(run_dir, _executor_result(req2, [c2])).commit_outcome
    assert outcome2.accepted is True

    # Step 3: replaced frontier contains c2 and excludes step-2 parent; R has 2 entries.
    state2_after = app.load_app_run(run_dir)
    assert len(state2_after.execution_transitions) == 2
    expected_frontier_3 = [nid for nid in expected_frontier_2 if nid != req2.parent_node_id] + ["c2"]
    q3 = 0.37
    ref3 = _independent_reference_step(state2_after, provider, q3)
    assert len(ref3["realized_returns"]) == 2

    req3 = app.next_app_episode(
        run_dir, embedding_provider=provider, selection_quantile=q3
    ).request
    assert req3 is not None and req3.role == "executor"
    assert req3.parent_node_id == ref3["selected_parent_node_id"]
    state3 = app.load_app_run(run_dir)
    _assert_record_matches_reference(
        state3.controller_iteration_records[-1],
        ref3,
        q3,
        expected_frontier=expected_frontier_3,
    )
    assert [r.transition_id for r in state3.execution_transitions] == list(
        ref3["realized_returns"].keys()
    )


def test_restart_reload_preserves_grant_and_audit_state(tmp_path):
    provider = HashEmbeddingProvider(dim=8)
    roots = [completed_node(node_id=f"r{i}", claim=f"root {i}") for i in range(3)]
    run_dir = tmp_path / "restart"
    app.create_app_run(run_dir, _base_spec(), roots)

    req1 = app.next_app_episode(
        run_dir, embedding_provider=provider, selection_quantile=0.25
    ).request
    assert req1 is not None
    child = completed_candidate(node_id="c1", parent_ids=[req1.parent_node_id], claim="child 1")
    assert app.submit_app_episode_result(run_dir, _executor_result(req1, [child])).commit_outcome.accepted

    before_reload = app.load_app_run(run_dir).model_dump(mode="json")
    after_reload = app.load_app_run(run_dir).model_dump(mode="json")
    assert before_reload == after_reload

    req2 = app.next_app_episode(
        run_dir, embedding_provider=provider, selection_quantile=0.6
    ).request
    assert req2 is not None and req2.role == "executor"
    reloaded = app.load_app_run(run_dir)
    rec = reloaded.controller_iteration_records[-1]
    assert req2.parent_node_id == rec.selected_parent_node_id
    assert rec.selection_quantile == pytest.approx(0.6)
    assert rec.selection_quantile_source == "explicit"
    assert len(reloaded.execution_transitions) == 1
    assert req1.parent_node_id not in rec.frontier_node_ids
    assert "c1" in rec.frontier_node_ids


def test_rejection_and_retry_do_not_double_count_execution_transition(tmp_path):
    provider = HashEmbeddingProvider(dim=8)
    roots = [completed_node(node_id=f"r{i}", claim=f"root {i}") for i in range(2)]
    run_dir = tmp_path / "retry"
    app.create_app_run(run_dir, _base_spec(), roots)

    req = app.next_app_episode(run_dir, embedding_provider=provider, selection_quantile=0.4).request
    assert req is not None

    # Returning 2 children violates max_returned_children=1 and must be rejected.
    bad_children = [
        completed_candidate(node_id="bad1", parent_ids=[req.parent_node_id], claim="too many 1"),
        completed_candidate(node_id="bad2", parent_ids=[req.parent_node_id], claim="too many 2"),
    ]
    rejected = app.submit_app_episode_result(run_dir, _executor_result(req, bad_children))
    assert rejected.commit_outcome.accepted is False

    mid_state = app.load_app_run(run_dir)
    assert mid_state.execution_transitions == []
    assert next(n for n in mid_state.nodes if n.node_id == req.parent_node_id).status == "frontier"

    retry_outcome = app.retry_app_episode(run_dir, req.episode_id)
    assert retry_outcome.status == "in_progress"
    assert retry_outcome.attempt_id != req.attempt_id
    req_retry = app.next_app_episode(run_dir, embedding_provider=provider).request
    assert req_retry is not None and req_retry.attempt_id != req.attempt_id
    assert req_retry.parent_node_id == req.parent_node_id

    good = completed_candidate(node_id="c1", parent_ids=[req_retry.parent_node_id], claim="valid child")
    committed = app.submit_app_episode_result(run_dir, _executor_result(req_retry, [good]))
    assert committed.commit_outcome.accepted is True

    final_state = app.load_app_run(run_dir)
    assert len(final_state.execution_transitions) == 1
    assert final_state.execution_transitions[0].child_node_id == "c1"
    _, kde = estimate_frontier_kde_state(
        final_state.nodes,
        provider=provider,
        expected_dimension=8,
        reference_roots=final_state.initial_nodes,
        execution_transitions=final_state.execution_transitions,
    )
    assert len(kde.realized_returns) == 1


def test_empty_commit_closes_parent_without_execution_transition(tmp_path):
    provider = HashEmbeddingProvider(dim=8)
    roots = [completed_node(node_id=f"r{i}", claim=f"root {i}") for i in range(2)]
    run_dir = tmp_path / "empty-commit"
    app.create_app_run(run_dir, _base_spec(), roots)

    req1 = app.next_app_episode(run_dir, embedding_provider=provider, selection_quantile=0.2).request
    assert req1 is not None
    outcome = app.submit_app_episode_result(run_dir, _executor_result(req1, [])).commit_outcome
    assert outcome.accepted is True

    mid = app.load_app_run(run_dir)
    assert next(n for n in mid.nodes if n.node_id == req1.parent_node_id).status == "closed"
    assert mid.execution_transitions == []

    req2 = app.next_app_episode(run_dir, embedding_provider=provider, selection_quantile=0.5).request
    assert req2 is not None and req2.role == "executor"
    assert req2.parent_node_id != req1.parent_node_id
    after = app.load_app_run(run_dir)
    rec = after.controller_iteration_records[-1]
    assert req1.parent_node_id not in rec.frontier_node_ids
    assert rec.realized_returns == {}


def test_deterministic_replay_with_identical_run_id(tmp_path):
    provider = HashEmbeddingProvider(dim=8)
    roots = [completed_node(node_id=f"r{i}", claim=f"root {i}") for i in range(3)]
    run_a = tmp_path / "run-a"
    run_b = tmp_path / "run-b"
    app.create_app_run(run_a, _base_spec(), roots)
    # Copy the exact initial state (including run_id) to simulate identical replay.
    run_b.mkdir()
    (run_b / "app_run_state.json").write_bytes((run_a / "app_run_state.json").read_bytes())

    req_a = app.next_app_episode(run_a, embedding_provider=provider).request
    req_b = app.next_app_episode(run_b, embedding_provider=provider).request
    assert req_a is not None and req_b is not None

    state_a = app.load_app_run(run_a)
    state_b = app.load_app_run(run_b)
    rec_a = state_a.controller_iteration_records[-1]
    rec_b = state_b.controller_iteration_records[-1]
    expected_q = derive_selection_quantile(
        run_id=state_a.run_id,
        iteration=rec_a.iteration,
        graph_revision=rec_a.input_graph_revision,
    )
    assert rec_a.selection_quantile_source == "deterministic_hash_v1"
    assert rec_b.selection_quantile_source == "deterministic_hash_v1"
    assert rec_a.selection_quantile == expected_q
    assert rec_b.selection_quantile == expected_q
    assert rec_a.selection_probabilities == rec_b.selection_probabilities
    assert rec_a.selected_parent_node_id == rec_b.selected_parent_node_id == req_a.parent_node_id == req_b.parent_node_id


@pytest.mark.parametrize(
    "budget_overrides,expected_records",
    [
        ({"max_committed_search_nodes": 3, "max_iterations": 5}, 1),
        ({"max_committed_search_nodes": 10, "max_iterations": 1}, 1),
    ],
)
def test_exhausted_budgets_terminate_cleanly_without_over_granting(
    tmp_path, budget_overrides, expected_records
):
    provider = HashEmbeddingProvider(dim=8)
    roots = [completed_node(node_id=f"r{i}", claim=f"root {i}") for i in range(2)]
    run_dir = tmp_path / "exhausted"
    app.create_app_run(run_dir, _base_spec(**budget_overrides), roots)

    req1 = app.next_app_episode(run_dir, embedding_provider=provider, selection_quantile=0.1).request
    assert req1 is not None and req1.role == "executor"
    child = completed_candidate(node_id="c1", parent_ids=[req1.parent_node_id], claim="child 1")
    assert app.submit_app_episode_result(run_dir, _executor_result(req1, [child])).commit_outcome.accepted

    step2 = app.next_app_episode(run_dir, embedding_provider=provider, selection_quantile=0.1)
    assert step2.controller_action in {"ready_for_synthesis", "run_complete"}
    assert step2.request is None
    final_state = app.load_app_run(run_dir)
    assert len(final_state.controller_iteration_records) == expected_records
    assert len(final_state.nodes) == 3


@pytest.mark.parametrize("tamper_kind", ["duplicate_id", "modified_snapshot", "selected_parent"])
def test_tampering_execution_history_or_selected_parent_fails_closed(tmp_path, tamper_kind):
    provider = HashEmbeddingProvider(dim=8)
    roots = [completed_node(node_id=f"r{i}", claim=f"root {i}") for i in range(2)]
    run_dir = tmp_path / f"tamper-{tamper_kind}"
    app.create_app_run(run_dir, _base_spec(), roots)

    req = app.next_app_episode(run_dir, embedding_provider=provider, selection_quantile=0.3).request
    assert req is not None
    child = completed_candidate(node_id="c1", parent_ids=[req.parent_node_id], claim="child 1")
    assert app.submit_app_episode_result(run_dir, _executor_result(req, [child])).commit_outcome.accepted

    state_path = run_dir / "app_run_state.json"
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    if tamper_kind == "duplicate_id":
        raw["execution_transitions"].append(deepcopy(raw["execution_transitions"][0]))
    elif tamper_kind == "modified_snapshot":
        raw["execution_transitions"][0]["child_transition"]["epistemic_change"] = "tampered snapshot"
    else:
        current = raw["controller_iteration_records"][-1]["selected_parent_node_id"]
        raw["controller_iteration_records"][-1]["selected_parent_node_id"] = (
            "r1" if current == "r0" else "r0"
        )
    state_path.write_text(json.dumps(raw, allow_nan=False), encoding="utf-8")

    with pytest.raises(ValueError):
        app.load_app_run(run_dir)


def test_multi_parent_child_attributes_only_executed_parent(tmp_path):
    provider = HashEmbeddingProvider(dim=8)
    roots = [completed_node(node_id=f"r{i}", claim=f"root {i}") for i in range(2)]
    run_dir = tmp_path / "multi-parent"
    app.create_app_run(run_dir, _base_spec(), roots)

    req = app.next_app_episode(run_dir, embedding_provider=provider, selection_quantile=0.2).request
    assert req is not None
    other = "r1" if req.parent_node_id == "r0" else "r0"
    child = completed_candidate(
        node_id="c1",
        parent_ids=[req.parent_node_id, other],
        claim="multi-parent child",
    )
    assert app.submit_app_episode_result(run_dir, _executor_result(req, [child])).commit_outcome.accepted

    state = app.load_app_run(run_dir)
    saved_child = next(n for n in state.nodes if n.node_id == "c1")
    assert saved_child.parent_ids == [req.parent_node_id, other]
    assert saved_child.executed_parent_id == req.parent_node_id
    assert saved_child.execution_parent_recorded is True
    assert len(state.execution_transitions) == 1
    assert state.execution_transitions[0].parent_node_id == req.parent_node_id

    _, kde_explicit = estimate_frontier_kde_state(
        state.nodes,
        provider=provider,
        expected_dimension=8,
        reference_roots=state.initial_nodes,
        execution_transitions=state.execution_transitions,
    )
    _, kde_direct = estimate_frontier_kde_state(
        state.nodes,
        provider=provider,
        expected_dimension=8,
        reference_roots=state.initial_nodes,
    )
    assert len(kde_explicit.realized_returns) == 1
    assert len(kde_direct.realized_returns) == 1
    np.testing.assert_allclose(kde_explicit.realized_returns, kde_direct.realized_returns)


def test_app_run_equivalent_merge_reload_and_rescore_no_phantom_edges(tmp_path):
    provider = HashEmbeddingProvider(dim=8)
    roots = [
        completed_node(
            node_id="r0",
            claim="The zero operator preserves every invariant subspace line.",
            retrospective_method="direct restriction",
            epistemic_change_kind="sharper_unknown",
            epistemic_change="isolated zero operator case",
        ),
        completed_node(
            node_id="r1",
            claim="Spectral decomposition diagonalizes generic operators.",
            retrospective_method="eigenvalue analysis",
            epistemic_change_kind="new_understanding",
            epistemic_change="separated diagonalizable case",
        ),
    ]
    run_dir = tmp_path / "app-merge"
    spec = _base_spec(
        max_iterations=1,
        max_relation_enrichment_pairs=1,
        max_relation_pairs_per_episode=2,
    )
    app.create_app_run(run_dir, spec, roots)

    req1 = app.next_app_episode(run_dir, embedding_provider=provider, selection_quantile=0.2).request
    assert req1 is not None and req1.role == "executor"
    other = "r1" if req1.parent_node_id == "r0" else "r0"
    child = completed_candidate(
        node_id="c1",
        parent_ids=[req1.parent_node_id],
        claim=next(n.claim for n in roots if n.node_id == other),
        rationale="same conclusion via child derivation",
        retrospective_method="dual subspace check",
        epistemic_change_kind="new_understanding",
        epistemic_change="confirmed identical invariant statement",
    )
    assert app.submit_app_episode_result(run_dir, _executor_result(req1, [child])).commit_outcome.accepted

    before_merge = app.load_app_run(run_dir)
    assert len(before_merge.execution_transitions) == 1
    before_transitions = deepcopy(before_merge.execution_transitions)
    _, kde_before = estimate_frontier_kde_state(
        before_merge.nodes,
        provider=provider,
        expected_dimension=8,
        reference_roots=before_merge.initial_nodes,
        execution_transitions=before_merge.execution_transitions,
    )

    relation_merged = False
    for _ in range(5):
        step = app.next_app_episode(run_dir, embedding_provider=provider)
        if step.request is None:
            break
        if step.request.role == "relation":
            outcome = app.submit_app_episode_result(
                run_dir, _relation_result(step.request, "equivalent")
            ).commit_outcome
            assert outcome.accepted is True
            relation_merged = True
            break
    assert relation_merged is True

    after_merge = app.load_app_run(run_dir)
    assert len(after_merge.merge_applications) >= 1
    assert after_merge.execution_transitions == before_transitions

    _, kde_after_explicit = estimate_frontier_kde_state(
        after_merge.nodes,
        provider=provider,
        expected_dimension=8,
        reference_roots=after_merge.initial_nodes,
        execution_transitions=after_merge.execution_transitions,
    )
    _, kde_after_direct = estimate_frontier_kde_state(
        after_merge.nodes,
        provider=provider,
        expected_dimension=8,
        reference_roots=after_merge.initial_nodes,
    )
    np.testing.assert_allclose(kde_after_explicit.realized_returns, kde_before.realized_returns)
    np.testing.assert_allclose(kde_after_direct.realized_returns, kde_before.realized_returns)


def test_root_child_equivalent_merge_has_no_phantom_root_edge():
    root = completed_node(node_id="root", claim="shared claim", parent_ids=[])
    other = completed_node(node_id="other", claim="separate parent", status="closed")
    child = completed_node(node_id="child", claim="shared claim", parent_ids=["other"])
    nodes = [root, other, child]
    revisions = {node.node_id: 0 for node in nodes}

    apply_relation_equivalent_merge(
        nodes,
        revisions,
        source_node_ids=["root", "child"],
        relation_record_id="rel-root-child",
        applied_graph_revision=1,
        applied_at="2026-12-20T00:00:00+00:00",
    )
    merged_root = next(node for node in nodes if node.node_id == "root")
    assert merged_root.executed_parent_id is None
    assert merged_root.execution_parent_recorded is True
    assert all(child_node.node_id != "root" for _, child_node in _collect_valid_history_edges(nodes))


def test_remeasure_execution_transitions_reflects_changed_atlas(tmp_path):
    provider = HashEmbeddingProvider(dim=8)
    roots = [
        completed_node(
            node_id="r0",
            claim="root zero",
            retrospective_method="direct construction",
            epistemic_change_kind="sharper_unknown",
            epistemic_change="narrowed branch zero",
        ),
        completed_node(
            node_id="r1",
            claim="root one",
            retrospective_method="duality mapping",
            epistemic_change_kind="new_understanding",
            epistemic_change="mapped branch one",
        ),
    ]
    run_dir = tmp_path / "remeasure"
    app.create_app_run(run_dir, _base_spec(), roots)
    req = app.next_app_episode(run_dir, embedding_provider=provider, selection_quantile=0.2).request
    assert req is not None
    child = completed_candidate(
        node_id="c1",
        parent_ids=[req.parent_node_id],
        claim="child transition",
        retrospective_method="counterexample construction",
        epistemic_change_kind="new_understanding",
        epistemic_change="refuted branch assumption",
    )
    assert app.submit_app_episode_result(run_dir, _executor_result(req, [child])).commit_outcome.accepted

    state = app.load_app_run(run_dir)
    records = state.execution_transitions
    assert len(records) == 1

    atlas_k2 = freeze_reference_atlas(
        list(combined_reference_nodes(state.initial_nodes)), provider=provider, graph_k=2
    )
    extra_cells = [
        completed_node(
            node_id=f"extra-{i}",
            claim="extra atlas anchor",
            status="archived",
            retrospective_method=f"extra method {i}",
            epistemic_change_kind="new_understanding",
            epistemic_change=f"extra anchor cell {i}",
        )
        for i in range(12)
    ]
    atlas_expanded = freeze_reference_atlas(
        list(packaged_reference_nodes()) + list(state.initial_nodes) + extra_cells,
        provider=provider,
        graph_k=4,
    )
    assert atlas_k2.identity != atlas_expanded.identity

    _, returns_k2, tids_k2 = remeasure_execution_transitions(
        records, atlas=atlas_k2, provider=provider
    )
    _, returns_expanded, tids_expanded = remeasure_execution_transitions(
        records, atlas=atlas_expanded, provider=provider
    )
    assert tids_k2 == tids_expanded == [records[0].transition_id]
    assert returns_k2.shape == returns_expanded.shape == (1,)
    assert not np.isclose(returns_k2[0], returns_expanded[0])


def test_legacy_run_loads_read_only_and_tags_unverified_history(tmp_path):
    from dte_backend.observability import _load_state_read_only

    provider = HashEmbeddingProvider(dim=8)
    roots = [completed_node(node_id="r0", claim="legacy root")]

    # (a) Valid legacy run missing allocation_policy and execution_transitions loads
    # cleanly via load_app_run without rewriting app_run_state.json on disk.
    valid_dir = tmp_path / "legacy-valid"
    app.create_app_run(valid_dir, _base_spec(), roots)
    req = app.next_app_episode(valid_dir, embedding_provider=provider, selection_quantile=0.2).request
    assert req is not None
    child = completed_candidate(node_id="c1", parent_ids=["r0"], claim="legacy committed child")
    assert app.submit_app_episode_result(valid_dir, _executor_result(req, [child])).commit_outcome.accepted

    valid_state_path = valid_dir / "app_run_state.json"
    raw_valid = json.loads(valid_state_path.read_text(encoding="utf-8"))
    legacy_budget = dict(raw_valid["spec"]["budget"])
    legacy_budget.pop("allocation_policy", None)
    legacy_spec = dict(raw_valid["spec"])
    legacy_spec["budget"] = legacy_budget
    raw_valid["spec"] = legacy_spec
    raw_valid["spec_hash"] = hashlib.sha256(
        json.dumps(legacy_spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    raw_valid.pop("execution_transitions", None)
    raw_valid["controller_iteration_records"][0]["allocation_policy"] = "batch_quota_compat_v1"
    valid_state_path.write_text(json.dumps(raw_valid, allow_nan=False), encoding="utf-8")

    valid_bytes_before = valid_state_path.read_bytes()
    loaded_valid = app.load_app_run(valid_dir)
    assert valid_state_path.read_bytes() == valid_bytes_before
    assert loaded_valid.spec.budget.allocation_policy == "batch_quota_compat_v1"
    assert len(loaded_valid.execution_transitions) == 1
    assert loaded_valid.execution_transitions[0].provenance_status == "committed_execution"

    # (b) Unrestorable legacy history (non-initial node lacking any Executor episode origin)
    # is rejected by strict load_app_run, while read-only observability loads it without
    # rewriting disk bytes, tags it legacy_inferred_unverified, and reports the limitation.
    orphan_dir = tmp_path / "legacy-orphan"
    app.create_app_run(orphan_dir, _base_spec(), roots)
    orphan_state_path = orphan_dir / "app_run_state.json"
    raw_orphan = json.loads(orphan_state_path.read_text(encoding="utf-8"))
    orphan_budget = dict(raw_orphan["spec"]["budget"])
    orphan_budget.pop("allocation_policy", None)
    orphan_spec = dict(raw_orphan["spec"])
    orphan_spec["budget"] = orphan_budget
    raw_orphan["spec"] = orphan_spec
    raw_orphan["spec_hash"] = hashlib.sha256(
        json.dumps(orphan_spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    raw_orphan.pop("execution_transitions", None)
    orphan_child = completed_node(
        node_id="legacy-orphan",
        claim="legacy orphan node",
        parent_ids=["r0"],
    ).model_dump(mode="json")
    raw_orphan["nodes"].append(orphan_child)
    raw_orphan["node_revisions"]["legacy-orphan"] = 0
    orphan_state_path.write_text(json.dumps(raw_orphan, allow_nan=False), encoding="utf-8")

    orphan_bytes_before = orphan_state_path.read_bytes()
    with pytest.raises(ValueError, match="producer outputs"):
        app.load_app_run(orphan_dir)
    assert orphan_state_path.read_bytes() == orphan_bytes_before

    ro_state, *_ = _load_state_read_only(orphan_dir)
    assert orphan_state_path.read_bytes() == orphan_bytes_before
    assert ro_state is not None
    assert ro_state.spec.budget.allocation_policy == "batch_quota_compat_v1"
    assert len(ro_state.execution_transitions) == 1
    assert ro_state.execution_transitions[0].provenance_status == "legacy_inferred_unverified"

    atlas = freeze_reference_atlas(
        list(combined_reference_nodes(ro_state.initial_nodes)), provider=provider, graph_k=2
    )
    _, excluded_returns, excluded_ids = remeasure_execution_transitions(
        ro_state.execution_transitions,
        atlas=atlas,
        provider=provider,
        include_legacy_unverified=False,
    )
    _, included_returns, included_ids = remeasure_execution_transitions(
        ro_state.execution_transitions,
        atlas=atlas,
        provider=provider,
        include_legacy_unverified=True,
    )
    assert excluded_returns.size == 0 and excluded_ids == []
    assert included_returns.size == 1 and included_ids == [
        ro_state.execution_transitions[0].transition_id
    ]

    summary = build_run_observability_summary(orphan_dir)
    assert orphan_state_path.read_bytes() == orphan_bytes_before
    assert "execution_history_provenance:legacy_inferred_unverified:1" in summary.data_quality.limitations


def test_explicit_batch_quota_compat_mode_and_symmetric_rounding(tmp_path):
    provider = HashEmbeddingProvider(dim=8)
    roots = [completed_node(node_id=f"r{i}", claim=f"root {i}") for i in range(3)]
    run_dir = tmp_path / "batch-compat"
    app.create_app_run(
        run_dir, _base_spec(allocation_policy="batch_quota_compat_v1"), roots
    )
    req = app.next_app_episode(run_dir, embedding_provider=provider).request
    assert req is not None
    state = app.load_app_run(run_dir)
    assert state.controller_iteration_records[0].allocation_policy == "batch_quota_compat_v1"

    summary = build_run_observability_summary(run_dir)
    assert summary.run.budget.allocation_policy == "batch_quota_compat_v1"
    assert summary.controller_trajectory[0].allocation_policy == "batch_quota_compat_v1"

    ids = [str(i) for i in range(7)]
    forward = boltzmann_allocation([1.0] * 7, 3, 5, ids, temperature=1.0)
    reversed_counts = boltzmann_allocation([1.0] * 7, 3, 5, list(reversed(ids)), temperature=1.0)
    assert sum(forward) == 3 > 0
    assert dict(zip(ids, forward)) == dict(zip(reversed(ids), reversed_counts))


def test_observational_field_invariance_scoring_and_selection(tmp_path):
    provider = HashEmbeddingProvider(dim=8)
    roots = [completed_node(node_id=f"r{i}", claim=f"root {i}") for i in range(3)]
    run_dir = tmp_path / "invariance"
    app.create_app_run(run_dir, _base_spec(), roots)

    req = app.next_app_episode(run_dir, embedding_provider=provider, selection_quantile=0.3).request
    assert req is not None
    child = completed_candidate(node_id="c1", parent_ids=[req.parent_node_id], claim="child 1")
    assert app.submit_app_episode_result(run_dir, _executor_result(req, [child])).commit_outcome.accepted

    state = app.load_app_run(run_dir)
    q = 0.42

    def snapshot(nodes):
        working = deepcopy(nodes)
        frontier, kde = estimate_frontier_kde_state(
            working,
            provider=provider,
            expected_dimension=8,
            reference_roots=state.initial_nodes,
            execution_transitions=state.execution_transitions,
        )
        ent = evaluate_entropy_state(
            spatial_entropy=kde.spatial_entropy,
            frontier_size=len(frontier),
            ucb_scores=kde.ucb_scores.tolist(),
            previous_entropy=None,
            iteration=2,
            min_iterations=2,
            entropy_change_threshold=0.05,
        )
        _, probs, selected = allocate_one_action_frontier(
            working,
            max_children_per_iteration=1,
            temperature=ent.effective_temperature,
            selection_quantile=q,
        )
        return (
            kde.realized_returns.tolist(),
            kde.values.tolist(),
            kde.standard_deviations.tolist(),
            kde.ucb_scores.tolist(),
            ent.effective_temperature,
            probs,
            selected,
        )

    mutated = deepcopy(state.nodes)
    for idx, node in enumerate(mutated):
        node.claim = f"mutated claim {idx}"
        node.rationale = f"mutated rationale {idx}"
        node.score = float(idx % 2)
        node.confidence = 1.0 - node.score
        node.assumptions = [f"assumption {idx}"]
        node.evidence = [f"evidence {idx}"]
        node.risks = [f"risk {idx}"]

    assert snapshot(state.nodes) == snapshot(mutated)


def test_installed_skill_bundle_two_step_hook_driver_e2e(tmp_path):
    target = tmp_path / "installed-skill"
    installed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "install_skill_bundle.py"),
            "--source",
            str(ROOT),
            "--target",
            str(target),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert installed.returncode == 0, installed.stdout + installed.stderr

    installed_manifest = verify_bundle_manifest(target)
    repo_manifest = json.loads((ROOT / "bundle-manifest.json").read_text(encoding="utf-8"))
    deploy_manifest = json.loads(
        (ROOT / "deploy" / "managed-template" / "bundle-manifest.json").read_text(encoding="utf-8")
    )
    assert installed_manifest["bundle_sha256"] == repo_manifest["bundle_sha256"]
    assert repo_manifest["bundle_sha256"] == deploy_manifest["bundle_sha256"]

    installed_cv = (target / "src" / "dte_backend" / "controller_value.py").read_text(encoding="utf-8")
    assert "_proper_volume_values_from_sparse" in installed_cv
    assert "nearest_reference_indices" not in installed_cv

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    state_root = tmp_path / "hook-state"
    entry = target / "scripts" / "dte_hook_driver_entry.py"
    capability_path = state_root / "capabilities" / "e2e-session.json"
    driver_env = {
        **os.environ,
        "DTE_HOOK_STATE_ROOT": str(state_root),
        "DTE_HOOK_SESSION_ID": "e2e-session",
        "DTE_HOOK_TURN_ID": "e2e-turn",
        "DTE_HOOK_CWD": str(workspace),
    }

    def run_cmd(*args: str) -> subprocess.CompletedProcess[str]:
        if capability_path.exists():
            driver_env["DTE_HOOK_CAPABILITY"] = json.loads(
                capability_path.read_text(encoding="utf-8")
            )["current"]
        completed = subprocess.run(
            [sys.executable, str(entry), "hook-driver", *args],
            capture_output=True,
            text=True,
            env=driver_env,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        return completed

    run_cmd("activate", "--source", "explicit")

    spec_path = tmp_path / "spec.json"
    nodes_path = tmp_path / "nodes.json"
    spec_data = json.loads((ROOT / "examples" / "run_spec.json").read_text(encoding="utf-8"))
    spec_data["role_isolation_mode"] = "shared_context_single_agent"
    spec_data["embedding_dimension"] = 64
    spec_data["budget"]["allocation_policy"] = "one_action_boltzmann_v1"
    spec_path.write_text(json.dumps(spec_data), encoding="utf-8")
    nodes_path.write_text(
        json.dumps(
            [
                {
                    "node_id": "seed-a",
                    "claim": "initial seed hypothesis A",
                    "retrospective_method": "direct derivation",
                    "epistemic_change_kind": "sharper_unknown",
                    "epistemic_change": "isolated assumption A",
                },
                {
                    "node_id": "seed-b",
                    "claim": "initial seed hypothesis B",
                    "retrospective_method": "duality test",
                    "epistemic_change_kind": "new_understanding",
                    "epistemic_change": "mapped problem to dual structure B",
                },
            ]
        ),
        encoding="utf-8",
    )
    run_cmd("init", "--spec", str(spec_path), "--nodes", str(nodes_path))

    step1 = HookDriverReceipt.model_validate_json(
        run_cmd("step", "--selection-quantile", "0.7").stdout
    )
    ref1 = HookRequestReference.model_validate(step1.payload["request_ref"])
    chunks = []
    for idx in range(ref1.chunk_count):
        chunk = HookRequestChunk.model_validate_json(
            run_cmd("request", "--chunk-index", str(idx)).stdout
        )
        chunks.append(chunk.content)
    req1_json = json.loads("".join(chunks))
    assert req1_json["role"] == "executor"
    parent1 = req1_json["parent_node_id"]

    child_output = {
        "nodes": [
            {
                "node_id": "child-1",
                "parent_ids": [parent1],
                "claim": "resolved first step branch",
                "rationale": "derived from granted parent",
                "retrospective_method": "explicit counterexample construction",
                "epistemic_change_kind": "new_understanding",
                "epistemic_change": "established concrete child transition",
            }
        ]
    }
    output_model = ExecutorEpisodeOutput.model_validate(child_output)
    result_payload = {
        "episode_id": req1_json["episode_id"],
        "attempt_id": req1_json["attempt_id"],
        "run_id": req1_json["run_id"],
        "role": "executor",
        "input_graph_revision": req1_json["input_graph_revision"],
        "selected_node_revisions": req1_json["selected_node_revisions"],
        "status": "completed",
        "structured_output": child_output,
        "runtime_diagnostics": _diagnostics().model_dump(mode="json"),
        "output_hash": compute_output_hash(output_model, req1_json["output_schema_version"]),
        "schema_version": req1_json["output_schema_version"],
    }
    result_path = tmp_path / "result1.json"
    result_path.write_text(json.dumps(result_payload), encoding="utf-8")
    run_cmd("submit", "--result", str(result_path))

    run_cmd("step", "--selection-quantile", "0.2")

    state_files = list(workspace.rglob("app_run_state.json")) + list(state_root.rglob("app_run_state.json"))
    assert len(state_files) == 1, state_files
    run_state = app.load_app_run(state_files[0].parent)
    assert run_state.controller_iteration == 2
    assert len(run_state.execution_transitions) == 1
    rec2 = run_state.controller_iteration_records[-1]
    assert "child-1" in rec2.frontier_node_ids
    assert parent1 not in rec2.frontier_node_ids
    assert rec2.atlas_identity
    assert rec2.allocation_policy == "one_action_boltzmann_v1"
    assert rec2.selection_quantile == pytest.approx(0.2)
    assert rec2.selection_quantile_source == "explicit"
    assert rec2.selected_parent_node_id in rec2.frontier_node_ids
    assert set(rec2.values) == set(rec2.frontier_node_ids)
    assert len(rec2.realized_returns) == 1
    assert set(rec2.selection_probabilities) == set(rec2.frontier_node_ids)
