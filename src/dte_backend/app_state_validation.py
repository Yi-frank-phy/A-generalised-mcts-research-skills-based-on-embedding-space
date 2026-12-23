"""Fail-closed validation for persistent App-run state and initial nodes.

Extracted from :mod:`dte_backend.app_driver` so the driver loop stays focused on
state transitions while persisted-state integrity checks are organized into
small, single-responsibility validators.
"""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timedelta
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Literal

from .control import authorize_synthesis_control
from .continuation import (
    ContinuationGateRecord,
    count_committed_search_nodes,
    epistemic_record_ids,
    evaluate_continuation_gate,
    expected_continuation_decision,
    remaining_search_node_slots,
)
from .entropy import evaluate_entropy_state
from .epistemic_models import EpistemicLedgerV1, stable_epistemic_id
from .episode_models import (
    ExecutorEpisodeOutput,
    compute_output_hash,
    compute_role_context_manifest_hash,
)
from .math_engine import derive_selection_quantile, select_next_index
from .merge import (
    resolve_merge_aliases,
    validate_merge_application_relation_provenance,
)
from .models import (
    ExecutionTransitionRecord,
    SearchNode,
    stable_execution_transition_id,
)
from .relation_candidates import (
    expected_relation_candidate_id,
    generate_blocking_relation_obligations,
    relation_record_covers_candidate,
)
from .relation_models import (
    MergeApplicationRecord,
    RelationCandidate,
    RelationEpisodeOutput,
    RelationRecord,
    SynthesisReadinessRecord,
    stable_relation_id,
)
from .relation_readiness import evaluate_synthesis_readiness
from .synthesis import select_provisional_synthesis_nodes
from .transition_state import require_completed_transition, snapshot_completed_transition

if TYPE_CHECKING:
    from .app_driver import (
        AppRunState,
        ControllerIterationRecord,
        EpisodeAttemptRecord,
        EpisodeLifecycleRecord,
    )


def _validate_initial_nodes(initial_nodes: list[SearchNode]) -> list[SearchNode]:
    """Re-parse and enforce the producer-safe new-run node boundary."""

    nodes = [
        SearchNode.model_validate(node.model_dump(mode="json"))
        for node in initial_nodes
    ]
    if not nodes:
        raise ValueError("App-native create-run requires at least one initial node")
    ids = [node.node_id for node in nodes]
    if any(not node_id.strip() for node_id in ids):
        raise ValueError("initial node IDs must be non-empty")
    if len(ids) != len(set(ids)):
        raise ValueError("initial nodes contain duplicate node IDs")
    known_ids = set(ids)
    for node in nodes:
        polluted: list[str] = []
        if node.status != "frontier":
            polluted.append("status")
        if node.node_type == "synthesis":
            polluted.append("node_type")
        for field_name in (
            "local_embedding",
            "score",
            "density",
            "uncertainty",
            "ucb_score",
        ):
            if getattr(node, field_name) is not None:
                polluted.append(field_name)
        if node.expansion_budget != 0:
            polluted.append("expansion_budget")
        if node.executed_parent_id is not None:
            polluted.append("executed_parent_id")
        if node.execution_parent_recorded:
            polluted.append("execution_parent_recorded")
        if polluted:
            raise ValueError(
                f"initial node {node.node_id!r} sets controller-owned fields: "
                + ", ".join(sorted(set(polluted)))
            )
        if len(node.parent_ids) != len(set(node.parent_ids)):
            raise ValueError(f"initial node {node.node_id!r} contains duplicate parent IDs")
        invalid_parents = sorted(set(node.parent_ids) - known_ids)
        if invalid_parents:
            raise ValueError(
                f"initial node {node.node_id!r} references unknown parent: {invalid_parents[0]}"
            )
        if node.node_id in node.parent_ids:
            raise ValueError(f"initial node {node.node_id!r} cannot parent itself")
        if not node.claim.strip():
            raise ValueError(f"initial node {node.node_id!r} claim must be non-empty")
        require_completed_transition(node)

    parents_by_id = {node.node_id: list(node.parent_ids) for node in nodes}
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in visiting:
            raise ValueError("initial node ancestry contains a cycle")
        if node_id in visited:
            return
        visiting.add(node_id)
        for parent_id in parents_by_id[node_id]:
            visit(parent_id)
        visiting.remove(node_id)
        visited.add(node_id)

    for node_id in ids:
        visit(node_id)
    return nodes



def _validate_terminal_intent_provenance(
    state: AppRunState,
    *,
    action: Literal["ready_for_synthesis", "run_complete"],
    reason: str,
    source: Literal[
        "authorized_synthesis",
        "max_iterations",
        "max_search_nodes",
        "continuation_gate",
        "controller_stop",
    ],
) -> None:
    """Rebuild the controller-owned terminal decision from durable facts."""

    policy_action: Literal["ready_for_synthesis", "run_complete"] = (
        "ready_for_synthesis" if state.spec.require_final_synthesis else "run_complete"
    )
    if source == "authorized_synthesis":
        if (
            state.synthesis_request is None
            or action != "ready_for_synthesis"
            or reason != "authorized synthesis request is pending"
        ):
            raise ValueError("terminal intent disagrees with its authorized synthesis command")
        return
    if state.synthesis_request is not None:
        raise ValueError("algorithmic terminal intent cannot override an authorized synthesis command")
    if action != policy_action:
        raise ValueError("terminal action disagrees with the run synthesis policy")
    if source == "max_iterations":
        if (
            state.controller_iteration < state.spec.budget.max_iterations
            or reason != "maximum controller iterations reached"
        ):
            raise ValueError("max-iteration terminal intent lacks its controller boundary")
        return
    if source == "max_search_nodes":
        if (
            count_committed_search_nodes(state.nodes)
            < state.spec.budget.max_committed_search_nodes
            or reason != "maximum committed search nodes reached"
        ):
            raise ValueError("search-node terminal intent lacks its hard boundary")
        return
    if source == "continuation_gate":
        if not state.continuation_gate_records:
            raise ValueError("continuation terminal intent lacks a durable gate record")
        gate = state.continuation_gate_records[-1]
        if gate.decision != "prepare_synthesis" or reason != gate.reason:
            raise ValueError("continuation terminal intent disagrees with its gate record")
        return

    if not state.controller_iteration_records:
        raise ValueError("controller-stop terminal intent predates any controller transition")
    latest = state.controller_iteration_records[-1]
    previous_entropy = (
        state.controller_iteration_records[-2].spatial_entropy
        if len(state.controller_iteration_records) > 1
        else None
    )
    entropy_state = evaluate_entropy_state(
        spatial_entropy=latest.spatial_entropy,
        frontier_size=len(latest.frontier_node_ids),
        ucb_scores=[latest.ucb_scores[node_id] for node_id in latest.frontier_node_ids],
        previous_entropy=previous_entropy,
        iteration=latest.iteration,
        min_iterations=state.spec.budget.min_iterations_before_synthesis,
        entropy_change_threshold=state.spec.budget.entropy_change_threshold,
        previous_plateau_count=(
            state.controller_iteration_records[-2].consecutive_plateau_count
            if len(state.controller_iteration_records) > 1
            else 0
        ),
        plateau_confirmations=state.spec.budget.entropy_plateau_confirmations,
        t_max=state.spec.budget.t_max,
    )
    if (
        state.spec.budget.continuation_policy == "legacy_entropy_v1"
        and entropy_state.plateau_signal
    ):
        expected_reason = entropy_state.stop_reason or "entropy stopping policy reached"
    elif not any(latest.allocations.values()):
        expected_reason = "controller produced no positive expandable frontier allocation"
    elif not any(node.status == "frontier" for node in state.nodes):
        expected_reason = "no expandable frontier remains"
    else:
        raise ValueError("controller-stop terminal intent lacks a reconstructable stop condition")
    if reason != expected_reason:
        raise ValueError("controller-stop terminal reason disagrees with durable controller facts")




def _validate_persisted_epistemic_ledger(
    state: AppRunState,
    attempts_by_identity: dict[
        tuple[str, str], tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord]
    ],
    *,
    created_at: datetime,
    updated_at: datetime,
) -> None:
    """Rebuild ledger identities and payloads from committed episode outputs."""

    from .app_driver import _parse_time

    ledger = state.epistemic_ledger
    statements = {item.statement_id: item for item in ledger.statements}
    edges = {item.edge_id: item for item in ledger.edges}
    dispositions = {
        item.disposition_id: item for item in ledger.path_dispositions
    }
    all_ids = {*statements, *edges, *dispositions}
    expected_ids: set[str] = set()

    for (episode_id, attempt_id), (episode, attempt) in attempts_by_identity.items():
        if attempt.status != "committed" or episode.role not in {"executor", "judge"}:
            continue
        result = attempt.committed_result
        assert result is not None
        output = result.structured_output
        bundle = (
            output.epistemic_contributions
            if isinstance(output, ExecutorEpisodeOutput)
            else None
        )
        if bundle is None:
            continue
        authorized = {
            attempt.canonical_node_id_map.get(node_id, node_id)
            for node_id in attempt.request.selected_node_revisions
        }
        if isinstance(output, ExecutorEpisodeOutput):
            authorized.update(item.node_id for item in output.nodes)
        local_statement_ids = {
            item.local_id: stable_epistemic_id(
                "epistmt",
                run_id=state.run_id,
                episode_id=episode_id,
                attempt_id=attempt_id,
                output_hash=result.output_hash,
                local_id=item.local_id,
                record_type="statement",
            )
            for item in bundle.statements
        }

        def resolved(ref: str) -> str:
            if not ref.startswith("local-statement:"):
                return ref
            local_id = ref.removeprefix("local-statement:")
            if local_id not in local_statement_ids:
                raise ValueError("persisted epistemic output has an unknown local reference")
            return f"epistemic:{local_statement_ids[local_id]}"

        def validate_episode_authority_and_source(
            source_type: str,
            refs: list[str],
        ) -> None:
            for ref in refs:
                if ref.startswith("node-claim:") and (
                    ref.removeprefix("node-claim:") not in authorized
                ):
                    raise ValueError(
                        "persisted epistemic output exceeds its node authority"
                    )
            if source_type not in {
                "agent_reported",
                "external_artifact_backed",
            }:
                raise ValueError(
                    "persisted episode output forges epistemic source authority"
                )
            if source_type == "external_artifact_backed" and not any(
                ref.startswith(("artifact:", "external:")) for ref in refs
            ):
                raise ValueError(
                    "persisted external-artifact-backed record lacks its basis"
                )

        def ref_target_node(ref: str) -> str | None:
            if ref.startswith("node-claim:"):
                return ref.removeprefix("node-claim:")
            if ref.startswith("epistemic:"):
                statement = statements.get(ref.removeprefix("epistemic:"))
                return None if statement is None else statement.target_node_id
            return None

        for contribution in bundle.statements:
            stable_id = local_statement_ids[contribution.local_id]
            expected_ids.add(stable_id)
            record = statements.get(stable_id)
            resolved_basis = [resolved(ref) for ref in contribution.basis_refs]
            validate_episode_authority_and_source(
                contribution.source_type, resolved_basis
            )
            if record is None or (
                record.local_id != contribution.local_id
                or record.statement_type != contribution.statement_type
                or record.text != contribution.text
                or record.target_node_id != contribution.target_node_id
                or record.source_type != contribution.source_type
                or record.basis_refs != resolved_basis
                or record.target_node_id not in authorized
            ):
                raise ValueError(
                    "persisted epistemic statement disagrees with its committed output"
                )
        for contribution in bundle.edges:
            stable_id = stable_epistemic_id(
                "epiedge",
                run_id=state.run_id,
                episode_id=episode_id,
                attempt_id=attempt_id,
                output_hash=result.output_hash,
                local_id=contribution.local_id,
                record_type="edge",
            )
            expected_ids.add(stable_id)
            record = edges.get(stable_id)
            resolved_refs = [
                resolved(contribution.source_ref),
                resolved(contribution.target_ref),
                *(resolved(ref) for ref in contribution.basis_refs),
            ]
            validate_episode_authority_and_source(
                contribution.source_type, resolved_refs
            )
            target_node = ref_target_node(resolved_refs[1])
            source_node = ref_target_node(resolved_refs[0])
            if (target_node is not None and target_node not in authorized) or (
                target_node is None and source_node not in authorized
            ):
                raise ValueError(
                    "persisted epistemic edge lacks an authorized node anchor"
                )
            if record is None or (
                record.local_id != contribution.local_id
                or record.source_ref != resolved(contribution.source_ref)
                or record.target_ref != resolved(contribution.target_ref)
                or record.relation_type != contribution.relation_type
                or record.source_type != contribution.source_type
                or record.basis_refs
                != [resolved(ref) for ref in contribution.basis_refs]
                or record.explanation != contribution.explanation
            ):
                raise ValueError(
                    "persisted epistemic edge disagrees with its committed output"
                )
        for contribution in bundle.path_dispositions:
            stable_id = stable_epistemic_id(
                "epidisp",
                run_id=state.run_id,
                episode_id=episode_id,
                attempt_id=attempt_id,
                output_hash=result.output_hash,
                local_id=contribution.local_id,
                record_type="path_disposition",
            )
            expected_ids.add(stable_id)
            record = dispositions.get(stable_id)
            resolved_basis = [resolved(ref) for ref in contribution.basis_refs]
            validate_episode_authority_and_source(
                contribution.source_type, resolved_basis
            )
            if record is None or (
                record.local_id != contribution.local_id
                or record.target_node_id != contribution.target_node_id
                or record.epistemic_disposition
                != contribution.epistemic_disposition
                or record.source_type != contribution.source_type
                or record.basis_refs != resolved_basis
                or record.explanation != contribution.explanation
                or record.target_node_id not in authorized
            ):
                raise ValueError(
                    "persisted epistemic disposition disagrees with its committed output"
                )

    if expected_ids != all_ids:
        raise ValueError(
            "persisted epistemic ledger is incomplete or contains non-committed records"
        )

    committed_attempts = {
        identity
        for identity, (episode, attempt) in attempts_by_identity.items()
        if attempt.status == "committed"
        and episode.committed_attempt_id == attempt.attempt_id
    }
    node_ids = {node.node_id for node in state.nodes}
    relation_ids = {item.relation_record_id for item in state.relation_ledger}
    merge_ids = {item.merge_application_id for item in state.merge_applications}

    def validate_ref(ref: str) -> None:
        if ref.startswith("node-claim:"):
            valid = ref.removeprefix("node-claim:") in node_ids
        elif ref.startswith("epistemic:"):
            valid = ref.removeprefix("epistemic:") in all_ids
        elif ref.startswith("relation:"):
            valid = ref.removeprefix("relation:") in relation_ids
        elif ref.startswith("merge:"):
            valid = ref.removeprefix("merge:") in merge_ids
        elif ref.startswith("episode-result:"):
            parts = ref.removeprefix("episode-result:").split(":")
            valid = len(parts) == 2 and tuple(parts) in committed_attempts
        elif ref.startswith("artifact:"):
            value = ref.removeprefix("artifact:")
            path = PurePosixPath(value)
            valid = bool(value) and not path.is_absolute() and not any(
                part in {"", ".", ".."} for part in path.parts
            ) and "\\" not in value and path.as_posix() == value
        elif ref.startswith("external:"):
            valid = bool(ref.removeprefix("external:").strip())
        elif ref.startswith("learning:"):
            valid = False
        else:
            valid = ref == f"run:{state.run_id}"
        if not valid:
            raise ValueError(f"persisted epistemic ledger has an invalid reference: {ref}")

    for record in [*ledger.statements, *ledger.edges, *ledger.path_dispositions]:
        owner = attempts_by_identity.get((record.episode_id, record.attempt_id))
        committed_at = _parse_time(record.committed_at)
        if owner is None:
            raise ValueError("persisted epistemic record references a missing attempt")
        owner_episode, owner_attempt = owner
        if (
            record.run_id != state.run_id
            or owner_episode.role != record.role
            or owner_episode.committed_attempt_id != owner_attempt.attempt_id
            or owner_attempt.status != "committed"
            or owner_attempt.result_hash != record.output_hash
            or record.source_type
            not in {"agent_reported", "external_artifact_backed"}
            or committed_at < created_at
            or committed_at > updated_at
        ):
            raise ValueError(
                "persisted epistemic record disagrees with committed attempt provenance"
            )
        for ref in record.basis_refs:
            validate_ref(ref)
        if hasattr(record, "source_ref"):
            validate_ref(record.source_ref)
            validate_ref(record.target_ref)



def _validate_state_header_and_controller(
    state: AppRunState,
) -> tuple[datetime, datetime, set[str], dict[str, SearchNode]]:
    from .app_driver import (
        _initial_nodes_hash,
        _parse_time,
        _run_spec_hash,
    )

    graph = state.graph()
    if not graph.nodes:
        raise ValueError("persisted App run has no committed initial nodes")
    node_ids = {node.node_id for node in graph.nodes}
    nodes_by_id = {node.node_id: node for node in graph.nodes}
    if state.spec_hash != _run_spec_hash(state.spec):
        raise ValueError("persisted RunSpec disagrees with its immutable run hash")
    if state.initial_nodes_hash != _initial_nodes_hash(state.initial_nodes):
        raise ValueError("persisted initial node snapshot disagrees with its immutable hash")
    _validate_initial_nodes(state.initial_nodes)
    created_at = _parse_time(state.created_at)
    updated_at = _parse_time(state.updated_at)
    if updated_at < created_at:
        raise ValueError("persisted App run was updated before it was created")
    if state.controller_iteration > state.spec.budget.max_iterations:
        raise ValueError("persisted controller iteration exceeds the run budget")
    if (
        state.spec.budget.continuation_policy == "bounded_node_yield_v1"
        and
        count_committed_search_nodes(state.nodes)
        > state.spec.budget.max_committed_search_nodes
    ):
        raise ValueError("persisted search graph exceeds the committed-node budget")
    if len(state.controller_iteration_records) != state.controller_iteration:
        raise ValueError("persisted controller iteration lacks durable transition records")
    previous_output_revision = -1
    for expected_iteration, record in enumerate(
        state.controller_iteration_records,
        start=1,
    ):
        record_ids = set(record.frontier_node_ids)
        if (
            record.iteration != expected_iteration
            or record.output_graph_revision != record.input_graph_revision + 1
            or record.input_graph_revision < previous_output_revision
            or record.output_graph_revision > state.graph_revision
            or len(record.frontier_node_ids) != len(record_ids)
            or record_ids != set(record.node_revisions_before)
            or record_ids != set(record.allocations)
            or record_ids != set(record.ucb_scores)
            or record_ids != set(record.local_embeddings)
            or record_ids != set(record.densities)
            or record_ids != set(record.uncertainties)
            or not record_ids.issubset(node_ids)
            or any(
                budget < 0
                or budget > state.spec.budget.max_children_per_iteration
                for budget in record.allocations.values()
            )
            or sum(record.allocations.values())
            > (
                state.spec.budget.max_children_per_iteration
                if record.effective_child_cap is None
                else record.effective_child_cap
            )
        ):
            raise ValueError("persisted controller allocation transition is inconsistent")
        if record.values and (
            set(record.values) != record_ids
            or any(not math.isfinite(val) for val in record.values.values())
        ):
            raise ValueError("persisted controller values are inconsistent")
        if record.realized_returns and any(
            not math.isfinite(val) for val in record.realized_returns.values()
        ):
            raise ValueError("persisted controller realized returns are inconsistent")
        if record.selection_probabilities and (
            set(record.selection_probabilities) != record_ids
            or any(
                not math.isfinite(prob) or prob < 0.0
                for prob in record.selection_probabilities.values()
            )
            or abs(sum(record.selection_probabilities.values()) - 1.0) > 1e-6
        ):
            raise ValueError("persisted controller selection probabilities are inconsistent")
        if (
            record.selection_quantile is not None
            and record.selection_quantile_source is None
        ):
            raise ValueError(
                "persisted controller selection quantile requires selection_quantile_source"
            )
        if (
            record.selection_quantile is not None
            and record.selection_quantile_source == "deterministic_hash_v1"
        ):
            expected_quantile = derive_selection_quantile(
                run_id=state.run_id,
                iteration=record.iteration,
                graph_revision=record.input_graph_revision,
            )
            if record.selection_quantile != expected_quantile:
                raise ValueError(
                    "persisted deterministic selection quantile disagrees with run coordinates"
                )
        if record.allocation_policy == "one_action_boltzmann_v1":
            if sum(record.allocations.values()) > 1:
                raise ValueError("one-action controller allocation granted multiple children")
            if record.selected_parent_node_id is not None:
                if (
                    record.selected_parent_node_id not in record_ids
                    or record.selection_quantile is None
                    or set(record.selection_probabilities) != record_ids
                ):
                    raise ValueError(
                        "persisted one-action controller selection lacks required fields"
                    )
                expected_selected_index = select_next_index(
                    [
                        record.selection_probabilities[node_id]
                        for node_id in record.frontier_node_ids
                    ],
                    record.selection_quantile,
                )
                if (
                    record.frontier_node_ids[expected_selected_index]
                    != record.selected_parent_node_id
                ):
                    raise ValueError(
                        "persisted one-action selected parent disagrees with probabilities and quantile"
                    )
                expected_allocations = {
                    node_id: (1 if node_id == record.selected_parent_node_id else 0)
                    for node_id in record.frontier_node_ids
                }
                if record.allocations != expected_allocations:
                    raise ValueError(
                        "persisted one-action allocations disagree with selected parent"
                    )
            elif sum(record.allocations.values()) != 0:
                raise ValueError(
                    "persisted one-action transition allocated children without a selected parent"
                )
        previous_output_revision = record.output_graph_revision
    if state.controller_iteration_records:
        if state.previous_spatial_entropy != state.controller_iteration_records[-1].spatial_entropy:
            raise ValueError("persisted controller entropy disagrees with its latest transition")
    elif state.previous_spatial_entropy is not None:
        raise ValueError("persisted controller entropy predates any allocation transition")
    if state.spec.budget.continuation_policy == "bounded_node_yield_v1":
        if len(state.continuation_gate_records) != state.controller_iteration:
            raise ValueError("persisted controller iteration lacks a continuation-gate record")
        durable_epistemic_ids = epistemic_record_ids(state.epistemic_ledger)
        initial_node_ids = {node.node_id for node in state.initial_nodes}
        committed_child_revisions: dict[str, int] = {}
        attempt_commit_revisions: dict[tuple[str, str], int] = {}
        for episode in state.episodes:
            for attempt in episode.attempts:
                outcome = attempt.commit_outcome
                if (
                    attempt.status != "committed"
                    or outcome is None
                    or not outcome.accepted
                ):
                    continue
                attempt_commit_revisions[(episode.episode_id, attempt.attempt_id)] = (
                    outcome.graph_revision_after
                )
                if episode.role == "executor":
                    for node_id in outcome.accepted_node_ids:
                        committed_child_revisions[node_id] = outcome.graph_revision_after

        def ledger_at_revision(graph_revision: int) -> EpistemicLedgerV1:
            def visible(record: object) -> bool:
                identity = (record.episode_id, record.attempt_id)  # type: ignore[attr-defined]
                revision = attempt_commit_revisions.get(identity)
                return revision is not None and revision <= graph_revision

            return EpistemicLedgerV1(
                statements=[
                    record
                    for record in state.epistemic_ledger.statements
                    if visible(record)
                ],
                edges=[
                    record
                    for record in state.epistemic_ledger.edges
                    if visible(record)
                ],
                path_dispositions=[
                    record
                    for record in state.epistemic_ledger.path_dispositions
                    if visible(record)
                ],
            )

        previously_considered_ids: set[str] = set()
        previous_committed_count = 0
        for expected_iteration, gate in enumerate(
            state.continuation_gate_records,
            start=1,
        ):
            controller_record = state.controller_iteration_records[
                expected_iteration - 1
            ]
            expected_triggers = []
            if gate.plateau_confirmed:
                expected_triggers.append("entropy_plateau_confirmed")
            if gate.canonical_frontier_count == 1:
                expected_triggers.append("single_canonical_frontier")
            positive_allocation_ids = sorted(
                node_id
                for node_id, budget in controller_record.allocations.items()
                if budget > 0
            )
            node_ids_at_revision = initial_node_ids | {
                node_id
                for node_id, revision in committed_child_revisions.items()
                if revision <= gate.graph_revision
            }
            nodes_at_revision = [
                nodes_by_id[node_id].model_copy(
                    update={
                        "status": (
                            "frontier"
                            if node_id in controller_record.frontier_node_ids
                            else "closed"
                        )
                    }
                )
                for node_id in sorted(node_ids_at_revision)
            ]
            previous_controller_record = (
                state.controller_iteration_records[expected_iteration - 2]
                if expected_iteration > 1
                else None
            )
            previous_gate = (
                state.continuation_gate_records[expected_iteration - 2]
                if expected_iteration > 1
                else None
            )
            replayed_gate = evaluate_continuation_gate(
                iteration=gate.iteration,
                graph_revision=gate.graph_revision,
                nodes=nodes_at_revision,
                max_committed_search_nodes=(
                    state.spec.budget.max_committed_search_nodes
                ),
                entropy_delta=controller_record.entropy_delta,
                consecutive_plateau_count=(
                    controller_record.consecutive_plateau_count
                ),
                plateau_confirmed=(
                    gate.iteration
                    >= state.spec.budget.min_iterations_before_synthesis
                    and controller_record.consecutive_plateau_count
                    >= state.spec.budget.entropy_plateau_confirmations
                ),
                allocations=controller_record.allocations,
                previous_frontier_node_ids=(
                    set(previous_controller_record.frontier_node_ids)
                    if previous_controller_record is not None
                    else set()
                ),
                previous_positive_allocation_node_ids=(
                    {
                        node_id
                        for node_id, budget in previous_controller_record.allocations.items()
                        if budget > 0
                    }
                    if previous_controller_record is not None
                    else set()
                ),
                previous_provisional_synthesis_node_ids=(
                    set(previous_gate.provisional_synthesis_node_ids)
                    if previous_gate is not None
                    else set()
                ),
                provisional_synthesis_node_ids=gate.provisional_synthesis_node_ids,
                ledger=ledger_at_revision(gate.graph_revision),
                previously_considered_epistemic_ids=previously_considered_ids,
                legacy_process_yield_allowed=(
                    state.spec.role_isolation_mode == "legacy_unverified"
                ),
            )
            expected_committed_count = count_committed_search_nodes(
                nodes_at_revision
            )
            if (
                gate.iteration != expected_iteration
                or gate.graph_revision != controller_record.output_graph_revision
                or gate.max_committed_search_nodes
                != state.spec.budget.max_committed_search_nodes
                or gate.committed_search_node_count < previous_committed_count
                or gate.committed_search_node_count != expected_committed_count
                or gate.committed_search_node_count
                > count_committed_search_nodes(state.nodes)
                or gate.remaining_search_node_slots
                != max(
                    0,
                    gate.max_committed_search_nodes
                    - gate.committed_search_node_count,
                )
                or len(gate.considered_epistemic_record_ids)
                != len(set(gate.considered_epistemic_record_ids))
                or len(gate.material_epistemic_record_ids)
                != len(set(gate.material_epistemic_record_ids))
                or set(gate.considered_epistemic_record_ids)
                & previously_considered_ids
                or not set(gate.considered_epistemic_record_ids).issubset(
                    durable_epistemic_ids
                )
                or not set(gate.material_epistemic_record_ids).issubset(
                    set(gate.considered_epistemic_record_ids)
                )
                or gate.entropy_delta != controller_record.entropy_delta
                or gate.consecutive_plateau_count
                != controller_record.consecutive_plateau_count
                or gate.plateau_confirmed
                != (
                    gate.iteration
                    >= state.spec.budget.min_iterations_before_synthesis
                    and gate.consecutive_plateau_count
                    >= state.spec.budget.entropy_plateau_confirmations
                )
                or gate.trigger_signals != expected_triggers
                or gate.canonical_frontier_count
                != len(controller_record.frontier_node_ids)
                or gate.positive_allocation_node_ids != positive_allocation_ids
                or not set(gate.continuation_target_node_ids).issubset(
                    set(gate.positive_allocation_node_ids)
                )
                or not set(gate.provisional_synthesis_node_ids).issubset(node_ids)
                or gate.decision != expected_continuation_decision(gate)
                or gate.model_dump(mode="json")
                != replayed_gate.model_dump(mode="json")
            ):
                raise ValueError("persisted continuation-gate record is inconsistent")
            previously_considered_ids.update(
                gate.considered_epistemic_record_ids
            )
            previous_committed_count = gate.committed_search_node_count
    elif state.continuation_gate_records:
        raise ValueError("legacy entropy state cannot contain bounded continuation records")
    return created_at, updated_at, node_ids, nodes_by_id


def _validate_episodes_and_telemetry(
    state: AppRunState,
    *,
    created_at: datetime,
    updated_at: datetime,
) -> tuple[
    dict[tuple[str, str], tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord]],
    list[tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord]],
    set[str],
]:
    from .app_driver import (
        _episode_request_hash,
        _parse_time,
        _validate_artifact_component,
    )

    def require_unique(values: list[str], label: str) -> None:
        if len(values) != len(set(values)):
            raise ValueError(f"persisted state contains duplicate {label}")

    require_unique([episode.episode_id for episode in state.episodes], "episode IDs")
    require_unique(
        [
            attempt.attempt_id
            for episode in state.episodes
            for attempt in episode.attempts
        ],
        "attempt IDs",
    )
    require_unique(
        [candidate.candidate_id for candidate in state.relation_candidates],
        "Relation candidate IDs",
    )
    require_unique(
        [record.relation_record_id for record in state.relation_ledger],
        "Relation record IDs",
    )
    require_unique(
        [application.merge_application_id for application in state.merge_applications],
        "merge application IDs",
    )
    require_unique(
        [application.relation_record_id for application in state.merge_applications],
        "merge application Relation record IDs",
    )

    attempts_by_identity: dict[
        tuple[str, str], tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord]
    ] = {}
    active_lifecycle_records: list[
        tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord]
    ] = []
    active_statuses = {"granted", "in_progress", "completed_uncommitted"}
    for episode in state.episodes:
        _validate_artifact_component(episode.episode_id, "episode_id")
        if episode.run_id != state.run_id:
            raise ValueError("persisted episode run_id disagrees with App run")
        if not episode.attempts:
            raise ValueError("persisted episode has no attempts")
        attempt_numbers = [attempt.attempt_number for attempt in episode.attempts]
        if attempt_numbers != list(range(1, len(episode.attempts) + 1)):
            raise ValueError("persisted episode attempt numbers are not contiguous")
        retry_limit = episode.attempts[0].request.runtime_limits.max_retries
        if (
            len(episode.attempts) > retry_limit + 1
            or any(
                attempt.request.runtime_limits.max_retries != retry_limit
                for attempt in episode.attempts
            )
        ):
            raise ValueError("persisted episode attempts exceed or rewrite the retry grant")
        for previous in episode.attempts[:-1]:
            if (
                previous.status != "superseded"
                or previous.superseded_from_status
                not in {
                    "granted",
                    "in_progress",
                    "completed_uncommitted",
                    "rejected",
                    "failed",
                    "cancelled",
                    "expired",
                }
            ):
                raise ValueError("persisted retry chain lacks a superseded predecessor")
        if episode.attempts[-1].status == "superseded":
            raise ValueError("persisted retry chain ends in a superseded attempt")
        if any(
            attempt.status != "superseded"
            and attempt.superseded_from_status is not None
            for attempt in episode.attempts
        ):
            raise ValueError("non-superseded attempt retains retry predecessor metadata")
        committed = [attempt for attempt in episode.attempts if attempt.status == "committed"]
        if episode.committed_attempt_id is None:
            if committed:
                raise ValueError("persisted committed attempt lacks episode commit identity")
        elif (
            len(committed) != 1
            or committed[0].attempt_id != episode.committed_attempt_id
            or committed[0].result_hash is None
            or committed[0].commit_outcome is None
            or not committed[0].commit_outcome.accepted
            or committed[0].commit_outcome.episode_id != episode.episode_id
        ):
            raise ValueError("persisted episode commit identity is inconsistent")
        if committed:
            attempt = committed[0]
            result = attempt.committed_result
            outcome = attempt.commit_outcome
            assert outcome is not None
            if result is None:
                raise ValueError("persisted committed attempt lacks its authoritative result")
            canonical_selected_node_revisions = {
                attempt.canonical_node_id_map.get(node_id, node_id): revision
                for node_id, revision in attempt.request.selected_node_revisions.items()
            }
            if (
                result.episode_id != episode.episode_id
                or result.attempt_id != attempt.attempt_id
                or result.run_id != state.run_id
                or result.role != episode.role
                or result.status != "completed"
                or result.input_graph_revision != attempt.request.input_graph_revision
                or result.selected_node_revisions != canonical_selected_node_revisions
                or result.schema_version != attempt.request.output_schema_version
                or result.output_hash != attempt.result_hash
                or result.output_hash
                != compute_output_hash(result.structured_output, result.schema_version)
                or outcome.graph_revision_before != attempt.request.input_graph_revision
                or outcome.graph_revision_after > state.graph_revision
            ):
                raise ValueError("persisted committed result disagrees with its attempt envelope")
            if episode.role == "executor" and isinstance(
                result.structured_output, ExecutorEpisodeOutput
            ):
                accepted_ids = [node.node_id for node in result.structured_output.nodes]
                expected_after = attempt.request.input_graph_revision + 1
            elif episode.role == "relation" and isinstance(
                result.structured_output, RelationEpisodeOutput
            ):
                accepted_ids = [
                    observation.candidate_id
                    for observation in result.structured_output.observations
                ]
                expected_after = attempt.request.input_graph_revision + 1 + int(
                    any(
                        observation.relation_type == "equivalent"
                        for observation in result.structured_output.observations
                    )
                )
            else:
                raise ValueError("persisted committed result has the wrong role output schema")
        for attempt in episode.attempts:
            _validate_artifact_component(attempt.attempt_id, "attempt_id")
            if attempt.status != "committed" and (
                attempt.committed_result is not None
                or attempt.result_hash is not None
                or (
                    attempt.commit_outcome is not None
                    and attempt.commit_outcome.accepted
                )
            ):
                raise ValueError("non-committed attempt claims an accepted commit fact")
            if attempt.retry_exhaustion_released and (
                episode.role != "relation"
                or attempt is not episode.attempts[-1]
                or episode.committed_attempt_id is not None
                or attempt.status
                not in {"rejected", "failed", "cancelled", "expired"}
                or attempt.attempt_number <= attempt.request.runtime_limits.max_retries
            ):
                raise ValueError("retry exhaustion release lacks a terminal Relation attempt")
            granted_at = _parse_time(attempt.granted_at)
            deadline_at = (
                None if attempt.deadline_at is None else _parse_time(attempt.deadline_at)
            )
            submitted_at = (
                None if attempt.submitted_at is None else _parse_time(attempt.submitted_at)
            )
            if granted_at < created_at or granted_at > updated_at:
                raise ValueError("persisted attempt grant timestamp is outside the run lifetime")
            wall_clock_seconds = attempt.request.runtime_limits.wall_clock_seconds
            expected_deadline = (
                None
                if wall_clock_seconds is None
                else granted_at + timedelta(seconds=wall_clock_seconds)
            )
            if deadline_at != expected_deadline:
                raise ValueError("persisted attempt deadline disagrees with its runtime grant")
            if submitted_at is not None and (
                submitted_at < granted_at or submitted_at > updated_at
            ):
                raise ValueError("persisted attempt submission is outside its run lifetime")
            if attempt.status in {"committed", "rejected", "completed_uncommitted"} and (
                submitted_at is None
            ):
                raise ValueError("persisted submitted attempt lacks its submission timestamp")
            if (
                attempt.status == "committed"
                and deadline_at is not None
                and submitted_at is not None
                and submitted_at > deadline_at
            ):
                raise ValueError("persisted committed attempt was submitted after its deadline")
            request = attempt.request
            if attempt.request_hash != _episode_request_hash(request):
                raise ValueError("persisted episode request disagrees with its durable grant hash")
            if request.run_id != state.run_id:
                raise ValueError("persisted attempt request run_id disagrees with App run")
            if request.episode_id != episode.episode_id:
                raise ValueError("persisted attempt request episode_id disagrees with lifecycle")
            if request.attempt_id != attempt.attempt_id:
                raise ValueError("persisted attempt request attempt_id disagrees with lifecycle")
            if request.role != episode.role:
                raise ValueError("persisted attempt request role disagrees with lifecycle")
            if request.role == "relation":
                payload = request.relation_payload
                if payload is None:
                    raise ValueError("persisted Relation request lacks its candidate payload")
                granted_node_ids = [
                    node_id
                    for pair in payload.candidate_pairs
                    for node_id in (pair.left.node_id, pair.right.node_id)
                ]
                if (
                    len(payload.candidate_pairs)
                    > state.spec.budget.max_relation_pairs_per_episode
                    or len(granted_node_ids) != len(set(granted_node_ids))
                ):
                    raise ValueError("persisted Relation grant is not node-disjoint and bounded")
            if (
                request.role_execution_contract.context_manifest_hash
                != compute_role_context_manifest_hash(request)
            ):
                raise ValueError(
                    "persisted episode request has an inconsistent role context manifest"
                )
            identity = (episode.episode_id, attempt.attempt_id)
            attempts_by_identity[identity] = (episode, attempt)
            if attempt.status in active_statuses:
                active_lifecycle_records.append((episode, attempt))
    if len(active_lifecycle_records) > 1:
        raise ValueError("persisted App state contains multiple active attempt lifecycles")

    require_unique(
        [
            f"{record.episode_id}\x1f{record.attempt_id}"
            for record in state.role_session_registry
        ],
        "role-session registry attempt identities",
    )
    strict_session_ids: list[str] = []
    registry_identities: set[tuple[str, str]] = set()
    for record in state.role_session_registry:
        identity = (record.episode_id, record.attempt_id)
        registry_identities.add(identity)
        owner = attempts_by_identity.get(identity)
        if owner is None:
            raise ValueError("role-session registry references a missing attempt")
        episode, attempt = owner
        result = attempt.committed_result
        if (
            attempt.status != "committed"
            or episode.committed_attempt_id != attempt.attempt_id
            or result is None
        ):
            raise ValueError("role-session registry references an uncommitted attempt")
        contract = attempt.request.role_execution_contract
        attestation = result.role_isolation_attestation
        expected_source = (
            attestation.isolation_attestation_source
            if attestation.role_session_id is not None
            else contract.isolation_attestation_source
        )
        if (
            record.role != episode.role
            or record.isolation_mode != contract.isolation_mode
            or record.role_session_id != attestation.role_session_id
            or record.context_manifest_hash != contract.context_manifest_hash
            or record.context_manifest_version != contract.context_manifest_version
            or record.isolation_attestation_source != expected_source
            or record.isolation_verified != attestation.isolation_verified
        ):
            raise ValueError(
                "role-session registry disagrees with its committed role contract"
            )
        if contract.isolation_mode == "strict_fresh_context":
            if record.role_session_id is None or not record.isolation_verified:
                raise ValueError(
                    "strict role-session registry lacks verified fresh-context facts"
                )
            strict_session_ids.append(record.role_session_id)
    require_unique(strict_session_ids, "strict role-session IDs")
    required_registry_identities = {
        identity
        for identity, (_, attempt) in attempts_by_identity.items()
        if attempt.status == "committed"
        and attempt.request.role_execution_contract.isolation_mode
        != "legacy_unverified"
    }
    if not required_registry_identities.issubset(registry_identities):
        raise ValueError("nonlegacy committed attempt lacks a role-session registry fact")
    if state.role_session_registry and state.correlated_error_risk != any(
        not record.isolation_verified for record in state.role_session_registry
    ):
        raise ValueError("correlated-error risk disagrees with role-session facts")

    _validate_persisted_epistemic_ledger(
        state,
        attempts_by_identity,
        created_at=created_at,
        updated_at=updated_at,
    )

    require_unique(
        [event.event_id for event in state.pending_telemetry_events],
        "pending telemetry event IDs",
    )
    commit_event_roles = {
        "judge_observations_committed": "judge",
        "nodes_committed": "executor",
        "relation_observations_committed": "relation",
        "merge_proposed": "relation",
        "complementarity_recorded": "relation",
        "conflict_recorded": "relation",
        "merge_applied": "relation",
        "relation_enrichment_committed": "relation",
        "episode_completed": None,
    }
    for event in state.pending_telemetry_events:
        try:
            uuid.UUID(event.event_id)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("pending telemetry event has an invalid durable identity") from exc
        fields = event.fields
        if fields.get("run_id") != state.run_id:
            raise ValueError("pending telemetry event disagrees with the App run")
        if event.event_type in commit_event_roles:
            identity = (fields.get("episode_id"), fields.get("attempt_id"))
            owner = attempts_by_identity.get(identity)  # type: ignore[arg-type]
            if owner is None:
                raise ValueError("pending commit telemetry references a missing attempt")
            owner_episode, owner_attempt = owner
            outcome = owner_attempt.commit_outcome
            expected_role = commit_event_roles[event.event_type]
            if (
                owner_episode.committed_attempt_id != owner_attempt.attempt_id
                or owner_attempt.status != "committed"
                or outcome is None
                or not outcome.accepted
                or (expected_role is not None and owner_episode.role != expected_role)
                or fields.get("role") != owner_episode.role
                or fields.get("status") != "committed"
                or fields.get("input_graph_revision")
                != owner_attempt.request.input_graph_revision
                or (
                    fields.get("graph_revision") is not None
                    and fields.get("graph_revision") != outcome.graph_revision_after
                )
                or (
                    fields.get("accepted_node_count") is not None
                    and fields.get("accepted_node_count") != outcome.accepted_node_count
                )
            ):
                raise ValueError("pending commit telemetry disagrees with its durable commit")
        elif event.event_type == "run_completed":
            if state.controller_action != "run_complete" or state.terminal_record is None:
                raise ValueError("pending run-completed telemetry lacks a terminal run fact")
        elif event.event_type == "allocation_recorded":
            record = next(
                (
                    item
                    for item in state.controller_iteration_records
                    if item.input_graph_revision == fields.get("input_graph_revision")
                ),
                None,
            )
            if record is None or (
                fields.get("allocated_child_count") != sum(record.allocations.values())
                or fields.get("spatial_entropy") != record.spatial_entropy
            ):
                raise ValueError("pending allocation telemetry lacks a controller transition")
    return attempts_by_identity, active_lifecycle_records, active_statuses


def _validate_producer_provenance_and_relations(
    state: AppRunState,
    *,
    created_at: datetime,
    updated_at: datetime,
    node_ids: set[str],
    attempts_by_identity: dict[
        tuple[str, str], tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord]
    ],
) -> tuple[
    dict[str, str],
    dict[str, RelationCandidate],
    dict[tuple[str, str], list[RelationRecord]],
]:
    from .app_driver import _parse_time

    allocation_record_by_node = {
        node_id: record
        for record in state.controller_iteration_records
        for node_id in record.frontier_node_ids
    }
    committed_executor_by_parent: dict[str, EpisodeAttemptRecord] = {}
    producer_origins: dict[str, dict[str, Any]] = {
        node.node_id: node.model_dump(mode="json") for node in state.initial_nodes
    }
    for episode in state.episodes:
        if episode.role != "executor" or episode.committed_attempt_id is None:
            continue
        attempt = next(
            item for item in episode.attempts if item.attempt_id == episode.committed_attempt_id
        )
        result = attempt.committed_result
        if result is None or not isinstance(result.structured_output, ExecutorEpisodeOutput):
            raise ValueError("committed Executor attempt lacks its authoritative child set")
        parent_id = attempt.request.parent_node_id
        if parent_id is None:
            raise ValueError("committed Executor attempt lacks its parent grant")
        if parent_id in committed_executor_by_parent:
            raise ValueError("persisted allocation parent has multiple committed Executor episodes")
        committed_executor_by_parent[parent_id] = attempt
        for candidate in result.structured_output.nodes:
            if candidate.node_id in producer_origins:
                raise ValueError("persisted graph node has multiple producer origins")
            producer_origins[candidate.node_id] = candidate.model_dump(mode="json")

    if set(producer_origins) != node_ids:
        raise ValueError("persisted graph nodes disagree with authoritative producer outputs")
    producer_fields = {
        "node_id",
        "node_type",
        "claim",
        "rationale",
        "assumptions",
        "evidence",
        "risks",
        "parent_ids",
        "confidence",
        "retrospective_method",
        "epistemic_change_kind",
        "epistemic_change",
    }
    expected_semantics = {
        node_id: {field: origin[field] for field in producer_fields}
        for node_id, origin in producer_origins.items()
    }
    absorbed_so_far: set[str] = set()
    applied_so_far: list[MergeApplicationRecord] = []
    for application in state.merge_applications:
        source_ids = set(application.source_node_ids)
        active_source_ids = sorted(source_ids - absorbed_so_far)
        if (
            not active_source_ids
            or application.canonical_node_id not in active_source_ids
        ):
            raise ValueError("merge application canonical was not active when committed")
        if len(active_source_ids) >= 2:
            canonical = expected_semantics[application.canonical_node_id]
            canonical["assumptions"] = sorted(
                {
                    item
                    for node_id in active_source_ids
                    for item in expected_semantics[node_id]["assumptions"]
                }
            )
            canonical["evidence"] = sorted(
                {
                    item
                    for node_id in active_source_ids
                    for item in expected_semantics[node_id]["evidence"]
                }
            )
            canonical["risks"] = sorted(
                {
                    item
                    for node_id in active_source_ids
                    for item in expected_semantics[node_id]["risks"]
                }
            )
            prior_aliases = resolve_merge_aliases(
                applied_so_far,
                committed_node_ids=node_ids,
            )
            canonical["parent_ids"] = sorted(
                {
                    prior_aliases.get(parent_id, parent_id)
                    for node_id in active_source_ids
                    for parent_id in expected_semantics[node_id]["parent_ids"]
                }
                - source_ids
            )
            if application.canonical_node_id in canonical["parent_ids"]:
                raise ValueError("replayed equivalent merge creates a canonical self-parent")
            canonical["confidence"] = max(
                expected_semantics[node_id]["confidence"]
                for node_id in active_source_ids
            )
            absorbed_so_far.update(
                node_id
                for node_id in active_source_ids
                if node_id != application.canonical_node_id
            )
        applied_so_far.append(application)

    for node in state.nodes:
        current = node.model_dump(mode="json", include=producer_fields)
        expected = expected_semantics[node.node_id]
        if current != expected:
            raise ValueError("persisted graph semantics disagree with authoritative producer output")
        expected_status = (
            "merged"
            if node.node_id in absorbed_so_far
            else "closed"
            if node.node_id in committed_executor_by_parent
            else "frontier"
        )
        if node.status != expected_status:
            raise ValueError("persisted node status disagrees with committed lifecycle transitions")

    for node in state.nodes:
        geometry = (
            node.density,
            node.uncertainty,
            node.ucb_score,
        )
        allocation_record = allocation_record_by_node.get(node.node_id)
        if any(value is not None for value in geometry) and allocation_record is None:
            raise ValueError("persisted controller geometry lacks an allocation transition")
        if allocation_record is not None:
            committed_executor = committed_executor_by_parent.get(node.node_id)
            expected_remaining = (
                0
                if committed_executor is not None
                else allocation_record.allocations[node.node_id]
            )
            if committed_executor is not None:
                result = committed_executor.committed_result
                assert result is not None
                assert isinstance(result.structured_output, ExecutorEpisodeOutput)
                if (
                    committed_executor.request.input_graph_revision
                    < allocation_record.output_graph_revision
                    or len(result.structured_output.nodes)
                    > allocation_record.allocations[node.node_id]
                ):
                    raise ValueError("committed Executor exceeded its controller allocation")
            if (
                state.node_revisions.get(node.node_id, -1)
                <= allocation_record.node_revisions_before[node.node_id]
                or node.ucb_score != allocation_record.ucb_scores[node.node_id]
                or node.density != allocation_record.densities[node.node_id]
                or node.uncertainty
                != allocation_record.uncertainties[node.node_id]
                or (
                    node.status != "merged"
                    and node.expansion_budget != expected_remaining
                )
                or (node.status == "merged" and node.expansion_budget != 0)
            ):
                raise ValueError("persisted node allocation/child accounting is inconsistent")
        if node.score is not None:
            raise ValueError("persisted node score is unsupported after generic Judge removal")

        if any(value is not None for value in geometry) and not all(
            value is not None for value in geometry
        ):
            raise ValueError("persisted controller geometry/allocation state is partial")
        if any(value is not None for value in geometry) and state.controller_iteration == 0:
            raise ValueError("persisted controller geometry predates any controller iteration")
        if node.expansion_budget > 0 and (
            node.status != "frontier"
            or not all(value is not None for value in geometry)
            or state.controller_iteration == 0
        ):
            raise ValueError("persisted positive expansion budget lacks controller allocation facts")

    transitions_by_id: dict[str, ExecutionTransitionRecord] = {}
    for record in state.execution_transitions:
        if record.transition_id in transitions_by_id:
            raise ValueError("persisted execution transitions contain duplicate transition IDs")
        transitions_by_id[record.transition_id] = record

    expected_committed_transition_ids: set[str] = set()
    initial_node_ids = {node.node_id for node in state.initial_nodes}
    nodes_by_id = {node.node_id: node for node in state.nodes}

    for episode in state.episodes:
        if episode.role != "executor" or episode.committed_attempt_id is None:
            continue
        attempt = next(
            item for item in episode.attempts if item.attempt_id == episode.committed_attempt_id
        )
        result = attempt.committed_result
        outcome = attempt.commit_outcome
        assert result is not None and isinstance(result.structured_output, ExecutorEpisodeOutput)
        assert outcome is not None
        parent_id = attempt.request.parent_node_id
        assert parent_id is not None
        if attempt.request.executor_payload is not None:
            parent_snapshot = snapshot_completed_transition(
                attempt.request.executor_payload.parent
            )
        else:
            parent_snapshot = snapshot_completed_transition(
                SearchNode.model_validate(producer_origins[parent_id])
            )
        for candidate in result.structured_output.nodes:
            child_snapshot = snapshot_completed_transition(candidate)
            expected_id = stable_execution_transition_id(
                run_id=state.run_id,
                episode_id=episode.episode_id,
                parent_node_id=parent_id,
                child_node_id=candidate.node_id,
            )
            expected_committed_transition_ids.add(expected_id)
            record = transitions_by_id.get(expected_id)
            if (
                record is None
                or record.provenance_status != "committed_execution"
                or record.run_id != state.run_id
                or record.episode_id != episode.episode_id
                or record.attempt_id != attempt.attempt_id
                or record.output_hash != attempt.result_hash
                or record.graph_revision_before != outcome.graph_revision_before
                or record.graph_revision_after != outcome.graph_revision_after
                or record.parent_node_id != parent_id
                or record.child_node_id != candidate.node_id
                or record.parent_transition != parent_snapshot
                or record.child_transition != child_snapshot
            ):
                raise ValueError(
                    "persisted execution transition disagrees with committed Executor provenance"
                )
            child_node = nodes_by_id.get(candidate.node_id)
            if (
                child_node is None
                or child_node.executed_parent_id != parent_id
                or not child_node.execution_parent_recorded
            ):
                raise ValueError(
                    "persisted Executor child node disagrees with committed execution parent"
                )

    for record in state.execution_transitions:
        if record.provenance_status == "committed_execution":
            if record.transition_id not in expected_committed_transition_ids:
                raise ValueError(
                    "persisted execution transitions contain an unexpected committed record"
                )
        elif record.provenance_status == "legacy_inferred_unverified":
            if not state.legacy_provenance_compatibility:
                raise ValueError(
                    "legacy_inferred_unverified execution transition requires legacy compatibility mode"
                )

    for initial_id in initial_node_ids:
        initial_node = nodes_by_id.get(initial_id)
        if initial_node is not None and initial_node.executed_parent_id is not None:
            raise ValueError("persisted initial node cannot record an executed parent")

    aliases = resolve_merge_aliases(
        state.merge_applications,
        committed_node_ids=node_ids,
    )
    records_by_id = {
        record.relation_record_id: record for record in state.relation_ledger
    }
    candidates_by_id = {
        candidate.candidate_id: candidate for candidate in state.relation_candidates
    }
    for episode in state.episodes:
        for attempt in episode.attempts:
            if not attempt.retry_exhaustion_released:
                continue
            payload = attempt.request.relation_payload
            assert payload is not None
            for pair in payload.candidate_pairs:
                candidate = candidates_by_id.get(pair.candidate_id)
                if candidate is not None and (
                    candidate.granted_episode_id == episode.episode_id
                    or candidate.granted_attempt_id == attempt.attempt_id
                ):
                    raise ValueError("retry exhaustion release retained a Relation grant")
    for candidate in state.relation_candidates:
        if candidate.candidate_id != expected_relation_candidate_id(candidate):
            raise ValueError("persisted Relation candidate ID disagrees with its identity")
        if candidate.left_node_id not in node_ids or candidate.right_node_id not in node_ids:
            raise ValueError("Relation candidate references a missing committed node")
        if candidate.status == "resolved":
            record = records_by_id.get(candidate.resolved_relation_record_id or "")
            if record is None or not relation_record_covers_candidate(record, candidate):
                raise ValueError("resolved Relation candidate has an inconsistent ledger link")

    records_by_attempt: dict[tuple[str, str], list[RelationRecord]] = {}
    for record in state.relation_ledger:
        committed_at = _parse_time(record.committed_at)
        if committed_at < created_at or committed_at > updated_at:
            raise ValueError("Relation record timestamp is outside the run lifetime")
        candidate = candidates_by_id.get(record.candidate_id)
        if (
            candidate is None
            or candidate.status != "resolved"
            or candidate.resolved_relation_record_id != record.relation_record_id
            or not relation_record_covers_candidate(record, candidate)
        ):
            raise ValueError("Relation ledger record lacks its exact resolved candidate")
        owner = attempts_by_identity.get((record.episode_id, record.attempt_id))
        if owner is None:
            raise ValueError("Relation ledger record references a missing attempt")
        owner_episode, owner_attempt = owner
        request = owner_attempt.request
        canonical_selected = {
            owner_attempt.canonical_node_id_map.get(node_id, node_id): revision
            for node_id, revision in request.selected_node_revisions.items()
        }
        outcome = owner_attempt.commit_outcome
        if (
            owner_episode.role != "relation"
            or owner_episode.committed_attempt_id != owner_attempt.attempt_id
            or owner_attempt.status != "committed"
            or owner_attempt.result_hash != record.output_hash
            or outcome is None
            or not outcome.accepted
            or outcome.episode_id != owner_episode.episode_id
            or outcome.graph_revision_before != request.input_graph_revision
            or request.relation_payload is None
            or record.input_graph_revision != request.input_graph_revision
            or record.selected_node_revisions != canonical_selected
            or record.schema_version != request.output_schema_version
        ):
            raise ValueError("Relation ledger record disagrees with its committed attempt")
        pair = next(
            (
                item
                for item in request.relation_payload.candidate_pairs
                if item.candidate_id == record.candidate_id
            ),
            None,
        )
        if pair is None or (
            owner_attempt.canonical_node_id_map.get(pair.left.node_id, pair.left.node_id),
            owner_attempt.canonical_node_id_map.get(pair.right.node_id, pair.right.node_id),
            pair.left_node_revision,
            pair.right_node_revision,
        ) != (
            record.left_node_id,
            record.right_node_id,
            record.selected_node_revisions.get(record.left_node_id),
            record.selected_node_revisions.get(record.right_node_id),
        ):
            raise ValueError("Relation ledger record disagrees with its granted pair")
        expected_disclosure = bool(
            record.relation_type == "conflict"
            and (record.observation.disclosure_required or candidate.material_to_synthesis)
        )
        if record.disclosure_required != expected_disclosure:
            raise ValueError("Relation ledger disclosure disagrees with committed candidate facts")
        expected_record_id = stable_relation_id(
            "relrec",
            record.candidate_id,
            record.episode_id,
            record.attempt_id,
            record.output_hash,
        )
        if record.relation_record_id != expected_record_id:
            raise ValueError("Relation ledger record has a forged stable identity")
        records_by_attempt.setdefault((record.episode_id, record.attempt_id), []).append(record)

    for episode in state.episodes:
        if episode.role != "relation" or episode.committed_attempt_id is None:
            continue
        attempt = next(
            item for item in episode.attempts if item.attempt_id == episode.committed_attempt_id
        )
        payload = attempt.request.relation_payload
        if payload is None:
            raise ValueError("committed Relation attempt lacks a request payload")
        expected_candidate_ids = {item.candidate_id for item in payload.candidate_pairs}
        actual_records = records_by_attempt.get((episode.episode_id, attempt.attempt_id), [])
        if {record.candidate_id for record in actual_records} != expected_candidate_ids:
            raise ValueError("committed Relation attempt has an incomplete or extra ledger record set")
        outcome = attempt.commit_outcome
        assert outcome is not None
        actual_candidate_ids = [record.candidate_id for record in actual_records]
        reconstructed_hash = compute_output_hash(
            RelationEpisodeOutput(
                observations=[record.observation for record in actual_records]
            ),
            attempt.request.output_schema_version,
        )
        if (
            attempt.result_hash != reconstructed_hash
            or any(record.output_hash != reconstructed_hash for record in actual_records)
            or outcome.accepted_node_ids != actual_candidate_ids
            or outcome.accepted_node_count != len(actual_candidate_ids)
        ):
            raise ValueError("committed Relation attempt output hash or accepted set is inconsistent")
        expected_after = attempt.request.input_graph_revision + 1 + int(
            any(record.relation_type == "equivalent" for record in actual_records)
        )
        if outcome.graph_revision_after != expected_after:
            raise ValueError("committed Relation attempt has an inconsistent graph revision outcome")

    for application in state.merge_applications:
        applied_at = _parse_time(application.applied_at)
        if applied_at < created_at or applied_at > updated_at:
            raise ValueError("merge application timestamp is outside the run lifetime")
        record = records_by_id.get(application.relation_record_id)
        if record is None:
            raise ValueError("merge application lacks an equivalent Relation record")
        validate_merge_application_relation_provenance(application, record)
        expected_merge_id = stable_relation_id(
            "merge",
            record.relation_record_id,
            application.canonical_node_id,
            *sorted(application.absorbed_node_ids),
        )
        if (
            application.merge_application_id != expected_merge_id
            or application.source_node_ids != sorted(application.source_node_ids)
            or application.absorbed_node_ids != sorted(application.absorbed_node_ids)
            or application.applied_at != record.committed_at
            or application.applied_graph_revision != record.input_graph_revision + 2
            or application.applied_graph_revision > state.graph_revision
        ):
            raise ValueError("merge application has inconsistent stable commit provenance")
        for source_node_id, source_revision in application.source_node_revisions.items():
            if state.node_revisions.get(source_node_id, -1) <= source_revision:
                raise ValueError("merge application was not reflected in source node revisions")
    equivalent_record_ids = {
        record.relation_record_id
        for record in state.relation_ledger
        if record.relation_type == "equivalent"
    }
    applied_record_ids = {
        application.relation_record_id for application in state.merge_applications
    }
    if applied_record_ids != equivalent_record_ids:
        raise ValueError("equivalent Relation ledger and merge applications are not one-to-one")
    return aliases, candidates_by_id, records_by_attempt


def _validate_transition_replay(
    state: AppRunState,
    *,
    node_ids: set[str],
    aliases: dict[str, str],
    records_by_attempt: dict[tuple[str, str], list[RelationRecord]],
) -> dict[str, SearchNode]:
    from .app_driver import ControllerIterationRecord, _canonicalize_synthesis_request

    transition_events: list[
        tuple[int, int, str, ControllerIterationRecord | tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord]]
    ] = []
    for record in state.controller_iteration_records:
        transition_events.append(
            (
                record.input_graph_revision,
                record.output_graph_revision,
                "controller",
                record,
            )
        )
    for episode in state.episodes:
        if episode.committed_attempt_id is None:
            continue
        attempt = next(
            item for item in episode.attempts if item.attempt_id == episode.committed_attempt_id
        )
        outcome = attempt.commit_outcome
        assert outcome is not None
        transition_events.append(
            (
                outcome.graph_revision_before,
                outcome.graph_revision_after,
                episode.role,
                (episode, attempt),
            )
        )
    transition_events.sort(key=lambda item: (item[0], item[1], item[2]))

    replay_graph_revision = 0
    replay_node_revisions = {node.node_id: 0 for node in state.initial_nodes}
    replay_statuses = {node.node_id: "frontier" for node in state.initial_nodes}
    applications_by_record = {
        application.relation_record_id: application
        for application in state.merge_applications
    }
    for revision_before, revision_after, transition_kind, payload in transition_events:
        if revision_before != replay_graph_revision or revision_after <= revision_before:
            raise ValueError("persisted graph revision transitions are not one continuous chain")
        if transition_kind == "controller":
            assert isinstance(payload, ControllerIterationRecord)
            frontier_ids = {
                node_id
                for node_id, status in replay_statuses.items()
                if status == "frontier"
            }
            if (
                set(payload.frontier_node_ids) != frontier_ids
                or payload.node_revisions_before
                != {
                    node_id: replay_node_revisions[node_id]
                    for node_id in payload.frontier_node_ids
                }
            ):
                raise ValueError("controller transition disagrees with replayed node revisions")
            for node_id in payload.frontier_node_ids:
                replay_node_revisions[node_id] += 1
        else:
            assert isinstance(payload, tuple)
            episode, attempt = payload
            request = attempt.request
            selected_node_revisions = {
                attempt.canonical_node_id_map.get(node_id, node_id): revision
                for node_id, revision in request.selected_node_revisions.items()
            }
            if selected_node_revisions != {
                node_id: replay_node_revisions.get(node_id, -1)
                for node_id in selected_node_revisions
            }:
                raise ValueError("episode grant disagrees with replayed node revisions")
            result = attempt.committed_result
            assert result is not None
            if transition_kind == "executor":
                parent_id = request.parent_node_id
                if parent_id is None or replay_statuses.get(parent_id) != "frontier":
                    raise ValueError("Executor transition targeted a non-frontier parent")
                replay_node_revisions[parent_id] += 1
                replay_statuses[parent_id] = "closed"
                assert isinstance(result.structured_output, ExecutorEpisodeOutput)
                for candidate in result.structured_output.nodes:
                    if candidate.node_id in replay_node_revisions:
                        raise ValueError("Executor transition replay found a duplicate child ID")
                    replay_node_revisions[candidate.node_id] = 0
                    replay_statuses[candidate.node_id] = "frontier"
            elif transition_kind == "relation":
                for node_id in selected_node_revisions:
                    if replay_statuses.get(node_id) == "merged":
                        raise ValueError("Relation transition targeted an already merged node")
                for record in records_by_attempt.get(
                    (episode.episode_id, attempt.attempt_id),
                    [],
                ):
                    if record.relation_type != "equivalent":
                        continue
                    application = applications_by_record.get(record.relation_record_id)
                    if application is None:
                        raise ValueError("equivalent Relation replay lacks its merge application")
                    if application.source_node_revisions != {
                        node_id: replay_node_revisions.get(node_id, -1)
                        for node_id in application.source_node_ids
                    }:
                        raise ValueError("merge application disagrees with replayed source revisions")
                    active_sources = [
                        node_id
                        for node_id in application.source_node_ids
                        if replay_statuses.get(node_id) != "merged"
                    ]
                    if (
                        not active_sources
                        or application.canonical_node_id not in active_sources
                    ):
                        raise ValueError("merge replay canonical was not active")
                    if len(active_sources) >= 2:
                        for node_id in active_sources:
                            replay_node_revisions[node_id] += 1
                            if node_id != application.canonical_node_id:
                                replay_statuses[node_id] = "merged"
            else:  # pragma: no cover - App-native commit roles are exhaustive above
                raise ValueError(f"unsupported committed transition role: {transition_kind}")
        replay_graph_revision = revision_after

    if replay_graph_revision != state.graph_revision:
        raise ValueError("persisted graph revision is not backed by committed transitions")
    if replay_node_revisions != state.node_revisions:
        raise ValueError("persisted node revisions disagree with committed transition replay")
    if replay_statuses != {node.node_id: node.status for node in state.nodes}:
        raise ValueError("persisted node statuses disagree with committed transition replay")

    nodes_by_id = {node.node_id: node for node in state.nodes}
    for node in state.nodes:
        if node.local_embedding is not None and (
            len(node.local_embedding) != state.spec.embedding_dimension
            or any(not math.isfinite(value) for value in node.local_embedding)
        ):
            raise ValueError(
                f"node {node.node_id!r} has an invalid persisted embedding dimension/value"
            )
    for absorbed_id, canonical_id in aliases.items():
        if nodes_by_id[absorbed_id].status != "merged":
            raise ValueError("absorbed merge alias is not marked merged")
        if nodes_by_id[canonical_id].status == "merged":
            raise ValueError("merge alias resolves to a merged canonical node")
    if state.synthesis_request is not None and state.synthesis_request.scope == "node_ids":
        for requested_id in state.synthesis_request.node_ids:
            if requested_id not in nodes_by_id:
                raise ValueError("persisted synthesis request references a missing node")
            canonical_id = aliases.get(requested_id, requested_id)
            target = nodes_by_id[canonical_id]
            if target.status not in {"frontier", "closed"} or target.node_type == "synthesis":
                raise ValueError("persisted synthesis request references an ineligible node")
    if state.synthesis_request is not None:
        authorize_synthesis_control(state.spec, state.synthesis_request)
        canonical_request = _canonicalize_synthesis_request(
            state,
            state.synthesis_request,
        )
        if (
            canonical_request.model_dump(mode="json")
            != state.synthesis_request.model_dump(mode="json")
        ):
            raise ValueError("persisted synthesis request is not canonical")

    active_ids = {
        node.node_id for node in state.nodes if node.status != "merged"
    }
    projected_parents: dict[str, list[str]] = {}
    for node in state.nodes:
        if node.status == "merged":
            continue
        if len(node.parent_ids) != len(set(node.parent_ids)):
            raise ValueError(f"node {node.node_id!r} contains duplicate parent IDs")
        missing = sorted(set(node.parent_ids) - node_ids)
        if missing:
            raise ValueError(f"node {node.node_id!r} references missing parent {missing[0]!r}")
        parents = [aliases.get(parent_id, parent_id) for parent_id in node.parent_ids]
        if node.node_id in parents:
            raise ValueError(f"node {node.node_id!r} has alias-projected self ancestry")
        projected_parents[node.node_id] = [parent for parent in parents if parent in active_ids]
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in visiting:
            raise ValueError("persisted node ancestry contains a cycle")
        if node_id in visited:
            return
        visiting.add(node_id)
        for parent_id in projected_parents.get(node_id, []):
            visit(parent_id)
        visiting.remove(node_id)
        visited.add(node_id)

    for node_id in projected_parents:
        visit(node_id)
    return nodes_by_id


def _validate_active_grant(
    state: AppRunState,
    *,
    nodes_by_id: dict[str, SearchNode],
    active_lifecycle_records: list[tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord]],
    active_statuses: set[str],
    attempts_by_identity: dict[
        tuple[str, str], tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord]
    ],
    candidates_by_id: dict[str, RelationCandidate],
    created_at: datetime,
    updated_at: datetime,
) -> tuple[
    tuple[str | None, str | None],
    tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord] | None,
]:
    from .app_driver import _parse_time

    active_identity = (state.active_episode_id, state.active_attempt_id)
    if (active_identity[0] is None) != (active_identity[1] is None):
        raise ValueError("persisted App state has a partial active-attempt identity")
    active_record: tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord] | None = None
    if active_identity[0] is not None:
        active_record = attempts_by_identity.get(
            (active_identity[0], active_identity[1])  # type: ignore[arg-type]
        )
        if active_record is None:
            raise ValueError("persisted App state references a missing active attempt")
        if active_record[1].status not in active_statuses:
            raise ValueError("persisted App state points at a non-active attempt lifecycle")
        active_attempt = active_record[1]
        request = active_attempt.request
        canonical_selected = {
            active_attempt.canonical_node_id_map.get(node_id, node_id): revision
            for node_id, revision in request.selected_node_revisions.items()
        }
        if request.input_graph_revision != state.graph_revision or any(
            state.node_revisions.get(node_id) != revision
            for node_id, revision in canonical_selected.items()
        ):
            raise ValueError("active episode grant is stale relative to committed graph state")
        executor_parent_fields = {
            "node_id",
            "node_type",
            "claim",
            "rationale",
            "assumptions",
            "evidence",
            "risks",
            "confidence",
            "parent_ids",
            "coverage_ids",
            "retrospective_method",
            "epistemic_change_kind",
            "epistemic_change",
        }
        if request.role == "executor":
            parent = nodes_by_id.get(request.parent_node_id or "")
            payload = request.executor_payload
            if (
                parent is None
                or payload is None
                or parent.status != "frontier"
                or parent.expansion_budget <= 0
                or request.selected_node_revisions
                != {parent.node_id: state.node_revisions[parent.node_id]}
                or request.parent_node_revision != state.node_revisions[parent.node_id]
                or request.max_returned_children
                != min(
                    parent.expansion_budget,
                    state.spec.budget.max_children_per_iteration,
                    remaining_search_node_slots(
                        state.nodes,
                        state.spec.budget.max_committed_search_nodes,
                    ),
                )
                or payload.parent.model_dump(mode="json")
                != parent.model_dump(mode="json", include=executor_parent_fields)
                or payload.iteration != max(1, state.controller_iteration)
                or payload.constraints != state.spec.constraints
                or request.objective != f"{state.spec.goal}: expand {parent.claim}"
            ):
                raise ValueError("active Executor grant disagrees with controller allocation")
        elif request.role == "relation":
            payload = request.relation_payload
            if (
                payload is None
                or len(payload.candidate_pairs)
                > state.spec.budget.max_relation_pairs_per_episode
            ):
                raise ValueError("active Relation grant exceeds the run pair budget")
    if active_lifecycle_records:
        lifecycle_identity = (
            active_lifecycle_records[0][0].episode_id,
            active_lifecycle_records[0][1].attempt_id,
        )
        if lifecycle_identity != active_identity:
            raise ValueError("persisted active lifecycle disagrees with App active identity")
    elif active_identity[0] is not None:
        raise ValueError("persisted App active identity has no active lifecycle")
    if active_record is not None and state.controller_action != "episode_required":
        raise ValueError("persisted active attempt requires controller_action='episode_required'")
    if active_record is None and state.controller_action == "episode_required":
        raise ValueError("persisted episode_required action has no active attempt")

    if state.synthesis_readiness is not None:
        readiness_evaluated_at = _parse_time(state.synthesis_readiness.evaluated_at)
        if readiness_evaluated_at < created_at or readiness_evaluated_at > updated_at:
            raise ValueError("synthesis readiness timestamp is outside the run lifetime")

    for candidate in state.relation_candidates:
        if candidate.status != "granted":
            continue
        owner_identity = (
            candidate.granted_episode_id or "",
            candidate.granted_attempt_id or "",
        )
        owner = attempts_by_identity.get(owner_identity)
        if owner is None:
            raise ValueError("granted Relation candidate references a missing attempt")
        owner_episode, owner_attempt = owner
        payload = owner_attempt.request.relation_payload
        if owner_attempt.request.role != "relation" or payload is None:
            raise ValueError("granted Relation candidate is owned by a non-Relation attempt")
        pair = next(
            (item for item in payload.candidate_pairs if item.candidate_id == candidate.candidate_id),
            None,
        )
        if pair is None or (
            owner_attempt.canonical_node_id_map.get(pair.left.node_id, pair.left.node_id),
            owner_attempt.canonical_node_id_map.get(pair.right.node_id, pair.right.node_id),
            pair.left_node_revision,
            pair.right_node_revision,
        ) != (
            candidate.left_node_id,
            candidate.right_node_id,
            candidate.left_node_revision,
            candidate.right_node_revision,
        ):
            raise ValueError("granted Relation candidate disagrees with its attempt request")
        if owner_identity != active_identity and not (
            owner_attempt.status == "rejected"
            and owner_episode.committed_attempt_id is None
            and owner_attempt is owner_episode.attempts[-1]
            and state.controller_action == "await_operator_decision"
        ):
            raise ValueError("granted Relation candidate lacks a retryable owner lifecycle")
    if active_record is not None and active_record[1].request.role == "relation":
        payload = active_record[1].request.relation_payload
        if payload is None:
            raise ValueError("active Relation attempt is missing its payload")
        for pair in payload.candidate_pairs:
            candidate = candidates_by_id.get(pair.candidate_id)
            if candidate is None or (
                candidate.status != "granted"
                or candidate.granted_episode_id != active_record[0].episode_id
                or candidate.granted_attempt_id != active_record[1].attempt_id
            ):
                raise ValueError("active Relation request lacks its committed candidate grant")
    return active_identity, active_record


def _validate_terminal_and_synthesis_state(
    state: AppRunState,
    *,
    active_identity: tuple[str | None, str | None],
    active_record: tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord] | None,
    created_at: datetime,
    updated_at: datetime,
) -> None:
    from .app_driver import (
        _build_unselected_dispositions,
        _canonicalize_synthesis_request,
        _explicit_blocking_relation_pairs,
        _has_synthesis_safe_checkpoint,
        _material_relation_review_pool_ids,
        _parse_time,
        _provenance_incomplete_material_nodes,
        _relation_enrichment_pairs_committed,
        _required_coverage_ids,
    )

    terminal = state.controller_action in {"ready_for_synthesis", "run_complete"}
    run_cancelled = state.controller_action == "run_cancelled"
    run_terminated = terminal or run_cancelled
    selection_present = state.provisional_synthesis_selection is not None
    readiness_present = state.synthesis_readiness is not None
    if selection_present != readiness_present:
        raise ValueError("persisted synthesis selection/readiness must be present together")
    if state.relation_readiness_status == "evaluated":
        if not selection_present or not (
            terminal or state.pending_terminal_gate_evaluated
        ):
            raise ValueError("evaluated synthesis readiness lacks an active gate or terminal state")
    elif state.relation_readiness_status == "not_evaluated":
        if selection_present:
            raise ValueError("unevaluated synthesis state contains controller-owned readiness")
    else:
        raise ValueError("legacy unchecked synthesis readiness cannot authorize App state")
    if run_terminated and active_identity[0] is not None:
        raise ValueError("terminal App state cannot retain an active attempt")
    pending_values = (
        state.pending_terminal_action,
        state.pending_terminal_reason,
        state.pending_terminal_source,
    )
    if any(value is None for value in pending_values) and any(
        value is not None for value in pending_values
    ):
        raise ValueError("persisted pending terminal action/reason/source must be present together")
    if run_terminated and state.pending_terminal_action is not None:
        raise ValueError("terminal App state cannot retain pending terminal intent")
    if state.pending_terminal_action is None and state.pending_terminal_gate_evaluated:
        raise ValueError("Relation gate marker lacks pending terminal intent")
    if state.pending_terminal_action is not None:
        if not state.pending_terminal_reason or not state.pending_terminal_reason.strip():
            raise ValueError("persisted pending terminal reason must be non-empty")
        assert state.pending_terminal_source is not None
        _validate_terminal_intent_provenance(
            state,
            action=state.pending_terminal_action,
            reason=state.pending_terminal_reason,
            source=state.pending_terminal_source,
        )
        if (
            state.pending_terminal_gate_evaluated
            and active_record is not None
            and active_record[1].request.role != "relation"
        ):
            raise ValueError(
                "pending terminal intent may only coexist with a Relation attempt"
            )
        if (
            state.synthesis_request is not None
            and state.pending_terminal_action != "ready_for_synthesis"
        ):
            raise ValueError("authorized synthesis request disagrees with pending terminal action")
        if state.pending_terminal_gate_evaluated:
            if state.relation_readiness_status != "evaluated" or (
                state.provisional_synthesis_selection is None
                or state.synthesis_readiness is None
            ):
                raise ValueError("pending terminal intent lacks a completed Relation gate evaluation")
        elif state.pending_terminal_source not in {
            "controller_stop",
            "authorized_synthesis",
            "max_iterations",
            "max_search_nodes",
            "continuation_gate",
        }:
            raise ValueError("ungated pending terminal intent lacks durable stop provenance")
        if not _has_synthesis_safe_checkpoint(state):
            raise ValueError("pending terminal intent predates a synthesis-safe checkpoint")
        if state.pending_terminal_source == "authorized_synthesis":
            if (
                state.synthesis_request is None
                or state.pending_terminal_action != "ready_for_synthesis"
            ):
                raise ValueError("pending authorized synthesis lacks its controller command")
        elif state.pending_terminal_source == "max_iterations":
            if state.controller_iteration < state.spec.budget.max_iterations:
                raise ValueError("pending max-iteration terminal intent is premature")

    blocking_operator_attempts: list[tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord]] = []
    for episode in state.episodes:
        if episode.committed_attempt_id is not None:
            continue
        latest = episode.attempts[-1]
        if latest.status not in {"rejected", "failed", "cancelled", "expired"}:
            continue
        if not latest.retry_exhaustion_released:
            blocking_operator_attempts.append((episode, latest))
    relation_gate_blocked = bool(
        state.pending_terminal_gate_evaluated
        and state.synthesis_readiness is not None
        and not state.synthesis_readiness.ready
    )
    if state.controller_action == "await_operator_decision":
        if not blocking_operator_attempts and not relation_gate_blocked:
            raise ValueError("await_operator_decision lacks a durable blocking fact")
    elif blocking_operator_attempts and not run_cancelled:
        raise ValueError("controller action bypasses an unresolved operator decision")
    if terminal and state.terminal_record is None:
        raise ValueError("terminal App state lacks its immutable terminal record")
    if state.terminal_record is not None:
        terminal_committed_at = _parse_time(state.terminal_record.committed_at)
        if terminal_committed_at < created_at or terminal_committed_at > updated_at:
            raise ValueError("terminal record timestamp is outside the run lifetime")
        _validate_terminal_intent_provenance(
            state,
            action=state.terminal_record.action,
            reason=state.terminal_record.reason,
            source=state.terminal_record.source,
        )
        if not terminal or state.terminal_record.action != state.controller_action:
            raise ValueError("persisted terminal record disagrees with controller action")
        if not state.terminal_record.reason.strip():
            raise ValueError("persisted terminal record has an empty reason")
        if (
            state.terminal_record.graph_revision != state.graph_revision
            or state.terminal_record.controller_iteration != state.controller_iteration
        ):
            raise ValueError("persisted terminal record disagrees with current controller state")
    if run_cancelled:
        if state.run_cancellation is None:
            raise ValueError("cancelled App state lacks its cancellation record")
        cancelled_at = _parse_time(state.run_cancellation.cancelled_at)
        if cancelled_at < created_at or cancelled_at > updated_at:
            raise ValueError("run cancellation timestamp is outside the run lifetime")
        if (
            state.run_cancellation.graph_revision != state.graph_revision
            or not state.run_cancellation.reason.strip()
        ):
            raise ValueError("run cancellation record disagrees with App state")
        if state.terminal_record is not None:
            raise ValueError("cancelled App state cannot carry a scientific terminal record")
    elif state.run_cancellation is not None:
        raise ValueError("non-cancelled App state carries a cancellation record")
    if terminal:
        selection = state.provisional_synthesis_selection
        readiness = state.synthesis_readiness
        if (
            selection is None
            or readiness is None
            or state.relation_readiness_status != "evaluated"
        ):
            raise ValueError("terminal App state lacks evaluated synthesis readiness")
        if any(node.expansion_budget > 0 for node in state.nodes):
            raise ValueError("terminal App state retains authorized expansion work")
        degraded_terminal = (
            state.terminal_record is not None
            and state.terminal_record.completeness == "degraded"
        )
        if not readiness.ready:
            if (
                not degraded_terminal
                or not readiness.blocking_inventory_complete
                or readiness.unresolved_blocking_pair_count != 0
                or readiness.undisposed_material_node_ids
                or not (
                    readiness.unresolved_coverage_ids
                    or readiness.provenance_incomplete_node_ids
                )
            ):
                raise ValueError(
                    "terminal synthesis readiness is blocked by a non-degradable condition"
                )
            assert state.terminal_record is not None
            if (
                state.terminal_record.unresolved_coverage_ids
                != readiness.unresolved_coverage_ids
                or state.terminal_record.provenance_incomplete_node_ids
                != readiness.provenance_incomplete_node_ids
                or not state.terminal_record.degradation_reason_codes
            ):
                raise ValueError(
                    "degraded terminal disclosure disagrees with synthesis readiness"
                )
        if (
            readiness.graph_revision != state.graph_revision
            or selection.selection_revision != state.graph_revision
            or readiness.provisional_selected_node_ids
            != selection.material_scope_node_ids
        ):
            raise ValueError("terminal synthesis readiness is stale or internally inconsistent")
        eligible_ids = {
            node.node_id
            for node in state.nodes
            if node.status in {"frontier", "closed"} and node.node_type != "synthesis"
        }
        if not set(selection.selected_node_ids).issubset(eligible_ids):
            raise ValueError("terminal synthesis selection contains an ineligible node")
        synthesis_request = state.synthesis_request
        if synthesis_request is not None:
            synthesis_request = _canonicalize_synthesis_request(state, synthesis_request)
        expected_selection = select_provisional_synthesis_nodes(
            state.nodes,
            graph_revision=state.graph_revision,
            synthesis_request=synthesis_request,
            required_coverage_ids=_required_coverage_ids(state),
        )
        if selection.model_dump(mode="json") != expected_selection.model_dump(mode="json"):
            raise ValueError("terminal synthesis selection disagrees with committed graph ranking")
        expected_dispositions = _build_unselected_dispositions(
            state, expected_selection
        )
        if (
            not state.legacy_provenance_compatibility
            and (
                state.spec.role_isolation_mode != "legacy_unverified"
                or state.unselected_node_dispositions
            )
        ) and (
            state.unselected_node_dispositions
            != expected_dispositions
        ):
            raise ValueError(
                "terminal unselected-node dispositions cannot be reproduced"
            )
        expected_provenance_incomplete = _provenance_incomplete_material_nodes(
            state, expected_selection
        )
        if (
            not state.legacy_provenance_compatibility
            and (
                state.spec.role_isolation_mode != "legacy_unverified"
                or state.provenance_incomplete_node_ids
            )
        ) and (
            state.provenance_incomplete_node_ids
            != expected_provenance_incomplete
        ):
            raise ValueError(
                "terminal provenance completeness cannot be reproduced"
            )
        relation_review_pool_ids = _material_relation_review_pool_ids(
            state,
            expected_selection,
            expected_dispositions,
        )
        expected_blocking = generate_blocking_relation_obligations(
            state.nodes,
            node_revisions=state.node_revisions,
            graph_revision=state.graph_revision,
            provisional_synthesis_node_ids=relation_review_pool_ids,
            include_material_review_pool=(
                state.spec.role_isolation_mode != "legacy_unverified"
            ),
            explicit_blocking_pairs=_explicit_blocking_relation_pairs(state),
        )
        enrichment_committed = _relation_enrichment_pairs_committed(state)
        expected_readiness = evaluate_synthesis_readiness(
            graph_revision=state.graph_revision,
            provisional_selected_node_ids=expected_selection.material_scope_node_ids,
            candidates=state.relation_candidates,
            relation_ledger=state.relation_ledger,
            merge_applications=state.merge_applications,
            evaluated_at=readiness.evaluated_at,
            blocking_inventory_candidate_ids=[
                candidate.candidate_id for candidate in expected_blocking
            ],
            blocking_inventory_complete=True,
            enrichment_budget_limit=state.spec.budget.max_relation_enrichment_pairs,
            enrichment_pairs_committed=enrichment_committed,
            eligible_enrichment_candidate_ids=[
                candidate.candidate_id
                for candidate in state.relation_candidates
                if candidate.scheduling_class == "enrichment"
                and candidate.priority == "high"
                and candidate.status == "pending"
            ],
            material_scope_node_ids=expected_selection.material_scope_node_ids,
            presentation_headline_node_ids=expected_selection.selected_node_ids,
            unresolved_coverage_ids=expected_selection.unresolved_coverage_ids,
            undisposed_material_node_ids=[],
            provenance_incomplete_node_ids=state.provenance_incomplete_node_ids,
            budget_skipped_enrichment_pair_ids=(
                [
                    candidate.candidate_id
                    for candidate in state.relation_candidates
                    if candidate.scheduling_class == "enrichment"
                    and candidate.priority == "high"
                    and candidate.status == "pending"
                ]
                if enrichment_committed
                >= state.spec.budget.max_relation_enrichment_pairs
                else []
            ),
        )
        if readiness.model_dump(mode="json") != expected_readiness.model_dump(mode="json"):
            raise ValueError("terminal synthesis readiness cannot be reproduced from durable facts")
        if not expected_readiness.ready and (
            state.terminal_record is None
            or state.terminal_record.completeness != "degraded"
        ):
            raise ValueError("terminal App state has unresolved Relation obligations")



def _validate_loaded_state(state: AppRunState) -> None:
    """Fail closed on persisted cross-object graph/ledger inconsistencies."""

    created_at, updated_at, node_ids, _nodes_by_id = _validate_state_header_and_controller(state)
    attempts_by_identity, active_lifecycle_records, active_statuses = (
        _validate_episodes_and_telemetry(
            state,
            created_at=created_at,
            updated_at=updated_at,
        )
    )
    aliases, candidates_by_id, records_by_attempt = (
        _validate_producer_provenance_and_relations(
            state,
            created_at=created_at,
            updated_at=updated_at,
            node_ids=node_ids,
            attempts_by_identity=attempts_by_identity,
        )
    )
    nodes_by_id = _validate_transition_replay(
        state,
        node_ids=node_ids,
        aliases=aliases,
        records_by_attempt=records_by_attempt,
    )
    active_identity, active_record = _validate_active_grant(
        state,
        nodes_by_id=nodes_by_id,
        active_lifecycle_records=active_lifecycle_records,
        active_statuses=active_statuses,
        attempts_by_identity=attempts_by_identity,
        candidates_by_id=candidates_by_id,
        created_at=created_at,
        updated_at=updated_at,
    )
    _validate_terminal_and_synthesis_state(
        state,
        active_identity=active_identity,
        active_record=active_record,
        created_at=created_at,
        updated_at=updated_at,
    )
