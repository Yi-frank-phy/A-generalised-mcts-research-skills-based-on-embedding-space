"""Mandatory DTE frontier-search runner prototype."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from .adapter import ExecutorAdapter
from .episode_adapter import AgentEpisodeAdapter
from .episode_commit import EpisodeGraph
from .cache import DTECache
from .control import authorize_synthesis_control, record_forced_synthesis
from .continuation import (
    ContinuationGateRecord,
    count_committed_search_nodes,
    evaluate_continuation_gate,
    remaining_search_node_slots,
)
from .embedding import get_embedding_provider
from .entropy import EntropyState, evaluate_entropy_state
from .expansion import expand_frontier
from .human import HumanQuestion, maybe_create_human_question
from .math_engine import (
    allocate_frontier,
    allocate_one_action_frontier,
    boltzmann_probabilities,
    calculate_ucb,
    derive_selection_quantile,
)
from .merge import apply_equivalent_merges
from .models import (
    AllocationResult,
    DTERunSpec,
    ExecutionTransitionRecord,
    ForcedSynthesisRecord,
    MergeProposal,
    SearchNode,
    SynthesisControlRequest,
)
from .novelty import estimate_frontier_kde_state
from .role_pipeline import seed_frontier_from_roles
from .synthesis import select_provisional_synthesis_nodes, synthesize_report
from .telemetry import EpisodeEventLog


@dataclass
class IterationTrace:
    iteration: int
    allocations: list[AllocationResult]
    notes: list[str] = field(default_factory=list)
    merges: list[MergeProposal] = field(default_factory=list)
    entropy_state: EntropyState | None = None
    continuation_gate: ContinuationGateRecord | None = None
    human_question: HumanQuestion | None = None
    allocation_policy: str | None = None
    atlas_identity: str | None = None
    values: dict[str, float] = field(default_factory=dict)
    realized_returns: dict[str, float] = field(default_factory=dict)
    selection_probabilities: dict[str, float] = field(default_factory=dict)
    selection_quantile: float | None = None
    selected_parent_node_id: str | None = None


@dataclass
class RunResult:
    spec: DTERunSpec
    nodes: list[SearchNode]
    traces: list[IterationTrace]
    report: str
    cache: DTECache
    role_audit: dict[str, object] = field(default_factory=dict)
    stop_reason: str | None = None
    forced_synthesis: ForcedSynthesisRecord | None = None
    run_id: str = "local-run"
    execution_transitions: list[ExecutionTransitionRecord] = field(default_factory=list)


ControlCallback = Callable[[DTERunSpec, list[SearchNode], list[IterationTrace]], SynthesisControlRequest | None]
CheckpointCallback = Callable[[RunResult], None]


def _seed_nodes_from_spec(spec: DTERunSpec) -> tuple[list[SearchNode], dict[str, object]]:
    """Seed frontier through the old role-isolated backend logic."""

    return seed_frontier_from_roles(spec)




def run_frontier_search(
    spec: DTERunSpec,
    initial_nodes: list[SearchNode] | None = None,
    executor_adapter: ExecutorAdapter | None = None,
    episode_adapter: AgentEpisodeAdapter | None = None,
    cache: DTECache | None = None,
    control_callback: ControlCallback | None = None,
    checkpoint_callback: CheckpointCallback | None = None,
    control_path: str | Path | None = None,
    episode_event_log: EpisodeEventLog | None = None,
    run_id: str = "local-run",
    selection_quantiles: Sequence[float] | Callable[[int], float] | None = None,
) -> RunResult:
    """Run the mandatory DTE loop.

    This preserves the old backend structure at the logical level:
    role-isolated seeding -> embedding/KDE/entropy -> UCB/Boltzmann ->
    Expansion/Executor -> merge/synthesis/HIL artifacts.
    """

    role_audit: dict[str, object] = {}
    if initial_nodes:
        nodes = list(initial_nodes)
    else:
        nodes, role_audit = _seed_nodes_from_spec(spec)
    # Keep nodes as a shallow list copy so caller-visible object mutations remain intact,
    # while freezing an unmutated snapshot for the reference atlas per SPEC.md section 5.
    initial_reference_nodes = [node.model_copy(deep=True) for node in nodes]

    if (
        spec.budget.continuation_policy == "bounded_node_yield_v1"
        and count_committed_search_nodes(nodes)
        > spec.budget.max_committed_search_nodes
    ):
        raise ValueError("initial search nodes exceed max_committed_search_nodes")

    traces: list[IterationTrace] = []
    cache = cache or DTECache()
    embedding_provider = get_embedding_provider(spec.embedding_provider, dim=spec.embedding_dimension)
    previous_entropy: float | None = None
    previous_plateau_count = 0
    previous_frontier_node_ids: set[str] = set()
    previous_positive_allocation_node_ids: set[str] = set()
    previous_provisional_synthesis_node_ids: set[str] = set()
    considered_epistemic_record_ids: set[str] = set()
    stop_reason: str | None = None
    forced_synthesis: ForcedSynthesisRecord | None = None
    episode_graph = EpisodeGraph(nodes=nodes)

    def maybe_checkpoint(current_nodes: list[SearchNode]) -> None:
        if checkpoint_callback is None:
            return
        checkpoint_callback(
            RunResult(
                spec=spec.model_copy(deep=True),
                nodes=[node.model_copy(deep=True) for node in current_nodes],
                traces=deepcopy(traces),
                report="",
                cache=cache,
                role_audit=deepcopy(role_audit),
                stop_reason=stop_reason,
                forced_synthesis=(
                    None
                    if forced_synthesis is None
                    else forced_synthesis.model_copy(deep=True)
                ),
                run_id=run_id,
                execution_transitions=[
                    record.model_copy(deep=True)
                    for record in episode_graph.execution_transitions
                ],
            )
        )

    def maybe_apply_operator_command(current_nodes: list[SearchNode]) -> bool:
        nonlocal forced_synthesis, stop_reason
        if control_callback is None:
            return False
        request = control_callback(spec, current_nodes, traces)
        if request is None:
            return False
        authorize_synthesis_control(spec, request)
        forced_synthesis = record_forced_synthesis(request, current_nodes, control_path=control_path)
        stop_reason = forced_synthesis.stop_reason
        if traces:
            traces[-1].notes.append(f"operator_command_trigger={stop_reason}")
        return True

    def checkpoint_then_maybe_apply_operator_command(current_nodes: list[SearchNode]) -> bool:
        """Persist a complete node-level commit before polling operator control."""

        maybe_checkpoint(current_nodes)
        return maybe_apply_operator_command(current_nodes)

    for iteration in range(1, spec.budget.max_iterations + 1):
        frontier = [node for node in nodes if node.status == "frontier"]
        if not frontier:
            traces.append(IterationTrace(iteration=iteration, allocations=[], notes=["no frontier nodes; stopped"]))
            break

        merges = apply_equivalent_merges(nodes)
        frontier = [node for node in nodes if node.status == "frontier"]
        if not frontier:
            traces.append(
                IterationTrace(
                    iteration=iteration,
                    allocations=[],
                    notes=["all frontier nodes merged; stopped"],
                    merges=merges,
                )
            )
            break

        frontier, kde_state = estimate_frontier_kde_state(
            nodes,
            cache=cache,
            provider=embedding_provider,
            expected_dimension=spec.embedding_dimension,
            graph_k=spec.budget.controller_graph_k,
            volume_bandwidth=spec.budget.volume_bandwidth,
            reference_roots=initial_reference_nodes,
            execution_transitions=episode_graph.execution_transitions,
        )
        for node, uncertainty in zip(frontier, kde_state.uncertainty):
            node.uncertainty = uncertainty

        current_ucb_scores = [float(value) for value in kde_state.ucb_scores]
        values_by_id = {
            node.node_id: float(value)
            for node, value in zip(frontier, kde_state.values)
        }
        realized_returns_by_id = {
            tid: float(ret)
            for tid, ret in zip(
                kde_state.realized_return_transition_ids,
                kde_state.realized_returns.tolist(),
            )
        }

        entropy_state = evaluate_entropy_state(
            spatial_entropy=kde_state.spatial_entropy,
            frontier_size=len(frontier),
            ucb_scores=current_ucb_scores,
            previous_entropy=previous_entropy,
            iteration=iteration,
            min_iterations=spec.budget.min_iterations_before_synthesis,
            entropy_change_threshold=spec.budget.entropy_change_threshold,
            t_max=spec.budget.t_max,
            previous_plateau_count=previous_plateau_count,
            plateau_confirmations=spec.budget.entropy_plateau_confirmations,
        )
        previous_entropy = kde_state.spatial_entropy
        previous_plateau_count = entropy_state.consecutive_plateau_count

        if (
            spec.budget.continuation_policy == "bounded_node_yield_v1"
            and remaining_search_node_slots(
                nodes,
                spec.budget.max_committed_search_nodes,
            )
            == 0
        ):
            traces.append(
                IterationTrace(
                    iteration=iteration,
                    allocations=[],
                    merges=merges,
                    notes=[
                        f"frontier={len(frontier)}",
                        "auto_synthesis_trigger=max_search_nodes",
                    ],
                    entropy_state=entropy_state,
                    allocation_policy=spec.budget.allocation_policy,
                    atlas_identity=kde_state.atlas_identity,
                    values=values_by_id,
                    realized_returns=realized_returns_by_id,
                )
            )
            stop_reason = "max_search_nodes"
            maybe_checkpoint(nodes)
            break

        effective_child_cap = spec.budget.max_children_per_iteration
        if spec.budget.continuation_policy == "bounded_node_yield_v1":
            effective_child_cap = min(
                effective_child_cap,
                remaining_search_node_slots(
                    nodes,
                    spec.budget.max_committed_search_nodes,
                ),
            )

        policy = spec.budget.allocation_policy
        if policy == "one_action_boltzmann_v1":
            if selection_quantiles is None:
                quantile: float | None = derive_selection_quantile(
                    run_id=run_id,
                    iteration=iteration,
                    graph_revision=episode_graph.revision,
                )
            elif callable(selection_quantiles):
                quantile = float(selection_quantiles(iteration))
            else:
                if iteration - 1 >= len(selection_quantiles):
                    raise ValueError(
                        f"selection_quantiles missing entry for iteration {iteration}"
                    )
                quantile = float(selection_quantiles[iteration - 1])
            if not math.isfinite(quantile) or not (0.0 <= quantile < 1.0):
                raise ValueError("selection quantile must be finite and in [0, 1)")
            allocations, prob_by_id, selected_parent_node_id = allocate_one_action_frontier(
                nodes,
                max_children_per_iteration=min(1, effective_child_cap),
                temperature=entropy_state.effective_temperature,
                selection_quantile=quantile,
            )
        elif policy == "batch_quota_compat_v1":
            allocations = allocate_frontier(
                nodes,
                allocation_mass_per_iteration=spec.budget.allocation_mass_per_iteration,
                max_children_per_iteration=effective_child_cap,
                temperature=entropy_state.effective_temperature,
            )
            probs = boltzmann_probabilities(
                current_ucb_scores,
                entropy_state.effective_temperature,
            )
            prob_by_id = {node.node_id: float(p) for node, p in zip(frontier, probs)}
            quantile = None
            selected_parent_node_id = None
        else:
            raise ValueError(f"unsupported allocation_policy: {policy}")

        for allocation in allocations:
            for node in frontier:
                if node.node_id == allocation.node_id:
                    node.ucb_score = allocation.ucb_score
                    node.expansion_budget = allocation.expansion_budget
                    break

        human_question = maybe_create_human_question(
            frontier,
            entropy_plateau=entropy_state.plateau_signal,
        )
        continuation_gate: ContinuationGateRecord | None = None
        if spec.budget.continuation_policy == "bounded_node_yield_v1":
            provisional = select_provisional_synthesis_nodes(
                nodes,
                graph_revision=episode_graph.revision,
            )
            allocation_map = {
                allocation.node_id: allocation.expansion_budget
                for allocation in allocations
            }
            continuation_gate = evaluate_continuation_gate(
                iteration=iteration,
                graph_revision=episode_graph.revision,
                nodes=nodes,
                max_committed_search_nodes=spec.budget.max_committed_search_nodes,
                entropy_delta=entropy_state.entropy_delta,
                consecutive_plateau_count=entropy_state.consecutive_plateau_count,
                plateau_confirmed=(
                    iteration >= spec.budget.min_iterations_before_synthesis
                    and entropy_state.consecutive_plateau_count
                    >= spec.budget.entropy_plateau_confirmations
                ),
                allocations=allocation_map,
                previous_frontier_node_ids=previous_frontier_node_ids,
                previous_positive_allocation_node_ids=(
                    previous_positive_allocation_node_ids
                ),
                previous_provisional_synthesis_node_ids=(
                    previous_provisional_synthesis_node_ids
                ),
                provisional_synthesis_node_ids=provisional.selected_node_ids,
                ledger=episode_graph.epistemic_ledger,
                previously_considered_epistemic_ids=(
                    considered_epistemic_record_ids
                ),
            )
            considered_epistemic_record_ids.update(
                continuation_gate.considered_epistemic_record_ids
            )
            previous_frontier_node_ids = {node.node_id for node in frontier}
            previous_positive_allocation_node_ids = {
                allocation.node_id
                for allocation in allocations
                if allocation.expansion_budget > 0
            }
            previous_provisional_synthesis_node_ids = set(
                provisional.selected_node_ids
            )
        traces.append(
            IterationTrace(
                iteration=iteration,
                allocations=allocations,
                merges=merges,
                notes=[
                    f"frontier={len(frontier)}",
                    f"allocation_mass={spec.budget.allocation_mass_per_iteration}",
                    f"max_children={effective_child_cap}",
                    f"embedding_cache_hits={cache.stats.embedding_hits}",
                    f"spatial_entropy={entropy_state.spatial_entropy:.4f}",
                    f"normalized_temperature={entropy_state.normalized_temperature:.4f}",
                    f"kde_bandwidth2={kde_state.bandwidth2:.4f}",
                ],
                entropy_state=entropy_state,
                continuation_gate=continuation_gate,
                human_question=human_question,
                allocation_policy=policy,
                atlas_identity=kde_state.atlas_identity,
                values=values_by_id,
                realized_returns=realized_returns_by_id,
                selection_probabilities=prob_by_id,
                selection_quantile=quantile,
                selected_parent_node_id=selected_parent_node_id,
            )
        )
        maybe_checkpoint(nodes)

        if (
            continuation_gate is not None
            and continuation_gate.decision == "prepare_synthesis"
        ):
            traces[-1].notes.append("auto_synthesis_trigger=continuation_gate")
            stop_reason = "continuation_gate"
            break
        if (
            spec.budget.continuation_policy == "legacy_entropy_v1"
            and entropy_state.should_synthesize
        ):
            traces[-1].notes.append(f"auto_synthesis_trigger={entropy_state.stop_reason}")
            stop_reason = entropy_state.stop_reason
            break
        if maybe_apply_operator_command(nodes):
            maybe_checkpoint(nodes)
            break

        budget_map = {a.node_id: a.expansion_budget for a in allocations if a.expansion_budget > 0}
        nodes = expand_frontier(
            nodes,
            budget_map,
            iteration=iteration,
            spec=spec,
            executor_adapter=executor_adapter,
            episode_adapter=episode_adapter,
            episode_graph=episode_graph,
            episode_event_log=episode_event_log,
            run_id=run_id,
            after_node_expanded=checkpoint_then_maybe_apply_operator_command,
        )
        maybe_checkpoint(nodes)
        if forced_synthesis is not None:
            break

    if stop_reason is None and traces and traces[-1].iteration >= spec.budget.max_iterations:
        stop_reason = "max_iterations"
        traces[-1].notes.append("auto_synthesis_trigger=max_iterations")

    report = synthesize_report(spec, nodes, forced_synthesis=forced_synthesis)
    return RunResult(
        spec=spec,
        nodes=nodes,
        traces=traces,
        report=report,
        cache=cache,
        role_audit=role_audit,
        stop_reason=stop_reason,
        forced_synthesis=forced_synthesis,
        run_id=run_id,
        execution_transitions=[
            record.model_copy(deep=True)
            for record in episode_graph.execution_transitions
        ],
    )
