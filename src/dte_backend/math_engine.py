"""Small deterministic math backend for DTE allocation.

This file deliberately avoids hidden agent logic. It only transforms structured
node scores/features into UCB scores and expansion budgets.
"""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

import numpy as np

from .models import AllocationResult, SearchNode


def calculate_ucb(
    score: float,
    uncertainty: float,
    tau: float = 1.0,
    c_explore: float = 1.0,
) -> float:
    """Return the canonical DTE upper-confidence score.

    The restored theoretical primitive is

        U = V + SD

    where ``uncertainty`` is the current standard-deviation/standard-error-like
    estimator. ``tau`` and ``c_explore`` remain accepted temporarily for call-site
    compatibility but do not alter the canonical score.
    """

    del tau, c_explore
    return float(score + uncertainty)


def boltzmann_probabilities(
    scores: Sequence[float],
    temperature: float,
) -> list[float]:
    """Return normalized Boltzmann probabilities for finite allocation values."""

    if not scores:
        return []
    values = np.asarray(scores, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    temp = float(temperature)
    if not math.isfinite(temp):
        raise ValueError("temperature must be finite")

    if temp <= 0.0:
        # Exact T -> 0 limit: only true maximizers have support. Do not use an
        # epsilon temperature here; a merely near-maximal branch must receive
        # zero probability in the canonical zero-temperature state.
        max_value = float(np.max(values))
        winners = values == max_value
        probs = winners.astype(float) / float(np.sum(winners))
    else:
        # Shift by max before scaling to avoid overflow at small positive T.
        log_weights = (values - float(np.max(values))) / temp
        weights = np.exp(log_weights)
        probs = weights / np.sum(weights)

    return [float(p) for p in probs]


def select_next_index(probabilities: Sequence[float], quantile: float) -> int:
    """Deterministically select one index from a probability vector and quantile in [0, 1)."""

    probs = np.asarray(probabilities, dtype=float)
    if probs.ndim != 1 or probs.size == 0:
        raise ValueError("probabilities must be a non-empty 1D sequence")
    if not np.isfinite(probs).all():
        raise ValueError("probabilities must be finite")
    if np.any(probs < 0.0):
        raise ValueError("probabilities must be nonnegative")

    q = float(quantile)
    if not math.isfinite(q) or not (0.0 <= q < 1.0):
        raise ValueError("quantile must be finite and in [0, 1)")

    total = float(np.sum(probs))
    if total <= 0.0:
        raise ValueError("probabilities must have positive total mass")

    cumulative = np.cumsum(probs / total)
    return min(int(np.searchsorted(cumulative, q, side="right")), len(probs) - 1)


def derive_selection_quantile(
    *,
    run_id: str,
    iteration: int,
    graph_revision: int,
    selection_seed: int = 0,
) -> float:
    """Derive a deterministic selection quantile in [0, 1) from run coordinates."""

    payload = (
        f"dte-selection-quantile.v1\x1f{run_id}\x1f{selection_seed}\x1f"
        f"{iteration}\x1f{graph_revision}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return (int.from_bytes(digest[:8], "big") >> 11) / float(1 << 53)


def boltzmann_allocation(
    scores: Sequence[float],
    allocation_mass_per_iteration: int,
    max_children_per_iteration: int,
    node_ids: Sequence[str],
    temperature: float = 1.0,
) -> list[int]:
    """Allocate integer expansion budgets with a Boltzmann rule.

    Args:
        scores: allocation values, normally canonical UCB scores.
        allocation_mass_per_iteration: continuous Boltzmann allocation mass.
        max_children_per_iteration: hard cap on committed children.
        node_ids: stable identifiers used for deterministic trimming.
        temperature: higher means more uniform; lower means greedier.

    Returns:
        A list of nonnegative integer child counts.
    """

    if allocation_mass_per_iteration <= 0 or max_children_per_iteration <= 0:
        return [0 for _ in scores]
    if not scores:
        return []
    if len(scores) != len(node_ids):
        raise ValueError("scores and node_ids must have equal length")

    values = np.asarray(scores, dtype=float)
    probs = np.asarray(boltzmann_probabilities(scores, temperature), dtype=float)
    quotas = probs * allocation_mass_per_iteration
    return discretize_allocation(
        quotas,
        allocation_values=values,
        node_ids=node_ids,
        max_children_per_iteration=max_children_per_iteration,
    )


def discretize_allocation(
    quotas: Sequence[float],
    allocation_values: Sequence[float],
    node_ids: Sequence[str],
    max_children_per_iteration: int,
) -> list[int]:
    """Discretize soft quotas, then enforce the deterministic hard child cap."""

    if not (len(quotas) == len(allocation_values) == len(node_ids)):
        raise ValueError("quotas, allocation_values, and node_ids must have equal length")
    if max_children_per_iteration <= 0:
        return [0 for _ in quotas]

    tentative = [
        int(math.floor(float(quota) + 0.5))
        if float(quota) < 1.0
        else int(math.ceil(float(quota)))
        for quota in quotas
    ]
    if sum(tentative) == 0 and any(float(q) > 0.0 for q in quotas):
        # Prevent zero-slot collapse when positive mass is spread thin across
        # many frontier nodes (e.g. quotas < 0.5 rounding individually to 0).
        positive_indices = [i for i, q in enumerate(quotas) if float(q) > 0.0]
        target_slots = min(
            max_children_per_iteration,
            len(positive_indices),
            max(1, int(math.floor(sum(float(q) for q in quotas) + 0.5))),
        )
        positive_indices.sort(
            key=lambda i: (
                -float(quotas[i]),
                -float(allocation_values[i]),
                str(node_ids[i]),
                i,
            )
        )
        allocation = [0 for _ in tentative]
        for index in positive_indices[:target_slots]:
            allocation[index] = 1
        return allocation
    if sum(tentative) <= max_children_per_iteration:
        return tentative

    slots: list[tuple[float, float, str, int, int]] = []
    for index, (quota, value, node_id, count) in enumerate(
        zip(quotas, allocation_values, node_ids, tentative)
    ):
        for child_index in range(1, count + 1):
            marginal_support = float(quota) - (child_index - 1)
            slots.append((marginal_support, float(value), str(node_id), child_index, index))

    slots.sort(key=lambda slot: (-slot[0], -slot[1], slot[2], slot[3]))
    allocation = [0 for _ in tentative]
    for _, _, _, _, index in slots[:max_children_per_iteration]:
        allocation[index] += 1
    return allocation


def _frontier_allocation_inputs(
    nodes: list[SearchNode],
    *,
    tau: float,
    c_explore: float,
    allocation_metric: str,
) -> tuple[list[SearchNode], list[float], list[float], list[float], list[float]]:
    frontier = [n for n in nodes if n.status == "frontier"]
    scores = [float(n.score if n.score is not None else n.confidence) for n in frontier]
    uncertainties = [float(n.uncertainty if n.uncertainty is not None else 0.0) for n in frontier]
    ucb_scores = [
        float(node.ucb_score)
        if node.ucb_score is not None
        else calculate_ucb(score, uncertainty, tau=tau, c_explore=c_explore)
        for node, score, uncertainty in zip(frontier, scores, uncertainties)
    ]

    if allocation_metric == "ucb":
        allocation_values = ucb_scores
    elif allocation_metric == "score":
        allocation_values = scores
    else:
        raise ValueError("allocation_metric must be 'ucb' or 'score'")

    return frontier, scores, uncertainties, ucb_scores, allocation_values


def allocate_one_action_frontier(
    nodes: list[SearchNode],
    *,
    max_children_per_iteration: int,
    temperature: float,
    selection_quantile: float,
    tau: float = 1.0,
    c_explore: float = 1.0,
    allocation_metric: str = "ucb",
) -> tuple[list[AllocationResult], dict[str, float], str | None]:
    """Select at most one frontier parent according to Boltzmann probabilities."""

    frontier, scores, uncertainties, ucb_scores, allocation_values = _frontier_allocation_inputs(
        nodes,
        tau=tau,
        c_explore=c_explore,
        allocation_metric=allocation_metric,
    )
    if not frontier:
        return [], {}, None

    probs = boltzmann_probabilities(allocation_values, temperature)
    prob_by_id = {node.node_id: float(prob) for node, prob in zip(frontier, probs)}

    if max_children_per_iteration <= 0:
        budgets = [0 for _ in frontier]
        selected_node_id: str | None = None
    else:
        selected_index = select_next_index(probs, selection_quantile)
        selected_node_id = frontier[selected_index].node_id
        budgets = [1 if index == selected_index else 0 for index in range(len(frontier))]

    allocations = [
        AllocationResult(
            node_id=node.node_id,
            score=score,
            uncertainty=uncertainty,
            ucb_score=ucb,
            expansion_budget=budget,
        )
        for node, score, uncertainty, ucb, budget in zip(
            frontier, scores, uncertainties, ucb_scores, budgets
        )
    ]
    return allocations, prob_by_id, selected_node_id


def allocate_frontier(
    nodes: list[SearchNode],
    allocation_mass_per_iteration: int,
    max_children_per_iteration: int,
    tau: float = 1.0,
    c_explore: float = 1.0,
    temperature: float = 1.0,
    allocation_metric: str = "ucb",
) -> list[AllocationResult]:
    """Compute canonical UCB scores and Boltzmann expansion budgets.

    ``score`` remains Judge-owned observability. On the `new` release line the
    proper-volume controller precomputes canonical ``ucb_score = V + SD`` and
    this allocator consumes it directly. Callers without a precomputed UCB retain
    the legacy ``score + uncertainty`` fallback for isolated compatibility tests.

    ``allocation_metric=\"ucb\"`` remains the default so local uncertainty affects
    actual expansion rather than display only. ``\"score\"`` retains the older
    pure-value allocation behavior as an explicit compatibility option.
    """

    frontier, scores, uncertainties, ucb_scores, allocation_values = _frontier_allocation_inputs(
        nodes,
        tau=tau,
        c_explore=c_explore,
        allocation_metric=allocation_metric,
    )

    budgets = boltzmann_allocation(
        allocation_values,
        allocation_mass_per_iteration=allocation_mass_per_iteration,
        max_children_per_iteration=max_children_per_iteration,
        node_ids=[node.node_id for node in frontier],
        temperature=temperature,
    )

    return [
        AllocationResult(
            node_id=node.node_id,
            score=score,
            uncertainty=uncertainty,
            ucb_score=ucb,
            expansion_budget=budget,
        )
        for node, score, uncertainty, ucb, budget in zip(frontier, scores, uncertainties, ucb_scores, budgets)
    ]
