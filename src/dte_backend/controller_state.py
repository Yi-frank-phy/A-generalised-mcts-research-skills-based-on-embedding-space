"""Frontier scoring for the new proper-volume controller."""

from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Sequence
import numpy as np
from .controller_atlas import FrozenReferenceAtlas, prepared_atlas_geometry
from .controller_value import (
    _collect_valid_history_edges,
    _edge_proper_volume_returns,
    _proper_volume_values_from_sparse,
)
from .models import ExecutionTransitionRecord, SearchNode
from .space_distribution import _node_reward_sd_from_volumes
from .space_geometry import _linf_distance_matrix
from .transition_state import (
    canonical_transition_text,
    canonical_transition_text_from_snapshot,
    embed_transition_texts,
    require_completed_transition,
)


@dataclass(frozen=True)
class FrontierControllerState:
    node_ids: tuple[str, ...]
    values: np.ndarray
    standard_deviations: np.ndarray
    ucb_scores: np.ndarray
    occupancy_fractions: np.ndarray
    target_entropies: np.ndarray
    spatial_entropy: float
    volume_bandwidth: float
    realized_returns: np.ndarray
    transition_embeddings: np.ndarray
    value_source: str = "proper_volume_history"
    sd_source: str = "proper_volume_boltzmann_reward"
    atlas_identity: str = ""
    atlas_graph_k: int | None = None
    realized_return_transition_ids: tuple[str, ...] = ()

    @property
    def log_density(self) -> np.ndarray:
        return np.log(self.occupancy_fractions)

    @property
    def uncertainty(self) -> list[float]:
        return self.standard_deviations.tolist()

    @property
    def bandwidth(self) -> float:
        return self.volume_bandwidth

    @property
    def bandwidth2(self) -> float:
        return self.volume_bandwidth * self.volume_bandwidth


def score_frontier(
    *,
    graph_nodes: Sequence[SearchNode],
    live_nodes: Sequence[SearchNode],
    atlas: FrozenReferenceAtlas,
    provider: object,
    volume_bandwidth: float = 1.0,
    execution_transitions: Sequence[ExecutionTransitionRecord] | None = None,
) -> FrontierControllerState:
    if not live_nodes:
        raise ValueError("live frontier must be non-empty")
    scale = float(volume_bandwidth)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("volume_bandwidth must be finite and positive")
    for node in live_nodes:
        require_completed_transition(node)

    prepared = prepared_atlas_geometry(atlas)

    unique_texts: list[str] = []
    text_to_index: dict[str, int] = {}

    def intern_text(key: str) -> int:
        idx = text_to_index.get(key)
        if idx is None:
            idx = len(unique_texts)
            text_to_index[key] = idx
            unique_texts.append(key)
        return idx

    live_indices = [intern_text(canonical_transition_text(node)) for node in live_nodes]
    if execution_transitions is not None:
        seen_ids: set[str] = set()
        for record in execution_transitions:
            if record.transition_id in seen_ids:
                raise ValueError(f"duplicate execution transition ID: {record.transition_id}")
            seen_ids.add(record.transition_id)
        active_records = [
            record
            for record in execution_transitions
            if record.provenance_status == "committed_execution"
        ]
        edge_pairs = [
            (
                intern_text(canonical_transition_text_from_snapshot(record.parent_transition)),
                intern_text(canonical_transition_text_from_snapshot(record.child_transition)),
            )
            for record in active_records
        ]
        transition_ids = tuple(record.transition_id for record in active_records)
        value_source = "proper_volume_execution_history"
    else:
        edges = _collect_valid_history_edges(graph_nodes)
        edge_pairs = [
            (
                intern_text(canonical_transition_text(parent)),
                intern_text(canonical_transition_text(child)),
            )
            for parent, child in edges
        ]
        transition_ids = tuple(f"{parent.node_id}->{child.node_id}" for parent, child in edges)
        value_source = "proper_volume_history"

    unique_embeddings = embed_transition_texts(unique_texts, provider)
    unique_sparse, unique_profiles = prepared.project_queries(unique_embeddings)

    live_embeddings = unique_embeddings[live_indices]
    live_sparse = [unique_sparse[i] for i in live_indices]
    live_profiles = unique_profiles[live_indices]

    if not edge_pairs:
        realized = np.asarray([], dtype=float)
        values = np.zeros(len(live_nodes), dtype=float)
    else:
        parent_col_by_idx: dict[int, int] = {}
        unique_hist_parent_indices: list[int] = []
        edge_to_unique_parent_col: list[int] = []
        for p_idx, _c_idx in edge_pairs:
            col = parent_col_by_idx.get(p_idx)
            if col is None:
                col = len(unique_hist_parent_indices)
                parent_col_by_idx[p_idx] = col
                unique_hist_parent_indices.append(p_idx)
            edge_to_unique_parent_col.append(col)

        realized = _edge_proper_volume_returns(unique_sparse, unique_profiles, edge_pairs, prepared)
        unique_parent_profiles = unique_profiles[unique_hist_parent_indices]
        unique_radii_lh = _linf_distance_matrix(live_profiles, unique_parent_profiles)
        unique_dist_lh = _proper_volume_values_from_sparse(live_sparse, unique_radii_lh, prepared)
        distance_lh = unique_dist_lh[:, edge_to_unique_parent_col]
        reg_weights = np.exp(-distance_lh / scale)
        mass = np.sum(reg_weights, axis=1)
        values = np.divide(
            reg_weights @ realized,
            mass,
            out=np.zeros(len(live_nodes), dtype=float),
            where=mass > np.finfo(float).tiny,
        )

    live_move_radii = _linf_distance_matrix(live_profiles, live_profiles)
    live_distance = _proper_volume_values_from_sparse(live_sparse, live_move_radii, prepared)
    np.fill_diagonal(live_distance, 0.0)
    occupancy = np.clip(
        np.mean(np.exp(-live_distance / scale), axis=1),
        np.finfo(float).tiny,
        1.0,
    )
    radii = live_profiles
    reward_values = _proper_volume_values_from_sparse(live_sparse, radii, prepared)
    stats = [
        _node_reward_sd_from_volumes(
            radii[i],
            prepared.cell_volumes,
            float(occupancy[i]),
            reward_values=reward_values[i],
        )
        for i in range(len(live_nodes))
    ]
    sd = np.asarray([float(item["volume_reward_sd"]) for item in stats])
    entropies = np.asarray([float(item["target_entropy"]) for item in stats])
    return FrontierControllerState(
        node_ids=tuple(node.node_id for node in live_nodes),
        values=values,
        standard_deviations=sd,
        ucb_scores=values + sd,
        occupancy_fractions=occupancy,
        target_entropies=entropies,
        spatial_entropy=float(np.mean(entropies)),
        volume_bandwidth=scale,
        realized_returns=realized,
        transition_embeddings=live_embeddings,
        value_source=value_source,
        atlas_identity=atlas.identity,
        atlas_graph_k=atlas.graph_k,
        realized_return_transition_ids=transition_ids,
    )
