"""Frontier scoring for the new proper-volume controller."""

from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Sequence
import numpy as np
from .controller_atlas import FrozenReferenceAtlas, prepared_atlas_geometry
from .controller_value import (
    _collect_valid_history_edges,
    _proper_volume_values_from_weights,
)
from .models import SearchNode
from .space_distribution import _node_reward_sd_from_volumes
from .space_geometry import (
    _linf_distance_matrix,
    _normalized,
    _query_reference_weights_normalized,
)
from .transition_state import (
    canonical_transition_text,
    embed_transition_nodes,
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
) -> FrontierControllerState:
    if not live_nodes:
        raise ValueError("live frontier must be non-empty")
    scale = float(volume_bandwidth)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("volume_bandwidth must be finite and positive")
    for node in live_nodes:
        require_completed_transition(node)

    prepared = prepared_atlas_geometry(atlas)
    edges = _collect_valid_history_edges(graph_nodes)

    unique_nodes: list[SearchNode] = []
    text_to_index: dict[str, int] = {}

    def intern(node: SearchNode) -> int:
        key = canonical_transition_text(node)
        idx = text_to_index.get(key)
        if idx is None:
            idx = len(unique_nodes)
            text_to_index[key] = idx
            unique_nodes.append(node)
        return idx

    live_indices = [intern(node) for node in live_nodes]
    edge_pairs = [(intern(parent), intern(child)) for parent, child in edges]

    unique_embeddings = embed_transition_nodes(unique_nodes, provider)
    unique_norm = _normalized(unique_embeddings, "query_embeddings")
    if unique_norm.shape[1] != prepared.normalized_embeddings.shape[1]:
        raise ValueError("query and reference embeddings must have the same dimension")
    unique_weights = _query_reference_weights_normalized(
        unique_norm,
        prepared.normalized_embeddings,
        neighbor_count=prepared.interpolation_neighbors,
    )
    unique_profiles = np.asarray(unique_weights @ prepared.geodesic_distances, dtype=float)

    live_embeddings = unique_embeddings[live_indices]
    live_weights = unique_weights[live_indices]
    live_profiles = unique_profiles[live_indices]

    if not edge_pairs:
        realized = np.asarray([], dtype=float)
        values = np.zeros(len(live_nodes), dtype=float)
    else:
        realized = np.zeros(len(edge_pairs), dtype=float)
        grouped: dict[int, list[tuple[int, int]]] = {}
        parent_col_by_idx: dict[int, int] = {}
        unique_hist_parent_indices: list[int] = []
        edge_to_unique_parent_col: list[int] = []
        for edge_idx, (p_idx, c_idx) in enumerate(edge_pairs):
            grouped.setdefault(p_idx, []).append((edge_idx, c_idx))
            col = parent_col_by_idx.get(p_idx)
            if col is None:
                col = len(unique_hist_parent_indices)
                parent_col_by_idx[p_idx] = col
                unique_hist_parent_indices.append(p_idx)
            edge_to_unique_parent_col.append(col)

        for p_idx, items in grouped.items():
            c_idxs = [c_idx for _, c_idx in items]
            radii_pc = _linf_distance_matrix(unique_profiles[[p_idx]], unique_profiles[c_idxs])
            vals_pc = _proper_volume_values_from_weights(
                unique_weights[[p_idx]], radii_pc, prepared
            )[0]
            for local_pos, (edge_idx, _) in enumerate(items):
                realized[edge_idx] = float(vals_pc[local_pos])

        unique_parent_profiles = unique_profiles[unique_hist_parent_indices]
        unique_radii_lh = _linf_distance_matrix(live_profiles, unique_parent_profiles)
        unique_dist_lh = _proper_volume_values_from_weights(live_weights, unique_radii_lh, prepared)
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
    live_distance = _proper_volume_values_from_weights(live_weights, live_move_radii, prepared)
    np.fill_diagonal(live_distance, 0.0)
    occupancy = np.clip(
        np.mean(np.exp(-live_distance / scale), axis=1),
        np.finfo(float).tiny,
        1.0,
    )
    radii = live_profiles
    reward_values = _proper_volume_values_from_weights(live_weights, radii, prepared)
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
    )
