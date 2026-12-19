"""Historical proper-volume return and local value regression."""

from __future__ import annotations
from collections.abc import Sequence
import numpy as np
from .controller_atlas import FrozenReferenceAtlas, _PreparedAtlasGeometry, prepared_atlas_geometry
from .models import SearchNode
from .space_geometry import (
    _linf_distance_matrix,
    _normalized,
    _query_reference_weights_normalized,
)
from .space_measure import _evaluate_volume_profile
from .transition_state import (
    canonical_transition_text,
    embed_transition_nodes,
    require_completed_transition,
)


def _interpolation_neighbors(atlas: FrozenReferenceAtlas) -> int:
    return min(len(atlas.embeddings), max(2, int(atlas.graph_k) + 1))


def _proper_volume_values_from_weights(
    weights: np.ndarray,
    query_radii: np.ndarray,
    prepared: _PreparedAtlasGeometry,
) -> np.ndarray:
    radii = np.asarray(query_radii, dtype=float)
    if radii.ndim != 2 or radii.shape[0] != len(weights):
        raise ValueError("query_radii must be a 2D array with one row per source")
    if not np.isfinite(radii).all() or np.any(radii < 0.0):
        raise ValueError("query_radii must be finite and non-negative")
    result = np.zeros_like(radii, dtype=float)
    for source_index in range(len(weights)):
        active_indices = np.flatnonzero(weights[source_index] > 0.0)
        for reference_index in active_indices:
            idx = int(reference_index)
            weight = float(weights[source_index, idx])
            profile_r, profile_v = prepared.volume_profile(idx)
            result[source_index] += weight * _evaluate_volume_profile(
                profile_r,
                profile_v,
                radii[source_index],
            )
    return result


def _collect_valid_history_edges(
    graph_nodes: Sequence[SearchNode],
) -> list[tuple[SearchNode, SearchNode]]:
    by_id = {node.node_id: node for node in graph_nodes}
    edges: list[tuple[SearchNode, SearchNode]] = []
    for child in graph_nodes:
        if not child.parent_ids:
            continue
        try:
            require_completed_transition(child)
        except ValueError:
            continue
        for parent_id in child.parent_ids:
            parent = by_id.get(parent_id)
            if parent is None:
                continue
            try:
                require_completed_transition(parent)
            except ValueError:
                continue
            edges.append((parent, child))
    return edges


def proper_volume_values_for_queries(
    source_embeddings: np.ndarray,
    query_radii: np.ndarray,
    atlas: FrozenReferenceAtlas,
) -> np.ndarray:
    """Continuously extend reference proper-volume profiles to arbitrary sources.

    Reference vertex a owns the finite cumulative ball-measure profile D_a(r)
    computed on the frozen atlas. An off-atlas source x receives the same local
    partition-of-unity interpolation used by the distance-profile extension:

        D_x(r) = sum_a lambda_a(x) D_a(r).

    This is continuous in x and r, monotone in r, and exactly recovers D_a at
    every frozen reference vertex.
    """
    radii = np.asarray(query_radii, dtype=float)
    if radii.ndim != 2 or radii.shape[0] != len(source_embeddings):
        raise ValueError("query_radii must be a 2D array with one row per source")
    if not np.isfinite(radii).all() or np.any(radii < 0.0):
        raise ValueError("query_radii must be finite and non-negative")

    prepared = prepared_atlas_geometry(atlas)
    source_norm = _normalized(source_embeddings, "query_embeddings")
    if source_norm.shape[1] != prepared.normalized_embeddings.shape[1]:
        raise ValueError("query and reference embeddings must have the same dimension")
    weights = _query_reference_weights_normalized(
        source_norm,
        prepared.normalized_embeddings,
        neighbor_count=prepared.interpolation_neighbors,
    )
    return _proper_volume_values_from_weights(weights, radii, prepared)


def proper_volume_distance_matrix(
    sources: np.ndarray,
    targets: np.ndarray,
    atlas: FrozenReferenceAtlas,
) -> np.ndarray:
    """Source-centred proper-volume displacement for arbitrary off-atlas queries."""
    prepared = prepared_atlas_geometry(atlas)
    source_norm = _normalized(sources, "query_embeddings")
    if source_norm.shape[1] != prepared.normalized_embeddings.shape[1]:
        raise ValueError("query and reference embeddings must have the same dimension")
    source_weights = _query_reference_weights_normalized(
        source_norm,
        prepared.normalized_embeddings,
        neighbor_count=prepared.interpolation_neighbors,
    )
    source_profiles = np.asarray(source_weights @ prepared.geodesic_distances, dtype=float)
    if targets is sources:
        target_profiles = source_profiles
    else:
        target_norm = _normalized(targets, "query_embeddings")
        if target_norm.shape[1] != prepared.normalized_embeddings.shape[1]:
            raise ValueError("query and reference embeddings must have the same dimension")
        target_weights = _query_reference_weights_normalized(
            target_norm,
            prepared.normalized_embeddings,
            neighbor_count=prepared.interpolation_neighbors,
        )
        target_profiles = np.asarray(target_weights @ prepared.geodesic_distances, dtype=float)
    move_radii = _linf_distance_matrix(source_profiles, target_profiles)
    return _proper_volume_values_from_weights(source_weights, move_radii, prepared)


def historical_parent_returns(
    graph_nodes: Sequence[SearchNode],
    atlas: FrozenReferenceAtlas,
    provider: object,
) -> tuple[np.ndarray, np.ndarray]:
    edges = _collect_valid_history_edges(graph_nodes)
    if not edges:
        return np.empty((0, atlas.embeddings.shape[1])), np.asarray([], dtype=float)

    unique_nodes: list[SearchNode] = []
    text_to_index: dict[str, int] = {}
    parent_indices: list[int] = []
    child_indices: list[int] = []
    for parent, child in edges:
        for node, target_list in ((parent, parent_indices), (child, child_indices)):
            key = canonical_transition_text(node)
            idx = text_to_index.get(key)
            if idx is None:
                idx = len(unique_nodes)
                text_to_index[key] = idx
                unique_nodes.append(node)
            target_list.append(idx)

    prepared = prepared_atlas_geometry(atlas)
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

    returns = np.zeros(len(edges), dtype=float)
    grouped: dict[int, list[tuple[int, int]]] = {}
    for edge_idx, (p_idx, c_idx) in enumerate(zip(parent_indices, child_indices)):
        grouped.setdefault(p_idx, []).append((edge_idx, c_idx))
    for p_idx, items in grouped.items():
        edge_idxs = [edge_idx for edge_idx, _ in items]
        c_idxs = [c_idx for _, c_idx in items]
        radii = _linf_distance_matrix(unique_profiles[[p_idx]], unique_profiles[c_idxs])
        values = _proper_volume_values_from_weights(unique_weights[[p_idx]], radii, prepared)[0]
        for local_pos, edge_idx in enumerate(edge_idxs):
            returns[edge_idx] = float(values[local_pos])

    return unique_embeddings[parent_indices], returns


def regress_values(
    live_embeddings: np.ndarray,
    history_embeddings: np.ndarray,
    realized_returns: np.ndarray,
    atlas: FrozenReferenceAtlas,
    volume_bandwidth: float,
) -> np.ndarray:
    if len(realized_returns) == 0:
        return np.zeros(len(live_embeddings), dtype=float)
    distance = proper_volume_distance_matrix(
        live_embeddings,
        history_embeddings,
        atlas,
    )
    weights = np.exp(-distance / float(volume_bandwidth))
    mass = np.sum(weights, axis=1)
    return np.divide(
        weights @ realized_returns,
        mass,
        out=np.zeros(len(live_embeddings), dtype=float),
        where=mass > np.finfo(float).tiny,
    )
