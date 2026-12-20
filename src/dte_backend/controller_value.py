"""Historical proper-volume return and local value regression."""

from __future__ import annotations
from collections.abc import Sequence
import numpy as np
from .controller_atlas import FrozenReferenceAtlas, _PreparedAtlasGeometry, prepared_atlas_geometry
from .models import ExecutionTransitionRecord, SearchNode
from .space_geometry import (
    _linf_distance_matrix,
    _normalized,
    _query_reference_weights_normalized,
)
from .space_measure import _evaluate_volume_profile
from .transition_state import (
    canonical_transition_text,
    canonical_transition_text_from_snapshot,
    embed_transition_nodes,
    embed_transition_texts,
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


def _proper_volume_values_from_sparse(
    sparse_weights: Sequence[tuple[np.ndarray, np.ndarray]],
    query_radii: np.ndarray,
    prepared: _PreparedAtlasGeometry,
) -> np.ndarray:
    radii = np.asarray(query_radii, dtype=float)
    if radii.ndim != 2 or radii.shape[0] != len(sparse_weights):
        raise ValueError("query_radii must be a 2D array with one row per source")
    if not np.isfinite(radii).all() or np.any(radii < 0.0):
        raise ValueError("query_radii must be finite and non-negative")
    result = np.zeros_like(radii, dtype=float)
    for source_index, (active_indices, active_weights) in enumerate(sparse_weights):
        row_radii = radii[source_index]
        for local_pos in range(len(active_indices)):
            idx = int(active_indices[local_pos])
            weight = float(active_weights[local_pos])
            profile_r, profile_v = prepared.volume_profile(idx)
            result[source_index] += weight * _evaluate_volume_profile(
                profile_r,
                profile_v,
                row_radii,
            )
    return result


def _edge_proper_volume_returns(
    unique_sparse: Sequence[tuple[np.ndarray, np.ndarray]],
    unique_profiles: np.ndarray,
    edge_pairs: Sequence[tuple[int, int]],
    prepared: _PreparedAtlasGeometry,
) -> np.ndarray:
    returns = np.zeros(len(edge_pairs), dtype=float)
    grouped: dict[int, list[tuple[int, int]]] = {}
    for edge_idx, (p_idx, c_idx) in enumerate(edge_pairs):
        grouped.setdefault(p_idx, []).append((edge_idx, c_idx))
    for p_idx, items in grouped.items():
        c_idxs = [c_idx for _, c_idx in items]
        radii_pc = np.max(np.abs(unique_profiles[p_idx] - unique_profiles[c_idxs]), axis=1)
        vals_pc = _proper_volume_values_from_sparse(
            [unique_sparse[p_idx]],
            radii_pc[None, :],
            prepared,
        )[0]
        for local_pos, (edge_idx, _) in enumerate(items):
            returns[edge_idx] = float(vals_pc[local_pos])
    return returns


def _collect_valid_history_edges(
    graph_nodes: Sequence[SearchNode],
) -> list[tuple[SearchNode, SearchNode]]:
    by_id = {node.node_id: node for node in graph_nodes}
    edges: list[tuple[SearchNode, SearchNode]] = []
    for child in graph_nodes:
        if child.execution_parent_recorded or child.executed_parent_id is not None:
            parent_ids = (
                [child.executed_parent_id]
                if child.executed_parent_id is not None
                else []
            )
        else:
            parent_ids = list(child.parent_ids)
        if not parent_ids:
            continue
        try:
            require_completed_transition(child)
        except ValueError:
            continue
        for parent_id in parent_ids:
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
    source_sparse, _ = prepared.project_queries(source_embeddings)
    return _proper_volume_values_from_sparse(source_sparse, radii, prepared)


def proper_volume_distance_matrix(
    sources: np.ndarray,
    targets: np.ndarray,
    atlas: FrozenReferenceAtlas,
) -> np.ndarray:
    """Source-centred proper-volume displacement for arbitrary off-atlas queries."""
    prepared = prepared_atlas_geometry(atlas)
    source_sparse, source_profiles = prepared.project_queries(sources)
    if targets is sources:
        target_profiles = source_profiles
    else:
        _, target_profiles = prepared.project_queries(targets)
    move_radii = _linf_distance_matrix(source_profiles, target_profiles)
    return _proper_volume_values_from_sparse(source_sparse, move_radii, prepared)


def remeasure_execution_transitions(
    records: Sequence[ExecutionTransitionRecord],
    *,
    atlas: FrozenReferenceAtlas,
    provider: object,
    include_legacy_unverified: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    seen_ids: set[str] = set()
    for record in records:
        if record.transition_id in seen_ids:
            raise ValueError(f"duplicate execution transition ID: {record.transition_id}")
        seen_ids.add(record.transition_id)

    active_records = [
        record
        for record in records
        if include_legacy_unverified or record.provenance_status == "committed_execution"
    ]
    if not active_records:
        return np.empty((0, atlas.embeddings.shape[1])), np.asarray([], dtype=float), []

    unique_texts: list[str] = []
    text_to_index: dict[str, int] = {}

    def intern_text(key: str) -> int:
        idx = text_to_index.get(key)
        if idx is None:
            idx = len(unique_texts)
            text_to_index[key] = idx
            unique_texts.append(key)
        return idx

    parent_indices: list[int] = []
    child_indices: list[int] = []
    for record in active_records:
        parent_indices.append(
            intern_text(canonical_transition_text_from_snapshot(record.parent_transition))
        )
        child_indices.append(
            intern_text(canonical_transition_text_from_snapshot(record.child_transition))
        )

    prepared = prepared_atlas_geometry(atlas)
    unique_embeddings = embed_transition_texts(unique_texts, provider)
    unique_sparse, unique_profiles = prepared.project_queries(unique_embeddings)
    edge_pairs = list(zip(parent_indices, child_indices))
    returns = _edge_proper_volume_returns(unique_sparse, unique_profiles, edge_pairs, prepared)
    return (
        unique_embeddings[parent_indices],
        returns,
        [record.transition_id for record in active_records],
    )


def historical_parent_returns(
    graph_nodes: Sequence[SearchNode],
    atlas: FrozenReferenceAtlas,
    provider: object,
    *,
    execution_transitions: Sequence[ExecutionTransitionRecord] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if execution_transitions is not None:
        parent_embeddings, returns, _ = remeasure_execution_transitions(
            execution_transitions,
            atlas=atlas,
            provider=provider,
        )
        return parent_embeddings, returns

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
    unique_sparse, unique_profiles = prepared.project_queries(unique_embeddings)
    edge_pairs = list(zip(parent_indices, child_indices))
    returns = _edge_proper_volume_returns(unique_sparse, unique_profiles, edge_pairs, prepared)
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
