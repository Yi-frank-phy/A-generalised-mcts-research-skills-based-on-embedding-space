"""Frozen reference atlas for the new proper-volume controller."""

from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
from collections.abc import Sequence
import numpy as np
from .models import SearchNode
from .space_geometry import (
    _connected_geodesic_with_normalized,
    _normalized,
    _validate_geodesic,
)
from .space_measure import _volume_profile, intrinsic_cell_volumes
from .transition_state import embed_transition_nodes, require_completed_transition


_ATLAS_GEOMETRY_CACHE_VERSION = "continuum-atlas-geom-v1"


@dataclass
class _PreparedAtlasGeometry:
    normalized_embeddings: np.ndarray
    geodesic_distances: np.ndarray
    cell_volumes: np.ndarray
    interpolation_neighbors: int
    cache_version: str = _ATLAS_GEOMETRY_CACHE_VERSION
    _volume_profiles: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def volume_profile(self, reference_index: int) -> tuple[np.ndarray, np.ndarray]:
        idx = int(reference_index)
        cached = self._volume_profiles.get(idx)
        if cached is not None:
            return cached
        profile = _volume_profile(self.geodesic_distances[idx], self.cell_volumes)
        self._volume_profiles[idx] = profile
        return profile


@dataclass(frozen=True)
class FrozenReferenceAtlas:
    node_ids: tuple[str, ...]
    embeddings: np.ndarray
    geodesic_distances: np.ndarray
    reference_density: np.ndarray
    graph_k: int
    identity: str
    _prepared_cache: _PreparedAtlasGeometry | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )


def _interpolation_neighbors_count(atlas: FrozenReferenceAtlas) -> int:
    return min(len(atlas.embeddings), max(2, int(atlas.graph_k) + 1))


def prepared_atlas_geometry(atlas: FrozenReferenceAtlas) -> _PreparedAtlasGeometry:
    """Return validated immutable atlas geometry, avoiding stale reuse on writable arrays."""
    expected_neighbors = _interpolation_neighbors_count(atlas)
    cached = atlas._prepared_cache
    if (
        cached is not None
        and cached.cache_version == _ATLAS_GEOMETRY_CACHE_VERSION
        and cached.interpolation_neighbors == expected_neighbors
        and isinstance(atlas.embeddings, np.ndarray)
        and isinstance(atlas.geodesic_distances, np.ndarray)
        and isinstance(atlas.reference_density, np.ndarray)
        and not atlas.embeddings.flags.writeable
        and not atlas.geodesic_distances.flags.writeable
        and not atlas.reference_density.flags.writeable
    ):
        return cached
    norm_embeddings = _normalized(atlas.embeddings, "reference_embeddings")
    geodesic = _validate_geodesic(atlas.geodesic_distances, len(norm_embeddings))
    volumes = intrinsic_cell_volumes(atlas.reference_density)
    return _PreparedAtlasGeometry(
        normalized_embeddings=norm_embeddings,
        geodesic_distances=geodesic,
        cell_volumes=volumes,
        interpolation_neighbors=expected_neighbors,
    )


def _connected_geodesic(embeddings: np.ndarray, requested_k: int) -> tuple[int, np.ndarray]:
    k, geodesic, _ = _connected_geodesic_with_normalized(embeddings, requested_k)
    return k, geodesic


def freeze_reference_atlas(
    nodes: Sequence[SearchNode],
    *,
    provider: object,
    graph_k: int = 2,
    reference_density: np.ndarray | None = None,
) -> FrozenReferenceAtlas:
    if len(nodes) < 2:
        raise ValueError("frozen reference atlas requires at least two completed transitions")
    for node in nodes:
        require_completed_transition(node)
    embeddings = embed_transition_nodes(nodes, provider)
    k, geodesic, norm_embeddings = _connected_geodesic_with_normalized(embeddings, graph_k)
    density = np.ones(len(nodes), dtype=float) if reference_density is None else np.asarray(reference_density, dtype=float)
    if density.shape != (len(nodes),) or not np.isfinite(density).all() or np.any(density <= 0.0):
        raise ValueError("reference_density must be positive with one value per atlas cell")
    embeddings_arr = (
        np.array(embeddings, dtype=np.float64, copy=True)
        if embeddings.base is not None or not embeddings.flags.c_contiguous or embeddings.dtype != np.float64
        else embeddings
    )
    geodesic_arr = np.ascontiguousarray(geodesic, dtype=np.float64)
    density_arr = (
        np.array(density, dtype=np.float64, copy=True)
        if reference_density is not None or not density.flags.c_contiguous or density.dtype != np.float64
        else density
    )
    norm_arr = np.ascontiguousarray(norm_embeddings, dtype=np.float64)
    volumes_arr = np.ascontiguousarray(intrinsic_cell_volumes(density_arr), dtype=np.float64)
    for arr in (embeddings_arr, geodesic_arr, density_arr, norm_arr, volumes_arr):
        arr.flags.writeable = False

    digest = hashlib.sha256()
    for node in nodes:
        digest.update(node.node_id.encode("utf-8"))
        digest.update(b"\0")
    digest.update(memoryview(embeddings_arr))
    digest.update(memoryview(density_arr))
    digest.update(str(k).encode("ascii"))
    atlas = FrozenReferenceAtlas(
        node_ids=tuple(node.node_id for node in nodes),
        embeddings=embeddings_arr,
        geodesic_distances=geodesic_arr,
        reference_density=density_arr,
        graph_k=k,
        identity=digest.hexdigest(),
    )
    prepared = _PreparedAtlasGeometry(
        normalized_embeddings=norm_arr,
        geodesic_distances=geodesic_arr,
        cell_volumes=volumes_arr,
        interpolation_neighbors=min(len(embeddings_arr), max(2, int(k) + 1)),
    )
    object.__setattr__(atlas, "_prepared_cache", prepared)
    return atlas
