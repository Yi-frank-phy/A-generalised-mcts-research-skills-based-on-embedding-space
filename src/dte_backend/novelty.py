"""Production frontier scoring boundary for the `new` release line.

The historical function names remain during schema migration, but no RBF/KDE
physics is executed here. Current-frontier state is the proper-volume controller
state defined by docs/PHYSICS.md.
"""

from __future__ import annotations
from collections import OrderedDict
from collections.abc import Sequence
from copy import deepcopy
import math
from pathlib import Path
from typing import Any, TypeAlias
import weakref

from .cache import DTECache, EmbeddingCacheNamespace
from .context_envelope import semantic_embedding_text
from .embedding import EmbeddingProvider, GeminiEmbedding2Provider, HashEmbeddingProvider
from .models import ExecutionTransitionRecord, SearchNode
from .new_controller import FrozenReferenceAtlas, FrontierControllerState, freeze_reference_atlas, score_frontier
from .reference_atlas import combined_reference_nodes
from .transition_state import canonical_transition_text, require_completed_transition

KDEState: TypeAlias = FrontierControllerState

_ATLAS_CACHE_VERSION = "continuum-atlas-v1"
_MAX_ATLAS_CACHE_ENTRIES = 16


def _validated_vector(value: Any, *, expected_dimension: int, source: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != expected_dimension:
        raise ValueError(f"{source} embedding dimension mismatch")
    vector = [float(item) for item in value]
    if not all(math.isfinite(item) for item in vector):
        raise ValueError(f"{source} embedding must contain only finite values")
    return vector


def _ensure_relation_embeddings(
    nodes: list[SearchNode],
    *,
    cache: DTECache | None,
    provider: EmbeddingProvider,
    expected_dimension: int,
) -> None:
    """Populate semantic embeddings used by Relation, never by the new controller."""

    namespace = EmbeddingCacheNamespace(
        provider=provider.name,
        model_snapshot=str(getattr(provider, "model", provider.name)),
        dimension=expected_dimension,
        contract_version="embedding-v1",
    )
    staged: list[tuple[SearchNode, list[float], bool]] = []
    missing: list[SearchNode] = []
    for node in nodes:
        if node.local_embedding is not None:
            staged.append((node, _validated_vector(
                node.local_embedding, expected_dimension=expected_dimension,
                source=f"existing node {node.node_id!r}",
            ), False))
            continue
        cached = cache.get_embedding(node, namespace=namespace) if cache is not None else None
        if cached is not None:
            staged.append((node, _validated_vector(
                cached, expected_dimension=expected_dimension,
                source=f"cached node {node.node_id!r}",
            ), False))
        else:
            missing.append(node)

    if missing:
        raw = provider.embed_texts([semantic_embedding_text(node) for node in missing])
        if not isinstance(raw, list) or len(raw) != len(missing):
            raise ValueError("embedding provider returned the wrong number of semantic vectors")
        for node, vector in zip(missing, raw):
            staged.append((node, _validated_vector(
                vector, expected_dimension=expected_dimension,
                source=f"provider result for node {node.node_id!r}",
            ), True))

    # Install cache entries before mutating graph state, so a cache I/O failure
    # cannot leave a partially updated App state.
    if cache is not None:
        snapshot = deepcopy(cache.__dict__)
        raw_path = getattr(cache, "path", None)
        path = Path(raw_path) if raw_path is not None else None
        existed = bool(path is not None and path.exists())
        contents = path.read_bytes() if existed and path is not None else None
        try:
            for node, vector, should_write in staged:
                if should_write:
                    cache.set_embedding(node, list(vector), namespace=namespace)
        except Exception:
            cache.__dict__.clear()
            cache.__dict__.update(deepcopy(snapshot))
            if path is not None:
                if existed:
                    assert contents is not None
                    path.write_bytes(contents)
                elif path.exists():
                    path.unlink()
            raise
    for node, vector, _ in staged:
        node.local_embedding = list(vector)


class _CachedTransitionProvider:
    """Cache-backed wrapper for canonical completed-transition embeddings."""

    def __init__(self, provider: EmbeddingProvider, cache: DTECache) -> None:
        self._provider = provider
        self._cache = cache
        self.name = provider.name
        self.model = str(getattr(provider, "model", provider.name))
        self.dim = provider.dim
        self._namespace = EmbeddingCacheNamespace(
            provider=provider.name,
            model_snapshot=self.model,
            dimension=int(provider.dim),
            contract_version="transition-embedding-v1",
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        unique_texts = list(dict.fromkeys(texts))
        resolved: dict[str, list[float]] = {}
        missing: list[str] = []
        if hasattr(self._cache, "get_transition_embeddings"):
            cached_map = self._cache.get_transition_embeddings(
                unique_texts,
                namespace=self._namespace,
            )
            for text in unique_texts:
                cached = cached_map.get(text)
                if cached is not None:
                    resolved[text] = _validated_vector(
                        cached,
                        expected_dimension=self.dim,
                        source="cached transition",
                    )
                else:
                    missing.append(text)
        else:
            for text in unique_texts:
                cached = self._cache.get_transition_embedding(text, namespace=self._namespace)
                if cached is not None:
                    resolved[text] = _validated_vector(
                        cached,
                        expected_dimension=self.dim,
                        source="cached transition",
                    )
                else:
                    missing.append(text)

        if missing:
            raw = self._provider.embed_texts(missing)
            if not isinstance(raw, list) or len(raw) != len(missing):
                raise ValueError("embedding provider returned an invalid transition batch")
            new_entries: dict[str, list[float]] = {}
            for text, vector in zip(missing, raw):
                validated = _validated_vector(
                    vector,
                    expected_dimension=self.dim,
                    source="provider transition",
                )
                resolved[text] = validated
                new_entries[text] = list(validated)

            snapshot = deepcopy(self._cache.__dict__)
            raw_path = getattr(self._cache, "path", None)
            path = Path(raw_path) if raw_path is not None else None
            existed = bool(path is not None and path.exists())
            contents = path.read_bytes() if existed and path is not None else None
            raw_db_path = getattr(self._cache, "transition_db_path", None)
            db_path = Path(raw_db_path) if raw_db_path is not None else None
            db_existed = bool(db_path is not None and db_path.exists())
            db_contents = db_path.read_bytes() if db_existed and db_path is not None else None
            try:
                self._cache.set_transition_embeddings(new_entries, namespace=self._namespace)
            except Exception:
                self._cache.__dict__.clear()
                self._cache.__dict__.update(deepcopy(snapshot))
                if path is not None:
                    if existed:
                        assert contents is not None
                        path.write_bytes(contents)
                    elif path.exists():
                        path.unlink()
                if db_path is not None:
                    if db_existed:
                        assert db_contents is not None
                        db_path.write_bytes(db_contents)
                    elif db_path.exists():
                        db_path.unlink()
                raise

        return [list(resolved[text]) for text in texts]


_ATLAS_CACHE: OrderedDict[
    tuple[object, ...],
    tuple[weakref.ReferenceType[Any] | None, weakref.ReferenceType[Any] | None, FrozenReferenceAtlas],
] = OrderedDict()


def _provider(provider: EmbeddingProvider | None, expected_dimension: int | None) -> EmbeddingProvider:
    if provider is None:
        return HashEmbeddingProvider(dim=expected_dimension or 3072)
    if expected_dimension is not None and provider.dim != expected_dimension:
        raise ValueError(
            "embedding provider dimension does not match expected dimension: "
            f"provider={provider.dim}, expected={expected_dimension}"
        )
    return provider


def _reference_roots(nodes: list[SearchNode]) -> list[SearchNode]:
    roots = [node for node in nodes if not node.parent_ids]
    if not roots:
        raise ValueError("new controller requires at least one initial completed transition")
    for node in roots:
        require_completed_transition(node)
    return roots


def _atlas_cache_key_and_refs(
    roots: list[SearchNode],
    provider: EmbeddingProvider,
    graph_k: int,
    cache: DTECache | None,
) -> tuple[tuple[object, ...] | None, weakref.ReferenceType[Any] | None, weakref.ReferenceType[Any] | None]:
    model = str(getattr(provider, "model", provider.name))
    provider_ref: weakref.ReferenceType[Any] | None = None
    if isinstance(provider, (HashEmbeddingProvider, GeminiEmbedding2Provider)):
        provider_key: tuple[object, ...] = (type(provider), provider.name, model, int(provider.dim))
    else:
        try:
            provider_ref = weakref.ref(provider)
        except TypeError:
            return None, None, None
        provider_key = (type(provider), id(provider), provider.name, model, int(provider.dim))

    cache_ref: weakref.ReferenceType[Any] | None = None
    if cache is None:
        cache_key: tuple[object, ...] | None = None
    else:
        raw_path = getattr(cache, "path", None)
        if raw_path is not None:
            cache_key = (type(cache), str(Path(raw_path).resolve()))
        else:
            try:
                cache_ref = weakref.ref(cache)
            except TypeError:
                return None, None, None
            cache_key = (type(cache), id(cache))

    key: tuple[object, ...] = (
        _ATLAS_CACHE_VERSION,
        provider_key,
        cache_key,
        int(graph_k),
        tuple((node.node_id, canonical_transition_text(node)) for node in roots),
    )
    return key, provider_ref, cache_ref


def _frozen_atlas(
    roots: list[SearchNode],
    provider: EmbeddingProvider,
    graph_k: int,
    *,
    cache: DTECache | None = None,
    embed_provider: EmbeddingProvider | None = None,
) -> FrozenReferenceAtlas:
    key, provider_ref, cache_ref = _atlas_cache_key_and_refs(roots, provider, graph_k, cache)
    if key is not None:
        entry = _ATLAS_CACHE.get(key)
        if entry is not None:
            stored_provider_ref, stored_cache_ref, cached_atlas = entry
            provider_alive = stored_provider_ref is None or stored_provider_ref() is provider
            cache_alive = stored_cache_ref is None or stored_cache_ref() is cache
            if provider_alive and cache_alive:
                _ATLAS_CACHE.move_to_end(key)
                return cached_atlas
            _ATLAS_CACHE.pop(key, None)

    atlas_nodes = combined_reference_nodes(roots)
    atlas = freeze_reference_atlas(
        atlas_nodes,
        provider=embed_provider if embed_provider is not None else provider,
        graph_k=graph_k,
    )
    if key is not None:
        _ATLAS_CACHE[key] = (provider_ref, cache_ref, atlas)
        _ATLAS_CACHE.move_to_end(key)
        while len(_ATLAS_CACHE) > _MAX_ATLAS_CACHE_ENTRIES:
            _ATLAS_CACHE.popitem(last=False)
    return atlas


def estimate_frontier_kde_state(
    nodes: list[SearchNode],
    cache: DTECache | None = None,
    provider: EmbeddingProvider | None = None,
    *,
    expected_dimension: int | None = None,
    graph_k: int = 2,
    volume_bandwidth: float = 1.0,
    reference_roots: list[SearchNode] | None = None,
    execution_transitions: Sequence[ExecutionTransitionRecord] | None = None,
) -> tuple[list[SearchNode], FrontierControllerState]:
    """Score live completed transitions on a frozen method-space atlas."""

    frontier = [node for node in nodes if node.status == "frontier"]
    if not frontier:
        raise ValueError("new controller requires a non-empty active frontier")
    resolved_provider = _provider(provider, expected_dimension)
    _ensure_relation_embeddings(
        frontier,
        cache=cache,
        provider=resolved_provider,
        expected_dimension=resolved_provider.dim,
    )
    use_transition_cache = (
        cache is not None
        and hasattr(cache, "get_transition_embedding")
        and hasattr(cache, "set_transition_embeddings")
    )
    transition_provider: EmbeddingProvider = (
        _CachedTransitionProvider(resolved_provider, cache)  # type: ignore[arg-type]
        if use_transition_cache
        else resolved_provider
    )
    if reference_roots is None:
        roots = _reference_roots(nodes)
    else:
        roots = list(reference_roots)
        if not roots:
            raise ValueError("new controller requires at least one initial completed transition")
        for node in roots:
            require_completed_transition(node)
    atlas = _frozen_atlas(
        roots,
        resolved_provider,
        graph_k,
        cache=cache,
        embed_provider=transition_provider,
    )
    state = score_frontier(
        graph_nodes=nodes,
        live_nodes=frontier,
        atlas=atlas,
        provider=transition_provider,
        volume_bandwidth=volume_bandwidth,
        execution_transitions=execution_transitions,
    )
    for node, embedding, value, rho, sd, ucb in zip(
        frontier,
        state.transition_embeddings,
        state.values,
        state.occupancy_fractions,
        state.standard_deviations,
        state.ucb_scores,
    ):
        node.density = float(rho)
        node.uncertainty = float(sd)
        node.ucb_score = float(ucb)
    return frontier, state


def estimate_uncertainty_from_density(
    nodes: list[SearchNode],
    cache: DTECache | None = None,
    provider: EmbeddingProvider | None = None,
    *,
    expected_dimension: int | None = None,
) -> dict[str, float]:
    """Compatibility wrapper returning proper-volume reward uncertainty."""

    frontier, state = estimate_frontier_kde_state(
        nodes,
        cache=cache,
        provider=provider,
        expected_dimension=expected_dimension,
    )
    return {
        node.node_id: float(value)
        for node, value in zip(frontier, state.standard_deviations)
    }
