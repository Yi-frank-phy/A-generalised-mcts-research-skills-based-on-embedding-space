"""Equivalence, numerical edge-case, and cache-invalidation tests for the DTE controller."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from dte_backend.cache import DTECache, EmbeddingCacheNamespace
from dte_backend.controller_atlas import FrozenReferenceAtlas, freeze_reference_atlas
from dte_backend.controller_state import score_frontier
from dte_backend.controller_value import (
    historical_parent_returns,
    proper_volume_distance_matrix,
    proper_volume_values_for_queries,
    regress_values,
)
from dte_backend.file_cache import FileDTECache
from dte_backend.models import SearchNode
from dte_backend.novelty import (
    _ATLAS_CACHE,
    _MAX_ATLAS_CACHE_ENTRIES,
    estimate_frontier_kde_state,
)
from dte_backend.space_distribution import (
    node_reward_sd_from_occupancy,
    temperature_for_entropy,
)
from dte_backend.space_geometry import (
    all_pairs_geodesic_distances,
    query_geodesic_distance_matrix,
    query_reference_weights,
    reference_radii_for_queries,
    symmetric_knn_graph,
)
from dte_backend.space_measure import (
    intrinsic_cell_volumes,
    intrinsic_proper_volume_at_radii,
)
from dte_backend.transition_state import canonical_transition_text


def _brute_force_query_reference_weights(
    query_embeddings: np.ndarray,
    reference_embeddings: np.ndarray,
    *,
    neighbor_count: int | None = None,
    power: float = 2.0,
) -> np.ndarray:
    """Direct reference implementation using the original (Q, R, D) chord norm."""
    q = np.asarray(query_embeddings, dtype=float)
    r = np.asarray(reference_embeddings, dtype=float)
    q = q / np.linalg.norm(q, axis=1)[:, None]
    r = r / np.linalg.norm(r, axis=1)[:, None]
    n_ref = len(r)
    support = n_ref if neighbor_count is None else min(int(neighbor_count), n_ref)
    cosine = np.clip(q @ r.T, -1.0, 1.0)
    angular = np.arccos(cosine)
    chord = np.linalg.norm(q[:, None, :] - r[None, :, :], axis=2)
    coincident = chord <= 1e-12
    weights = np.zeros_like(angular)
    eps = np.finfo(float).eps
    for row in range(len(q)):
        exact = np.flatnonzero(coincident[row])
        if len(exact):
            weights[row, exact] = 1.0 / float(len(exact))
            continue
        boundary_index = min(support, n_ref - 1)
        local_radius = float(np.partition(angular[row], boundary_index)[boundary_index])
        support_radius = max(local_radius * (1.0 + 1e-6), local_radius + 1e-12, eps)
        inside = angular[row] < support_radius
        distances = np.maximum(angular[row, inside], eps)
        taper = np.maximum(support_radius - angular[row, inside], 0.0) / support_radius
        raw = np.power(taper / distances, float(power))
        weights[row, inside] = raw / float(np.sum(raw))
    return weights


def _circle(angles: list[float]) -> np.ndarray:
    return np.asarray([[np.cos(a), np.sin(a)] for a in angles], dtype=float)


def _make_node(
    node_id: str,
    method: str,
    *,
    kind: str = "new_understanding",
    change: str | None = None,
    parent_ids: list[str] | None = None,
    status: str = "frontier",
    claim: str | None = None,
) -> SearchNode:
    return SearchNode(
        node_id=node_id,
        claim=claim or f"claim-{node_id}",
        parent_ids=parent_ids or [],
        status=status,
        retrospective_method=method,
        epistemic_change_kind=kind,
        epistemic_change=change or f"change for {method}",
    )


class _DictProvider:
    def __init__(
        self,
        vectors: dict[str, list[float]],
        *,
        dim: int,
        name: str = "dict-provider",
        model: str = "dict-v1",
    ) -> None:
        self.name = name
        self.model = model
        self.dim = dim
        self._vectors = vectors
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [list(self._vectors[text]) for text in texts]


def _make_dict_provider_for_nodes(
    nodes: list[SearchNode],
    vectors_by_index: np.ndarray,
    *,
    name: str = "dict-provider",
    model: str = "dict-v1",
) -> _DictProvider:
    mapping = {
        canonical_transition_text(n): vectors_by_index[i].tolist()
        for i, n in enumerate(nodes)
    }
    return _DictProvider(mapping, dim=int(vectors_by_index.shape[1]), name=name, model=model)


def test_exact_and_near_coincidence_weights_match_bruteforce_identically() -> None:
    rng = np.random.default_rng(7)
    dim = 3072
    ref = rng.standard_normal((130, dim))
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    base = ref[0]
    ortho = np.zeros(dim, dtype=float)
    ortho[1] = 1.0
    ortho -= np.dot(ortho, base) * base
    ortho /= np.linalg.norm(ortho)

    chord_scales = [
        0.0,
        0.9e-12,
        0.999999e-12,
        (1.0 - 1e-15) * 1e-12,
        1.0e-12,
        (1.0 + 1e-15) * 1e-12,
        1.000001e-12,
        1.5e-12,
        2.0e-12,
        2.5e-12,
        1e-8,
        1e-4,
    ]
    queries = []
    for d in chord_scales:
        theta = 2.0 * np.arcsin(min(1.0, d / 2.0))
        queries.append(np.cos(theta) * base + np.sin(theta) * ortho)
    q_arr = np.vstack(queries)

    got = query_reference_weights(q_arr, ref, neighbor_count=3)
    exp = _brute_force_query_reference_weights(q_arr, ref, neighbor_count=3)
    assert np.array_equal(got, exp)

    # Also test dense near-collinear case (>64 candidates survive cosine screen).
    near_collinear_ref = np.vstack([
        (base + 1e-5 * i * ortho) for i in range(80)
    ])
    near_collinear_ref /= np.linalg.norm(near_collinear_ref, axis=1, keepdims=True)
    got_dense = query_reference_weights(q_arr[:8], near_collinear_ref, neighbor_count=3)
    exp_dense = _brute_force_query_reference_weights(q_arr[:8], near_collinear_ref, neighbor_count=3)
    assert np.array_equal(got_dense, exp_dense)


def test_duplicate_points_and_tied_support_radii() -> None:
    ref = _circle([0.0, 0.2, -0.2, 0.4, -0.4])
    dup_ref = np.vstack([ref[0], ref[0], ref[1], ref[2]])
    q_exact = _circle([0.0, 0.2])
    weights_dup = query_reference_weights(q_exact, dup_ref, neighbor_count=2)
    assert np.allclose(weights_dup[0], [0.5, 0.5, 0.0, 0.0], atol=0.0)
    assert np.allclose(weights_dup[1], [0.0, 0.0, 1.0, 0.0], atol=0.0)

    # Midpoint with tied radii to symmetric landmarks.
    q_tied = _circle([0.0, 0.1, -0.1])
    w_tied = query_reference_weights(q_tied, ref, neighbor_count=2)
    w_bf = _brute_force_query_reference_weights(q_tied, ref, neighbor_count=2)
    assert np.array_equal(w_tied, w_bf)
    assert np.isclose(w_tied[1, 0], w_tied[1, 1], atol=1e-15)
    assert np.isclose(w_tied[2, 0], w_tied[2, 2], atol=1e-15)


def test_same_cell_motion_boundary_crossing_and_asymmetric_volume() -> None:
    ref = _circle([0.0, 0.3, 0.6, 0.9, 1.2])
    geo = all_pairs_geodesic_distances(ref, k=1)
    # Non-uniform density creates asymmetric directed proper volumes.
    density = np.asarray([0.5, 1.0, 2.0, 4.0, 1.0], dtype=float)
    atlas = FrozenReferenceAtlas(
        node_ids=tuple(f"r{i}" for i in range(len(ref))),
        embeddings=ref,
        geodesic_distances=geo,
        reference_density=density,
        graph_k=1,
        identity="asym",
    )
    # Same-cell motion and Voronoi boundary crossing remain smooth.
    queries = _circle([0.05, 0.10, 0.15 - 1e-4, 0.15 + 1e-4])
    dmat = query_geodesic_distance_matrix(queries, queries, ref, geo, neighbor_count=2)
    assert 0.0 < dmat[0, 1] < 0.3
    assert dmat[2, 3] < 0.01

    # Source-centred proper volume is asymmetric.
    vmat = proper_volume_distance_matrix(ref[[0, 4]], ref[[0, 4]], atlas)
    assert vmat[0, 0] == 0.0 and vmat[1, 1] == 0.0
    assert not np.isclose(vmat[0, 1], vmat[1, 0])


def test_empty_history_and_repeated_or_orphan_parents_match_direct_path() -> None:
    r0 = _make_node("r0", "method r0")
    r1 = _make_node("r1", "method r1")
    r2 = _make_node("r2", "method r2")
    r3 = _make_node("r3", "method r3")
    c1 = _make_node("c1", "method c1", parent_ids=["r0"], status="closed")
    c2 = _make_node("c2", "method c2", parent_ids=["r0", "r0"], status="closed")
    orphan = _make_node("orphan", "method orphan", parent_ids=["missing-parent"], status="frontier")
    live = [r2, r3, orphan]
    graph = [r0, r1, r2, r3, c1, c2, orphan]

    vecs = _circle([0.0, 0.3, 0.6, 0.9, 0.15, 0.75, 0.45])
    provider = _make_dict_provider_for_nodes(graph, vecs)
    atlas = freeze_reference_atlas([r0, r1, r2, r3], provider=provider, graph_k=1)

    # Empty history
    provider.calls.clear()
    st_empty = score_frontier(graph_nodes=live, live_nodes=live, atlas=atlas, provider=provider)
    assert st_empty.realized_returns.size == 0
    assert np.all(st_empty.values == 0.0)
    assert len(provider.calls) == 1

    # Repeated parent + duplicate parent_id + orphan child
    provider.calls.clear()
    st = score_frontier(graph_nodes=graph, live_nodes=live, atlas=atlas, provider=provider)
    assert len(provider.calls) == 1
    assert st.realized_returns.size == 3  # c1<-r0, c2<-r0, c2<-r0

    hist_emb, hist_ret = historical_parent_returns(graph, atlas, provider)
    assert np.allclose(hist_ret, st.realized_returns, atol=1e-15, rtol=1e-15)
    expected_v = regress_values(st.transition_embeddings, hist_emb, hist_ret, atlas, 1.0)
    assert np.allclose(st.values, expected_v, atol=1e-15, rtol=1e-15)


def test_invalid_inputs_preserve_value_error_behavior() -> None:
    ref = _circle([0.0, 0.3, 0.6])
    geo = all_pairs_geodesic_distances(ref, k=1)
    atlas = FrozenReferenceAtlas(
        node_ids=("r0", "r1", "r2"),
        embeddings=ref,
        geodesic_distances=geo,
        reference_density=np.ones(3),
        graph_k=1,
        identity="valid",
    )
    with pytest.raises(ValueError, match="power"):
        query_reference_weights(ref, ref, power=0.0)
    with pytest.raises(ValueError, match="neighbor_count"):
        query_reference_weights(ref, ref, neighbor_count=0)
    with pytest.raises(ValueError, match="same dimension"):
        query_reference_weights(np.ones((1, 3)), ref)
    with pytest.raises(ValueError, match="k must satisfy"):
        symmetric_knn_graph(ref, k=0)
    with pytest.raises(ValueError, match="query_radii"):
        proper_volume_values_for_queries(ref, np.asarray([[-1.0, 0.0, 0.0]]), atlas)
    with pytest.raises(ValueError, match="non-empty"):
        score_frontier(graph_nodes=[], live_nodes=[], atlas=atlas, provider=_DictProvider({}, dim=2))
    with pytest.raises(ValueError, match="volume_bandwidth"):
        score_frontier(
            graph_nodes=[_make_node("a", "m")],
            live_nodes=[_make_node("a", "m")],
            atlas=atlas,
            provider=_DictProvider({}, dim=2),
            volume_bandwidth=0.0,
        )
    with pytest.raises(ValueError, match="completed transition"):
        score_frontier(
            graph_nodes=[],
            live_nodes=[SearchNode(node_id="bad", claim="missing fields")],
            atlas=atlas,
            provider=_DictProvider({}, dim=2),
        )
    with pytest.raises(ValueError, match="nontrivial"):
        temperature_for_entropy(np.ones(3), np.ones(3), 0.5)
    with pytest.raises(ValueError, match="occupancy_fraction"):
        node_reward_sd_from_occupancy(geo[0], np.ones(3), 0.0)


def test_writable_manual_atlas_mutation_is_never_stale() -> None:
    ref = _circle([0.0, 0.3, 0.6, 0.9])
    geo = all_pairs_geodesic_distances(ref, k=1)
    density = np.ones(4, dtype=float)
    atlas = FrozenReferenceAtlas(
        node_ids=("r0", "r1", "r2", "r3"),
        embeddings=ref.copy(),
        geodesic_distances=geo.copy(),
        reference_density=density,
        graph_k=1,
        identity="writable",
    )
    q = _circle([0.05])
    target = ref[[3]]
    before = proper_volume_distance_matrix(q, target, atlas)[0, 0]
    # Mutate writable array in place — must recompute, not hit a stale cache.
    atlas.geodesic_distances[0, 3] *= 2.0
    atlas.geodesic_distances[3, 0] *= 2.0
    atlas.reference_density[1] = 0.25
    after = proper_volume_distance_matrix(q, target, atlas)[0, 0]
    assert not np.isclose(before, after)


def test_state_invalidation_permutation_and_append_child() -> None:
    _ATLAS_CACHE.clear()
    nodes = [
        _make_node("a", "method alpha"),
        _make_node("b", "method beta"),
        _make_node("c", "method gamma"),
        _make_node("d", "method delta"),
    ]
    vecs = _circle([0.0, 0.4, 0.9, 1.4])
    provider = _make_dict_provider_for_nodes(nodes, vecs)
    atlas = freeze_reference_atlas(nodes, provider=provider, graph_k=1)

    st1 = score_frontier(graph_nodes=nodes, live_nodes=nodes, atlas=atlas, provider=provider)
    perm = [2, 0, 3, 1]
    st_perm = score_frontier(
        graph_nodes=nodes,
        live_nodes=[nodes[i] for i in perm],
        atlas=atlas,
        provider=provider,
    )
    assert np.allclose(st_perm.values, st1.values[perm], atol=1e-15)
    assert np.allclose(st_perm.occupancy_fractions, st1.occupancy_fractions[perm], atol=1e-15)
    assert np.allclose(st_perm.standard_deviations, st1.standard_deviations[perm], atol=1e-13)
    assert np.allclose(st_perm.ucb_scores, st1.ucb_scores[perm], atol=1e-13)
    assert np.isclose(st_perm.spatial_entropy, st1.spatial_entropy, atol=1e-15)

    # Dropping one frontier node updates occupancy & SD.
    st_drop = score_frontier(graph_nodes=nodes, live_nodes=nodes[:3], atlas=atlas, provider=provider)
    assert not np.allclose(st_drop.occupancy_fractions, st1.occupancy_fractions[:3])

    # Appending a child updates realized_returns, V, and U.
    child = _make_node("child", "method child", parent_ids=["a"], status="frontier")
    provider._vectors[canonical_transition_text(child)] = _circle([0.75])[0].tolist()
    graph2 = [nodes[0].model_copy(update={"status": "closed"}), *nodes[1:], child]
    live2 = [*nodes[1:], child]
    st2 = score_frontier(graph_nodes=graph2, live_nodes=live2, atlas=atlas, provider=provider)
    assert st2.realized_returns.size == 1
    assert np.any(st2.values > 0.0)


def test_atlas_cache_isolation_and_bound() -> None:
    _ATLAS_CACHE.clear()
    base_node = _make_node("r0", "unique root zero")
    text = canonical_transition_text(base_node)
    # Two distinct custom providers with identical (name, model, dim) but different vectors.
    p1 = _DictProvider({}, dim=8, name="custom", model="v1")
    p2 = _DictProvider({}, dim=8, name="custom", model="v1")
    from dte_backend.reference_atlas import combined_reference_nodes

    rng = np.random.default_rng(1)
    for n in combined_reference_nodes([base_node]):
        t = canonical_transition_text(n)
        v1 = rng.standard_normal(8)
        v2 = rng.standard_normal(8)
        p1._vectors[t] = (v1 / np.linalg.norm(v1)).tolist()
        p2._vectors[t] = (v2 / np.linalg.norm(v2)).tolist()

    n1 = base_node.model_copy(deep=True, update={"local_embedding": [1.0] + [0.0] * 7})
    n2 = base_node.model_copy(deep=True, update={"local_embedding": [1.0] + [0.0] * 7})
    _ATLAS_CACHE.clear()
    _, st_a = estimate_frontier_kde_state([n1], provider=p1, expected_dimension=8, graph_k=2)
    _, st_b = estimate_frontier_kde_state([n2], provider=p2, expected_dimension=8, graph_k=2)
    assert not np.allclose(st_a.transition_embeddings, st_b.transition_embeddings)

    # Distinct root node_id with same canonical text must not collide in _ATLAS_CACHE.
    before_len = len(_ATLAS_CACHE)
    n3 = n1.model_copy(deep=True, update={"node_id": "different-id"})
    estimate_frontier_kde_state([n3], provider=p1, expected_dimension=8, graph_k=2)
    assert len(_ATLAS_CACHE) == before_len + 1

    # Distinct graph_k must not collide.
    estimate_frontier_kde_state([n1], provider=p1, expected_dimension=8, graph_k=3)
    assert len(_ATLAS_CACHE) == before_len + 2

    # LRU bound is strictly enforced.
    for i in range(_MAX_ATLAS_CACHE_ENTRIES + 5):
        node_i = _make_node(
            f"lru-{i}",
            f"lru method {i}",
            claim=f"lru claim {i}",
        )
        node_i.local_embedding = [1.0] + [0.0] * 7
        estimate_frontier_kde_state([node_i], provider=None, expected_dimension=8, graph_k=2)
    assert len(_ATLAS_CACHE) <= _MAX_ATLAS_CACHE_ENTRIES


def test_transition_embedding_cache_namespace_and_rollback(tmp_path: Path) -> None:
    _ATLAS_CACHE.clear()
    cache_path = tmp_path / "cache.json"
    cache = FileDTECache(cache_path)

    n_a = _make_node("a", "method alpha", claim="claim one")
    n_b = _make_node("a-renamed", "method alpha", claim="claim two different")
    n_a.local_embedding = [1.0] + [0.0] * 7
    n_b.local_embedding = [0.0, 1.0] + [0.0] * 6
    assert canonical_transition_text(n_a) == canonical_transition_text(n_b)

    from dte_backend.embedding import HashEmbeddingProvider

    class _CountingHash:
        name = "hash"
        model = "hash-v1"
        dim = 8

        def __init__(self) -> None:
            self._inner = HashEmbeddingProvider(dim=8)
            self.calls = 0
            self.texts = 0

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            self.texts += len(texts)
            return self._inner.embed_texts(texts)

    p1 = _CountingHash()
    estimate_frontier_kde_state([n_a], cache=cache, provider=p1, expected_dimension=8, graph_k=2)
    assert p1.calls >= 1

    # Simulated restart: clear in-memory atlas cache and reopen FileDTECache.
    _ATLAS_CACHE.clear()
    cache2 = FileDTECache(cache_path)
    p2 = _CountingHash()
    estimate_frontier_kde_state([n_b], cache=cache2, provider=p2, expected_dimension=8, graph_k=2)
    assert p2.calls == 0
    assert p2.texts == 0

    # Semantic namespace never collides with transition namespace.
    sem_ns = EmbeddingCacheNamespace("hash", "hash-v1", 8, "embedding-v1")
    trans_ns = EmbeddingCacheNamespace("hash", "hash-v1", 8, "transition-embedding-v1")
    cache2.set_embedding(n_a, [2.0] * 8, namespace=sem_ns)
    assert cache2.get_transition_embedding(canonical_transition_text(n_a), namespace=trans_ns) != [2.0] * 8

    # Rollback on cache save failure leaves cache file untouched.
    _ATLAS_CACHE.clear()
    before_bytes = cache_path.read_bytes()
    failing_cache = FileDTECache(cache_path)

    def boom() -> None:
        raise OSError("disk full")

    failing_cache.save = boom  # type: ignore[method-assign]
    n_new = _make_node("new", "brand new uncached method", claim="new")
    n_new.local_embedding = [1.0] + [0.0] * 7
    with pytest.raises(OSError, match="disk full"):
        estimate_frontier_kde_state([n_new], cache=failing_cache, provider=_CountingHash(), expected_dimension=8, graph_k=2)
    assert cache_path.read_bytes() == before_bytes


def test_score_frontier_single_embed_and_single_weight_call(monkeypatch: pytest.MonkeyPatch) -> None:
    import dte_backend.controller_state as controller_state_mod
    import dte_backend.space_geometry as space_geometry_mod

    nodes = [
        _make_node("r0", "m0"),
        _make_node("r1", "m1"),
        _make_node("r2", "m2"),
        _make_node("r3", "m3"),
    ]
    c1 = _make_node("c1", "mc1", parent_ids=["r0"], status="closed")
    c2 = _make_node("c2", "mc2", parent_ids=["r0"], status="closed")
    c3 = _make_node("c3", "mc3", parent_ids=["r1"], status="closed")
    graph = [*nodes, c1, c2, c3]
    vecs = _circle([0.0, 0.3, 0.6, 0.9, 0.1, 0.2, 0.5])
    provider = _make_dict_provider_for_nodes(graph, vecs)
    atlas = freeze_reference_atlas(nodes, provider=provider, graph_k=1)

    weight_calls = 0
    orig_weights = space_geometry_mod._query_reference_weights_normalized

    def counting_weights(*args, **kwargs):
        nonlocal weight_calls
        weight_calls += 1
        return orig_weights(*args, **kwargs)

    monkeypatch.setattr(controller_state_mod, "_query_reference_weights_normalized", counting_weights)
    provider.calls.clear()
    score_frontier(graph_nodes=graph, live_nodes=nodes, atlas=atlas, provider=provider)
    assert len(provider.calls) == 1
    assert weight_calls == 1
