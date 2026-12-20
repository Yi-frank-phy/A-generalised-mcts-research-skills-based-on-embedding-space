"""Frozen research-space angular graph geometry for the new controller."""

from __future__ import annotations
import heapq
import numpy as np


def _normalized(points: np.ndarray, name: str) -> np.ndarray:
    cloud = np.asarray(points, dtype=float)
    if cloud.ndim != 2 or len(cloud) == 0 or cloud.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array")
    if not np.isfinite(cloud).all():
        raise ValueError(f"{name} must contain only finite values")
    norms = np.linalg.norm(cloud, axis=1)
    if np.any(norms <= 0.0):
        raise ValueError(f"{name} rows must have non-zero norm")
    return cloud / norms[:, None]


def pairwise_angular_distances(embeddings: np.ndarray) -> np.ndarray:
    cloud = _normalized(embeddings, "embeddings")
    distance = np.arccos(np.clip(cloud @ cloud.T, -1.0, 1.0))
    np.fill_diagonal(distance, 0.0)
    return distance


def _symmetric_knn_graph_from_distances(
    distance: np.ndarray,
    sorted_order: np.ndarray,
    k: int,
) -> np.ndarray:
    n = len(distance)
    k = int(k)
    if k < 1 or k >= n:
        raise ValueError("k must satisfy 1 <= k < number of embeddings")
    graph = np.full((n, n), np.inf, dtype=float)
    np.fill_diagonal(graph, 0.0)
    for i in range(n):
        count = 0
        for raw_j in sorted_order[i]:
            j = int(raw_j)
            if j == i:
                continue
            edge = float(distance[i, j])
            if edge < graph[i, j]:
                graph[i, j] = edge
            if edge < graph[j, i]:
                graph[j, i] = edge
            count += 1
            if count == k:
                break
    return graph


def symmetric_knn_graph(embeddings: np.ndarray, k: int) -> np.ndarray:
    distance = pairwise_angular_distances(embeddings)
    sorted_order = np.argsort(distance, axis=1, kind="stable")
    return _symmetric_knn_graph_from_distances(distance, sorted_order, k)


def _dijkstra_adj(adj: list[list[tuple[int, float]]], source: int) -> np.ndarray:
    distance = np.full(len(adj), np.inf, dtype=float)
    distance[source] = 0.0
    queue: list[tuple[float, int]] = [(0.0, int(source))]
    heappop = heapq.heappop
    heappush = heapq.heappush
    while queue:
        current, u = heappop(queue)
        if current > distance[u]:
            continue
        for v, weight in adj[u]:
            candidate = current + weight
            if candidate < distance[v] - 1e-15:
                distance[v] = candidate
                heappush(queue, (candidate, v))
    return distance


def _dijkstra(graph: np.ndarray, source: int) -> np.ndarray:
    n = len(graph)
    adj: list[list[tuple[int, float]]] = [
        [(int(v), float(graph[u, v])) for v in np.flatnonzero(np.isfinite(graph[u])) if int(v) != u]
        for u in range(n)
    ]
    return _dijkstra_adj(adj, source)


def _is_connected_from_zero(finite_adj: np.ndarray) -> bool:
    n = len(finite_adj)
    visited = [False] * n
    visited[0] = True
    stack = [0]
    visited_count = 1
    while stack:
        u = stack.pop()
        for raw_v in np.flatnonzero(finite_adj[u]):
            v = int(raw_v)
            if not visited[v]:
                visited[v] = True
                visited_count += 1
                stack.append(v)
    return visited_count == n


def _all_pairs_geodesic_from_graph(graph: np.ndarray) -> np.ndarray:
    n = len(graph)
    finite_adj = np.isfinite(graph)
    # Because the graph is symmetric, checking reachability from vertex 0
    # detects disconnection in one O(N + E) pass before any APSP work.
    if not _is_connected_from_zero(finite_adj):
        raise ValueError("kNN graph is disconnected; increase k or use one connected atlas")

    if n <= 512:
        geodesic = np.array(graph, dtype=np.float64, copy=True)
        for k in range(n):
            np.minimum(geodesic, geodesic[:, k : k + 1] + geodesic[k : k + 1, :], out=geodesic)
    else:
        adj: list[list[tuple[int, float]]] = [
            [(int(v), float(graph[u, v])) for v in np.flatnonzero(finite_adj[u]) if int(v) != u]
            for u in range(n)
        ]
        geodesic = np.vstack([_dijkstra_adj(adj, i) for i in range(n)])
    if not np.isfinite(geodesic).all():
        raise ValueError("kNN graph is disconnected; increase k or use one connected atlas")
    return geodesic


def all_pairs_geodesic_distances(embeddings: np.ndarray, k: int) -> np.ndarray:
    graph = symmetric_knn_graph(embeddings, k)
    return _all_pairs_geodesic_from_graph(graph)


def _connected_geodesic_with_normalized(
    embeddings: np.ndarray,
    requested_k: int,
) -> tuple[int, np.ndarray, np.ndarray]:
    norm_embeddings = _normalized(embeddings, "embeddings")
    n = len(norm_embeddings)
    distance = np.arccos(np.clip(norm_embeddings @ norm_embeddings.T, -1.0, 1.0))
    np.fill_diagonal(distance, 0.0)
    sorted_order = np.argsort(distance, axis=1, kind="stable")

    start = min(max(1, int(requested_k)), n - 1)
    last_error: ValueError | None = None
    for k in range(start, n):
        try:
            graph = _symmetric_knn_graph_from_distances(distance, sorted_order, k)
            geodesic = _all_pairs_geodesic_from_graph(graph)
            return k, geodesic, norm_embeddings
        except ValueError as exc:
            last_error = exc
    raise ValueError("reference atlas could not form a connected angular graph") from last_error


def nearest_reference_indices(query_embeddings: np.ndarray, reference_embeddings: np.ndarray) -> np.ndarray:
    """Legacy zero-order query quantization helper.

    The authoritative proper-volume geometry no longer uses this function for
    live/query distances. It remains available for compatibility and explicit
    nearest-neighbour diagnostics.
    """
    query = _normalized(query_embeddings, "query_embeddings")
    reference = _normalized(reference_embeddings, "reference_embeddings")
    if query.shape[1] != reference.shape[1]:
        raise ValueError("query and reference embeddings must have the same dimension")
    return np.argmin(np.arccos(np.clip(query @ reference.T, -1.0, 1.0)), axis=1).astype(int)


def _validate_geodesic(values: np.ndarray, count: int) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.shape != (count, count):
        raise ValueError("geodesic_distances must be square over the reference atlas")
    if not np.isfinite(matrix).all() or np.any(matrix < 0.0) or not np.allclose(matrix, matrix.T):
        raise ValueError("geodesic_distances must be finite, non-negative, and symmetric")
    return matrix


def _query_reference_weights_normalized(
    query: np.ndarray,
    reference: np.ndarray,
    *,
    neighbor_count: int | None = None,
    power: float = 2.0,
) -> np.ndarray:
    exponent = float(power)
    if not np.isfinite(exponent) or exponent <= 0.0:
        raise ValueError("power must be finite and positive")

    n_reference = len(reference)
    if neighbor_count is None:
        support_count = n_reference
    else:
        support_count = int(neighbor_count)
        if support_count < 1:
            raise ValueError("neighbor_count must be positive")
        support_count = min(support_count, n_reference)

    cosine = np.clip(query @ reference.T, -1.0, 1.0)
    angular = np.arccos(cosine)
    # Detect actual coincident normalized references by chord distance rather
    # than trusting arccos(1-eps), which can be around 1e-8.
    # For unit vectors ||q - r||^2 = 2(1 - q·r); screen conservatively using
    # the already-computed cosine similarity, fall back to a pivot-component
    # filter if many candidates survive, then evaluate exact chord norms in
    # bounded blocks of 64 without allocating a (Q, R, D) tensor.
    cosine_tol = min(1e-2, max(1e-6, 1e-11 * query.shape[1]))
    coincident = np.zeros_like(angular, dtype=bool)
    for row, point in enumerate(query):
        candidates = np.flatnonzero(cosine[row] >= 1.0 - cosine_tol)
        if len(candidates) > 64:
            pivot = int(np.argmax(np.abs(point)))
            mask = np.abs(reference[candidates, pivot] - point[pivot]) <= 2e-12
            candidates = candidates[mask]
        for start in range(0, len(candidates), 64):
            selected = candidates[start:start + 64]
            chord = np.linalg.norm(point - reference[selected], axis=1)
            coincident[row, selected] = chord <= 1e-12

    weights = np.zeros_like(angular)
    eps = np.finfo(float).eps
    for row in range(len(query)):
        exact = np.flatnonzero(coincident[row])
        if len(exact):
            weights[row, exact] = 1.0 / float(len(exact))
            continue

        # Use the next-nearest point as the compact-support boundary whenever
        # possible. This leaves a finite overlap region between the landmarks
        # that actually interpolate the query instead of approximating a hard
        # nearest-cell switch.
        boundary_index = min(support_count, n_reference - 1)
        local_radius = float(
            np.partition(angular[row], boundary_index)[boundary_index]
        )
        support_radius = max(
            local_radius * (1.0 + 1e-6),
            local_radius + 1e-12,
            eps,
        )
        inside = angular[row] < support_radius
        distances = np.maximum(angular[row, inside], eps)
        taper = np.maximum(support_radius - angular[row, inside], 0.0) / support_radius
        raw = np.power(taper / distances, exponent)
        mass = float(np.sum(raw))
        if not np.isfinite(mass) or mass <= 0.0:
            raise ValueError("could not construct continuous query interpolation weights")
        weights[row, inside] = raw / mass
    return weights


def query_reference_weights(
    query_embeddings: np.ndarray,
    reference_embeddings: np.ndarray,
    *,
    neighbor_count: int | None = None,
    power: float = 2.0,
) -> np.ndarray:
    """Continuous local partition-of-unity weights over the frozen atlas.

    Off atlas this uses a compact-support modified Shepard construction. The
    requested local neighbours receive overlapping support whose boundary is
    set by the next-nearest reference; landmarks enter or leave that support
    with vanishing weight. This avoids both hard kNN membership jumps and the
    near-uniform global Shepard weights caused by high-dimensional angular
    concentration.

    At an exact reference location the corresponding reference row is recovered
    exactly. ``neighbor_count=None`` retains all references for compatibility;
    the authoritative controller supplies a local count tied to frozen graph k.
    """
    query = _normalized(query_embeddings, "query_embeddings")
    reference = _normalized(reference_embeddings, "reference_embeddings")
    if query.shape[1] != reference.shape[1]:
        raise ValueError("query and reference embeddings must have the same dimension")
    return _query_reference_weights_normalized(
        query,
        reference,
        neighbor_count=neighbor_count,
        power=power,
    )


def _linf_distance_matrix(
    profile_a: np.ndarray,
    profile_b: np.ndarray,
    *,
    block_rows: int = 64,
) -> np.ndarray:
    if len(profile_a) * len(profile_b) * profile_a.shape[1] <= 4_000_000:
        return np.max(np.abs(profile_a[:, None, :] - profile_b[None, :, :]), axis=2)
    out = np.empty((len(profile_a), len(profile_b)), dtype=float)
    for start in range(0, len(profile_a), block_rows):
        stop = min(len(profile_a), start + block_rows)
        out[start:stop] = np.max(
            np.abs(profile_a[start:stop, None, :] - profile_b[None, :, :]),
            axis=2,
        )
    return out


def reference_radii_for_queries(
    query_embeddings: np.ndarray,
    reference_embeddings: np.ndarray,
    geodesic_distances: np.ndarray,
    *,
    neighbor_count: int | None = None,
) -> np.ndarray:
    """Continuously extend atlas geodesic distance profiles to arbitrary queries."""
    reference = _normalized(reference_embeddings, "reference_embeddings")
    geodesic = _validate_geodesic(geodesic_distances, len(reference))
    query = _normalized(query_embeddings, "query_embeddings")
    if query.shape[1] != reference.shape[1]:
        raise ValueError("query and reference embeddings must have the same dimension")
    weights = _query_reference_weights_normalized(
        query,
        reference,
        neighbor_count=neighbor_count,
    )
    return np.asarray(weights @ geodesic, dtype=float)


def query_geodesic_distance_matrix(
    query_a: np.ndarray,
    query_b: np.ndarray,
    reference_embeddings: np.ndarray,
    geodesic_distances: np.ndarray,
    *,
    neighbor_count: int | None = None,
) -> np.ndarray:
    """Pairwise continuous extension of the frozen graph metric.

    The atlas metric is embedded isometrically into L-infinity by its distance
    profiles. Interpolated query profiles are compared in that same norm. This
    is a continuous pseudometric off atlas and exactly equals the frozen graph
    geodesic for reference vertices.
    """
    reference = _normalized(reference_embeddings, "reference_embeddings")
    geodesic = _validate_geodesic(geodesic_distances, len(reference))
    norm_a = _normalized(query_a, "query_embeddings")
    if norm_a.shape[1] != reference.shape[1]:
        raise ValueError("query and reference embeddings must have the same dimension")
    weights_a = _query_reference_weights_normalized(
        norm_a,
        reference,
        neighbor_count=neighbor_count,
    )
    profile_a = np.asarray(weights_a @ geodesic, dtype=float)
    if query_b is query_a:
        profile_b = profile_a
    else:
        norm_b = _normalized(query_b, "query_embeddings")
        if norm_b.shape[1] != reference.shape[1]:
            raise ValueError("query and reference embeddings must have the same dimension")
        weights_b = _query_reference_weights_normalized(
            norm_b,
            reference,
            neighbor_count=neighbor_count,
        )
        profile_b = np.asarray(weights_b @ geodesic, dtype=float)
    return _linf_distance_matrix(profile_a, profile_b)


def query_geodesic_distance(
    query_a: np.ndarray,
    query_b: np.ndarray,
    reference_embeddings: np.ndarray,
    geodesic_distances: np.ndarray,
    *,
    neighbor_count: int | None = None,
) -> float:
    pair = query_geodesic_distance_matrix(
        np.asarray(query_a, dtype=float)[None, :],
        np.asarray(query_b, dtype=float)[None, :],
        reference_embeddings,
        geodesic_distances,
        neighbor_count=neighbor_count,
    )
    return float(pair[0, 0])
