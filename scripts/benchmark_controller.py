"""Offline benchmark and numerical-equivalence harness for the DTE controller.

All synthetic inputs are clearly tagged as ``synthetic``. Repository fixtures
(``examples/frontier_nodes.json`` + packaged 128-cell reference atlas) are
tagged as ``repo_fixture``. No external model API calls are made and no live
runs are modified.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import os
import platform
import pstats
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dte_backend import (  # noqa: E402
    controller_value,
    space_distribution,
    space_geometry,
    space_measure,
)
from dte_backend.controller_atlas import FrozenReferenceAtlas, freeze_reference_atlas  # noqa: E402
from dte_backend.controller_state import FrontierControllerState, score_frontier  # noqa: E402
from dte_backend.controller_value import (  # noqa: E402
    proper_volume_distance_matrix,
    proper_volume_values_for_queries,
)
from dte_backend.embedding import HashEmbeddingProvider  # noqa: E402
from dte_backend.entropy import temperature_for_target_entropy  # noqa: E402
from dte_backend.file_cache import FileDTECache  # noqa: E402
from dte_backend.math_engine import boltzmann_allocation  # noqa: E402
from dte_backend.models import SearchNode  # noqa: E402
from dte_backend.novelty import _ATLAS_CACHE, estimate_frontier_kde_state  # noqa: E402
from dte_backend.reference_atlas import combined_reference_nodes, packaged_reference_nodes  # noqa: E402
from dte_backend.space_geometry import (  # noqa: E402
    all_pairs_geodesic_distances,
    query_geodesic_distance_matrix,
    query_reference_weights,
    reference_radii_for_queries,
)
from dte_backend.transition_state import canonical_transition_text  # noqa: E402


DIM = 3072
GRAPH_K = 2
VOLUME_BANDWIDTH = 1.0
ALLOCATION_MASS = 3
MAX_CHILDREN = 5


class OfflineVectorProvider:
    """In-memory deterministic lookup provider (zero network, zero hash cost)."""

    def __init__(self, vectors: dict[str, list[float]], *, dim: int = DIM) -> None:
        self.name = "offline-cached"
        self.model = "offline-cached-v1"
        self.dim = dim
        self._vectors = vectors
        self.call_count = 0
        self.text_count = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        self.text_count += len(texts)
        out: list[list[float]] = []
        for text in texts:
            vec = self._vectors.get(text)
            if vec is None:
                raise KeyError(f"missing offline vector for text prefix: {text[:80]!r}")
            out.append(vec)
        return out


class CountingHashProvider:
    """Hash provider wrapper counting embed_texts calls for cache measurements."""

    def __init__(self, dim: int = DIM) -> None:
        self._inner = HashEmbeddingProvider(dim=dim)
        self.name = "hash"
        self.model = "hash-v1"
        self.dim = dim
        self.call_count = 0
        self.text_count = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        self.text_count += len(texts)
        return self._inner.embed_texts(texts)


def _unit_random(rng: np.random.Generator, count: int, dim: int = DIM) -> np.ndarray:
    raw = rng.standard_normal((count, dim))
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return raw / norms


def _make_node(
    node_id: str,
    method: str,
    kind: str,
    change: str,
    *,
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
        epistemic_change=change,
    )


def _build_synthetic_suite(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    packaged = list(packaged_reference_nodes())
    roots = [
        _make_node(
            "root-0",
            "synthetic root method alpha",
            "sharper_unknown",
            "Isolated synthetic constraint alpha.",
        ),
        _make_node(
            "root-1",
            "synthetic root method beta",
            "new_understanding",
            "Constructed synthetic route beta.",
        ),
    ]
    atlas_nodes = list(combined_reference_nodes(roots))
    assert len(atlas_nodes) == 130

    # Synthetic 130-reference unit sphere vectors.
    vectors: dict[str, list[float]] = {}
    atlas_vecs = _unit_random(rng, len(atlas_nodes), DIM)
    for node, vec in zip(atlas_nodes, atlas_vecs):
        vectors[canonical_transition_text(node)] = vec.tolist()

    # Build a synthetic disconnected-at-k=1 atlas: a small 5-point cluster
    # separated from the remaining 125 points so k escalates 1 -> ... -> 5.
    disc_vecs = np.zeros((130, DIM), dtype=float)
    half = 5
    base_a = np.zeros(DIM, dtype=float)
    base_a[0] = 1.0
    base_b = np.zeros(DIM, dtype=float)
    base_b[1] = 1.0
    disc_vecs[:half] = base_a + 0.05 * rng.standard_normal((half, DIM))
    disc_vecs[half:] = base_b + 0.05 * rng.standard_normal((130 - half, DIM))
    disc_vecs /= np.linalg.norm(disc_vecs, axis=1, keepdims=True)
    disc_vectors: dict[str, list[float]] = {}
    for node, vec in zip(atlas_nodes, disc_vecs):
        disc_vectors[canonical_transition_text(node)] = vec.tolist()

    def register_node(node: SearchNode, vec: np.ndarray) -> SearchNode:
        vectors[canonical_transition_text(node)] = (vec / np.linalg.norm(vec)).tolist()
        return node

    # Create off-atlas perturbations around random atlas vertices to exercise
    # continuous Shepard interpolation without accidental coincidence.
    def off_atlas_vec(anchor_idx: int, eps: float = 0.08) -> np.ndarray:
        partner_idx = (anchor_idx + 1) % len(atlas_vecs)
        mix = 0.7 * atlas_vecs[anchor_idx] + 0.3 * atlas_vecs[partner_idx]
        mix += eps * rng.standard_normal(DIM)
        return mix / np.linalg.norm(mix)

    # 12 unique historical parents (roots + 10 closed internal nodes)
    hist_parents: list[SearchNode] = list(roots)
    for i in range(10):
        p = _make_node(
            f"hp-{i}",
            f"synthetic historical parent method {i}",
            "sharper_unknown" if i % 2 == 0 else "new_understanding",
            f"Synthetic parent epistemic change {i}.",
            parent_ids=[roots[i % 2].node_id],
            status="closed",
        )
        register_node(p, off_atlas_vec(i * 7 + 3))
        hist_parents.append(p)

    # Build 32 historical children with repeated parents.
    hist_children: list[SearchNode] = []
    for i in range(32):
        parent = hist_parents[i % len(hist_parents)]
        c = _make_node(
            f"hc-{i}",
            f"synthetic historical child method {i}",
            "new_understanding" if i % 3 == 0 else "sharper_unknown",
            f"Synthetic child epistemic change {i}.",
            parent_ids=[parent.node_id],
            status="closed",
        )
        register_node(c, off_atlas_vec((i * 11 + 5) % len(atlas_vecs)))
        hist_children.append(c)

    # Live frontier nodes (up to 6 distinct off-atlas points)
    live_all: list[SearchNode] = []
    for i in range(6):
        n = _make_node(
            f"live-{i}",
            f"synthetic live method {i}",
            "new_understanding" if i % 2 == 0 else "sharper_unknown",
            f"Synthetic live epistemic change {i}.",
            parent_ids=[hist_parents[i % len(hist_parents)].node_id],
            status="frontier",
        )
        register_node(n, off_atlas_vec((i * 17 + 13) % len(atlas_vecs)))
        live_all.append(n)

    def make_scenario_graph(
        n_live: int,
        n_edges: int,
    ) -> tuple[list[SearchNode], list[SearchNode]]:
        live = [n.model_copy(deep=True) for n in live_all[:n_live]]
        # Include parents referenced by edges (closed copies if not in live).
        used_children = [c.model_copy(deep=True) for c in hist_children[:n_edges]]
        parent_ids_needed = {pid for c in used_children for pid in c.parent_ids}
        parent_ids_needed.update(pid for n in live for pid in n.parent_ids)
        parent_nodes = [
            p.model_copy(deep=True, update={"status": "closed"})
            for p in hist_parents
            if p.node_id in parent_ids_needed
        ]
        # Ensure roots exist for estimate_frontier_kde_state
        present_ids = {n.node_id for n in parent_nodes} | {n.node_id for n in used_children} | {n.node_id for n in live}
        for r in roots:
            if r.node_id not in present_ids:
                parent_nodes.insert(0, r.model_copy(deep=True, update={"status": "closed"}))
        return parent_nodes + used_children + live, live

    # One new child derived from retiring live-0
    g_4_8, l_4_8 = make_scenario_graph(4, 8)
    new_child = _make_node(
        "live-new-child",
        "synthetic newly expanded child method",
        "new_understanding",
        "Synthetic child epistemic change after one expansion.",
        parent_ids=[l_4_8[0].node_id],
        status="frontier",
    )
    register_node(new_child, off_atlas_vec(99))
    g_one_new_child: list[SearchNode] = []
    for n in g_4_8:
        copy = n.model_copy(deep=True)
        if copy.node_id == l_4_8[0].node_id:
            copy.status = "closed"
        g_one_new_child.append(copy)
    g_one_new_child.append(new_child)
    l_one_new_child = [n for n in g_one_new_child if n.status == "frontier"]

    # Repository fixture scenario: examples/frontier_nodes.json + packaged 128 cells
    fixture_raw = json.loads((ROOT / "examples" / "frontier_nodes.json").read_text(encoding="utf-8"))
    fixture_roots = [SearchNode.model_validate(item) for item in fixture_raw]
    fixture_atlas_nodes = list(combined_reference_nodes(fixture_roots))
    hash_provider = HashEmbeddingProvider(dim=DIM)
    fixture_vectors: dict[str, list[float]] = {}
    for node, vec in zip(
        fixture_atlas_nodes,
        hash_provider.embed_texts([canonical_transition_text(n) for n in fixture_atlas_nodes]),
    ):
        fixture_vectors[canonical_transition_text(node)] = vec

    # Build a synthetic atlas where the first cluster uses packaged vectors
    # and we test replay_16_views cleanly with OfflineVectorProvider.
    provider = OfflineVectorProvider(vectors, dim=DIM)
    disc_provider = OfflineVectorProvider(disc_vectors, dim=DIM)
    fixture_provider = OfflineVectorProvider(fixture_vectors, dim=DIM)

    atlas = freeze_reference_atlas(atlas_nodes, provider=provider, graph_k=GRAPH_K)
    fixture_atlas = freeze_reference_atlas(fixture_atlas_nodes, provider=fixture_provider, graph_k=GRAPH_K)

    # Reset counters after setup.
    provider.call_count = 0
    provider.text_count = 0
    disc_provider.call_count = 0
    disc_provider.text_count = 0
    fixture_provider.call_count = 0
    fixture_provider.text_count = 0

    g_2_2, l_2_2 = make_scenario_graph(2, 2)
    g_2_8, l_2_8 = make_scenario_graph(2, 8)
    g_4_2, l_4_2 = make_scenario_graph(4, 2)
    g_6_32, l_6_32 = make_scenario_graph(6, 32)

    return {
        "atlas_nodes": atlas_nodes,
        "atlas": atlas,
        "provider": provider,
        "disc_provider": disc_provider,
        "fixture_atlas_nodes": fixture_atlas_nodes,
        "fixture_atlas": fixture_atlas,
        "fixture_provider": fixture_provider,
        "fixture_roots": fixture_roots,
        "packaged": packaged,
        "g_2_2": g_2_2,
        "l_2_2": l_2_2,
        "g_2_8": g_2_8,
        "l_2_8": l_2_8,
        "g_4_2": g_4_2,
        "l_4_2": l_4_2,
        "g_4_8": g_4_8,
        "l_4_8": l_4_8,
        "g_one_new_child": g_one_new_child,
        "l_one_new_child": l_one_new_child,
        "g_6_32": g_6_32,
        "l_6_32": l_6_32,
        "atlas_vecs": atlas_vecs,
        "roots": roots,
        "vectors": vectors,
    }


def _decisions_from_state(state: FrontierControllerState) -> tuple[float, np.ndarray, np.ndarray]:
    ucb_list = [float(x) for x in state.ucb_scores]
    temp = temperature_for_target_entropy(ucb_list, state.spatial_entropy)
    alloc = np.asarray(
        boltzmann_allocation(
            ucb_list,
            allocation_mass_per_iteration=ALLOCATION_MASS,
            max_children_per_iteration=MAX_CHILDREN,
            node_ids=list(state.node_ids),
            temperature=temp,
        ),
        dtype=np.int64,
    )
    ranking = np.argsort(-state.ucb_scores, kind="stable").astype(np.int64)
    return float(temp), alloc, ranking


def _measure_fn(
    fn: Callable[[], Any],
    *,
    warmup: int,
    reps: int,
    profile_calls: bool = True,
) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    times_ms: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    # Separate allocation peak measurement (non-timed).
    tracemalloc.start()
    fn()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    result: dict[str, Any] = {
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "mean_ms": float(np.mean(times_ms)),
        "min_ms": float(np.min(times_ms)),
        "max_ms": float(np.max(times_ms)),
        "peak_alloc_mb": float(peak_bytes / (1024.0 * 1024.0)),
    }

    if profile_calls:
        profiler = cProfile.Profile()
        profiler.enable()
        fn()
        profiler.disable()
        stats = pstats.Stats(profiler)
        tracked = {
            "query_reference_weights",
            "_query_reference_weights_normalized",
            "project_queries",
            "embed_texts",
            "_volume_profile",
            "temperature_for_entropy",
            "_solve_boltzmann_for_entropy",
            "proper_volume_values_for_queries",
            "_proper_volume_values_from_weights",
            "_proper_volume_values_from_sparse",
            "score_frontier",
            "freeze_reference_atlas",
            "_dijkstra",
            "_dijkstra_adj",
        }
        breakdown: dict[str, dict[str, float | int]] = {}
        for (_filename, _line, funcname), (_cc, ncalls, _tt, ct, _callers) in stats.stats.items():
            if funcname in tracked:
                prev = breakdown.get(funcname, {"calls": 0, "cumtime_ms": 0.0})
                breakdown[funcname] = {
                    "calls": int(prev["calls"]) + int(ncalls),
                    "cumtime_ms": float(prev["cumtime_ms"]) + float(ct * 1000.0),
                }
        result["profile"] = breakdown
    return result


def _collect_equivalence_arrays(suite: dict[str, Any]) -> dict[str, np.ndarray]:
    atlas: FrozenReferenceAtlas = suite["atlas"]
    provider: OfflineVectorProvider = suite["provider"]
    out: dict[str, np.ndarray] = {}

    # Main scoring scenarios
    scenarios = [
        ("warm_2live_2hist", suite["g_2_2"], suite["l_2_2"]),
        ("warm_2live_8hist", suite["g_2_8"], suite["l_2_8"]),
        ("warm_4live_2hist", suite["g_4_2"], suite["l_4_2"]),
        ("warm_4live_8hist", suite["g_4_8"], suite["l_4_8"]),
        ("one_new_child", suite["g_one_new_child"], suite["l_one_new_child"]),
        ("large_history_6live_32hist", suite["g_6_32"], suite["l_6_32"]),
    ]
    for name, graph, live in scenarios:
        st = score_frontier(
            graph_nodes=graph,
            live_nodes=live,
            atlas=atlas,
            provider=provider,
            volume_bandwidth=VOLUME_BANDWIDTH,
        )
        temp, alloc, ranking = _decisions_from_state(st)
        out[f"{name}.realized_returns"] = np.asarray(st.realized_returns, dtype=np.float64)
        out[f"{name}.values"] = np.asarray(st.values, dtype=np.float64)
        out[f"{name}.occupancy_fractions"] = np.asarray(st.occupancy_fractions, dtype=np.float64)
        out[f"{name}.target_entropies"] = np.asarray(st.target_entropies, dtype=np.float64)
        out[f"{name}.spatial_entropy"] = np.asarray([st.spatial_entropy], dtype=np.float64)
        out[f"{name}.standard_deviations"] = np.asarray(st.standard_deviations, dtype=np.float64)
        out[f"{name}.ucb_scores"] = np.asarray(st.ucb_scores, dtype=np.float64)
        out[f"{name}.effective_temperature"] = np.asarray([temp], dtype=np.float64)
        out[f"{name}.allocations"] = alloc
        out[f"{name}.ranking"] = ranking

        # Intermediate geometry for 4live_8hist
        if name == "warm_4live_8hist":
            emb = np.asarray(st.transition_embeddings, dtype=np.float64)
            k_n = min(len(atlas.embeddings), max(2, int(atlas.graph_k) + 1))
            out[f"{name}.weights"] = query_reference_weights(emb, atlas.embeddings, neighbor_count=k_n)
            out[f"{name}.radii"] = reference_radii_for_queries(
                emb, atlas.embeddings, atlas.geodesic_distances, neighbor_count=k_n
            )
            out[f"{name}.distances"] = query_geodesic_distance_matrix(
                emb, emb, atlas.embeddings, atlas.geodesic_distances, neighbor_count=k_n
            )
            out[f"{name}.directed_volumes"] = proper_volume_distance_matrix(emb, emb, atlas)
            out[f"{name}.reward_values"] = proper_volume_values_for_queries(
                emb, out[f"{name}.radii"], atlas
            )

    # Edge-case suite
    circle = lambda angles: np.asarray([[np.cos(a), np.sin(a)] for a in angles], dtype=np.float64)
    ref_circle = circle([0.0, 0.3, 0.6, 0.9, 1.2])
    geo_circle = all_pairs_geodesic_distances(ref_circle, k=1)
    atlas_circle = FrozenReferenceAtlas(
        node_ids=tuple(f"r{i}" for i in range(len(ref_circle))),
        embeddings=ref_circle,
        geodesic_distances=geo_circle,
        reference_density=np.ones(len(ref_circle), dtype=np.float64),
        graph_k=1,
        identity="edge-circle",
    )

    # 1. Exact vertices
    out["edge_exact.weights"] = query_reference_weights(ref_circle, ref_circle, neighbor_count=2)
    out["edge_exact.distances"] = query_geodesic_distance_matrix(
        ref_circle, ref_circle, ref_circle, geo_circle, neighbor_count=2
    )
    out["edge_exact.directed_volumes"] = proper_volume_distance_matrix(ref_circle, ref_circle, atlas_circle)

    # 2. Near-coincidence around 1e-12 chord threshold (3072-D + 2-D)
    chord_scales = np.asarray(
        [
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
        ],
        dtype=np.float64,
    )
    ref_3072 = suite["atlas"].embeddings[:16].copy()
    base = ref_3072[0]
    ortho = np.zeros(DIM, dtype=np.float64)
    ortho[1] = 1.0
    ortho -= np.dot(ortho, base) * base
    ortho /= np.linalg.norm(ortho)
    near_queries = []
    for d in chord_scales:
        # Chord distance between unit vectors is 2*sin(theta/2) = d.
        theta = 2.0 * np.arcsin(min(1.0, d / 2.0))
        q = np.cos(theta) * base + np.sin(theta) * ortho
        near_queries.append(q)
    near_q_arr = np.vstack(near_queries)
    out["edge_near_coincident_3072.weights"] = query_reference_weights(near_q_arr, ref_3072, neighbor_count=3)

    # Also test exact 1.0 - 1e-15 cosine perturbation in 2D
    ref_2d = np.asarray([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
    q_2d = circle(list(chord_scales) + [1e-15, float(np.arccos(1.0 - 1e-15))])
    out["edge_near_coincident_2d.weights"] = query_reference_weights(q_2d, ref_2d, neighbor_count=2)

    # 3. Duplicate reference points
    dup_ref = np.vstack([ref_circle[0], ref_circle[0], ref_circle[1], ref_circle[2]])
    out["edge_duplicate_ref.weights"] = query_reference_weights(ref_circle[[0, 1]], dup_ref, neighbor_count=2)

    # 4. Tied support radii
    tied_ref = circle([0.0, 0.2, -0.2, 0.4, -0.4])
    tied_q = circle([0.0])
    tied_q_mid = np.asarray([[np.cos(0.1), np.sin(0.1)]], dtype=np.float64)
    out["edge_tied.weights"] = query_reference_weights(
        np.vstack([tied_q, tied_q_mid, circle([0.0001])]),
        tied_ref,
        neighbor_count=2,
    )

    # 5. Same-cell motion and Voronoi boundary crossing
    sc_queries = circle([0.05, 0.10, 0.15 - 1e-4, 0.15 + 1e-4])
    out["edge_motion.weights"] = query_reference_weights(sc_queries, ref_circle, neighbor_count=2)
    out["edge_motion.distances"] = query_geodesic_distance_matrix(
        sc_queries, sc_queries, ref_circle, geo_circle, neighbor_count=2
    )
    out["edge_motion.directed_volumes"] = proper_volume_distance_matrix(sc_queries, sc_queries, atlas_circle)

    # 6. Empty history
    st_empty = score_frontier(
        graph_nodes=suite["l_2_2"],
        live_nodes=suite["l_2_2"],
        atlas=atlas,
        provider=provider,
        volume_bandwidth=VOLUME_BANDWIDTH,
    )
    out["edge_empty_history.values"] = np.asarray(st_empty.values, dtype=np.float64)
    out["edge_empty_history.standard_deviations"] = np.asarray(st_empty.standard_deviations, dtype=np.float64)
    out["edge_empty_history.ucb_scores"] = np.asarray(st_empty.ucb_scores, dtype=np.float64)

    # 7. Repeated parents (including duplicate parent_id in one child)
    dup_child = suite["l_4_8"][0].model_copy(
        deep=True,
        update={
            "node_id": "dup-parent-child",
            "parent_ids": [suite["roots"][0].node_id, suite["roots"][0].node_id],
            "status": "closed",
        },
    )
    suite["vectors"][canonical_transition_text(dup_child)] = suite["vectors"][canonical_transition_text(suite["l_4_8"][0])]
    st_rep = score_frontier(
        graph_nodes=suite["g_4_8"] + [dup_child],
        live_nodes=suite["l_4_8"],
        atlas=atlas,
        provider=provider,
        volume_bandwidth=VOLUME_BANDWIDTH,
    )
    out["edge_repeated_parents.realized_returns"] = np.asarray(st_rep.realized_returns, dtype=np.float64)
    out["edge_repeated_parents.values"] = np.asarray(st_rep.values, dtype=np.float64)
    out["edge_repeated_parents.ucb_scores"] = np.asarray(st_rep.ucb_scores, dtype=np.float64)

    # 8. Near-tie UCB case (direct allocation check)
    near_tie_ucb = np.asarray([1.0, 1.0 + 1e-12, 1.0 - 1e-12, 0.5], dtype=np.float64)
    nt_temp = temperature_for_target_entropy(near_tie_ucb.tolist(), 0.9)
    out["edge_near_tie.effective_temperature"] = np.asarray([nt_temp], dtype=np.float64)
    out["edge_near_tie.allocations"] = np.asarray(
        boltzmann_allocation(
            near_tie_ucb.tolist(),
            allocation_mass_per_iteration=ALLOCATION_MASS,
            max_children_per_iteration=MAX_CHILDREN,
            node_ids=["a", "b", "c", "d"],
            temperature=nt_temp,
        ),
        dtype=np.int64,
    )

    # 9. Disconnected k=1 escalation atlas geodesic
    disc_atlas = freeze_reference_atlas(suite["atlas_nodes"], provider=suite["disc_provider"], graph_k=1)
    out["cold_atlas_disc.graph_k"] = np.asarray([disc_atlas.graph_k], dtype=np.int64)
    out["cold_atlas_disc.geodesic_sample"] = disc_atlas.geodesic_distances[:10, :10].astype(np.float64)

    return out


def _compare_arrays(ref_path: Path, cur: dict[str, np.ndarray]) -> dict[str, Any]:
    ref = dict(np.load(ref_path))
    summary: dict[str, Any] = {"entries": {}, "max_abs_by_group": {}, "decision_mismatches": []}
    for key in sorted(set(ref) | set(cur)):
        if key not in ref or key not in cur:
            summary["entries"][key] = {"missing": True}
            continue
        a = ref[key]
        b = cur[key]
        if a.shape != b.shape:
            summary["entries"][key] = {"shape_mismatch": [list(a.shape), list(b.shape)]}
            continue
        if np.issubdtype(a.dtype, np.integer):
            exact = bool(np.array_equal(a, b))
            summary["entries"][key] = {"exact_match": exact, "max_abs": int(np.max(np.abs(a - b))) if a.size else 0}
            if not exact:
                summary["decision_mismatches"].append(key)
        else:
            diff = np.abs(a - b)
            max_abs = float(np.max(diff)) if diff.size else 0.0
            nonzero = np.abs(a) > 0.0
            max_rel = float(np.max(diff[nonzero] / np.abs(a[nonzero]))) if np.any(nonzero) else 0.0
            summary["entries"][key] = {"max_abs": max_abs, "max_rel": max_rel}
            group = key.split(".")[-1]
            prev = summary["max_abs_by_group"].get(group, {"max_abs": 0.0, "max_rel": 0.0})
            summary["max_abs_by_group"][group] = {
                "max_abs": max(prev["max_abs"], max_abs),
                "max_rel": max(prev["max_rel"], max_rel),
            }
    return summary


def _measure_provider_cache_cost(suite: dict[str, Any]) -> dict[str, Any]:
    """Measure provider embed_texts calls and cache I/O across 2 simulated steps."""
    with tempfile.TemporaryDirectory(prefix="dte-bench-cache-") as tmp:
        cache_path = Path(tmp) / "cache.json"
        provider = CountingHashProvider(dim=DIM)
        _ATLAS_CACHE.clear()
        g1 = [n.model_copy(deep=True) for n in suite["g_4_8"]]
        t0 = time.perf_counter()
        cache1 = FileDTECache(cache_path)
        estimate_frontier_kde_state(g1, cache=cache1, provider=provider, expected_dimension=DIM, graph_k=GRAPH_K)
        t1 = time.perf_counter()
        step1_calls = provider.call_count
        step1_texts = provider.text_count

        # Simulate a second process (fresh FileDTECache, cleared in-memory atlas cache)
        _ATLAS_CACHE.clear()
        g2 = [n.model_copy(deep=True) for n in suite["g_one_new_child"]]
        provider2 = CountingHashProvider(dim=DIM)
        t2 = time.perf_counter()
        cache2 = FileDTECache(cache_path)
        t3 = time.perf_counter()
        estimate_frontier_kde_state(g2, cache=cache2, provider=provider2, expected_dimension=DIM, graph_k=GRAPH_K)
        t4 = time.perf_counter()
        step2_calls = provider2.call_count
        step2_texts = provider2.text_count
        json_bytes = cache_path.stat().st_size if cache_path.exists() else 0
        db_path = getattr(cache2, "transition_db_path", None)
        db_bytes = db_path.stat().st_size if db_path is not None and db_path.exists() else 0
    return {
        "step1_embed_calls": step1_calls,
        "step1_embed_texts": step1_texts,
        "step1_total_ms": float((t1 - t0) * 1000.0),
        "step2_after_1_child_embed_calls": step2_calls,
        "step2_after_1_child_embed_texts": step2_texts,
        "step2_load_ms": float((t3 - t2) * 1000.0),
        "step2_score_and_save_ms": float((t4 - t3) * 1000.0),
        "json_cache_bytes": json_bytes,
        "transition_db_bytes": db_bytes,
        "file_cache_bytes": json_bytes + db_bytes,
    }


def _env_info(warmup: int, reps: int, seed: int) -> dict[str, Any]:
    blas_info = ""
    try:
        cfg = np.show_config(mode="dicts")
        blas_info = json.dumps(cfg.get("Build Dependencies", {}).get("blas", {}))
    except Exception:
        blas_info = "unavailable"
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version,
        "numpy": np.__version__,
        "blas": blas_info,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
        "warmup": warmup,
        "reps": reps,
        "seed": seed,
        "io_included": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark and verify DTE controller math.")
    parser.add_argument("--label", default="run")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--dump-npz", type=Path)
    parser.add_argument("--compare-npz", type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    suite = _build_synthetic_suite(args.seed)
    atlas = suite["atlas"]
    provider = suite["provider"]

    def make_replay_fn() -> Callable[[], Any]:
        g_copy = [n.model_copy(deep=True) for n in suite["g_4_8"]]
        for n in g_copy:
            if n.status == "frontier" and n.local_embedding is None:
                n.local_embedding = suite["vectors"][canonical_transition_text(n)]

        def _run() -> None:
            for _ in range(16):
                estimate_frontier_kde_state(
                    g_copy,
                    cache=None,
                    provider=provider,
                    expected_dimension=DIM,
                    graph_k=GRAPH_K,
                    volume_bandwidth=VOLUME_BANDWIDTH,
                )

        return _run

    benchmarks: dict[str, dict[str, Any]] = {}
    scenario_specs: list[tuple[str, str, Callable[[], Any]]] = [
        (
            "cold_atlas_130x3072_k2",
            "synthetic",
            lambda: freeze_reference_atlas(suite["atlas_nodes"], provider=provider, graph_k=GRAPH_K),
        ),
        (
            "cold_atlas_disconnected_k1",
            "synthetic",
            lambda: freeze_reference_atlas(suite["atlas_nodes"], provider=suite["disc_provider"], graph_k=1),
        ),
        (
            "warm_2live_2hist",
            "synthetic",
            lambda: score_frontier(
                graph_nodes=suite["g_2_2"],
                live_nodes=suite["l_2_2"],
                atlas=atlas,
                provider=provider,
                volume_bandwidth=VOLUME_BANDWIDTH,
            ),
        ),
        (
            "warm_2live_8hist",
            "synthetic",
            lambda: score_frontier(
                graph_nodes=suite["g_2_8"],
                live_nodes=suite["l_2_8"],
                atlas=atlas,
                provider=provider,
                volume_bandwidth=VOLUME_BANDWIDTH,
            ),
        ),
        (
            "warm_4live_2hist",
            "synthetic",
            lambda: score_frontier(
                graph_nodes=suite["g_4_2"],
                live_nodes=suite["l_4_2"],
                atlas=atlas,
                provider=provider,
                volume_bandwidth=VOLUME_BANDWIDTH,
            ),
        ),
        (
            "warm_4live_8hist",
            "synthetic",
            lambda: score_frontier(
                graph_nodes=suite["g_4_8"],
                live_nodes=suite["l_4_8"],
                atlas=atlas,
                provider=provider,
                volume_bandwidth=VOLUME_BANDWIDTH,
            ),
        ),
        (
            "warm_4live_8hist_uncached_query",
            "synthetic",
            lambda: (
                getattr(atlas, "_prepared_cache", None) is not None
                and hasattr(atlas._prepared_cache, "_query_cache")
                and atlas._prepared_cache._query_cache.clear(),
                score_frontier(
                    graph_nodes=suite["g_4_8"],
                    live_nodes=suite["l_4_8"],
                    atlas=atlas,
                    provider=provider,
                    volume_bandwidth=VOLUME_BANDWIDTH,
                ),
            )[1],
        ),
        (
            "one_new_child",
            "synthetic",
            lambda: score_frontier(
                graph_nodes=suite["g_one_new_child"],
                live_nodes=suite["l_one_new_child"],
                atlas=atlas,
                provider=provider,
                volume_bandwidth=VOLUME_BANDWIDTH,
            ),
        ),
        (
            "large_history_6live_32hist",
            "synthetic",
            lambda: score_frontier(
                graph_nodes=suite["g_6_32"],
                live_nodes=suite["l_6_32"],
                atlas=atlas,
                provider=provider,
                volume_bandwidth=VOLUME_BANDWIDTH,
            ),
        ),
        (
            "replay_16_views",
            "synthetic",
            make_replay_fn(),
        ),
        (
            "fixture_examples_frontier",
            "repo_fixture",
            lambda: score_frontier(
                graph_nodes=suite["fixture_roots"],
                live_nodes=suite["fixture_roots"],
                atlas=suite["fixture_atlas"],
                provider=suite["fixture_provider"],
                volume_bandwidth=VOLUME_BANDWIDTH,
            ),
        ),
    ]

    for name, source_kind, fn in scenario_specs:
        _ATLAS_CACHE.clear()
        if name == "replay_16_views":
            metrics = _measure_fn(fn, warmup=1, reps=max(3, args.reps // 4), profile_calls=True)
        elif name == "cold_atlas_disconnected_k1":
            metrics = _measure_fn(fn, warmup=1, reps=max(3, args.reps // 4), profile_calls=True)
        elif name.startswith("cold_atlas"):
            metrics = _measure_fn(fn, warmup=1, reps=max(5, args.reps // 2), profile_calls=True)
        else:
            metrics = _measure_fn(fn, warmup=args.warmup, reps=args.reps, profile_calls=True)
        metrics["source"] = source_kind
        benchmarks[name] = metrics
        print(
            f"  [done] {name:28s} p50={metrics['p50_ms']:7.2f}ms p95={metrics['p95_ms']:7.2f}ms "
            f"peak={metrics['peak_alloc_mb']:5.2f}MB",
            flush=True,
        )

    provider_cache = _measure_provider_cache_cost(suite)

    eq_arrays = _collect_equivalence_arrays(suite)
    if args.dump_npz is not None:
        args.dump_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.dump_npz, **eq_arrays)

    comparison = None
    if args.compare_npz is not None:
        comparison = _compare_arrays(args.compare_npz, eq_arrays)

    report = {
        "label": args.label,
        "env": _env_info(args.warmup, args.reps, args.seed),
        "benchmarks": benchmarks,
        "provider_cache_cost_io_included": provider_cache,
        "equivalence_comparison": comparison,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[{args.label}] wrote {args.out_json}")
    for name, m in benchmarks.items():
        print(
            f"  {name:28s} p50={m['p50_ms']:7.2f}ms p95={m['p95_ms']:7.2f}ms "
            f"peak={m['peak_alloc_mb']:5.2f}MB"
        )
    print("  provider_cache:", provider_cache)
    if comparison is not None:
        print("  max_abs_by_group:", comparison["max_abs_by_group"])
        print("  decision_mismatches:", comparison["decision_mismatches"])


if __name__ == "__main__":
    main()
