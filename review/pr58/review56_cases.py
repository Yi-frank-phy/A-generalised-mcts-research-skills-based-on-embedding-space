"""Offline regression checks for the public DTE repository, starting at 185ca07.

Run from the checkout root with python -B -m pytest -q /path/to/review56_cases.py
These assertions describe desired behavior. No live embeddings or user data.
"""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

root = Path.cwd()
assert (root / "src/dte_backend/runner.py").is_file()
sys.path[:0] = [str(root / "src"), str(root)]
from dte_backend import app_driver, runner
from dte_backend.adapter import validate_adapter_output
from dte_backend.embedding import HashEmbeddingProvider
from dte_backend.episode_adapter import build_executor_episode_request
from dte_backend.episode_commit import EpisodeGraph, commit_episode_result
from dte_backend.episode_models import (
    EpisodeResult, ExecutorEpisodeOutput, ExecutorNodeCandidate,
    RuntimeDiagnostics, compute_output_hash,
)
from dte_backend.file_cache import FileDTECache
from dte_backend.novelty import _CachedTransitionProvider, estimate_frontier_kde_state
from dte_backend.transition_state import audit_node_content_sufficiency
from tests.helpers import completed_node
from tests.test_node_generation_alignment import _spec


def test_same_initial_graph_same_scores(tmp_path):
    nodes = [
        completed_node(node_id=k, claim=f"Consequence {k}", parent_ids=parents,
                       retrospective_method=f"Bound via case {k}",
                       epistemic_change_kind="sharper_unknown",
                       epistemic_change=f"Isolated the remaining inequality in case {k}")
        for k, parents in [("R0", []), ("R1", []), ("F0", ["R0"]), ("F1", ["R1"])]
    ]
    spec = _spec().model_copy(update={"embedding_dimension": 128})
    results = []

    class Scored(Exception):
        pass

    def stop_after_score(*args, **kwargs):
        _, state = estimate_frontier_kde_state(*args, **kwargs)
        results.append((state.node_ids, state.ucb_scores.copy()))
        raise Scored

    state = app_driver.create_app_run(tmp_path, spec, nodes)
    with patch.object(app_driver, "estimate_frontier_kde_state", stop_after_score):
        with pytest.raises(Scored):
            app_driver._progress_controller(tmp_path, state, embedding_provider=HashEmbeddingProvider(dim=128))
    with patch.object(runner, "estimate_frontier_kde_state", stop_after_score):
        with pytest.raises(Scored):
            runner.run_frontier_search(spec, initial_nodes=nodes)
    assert results[0][0] == results[1][0]
    np.testing.assert_allclose(results[0][1], results[1][1], rtol=0, atol=1e-8)


def test_independent_commit_survives_failed_writer(tmp_path, monkeypatch):
    path = tmp_path / "cache.json"
    cache = FileDTECache(path)
    first = _CachedTransitionProvider(HashEmbeddingProvider(dim=8), cache)
    second = _CachedTransitionProvider(HashEmbeddingProvider(dim=8), FileDTECache(path))
    first.embed_texts(["existing"])

    def read_second():
        return FileDTECache(path).get_transition_embedding("second", namespace=second._namespace)

    def interleave(*args, **kwargs):
        second.embed_texts(["second"])
        assert read_second() is not None
        raise OSError("first writer failed before SQLite insert")

    monkeypatch.setattr(cache, "set_transition_embeddings", interleave)
    with pytest.raises(OSError, match="first writer failed"):
        first.embed_texts(["first"])
    assert read_second() is not None


def hollow():
    return dict(node_id="child", parent_ids=["parent"], claim="TODO",
                retrospective_method="TODO", epistemic_change_kind="new_understanding",
                epistemic_change="TODO")


def test_hollow_adapter_output():
    parent = completed_node(node_id="parent", claim="parent claim")
    with pytest.raises(ValueError):
        validate_adapter_output(parent, 1, {"nodes": [hollow()]})


def test_hollow_episode_output():
    parent = completed_node(node_id="parent", claim="parent claim")
    graph = EpisodeGraph(nodes=[parent])
    request = build_executor_episode_request(
        graph, parent, run_id="r1", iteration=1, max_returned_children=1, objective="expand parent"
    )
    try:
        candidate = ExecutorNodeCandidate(**hollow())
    except ValueError:
        return
    assert audit_node_content_sufficiency(candidate)
    output = ExecutorEpisodeOutput(nodes=[candidate])
    result = EpisodeResult(
        episode_id=request.episode_id, attempt_id=request.attempt_id, run_id=request.run_id,
        role="executor", input_graph_revision=request.input_graph_revision,
        selected_node_revisions=request.selected_node_revisions, status="completed",
        structured_output=output, runtime_diagnostics=RuntimeDiagnostics(
            adapter_name="test", transport_name="test", profile="native-autonomous"
        ),
        output_hash=compute_output_hash(output, request.output_schema_version),
        schema_version=request.output_schema_version,
    )
    outcome = commit_episode_result(graph, request, result)
    assert not outcome.accepted
    assert len(graph.nodes) == 1
