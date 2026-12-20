"""Offline acceptance cases for PR 57. Run pytest from the source checkout."""
from pathlib import Path
import sys
import warnings
import pytest

root = Path.cwd()
sys.path[:0] = [str(root / "src"), str(root)]
from tests.helpers import completed_node
from tests.test_pr56_review_regressions import _build_episode_result
from tests.test_pr56_review_regressions import _spec
from dte_backend import app_driver
from dte_backend.embedding import HashEmbeddingProvider
from dte_backend.adapter import validate_adapter_output
from dte_backend.episode_adapter import build_executor_episode_request
from dte_backend.episode_commit import EpisodeGraph, commit_episode_result
from dte_backend.episode_models import ExecutorNodeCandidate
from dte_backend.transition_state import audit_node_content

def parent_node():
    return completed_node(node_id="p", claim="Determine which squares are even.")

def payload():
    return dict(node_id="c", parent_ids=["p"], claim="The square of an even integer is divisible by four.",
                rationale="Substitution of 2m gives (2m)^2 = 4m^2.",
                retrospective_method="I substituted the parity representation into the square.",
                epistemic_change_kind="new_understanding",
                epistemic_change="The square of an even integer is divisible by four.")

class Capture:
    def __init__(self):
        self.events = []
    def emit(self, event_type, **fields):
        self.events.append((event_type, fields))

def submit(row):
    p = parent_node()
    graph = EpisodeGraph(nodes=[p])
    req = build_executor_episode_request(graph, p, run_id="demo", iteration=1,
        max_returned_children=1, objective="Evaluate the parity condition.")
    log = Capture()
    result = _build_episode_result(req, ExecutorNodeCandidate(**row))
    outcome = commit_episode_result(graph, req, result, telemetry=log)
    return outcome, graph, log.events

@pytest.mark.parametrize("marker", ["TODO", "TODO。", "待补充", "……", "[TODO]."])
@pytest.mark.parametrize("boundary", ["adapter", "episode"])
def test_marker_only_is_rejected(marker, boundary):
    row = payload()
    for key in ("claim", "rationale", "retrospective_method", "epistemic_change"):
        row[key] = marker
    if boundary == "adapter":
        with pytest.raises(ValueError):
            validate_adapter_output(parent_node(), 1, {"nodes": [row]})
    else:
        outcome, graph, _ = submit(row)
        assert not outcome.accepted
        assert len(graph.nodes) == 1 and graph.revision == 0

def test_advisory_codes_reach_observer_without_blocking():
    row = payload()
    audit = audit_node_content(ExecutorNodeCandidate(**row))
    codes = {w.split(":", 1)[0] for w in audit.warnings}
    assert codes == {"ungrounded_new_understanding", "epistemic_change_copies_claim"}
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        outcome, graph, events = submit(row)
    assert outcome.accepted and len(graph.nodes) == 2
    assert any(name == "nodes_committed" for name, _ in events)
    observable = repr((outcome.model_dump(), events, [str(w.message) for w in emitted]))
    assert all(code in observable for code in codes), observable

def test_ordinary_chinese_prose_is_accepted():
    row = payload()
    row.update(claim="偶数的平方一定是四的倍数。", rationale="将偶数写成 2k，平方即得 4k²。")
    assert validate_adapter_output(parent_node(), 1, {"nodes": [row]})
    assert submit(row)[0].accepted

@pytest.mark.parametrize("marker", ["TODO", "TODO。", "待补充", "……", "[TODO]."])
def test_app_rejects_marker_before_graph_commit(tmp_path, marker):
    path = tmp_path / "isolated"
    app_driver.create_app_run(path, _spec(dim=8, max_iterations=1), [parent_node()])
    step = app_driver.next_app_episode(path, embedding_provider=HashEmbeddingProvider(dim=8))
    assert step.request and step.request.role == "executor"
    row = payload()
    for key in ("claim", "rationale", "retrospective_method", "epistemic_change"):
        row[key] = marker
    raw = _build_episode_result(step.request, ExecutorNodeCandidate(**row))
    res = app_driver.submit_app_episode_result(path, raw)
    assert not res.commit_outcome.accepted, res.commit_outcome
    assert res.commit_outcome.graph_revision_before == res.commit_outcome.graph_revision_after

def test_missing_rationale_is_rejected():
    row = payload()
    del row["rationale"]
    with pytest.raises(ValueError, match="missing_rationale"):
        validate_adapter_output(parent_node(), 1, {"nodes": [row]})
    outcome, graph, _ = submit(row)
    assert not outcome.accepted and len(graph.nodes) == 1
