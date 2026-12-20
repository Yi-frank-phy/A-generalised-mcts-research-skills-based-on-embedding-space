"""Run from a clean checkout. These tests specify the original one-action design."""
from pathlib import Path
import sys
from copy import deepcopy

root = Path.cwd()
sys.path[:0] = [str(root / 'src'), str(root)]
from tests.helpers import completed_node
from tests.test_node_generation_alignment import _spec
from dte_backend import app_driver as app
from dte_backend.models import BudgetSpec
from dte_backend.embedding import HashEmbeddingProvider
from dte_backend.episode_models import (ExecutorNodeCandidate, ExecutorEpisodeOutput,
    EpisodeResult, RuntimeDiagnostics, compute_output_hash)
from dte_backend.controller_value import _collect_valid_history_edges
from dte_backend.merge import apply_relation_equivalent_merge
from dte_backend.novelty import estimate_frontier_kde_state
from dte_backend.transition_state import canonical_transition_text
from dte_backend.math_engine import boltzmann_allocation


def start(path,dim=128):
    spec = _spec().model_copy(update=dict(budget=BudgetSpec(), embedding_dimension=dim))
    provider = HashEmbeddingProvider(dim=dim)
    roots = [completed_node(node_id=f'r{i}', claim=f'Consider the invariant subspace of dimension {i+1}.')
             for i in range(2)]
    if dim==8:
        # Close but distinct positions let both roots receive positive quota.
        lookup={canonical_transition_text(n): [1.0,0.01*i,0,0,0,0,0,0] for i,n in enumerate(roots)}
        class CloseRoots:
            name='nearby-roots-test'
            dim=8
            def embed_texts(self,texts):
                return [lookup.get(s,v) for s,v in zip(texts,HashEmbeddingProvider(dim=8).embed_texts(texts))]
        provider=CloseRoots()
    app.create_app_run(path, spec, roots)
    req = app.next_app_episode(path, embedding_provider=provider).request
    assert req.role == 'executor'
    return req, provider


def submit(path, req, parents):
    n = ExecutorNodeCandidate(node_id='c', parent_ids=parents, claim='The zero operator preserves each line.',
        rationale='The image is zero, which belongs to every line.',
        retrospective_method='I restricted the map to a one-dimensional subspace.',
        epistemic_change_kind='sharper_unknown', epistemic_change='The zero map is excluded from the remaining cases.')
    out = ExecutorEpisodeOutput(nodes=[n])
    result = EpisodeResult(episode_id=req.episode_id,attempt_id=req.attempt_id,run_id=req.run_id,
        role='executor',input_graph_revision=req.input_graph_revision,
        selected_node_revisions=req.selected_node_revisions,status='completed',structured_output=out,
        runtime_diagnostics=RuntimeDiagnostics(adapter_name='test',transport_name='test',profile='native-autonomous'),
        output_hash=compute_output_hash(out,req.output_schema_version),schema_version=req.output_schema_version)
    return app.submit_app_episode_result(path,result).commit_outcome


def test_second_grant_uses_replaced_frontier(tmp_path):
    req,provider=start(tmp_path,8)
    before=app.load_app_run(tmp_path)
    print('initial grants',before.controller_iteration_records[-1].allocations)
    assert submit(tmp_path,req,[req.parent_node_id]).accepted
    nxt=app.next_app_episode(tmp_path,embedding_provider=provider).request
    state=app.load_app_run(tmp_path)
    assert nxt and nxt.role=='executor'
    record=state.controller_iteration_records[-1]
    assert 'c' in record.frontier_node_ids and req.parent_node_id not in record.frontier_node_ids, record.allocations
    assert state.controller_iteration > before.controller_iteration


def test_only_executed_source_gets_return(tmp_path):
    req,provider=start(tmp_path)
    other='r1' if req.parent_node_id=='r0' else 'r0'
    if not submit(tmp_path,req,[req.parent_node_id,other]).accepted:
        return
    state=app.load_app_run(tmp_path)
    _,score=estimate_frontier_kde_state(state.nodes,provider=provider,expected_dimension=128,
        reference_roots=state.initial_nodes)
    edges=[(p.node_id,c.node_id) for p,c in _collect_valid_history_edges(state.nodes)]
    print('executed',req.parent_node_id,'edges',edges,'returns',score.realized_returns)
    assert len(score.realized_returns)==1


def test_merge_preserves_executed_edges():
    a,b=[completed_node(node_id=i,claim=f'Source {i}',status='closed') for i in ('a','b')]
    x,y=[completed_node(node_id=i,claim='The zero operator preserves each line.',parent_ids=[p])
         for i,p in [('x','a'),('y','b')]]
    nodes=[a,b,x,y]
    def edges():
        return sorted((p.node_id,c.node_id) for p,c in _collect_valid_history_edges(nodes))
    original=edges()
    apply_relation_equivalent_merge(nodes,{n.node_id:0 for n in nodes},source_node_ids=['x','y'],
        relation_record_id='rel-1',applied_graph_revision=1,applied_at='2026-09-01T00:00:00+00:00')
    assert edges()==original


def test_judge_fields_do_not_change_geometry(tmp_path):
    req,provider=start(tmp_path)
    assert submit(tmp_path,req,[req.parent_node_id]).accepted
    state=app.load_app_run(tmp_path)
    def scores(nodes):
        _,s=estimate_frontier_kde_state(nodes,provider=provider,expected_dimension=128,
            reference_roots=state.initial_nodes)
        return [v.tolist() for v in [s.realized_returns,s.values,s.standard_deviations,s.ucb_scores]]
    nodes=deepcopy(state.nodes)
    for i,n in enumerate(nodes):
        n.score=float(i%2)
        n.confidence=1-n.score
        n.claim='A different research assertion.'
        n.rationale='Different accompanying prose.'
    assert scores(state.nodes)==scores(nodes)


def test_symmetric_frontier_does_not_lose_every_slot():
    # Diagnostic for the existing quota API, not a proposed replacement policy.
    counts=boltzmann_allocation([1.0]*7,3,5,[str(i) for i in range(7)],temperature=1.0)
    assert sum(counts)>0, counts
