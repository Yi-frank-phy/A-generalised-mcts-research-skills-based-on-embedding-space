"""Offline cross-checkout regression. Use only with fresh test fixtures."""
import sys, json, hashlib, tempfile, shutil
from pathlib import Path
from test_dte_feedback import app, _spec, completed_node, start, submit, HashEmbeddingProvider

def generate(base):
    base.mkdir()
    for i in range(4):
        path=base/str(i)
        if i==0:
            app.create_app_run(path,_spec(),[completed_node(node_id='r0',claim='root')])
        else:
            req,provider=start(path)
            if i>=2:
                assert submit(path,req,[req.parent_node_id]).accepted
            if i==3:
                assert app.next_app_episode(path,embedding_provider=provider).request.role=='executor'
        state=app.load_app_run(path)
        print('source read OK',i,state.controller_iteration)

def check(base):
    from dte_backend.observability import _load_state_read_only
    from dte_backend.models import SearchNode
    failures=[]
    for i in range(4):
        path=base/str(i)
        raw=json.loads((path/'app_run_state.json').read_bytes())
        orig=raw['initial_nodes']
        parsed=[SearchNode.model_validate(x) for x in orig]
        new=[x.model_dump(mode='json') for x in parsed]
        added=set(new[0])-set(orig[0])
        digest=lambda x: hashlib.sha256(app.canonical_json_bytes(x)).hexdigest()
        assert digest(orig)==raw['initial_nodes_hash']
        assert [{k:v for k,v in x.items() if k not in added} for x in new]==orig
        print(i,'added',sorted(added),'new digest matches',digest(new)==digest(orig))
        for name,reader in [('observe',_load_state_read_only),('load',app.load_app_run)]:
            with tempfile.TemporaryDirectory(dir=base.parent) as temp:
                copy=shutil.copytree(path,Path(temp)/'copy')
                f=copy/'app_run_state.json'
                before=f.read_bytes()
                try:
                    output=reader(copy)
                    state=output[0] if name=='observe' else output
                    if name=='observe' and output[3]:
                        raise ValueError(output[3])
                    assert f.read_bytes()==before
                    assert state.spec.budget.allocation_policy=='batch_quota_compat_v1'
                    assert len(state.execution_transitions)==int(i>=2)
                    if name=='load':
                        nxt=app.next_app_episode(copy,embedding_provider=HashEmbeddingProvider(dim=state.spec.embedding_dimension))
                        assert nxt.request is not None
                        if i in (1,3):
                            assert nxt.request.attempt_id==state.active_attempt_id
                        from test_dte_feedback import ExecutorNodeCandidate, ExecutorEpisodeOutput, EpisodeResult, RuntimeDiagnostics, compute_output_hash
                        req=nxt.request
                        assert req.role=='executor'
                        node=ExecutorNodeCandidate(node_id='extra',parent_ids=[req.parent_node_id],
                            claim='The identity also preserves every line.',rationale='Multiplication by one fixes every vector.',
                            retrospective_method='I applied the identity map to a general vector.',
                            epistemic_change_kind='sharper_unknown',epistemic_change='The identity case can be set aside.')
                        out=ExecutorEpisodeOutput(nodes=[node])
                        result=EpisodeResult(episode_id=req.episode_id,attempt_id=req.attempt_id,run_id=req.run_id,
                            role='executor',input_graph_revision=req.input_graph_revision,
                            selected_node_revisions=req.selected_node_revisions,status='completed',structured_output=out,
                            runtime_diagnostics=RuntimeDiagnostics(adapter_name='test',transport_name='test',profile='native-autonomous'),
                            output_hash=compute_output_hash(out,req.output_schema_version),schema_version=req.output_schema_version)
                        res=app.submit_app_episode_result(copy,result)
                        assert res.commit_outcome.accepted, res.commit_outcome
                        resumed=app.load_app_run(copy)
                        assert len(resumed.execution_transitions)==1+int(i>=2)
                        assert resumed.execution_transitions[-1].child_node_id=='extra'
                        assert resumed.execution_transitions[-1].parent_node_id==req.parent_node_id
                        assert all(e.provenance_status=='committed_execution' for e in resumed.execution_transitions)
                    print(name,'OK')
                except Exception as exc:
                    failures.append((i,name))
                    print(name,type(exc).__name__,str(exc)[:220])
        with tempfile.TemporaryDirectory(dir=base.parent) as temp:
            copy=shutil.copytree(path,Path(temp)/'copy')
            f=copy/'app_run_state.json'
            raw['initial_nodes'][0]['claim']+=' changed'
            f.write_text(json.dumps(raw),encoding='utf8')
            try:
                app.load_app_run(copy)
            except ValueError as exc:
                assert 'immutable hash' in str(exc), exc
            else:
                raise AssertionError('unexpectedly accepted changed initial snapshot')
    assert not failures, failures

if __name__=='__main__':
    assert Path(app.__file__).resolve().is_relative_to(Path.cwd()/'src')
    mode,base=sys.argv[1:]
    {'generate':generate,'check':check}[mode](Path(base).resolve())
