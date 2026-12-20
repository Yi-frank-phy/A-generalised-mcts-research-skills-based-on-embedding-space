from dte_backend.adapter import validate_adapter_output
from tests.helpers import completed_node
from tests.test_pr56_review_regressions import _build_episode_result
from dte_backend.episode_adapter import build_executor_episode_request
from dte_backend.episode_commit import EpisodeGraph, commit_episode_result
from dte_backend.episode_models import ExecutorNodeCandidate
import pytest

@pytest.mark.parametrize("boundary", ["adapter","episode"])
@pytest.mark.parametrize("prefix", ["待确认：", "尚需确认的是"])
def test_substantive_uncertainty(boundary,prefix):
    p=completed_node(node_id="p",claim="哪些实对称矩阵可以同时正交对角化？")
    row=dict(node_id="c",parent_ids=["p"],claim="若两个实对称矩阵同时正交对角化，则它们可交换。",
        rationale="在同一正交基下两个矩阵均为对角矩阵，故乘积与次序无关。换回原基后等式仍成立。",
        retrospective_method="我把乘积换到共同的对角基，再把交换关系换回原基。",
        epistemic_change_kind="sharper_unknown",
        epistemic_change=prefix+"可交换性是否也充分，特别是第一个矩阵有重特征值时，第二个矩阵是否保持每个特征子空间。")
    if boundary=="adapter":
        assert validate_adapter_output(p,1,[row])[0].epistemic_change==row["epistemic_change"]
    else:
        graph=EpisodeGraph(nodes=[p])
        req=build_executor_episode_request(graph,p,run_id="demo",iteration=1,max_returned_children=1,objective="Study the converse.")
        result=_build_episode_result(req,ExecutorNodeCandidate(**row))
        outcome=commit_episode_result(graph,req,result)
        assert outcome.accepted, outcome

