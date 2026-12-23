"""Durable regression tests for PR #59 integration (#57 + #58 + legacy resume)."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from dte_backend import app_driver
from dte_backend.adapter import validate_adapter_output
from dte_backend.embedding import HashEmbeddingProvider
from dte_backend.episode_adapter import build_executor_episode_request
from dte_backend.episode_commit import EpisodeGraph, commit_episode_result
from dte_backend.episode_models import (
    EpisodeResult,
    ExecutorEpisodeOutput,
    ExecutorNodeCandidate,
    RuntimeDiagnostics,
    canonical_json_bytes,
    compute_output_hash,
)
from dte_backend.expansion import expand_frontier
from dte_backend.models import BudgetSpec, DTERunSpec, SearchNode
from dte_backend.observability import _load_state_read_only, build_run_observability_summary
from dte_backend.runner import run_frontier_search
from dte_backend.telemetry import EpisodeEventLog
from dte_backend.transition_state import audit_node_content
from tests.helpers import completed_node


_HISTORY_FIELDS = {"executed_parent_id", "execution_parent_recorded"}


def _spec(*, dim: int = 8, max_iterations: int = 4) -> DTERunSpec:
    return DTERunSpec(
        problem="Determine whether a finite symmetric operator preserves a proper subspace.",
        goal="Separate constructive proofs from counterexamples without modifying invariants.",
        constraints=["preserve unitarity", "finite dimension"],
        budget=BudgetSpec(
            max_iterations=max_iterations,
            allocation_mass_per_iteration=2,
            max_children_per_iteration=2,
            max_relation_enrichment_pairs=0,
        ),
        embedding_provider="hash",
        embedding_dimension=dim,
    )


def _episode_result(request, candidates: list[ExecutorNodeCandidate]) -> EpisodeResult:
    output = ExecutorEpisodeOutput(nodes=candidates)
    return EpisodeResult(
        episode_id=request.episode_id,
        attempt_id=request.attempt_id,
        run_id=request.run_id,
        role="executor",
        input_graph_revision=request.input_graph_revision,
        selected_node_revisions=request.selected_node_revisions,
        status="completed",
        structured_output=output,
        runtime_diagnostics=RuntimeDiagnostics(
            adapter_name="test",
            transport_name="in-process",
            profile="native-autonomous",
        ),
        output_hash=compute_output_hash(output, request.output_schema_version),
        schema_version=request.output_schema_version,
    )


def _strip_history_fields(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            key: _strip_history_fields(value)
            for key, value in obj.items()
            if key not in _HISTORY_FIELDS
        }
    if isinstance(obj, list):
        return [_strip_history_fields(item) for item in obj]
    return obj


def _downgrade_to_pre_execution_history(
    run_dir: Path,
    *,
    child_rationale: str | None = None,
) -> dict[str, Any]:
    """Convert a current AppRunState directory to match pre-#58 (#56/#57) persisted bytes."""

    state_path = run_dir / "app_run_state.json"
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    raw.pop("execution_transitions", None)
    raw["spec"]["budget"].pop("allocation_policy", None)
    raw["spec_hash"] = hashlib.sha256(canonical_json_bytes(raw["spec"])).hexdigest()

    raw["initial_nodes"] = _strip_history_fields(raw["initial_nodes"])
    raw["initial_nodes_hash"] = hashlib.sha256(
        canonical_json_bytes(raw["initial_nodes"])
    ).hexdigest()
    raw["nodes"] = _strip_history_fields(raw["nodes"])

    for record in raw.get("controller_iteration_records", []):
        for key in (
            "atlas_identity",
            "allocation_policy",
            "values",
            "realized_returns",
            "effective_temperature",
            "selection_probabilities",
            "selection_quantile",
            "selection_quantile_source",
            "selected_parent_node_id",
        ):
            record.pop(key, None)

    for episode in raw.get("episodes", []):
        for attempt in episode.get("attempts", []):
            if isinstance(attempt.get("request"), dict):
                attempt["request"] = _strip_history_fields(attempt["request"])
                # Note: pre-#58 did not include history fields in executor_payload.parent.
            if child_rationale is not None and isinstance(attempt.get("request"), dict):
                exec_payload = attempt["request"].get("executor_payload")
                if (
                    isinstance(exec_payload, dict)
                    and isinstance(exec_payload.get("parent"), dict)
                    and exec_payload["parent"].get("node_id") == "c1"
                ):
                    from dte_backend.episode_models import (
                        EpisodeRequest,
                        compute_role_context_manifest_hash,
                    )

                    exec_payload["parent"]["rationale"] = child_rationale
                    parsed_req = EpisodeRequest.model_validate(attempt["request"])
                    parsed_req.role_execution_contract.context_manifest_hash = (
                        compute_role_context_manifest_hash(parsed_req)
                    )
                    attempt["request"] = parsed_req.model_dump(mode="json")
                    attempt["request_hash"] = hashlib.sha256(
                        canonical_json_bytes(attempt["request"])
                    ).hexdigest()
            committed = attempt.get("committed_result")
            if child_rationale is not None and isinstance(committed, dict):
                nodes = committed.get("structured_output", {}).get("nodes", [])
                for node in nodes:
                    node["rationale"] = child_rationale
                parsed_output = ExecutorEpisodeOutput.model_validate(
                    committed["structured_output"]
                )
                new_hash = compute_output_hash(parsed_output, committed["schema_version"])
                committed["output_hash"] = new_hash
                attempt["result_hash"] = new_hash
            if isinstance(attempt.get("commit_outcome"), dict):
                attempt["commit_outcome"].pop("advisory_warnings", None)
    if child_rationale is not None:
        for node in raw.get("nodes", []):
            if node.get("node_id") == "c1":
                node["rationale"] = child_rationale

    state_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    return raw


def _make_legacy_run(tmp_path: Path, stage: int, *, style: str) -> Path:
    run_dir = tmp_path / f"legacy-{style}-stage-{stage}"
    provider = HashEmbeddingProvider(dim=8)
    spec = _spec(dim=8, max_iterations=4)
    roots = [
        completed_node(node_id=f"r{i}", claim=f"Consider invariant subspace dimension {i + 1}.")
        for i in range(1 if stage == 0 else 2)
    ]
    app_driver.create_app_run(run_dir, spec, roots)
    if stage >= 1:
        req1 = app_driver.next_app_episode(
            run_dir, embedding_provider=provider, selection_quantile=0.25
        ).request
        assert req1 is not None and req1.role == "executor"
    if stage >= 2:
        rationale = (
            ""
            if style == "pr56"
            else "The image of the zero operator lies inside every invariant subspace."
        )
        child = ExecutorNodeCandidate(
            node_id="c1",
            parent_ids=[req1.parent_node_id],
            claim="The zero operator preserves every line.",
            rationale=rationale or "Initial rationale to rewrite into PR #56 legacy bytes.",
            retrospective_method="I restricted the operator to a one-dimensional subspace.",
            epistemic_change_kind="sharper_unknown",
            epistemic_change="Excluded the zero map from the remaining cases.",
        )
        assert app_driver.submit_app_episode_result(
            run_dir, _episode_result(req1, [child])
        ).commit_outcome.accepted
    if stage >= 3:
        req2 = app_driver.next_app_episode(
            run_dir, embedding_provider=provider, selection_quantile=0.75
        ).request
        assert req2 is not None and req2.role == "executor"

    _downgrade_to_pre_execution_history(
        run_dir,
        child_rationale="" if (style == "pr56" and stage >= 2) else None,
    )
    return run_dir


@pytest.mark.parametrize("style", ["pr56", "pr57"])
@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_legacy_pre_execution_history_runs_resume_and_commit_once(
    tmp_path: Path,
    style: str,
    stage: int,
) -> None:
    run_dir = _make_legacy_run(tmp_path, stage, style=style)
    state_path = run_dir / "app_run_state.json"
    disk_bytes_before = state_path.read_bytes()

    observed_state, _, _, validation_error, reconstructed, _ = _load_state_read_only(run_dir)
    assert validation_error is None, validation_error
    assert state_path.read_bytes() == disk_bytes_before
    assert "initial_nodes_hash:pre_execution_history" in reconstructed
    assert observed_state.spec.budget.allocation_policy == "batch_quota_compat_v1"
    assert len(observed_state.execution_transitions) == int(stage >= 2)

    summary = build_run_observability_summary(run_dir)
    assert summary.run.budget.allocation_policy == "batch_quota_compat_v1"
    assert state_path.read_bytes() == disk_bytes_before

    loaded = app_driver.load_app_run(run_dir)
    assert state_path.read_bytes() == disk_bytes_before
    assert loaded.spec.budget.allocation_policy == "batch_quota_compat_v1"
    assert len(loaded.execution_transitions) == int(stage >= 2)

    # Confirm new runs still default to one_action_boltzmann_v1.
    fresh_dir = tmp_path / f"fresh-{style}-{stage}"
    fresh_state = app_driver.create_app_run(
        fresh_dir,
        _spec(dim=8, max_iterations=2),
        [completed_node(node_id="r0", claim="fresh root")],
    )
    assert fresh_state.spec.budget.allocation_policy == "one_action_boltzmann_v1"

    provider = HashEmbeddingProvider(dim=8)
    stepped = app_driver.next_app_episode(run_dir, embedding_provider=provider)
    assert stepped.request is not None and stepped.request.role == "executor"
    if stage in (1, 3):
        assert stepped.request.attempt_id == loaded.active_attempt_id

    extra = ExecutorNodeCandidate(
        node_id="extra",
        parent_ids=[stepped.request.parent_node_id],
        claim="The identity map preserves every invariant line.",
        rationale="Scalar multiplication by one maps every vector to itself.",
        retrospective_method="I evaluated the identity operator on an arbitrary vector.",
        epistemic_change_kind="sharper_unknown",
        epistemic_change="Separated the trivial identity case from non-scalar operators.",
    )
    res = app_driver.submit_app_episode_result(
        run_dir, _episode_result(stepped.request, [extra])
    )
    assert res.commit_outcome.accepted, res.commit_outcome

    reloaded = app_driver.load_app_run(run_dir)
    assert len(reloaded.execution_transitions) == 1 + int(stage >= 2)
    assert reloaded.execution_transitions[-1].child_node_id == "extra"
    assert reloaded.execution_transitions[-1].parent_node_id == stepped.request.parent_node_id
    assert all(
        record.provenance_status == "committed_execution"
        for record in reloaded.execution_transitions
    )


@pytest.mark.parametrize(
    "tamper_kind",
    ["claim", "epistemic_change", "extra_field", "missing_hash", "wrong_hash", "spec"],
)
def test_legacy_resume_rejects_altered_snapshots(tmp_path: Path, tamper_kind: str) -> None:
    run_dir = _make_legacy_run(tmp_path, stage=1, style="pr57")
    state_path = run_dir / "app_run_state.json"
    raw = json.loads(state_path.read_text(encoding="utf-8"))

    if tamper_kind == "claim":
        raw["initial_nodes"][0]["claim"] += " tampered"
        expected_error = "immutable hash"
    elif tamper_kind == "epistemic_change":
        raw["initial_nodes"][0]["epistemic_change"] += " tampered"
        expected_error = "immutable hash"
    elif tamper_kind == "extra_field":
        raw["initial_nodes"][0]["executed_parent_id"] = "fake-parent"
        expected_error = "immutable hash"
    elif tamper_kind == "missing_hash":
        raw.pop("initial_nodes_hash", None)
        expected_error = "immutable hash"
    elif tamper_kind == "wrong_hash":
        raw["initial_nodes_hash"] = "0" * 64
        expected_error = "immutable hash"
    else:
        raw["spec"]["problem"] += " tampered"
        expected_error = "immutable run hash"

    state_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match=expected_error):
        app_driver.load_app_run(run_dir)

    if tamper_kind != "missing_hash":
        _, _, _, validation_error, _, _ = _load_state_read_only(run_dir)
        assert validation_error is not None and expected_error in validation_error


def test_checkpoint_callback_cannot_mutate_nested_history_or_traces() -> None:
    def execute(*, mutate: bool):
        spec = DTERunSpec(
            problem="test checkpoint isolation",
            goal="ensure writing checkpoint callbacks cannot alter controller inputs",
            embedding_dimension=128,
            budget=BudgetSpec(max_iterations=2),
        )
        nodes = [completed_node(node_id=k, claim=f"route {k}") for k in ("a", "b")]
        observed_child_change: list[str] = []

        def callback(result) -> None:
            if result.execution_transitions and not observed_child_change:
                record = result.execution_transitions[0]
                observed_child_change.append(record.child_transition.epistemic_change)
                if mutate:
                    record.child_transition.epistemic_change = "mutated child note"
                    record.parent_transition.retrospective_method = "mutated parent method"
            if mutate and result.nodes:
                result.nodes[0].epistemic_change = "mutated node change"
            if mutate and result.traces:
                result.traces[0].realized_returns["injected"] = -999.0

        output = run_frontier_search(
            spec,
            initial_nodes=nodes,
            selection_quantiles=[0.25, 0.25],
            checkpoint_callback=callback,
        )
        return (
            observed_child_change[0],
            output.execution_transitions[0].child_transition.epistemic_change,
            output.execution_transitions[0].parent_transition.retrospective_method,
            dict(output.traces[1].realized_returns),
            dict(output.traces[1].values),
            list(output.traces[1].ucb_scores if hasattr(output.traces[1], "ucb_scores") else []),
            output.traces[1].selected_parent_node_id,
            "injected" in output.traces[0].realized_returns,
        )

    clean = execute(mutate=False)
    mutated = execute(mutate=True)
    assert clean[0] == clean[1] == mutated[0] == mutated[1]
    assert clean[2] == mutated[2]
    assert list(clean[3].values()) == list(mutated[3].values()) and len(clean[3]) == 1
    assert sorted(clean[4].values()) == sorted(mutated[4].values())
    assert mutated[7] is False


@pytest.mark.parametrize(
    "marker",
    [
        "TODO",
        "TODO。",
        "待补充",
        "待补充。",
        "【待补充】。",
        "……",
        "。。。",
        "[TODO].",
        "([TODO].)",
        "（TODO）!",
        "待完善：稍后填写",
        "TODO：补齐",
    ],
)
def test_unicode_punctuation_wrappers_and_chinese_fillers_rejected(
    tmp_path: Path,
    marker: str,
) -> None:
    parent = completed_node(node_id="p", claim="Determine which squares are even.")
    row = dict(
        node_id="c",
        parent_ids=["p"],
        claim=marker,
        rationale=marker,
        retrospective_method=marker,
        epistemic_change_kind="new_understanding",
        epistemic_change=marker,
    )

    with pytest.raises(ValueError, match="placeholder"):
        validate_adapter_output(parent, 1, {"nodes": [row]})

    graph = EpisodeGraph(nodes=[parent])
    req = build_executor_episode_request(
        graph, parent, run_id="demo", iteration=1, max_returned_children=1, objective="check"
    )
    outcome = commit_episode_result(graph, req, _episode_result(req, [ExecutorNodeCandidate(**row)]))
    assert not outcome.accepted
    assert len(graph.nodes) == 1
    assert graph.revision == 0
    assert graph.execution_transitions == []

    run_dir = tmp_path / "app-reject"
    app_driver.create_app_run(run_dir, _spec(dim=8, max_iterations=1), [parent])
    step = app_driver.next_app_episode(run_dir, embedding_provider=HashEmbeddingProvider(dim=8))
    assert step.request is not None
    app_outcome = app_driver.submit_app_episode_result(
        run_dir, _episode_result(step.request, [ExecutorNodeCandidate(**row)])
    )
    assert not app_outcome.commit_outcome.accepted
    assert (
        app_outcome.commit_outcome.graph_revision_before
        == app_outcome.commit_outcome.graph_revision_after
    )
    assert app_driver.load_app_run(run_dir).execution_transitions == []


def test_substantive_chinese_and_honest_negatives_accepted() -> None:
    parent = completed_node(node_id="p", claim="Determine which squares are even.")
    cases = [
        dict(
            node_id="zh",
            parent_ids=["p"],
            claim="偶数的平方一定是四的倍数。",
            rationale="将偶数写成 2k，平方即得 4k²。",
            retrospective_method="将偶数参数化为 2k 并展开平方项。",
            epistemic_change_kind="new_understanding",
            epistemic_change="确认偶数平方必可被 4 整除。",
            evidence=["(2k)^2 = 4k^2"],
        ),
        dict(
            node_id="neg",
            parent_ids=["p"],
            claim="未能构造出在对称条件下破坏不变子空间的反例。",
            rationale="检查二维实对称矩阵特征向量分解，所有试验参数均存在实特征方向。",
            retrospective_method="枚举二维实对称矩阵并检查特征方程判别式。",
            epistemic_change_kind="no_material_change",
            epistemic_change="未发现新的反例，需转向无穷维或非对称情形。",
        ),
        dict(
            node_id="tech",
            parent_ids=["p"],
            claim="Using a placeholder variable separates the boundary term cleanly.",
            rationale="Checked the algebraic expansion and confirmed no TODO or 占位 marker remains.",
            retrospective_method="Substituted a temporary auxiliary variable into the boundary sum.",
            epistemic_change_kind="sharper_unknown",
            epistemic_change="Isolated the residual boundary term after algebraic cancellation.",
        ),
    ]
    for row in cases:
        audit = audit_node_content(ExecutorNodeCandidate(**row))
        assert audit.errors == ()
        assert audit.warnings == ()
        assert validate_adapter_output(parent, 1, {"nodes": [row]})
        graph = EpisodeGraph(nodes=[parent])
        req = build_executor_episode_request(
            graph, parent, run_id="demo", iteration=1, max_returned_children=1, objective="check"
        )
        assert commit_episode_result(
            graph, req, _episode_result(req, [ExecutorNodeCandidate(**row)])
        ).accepted


def test_advisory_warnings_are_observable_nonblocking_and_score_neutral(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    parent = completed_node(node_id="p", claim="Determine which squares are even.")
    warn_row = dict(
        node_id="c",
        parent_ids=["p"],
        claim="The square of an even integer is divisible by four.",
        rationale="Substitution of 2m gives (2m)^2 = 4m^2.",
        retrospective_method="I substituted the parity representation into the square.",
        epistemic_change_kind="new_understanding",
        epistemic_change="The square of an even integer is divisible by four.",
        evidence=["TODO"],
    )
    clean_row = {
        **warn_row,
        "epistemic_change": "Excluded odd multiples from the even-square residue class.",
        "evidence": ["(2m)^2 = 4m^2"],
    }

    with caplog.at_level(logging.WARNING, logger="dte_backend.adapter"):
        assert validate_adapter_output(parent, 1, {"nodes": [warn_row]})
    assert "epistemic_change_copies_claim" in caplog.text
    assert "placeholder_evidence" in caplog.text

    # Standalone commit_episode_result + telemetry log
    warn_row_ungrounded = {**warn_row, "evidence": []}
    graph = EpisodeGraph(nodes=[parent])
    req = build_executor_episode_request(
        graph, parent, run_id="demo", iteration=1, max_returned_children=1, objective="check"
    )
    log_path = tmp_path / "events.jsonl"
    log = EpisodeEventLog(log_path)
    outcome = commit_episode_result(
        graph, req, _episode_result(req, [ExecutorNodeCandidate(**warn_row_ungrounded)]), telemetry=log
    )
    assert outcome.accepted
    joined_outcome = " ".join(outcome.advisory_warnings)
    assert "epistemic_change_copies_claim" in joined_outcome
    assert "ungrounded_new_understanding" in joined_outcome
    committed_events = [e for e in log.read_events() if e["event_type"] == "nodes_committed"]
    assert len(committed_events) == 1
    assert committed_events[0]["advisory_warnings"] == outcome.advisory_warnings

    # App driver commit outcome + persisted events.jsonl + score invariance
    def run_app_with(row: dict[str, Any], name: str):
        run_dir = tmp_path / name
        provider = HashEmbeddingProvider(dim=8)
        app_parent = completed_node(node_id="p", claim="Determine which squares are even.")
        app_driver.create_app_run(
            run_dir,
            _spec(dim=8, max_iterations=2),
            [app_parent],
            run_id="score-invariance-test",
        )
        s1 = app_driver.next_app_episode(
            run_dir, embedding_provider=provider, selection_quantile=0.3
        )
        assert s1.request is not None
        res = app_driver.submit_app_episode_result(
            run_dir, _episode_result(s1.request, [ExecutorNodeCandidate(**row)])
        )
        assert res.commit_outcome.accepted
        app_driver.next_app_episode(
            run_dir, embedding_provider=provider, selection_quantile=0.4
        )
        state = app_driver.load_app_run(run_dir)
        events = EpisodeEventLog(run_dir / "episode_events.jsonl").read_events()
        return res.commit_outcome, events, state.controller_iteration_records[-1]

    warn_outcome, warn_events, warn_rec = run_app_with(warn_row_ungrounded, "app-warn")
    clean_outcome, _, clean_rec = run_app_with(
        {**warn_row_ungrounded, "evidence": ["(2m)^2 = 4m^2"]},
        "app-clean",
    )
    assert any("epistemic_change_copies_claim" in w for w in warn_outcome.advisory_warnings)
    assert any("ungrounded_new_understanding" in w for w in warn_outcome.advisory_warnings)
    app_committed = [e for e in warn_events if e["event_type"] == "nodes_committed"]
    assert len(app_committed) == 1
    assert app_committed[0]["advisory_warnings"] == warn_outcome.advisory_warnings
    assert any("epistemic_change_copies_claim" in w for w in clean_outcome.advisory_warnings)
    assert not any("ungrounded_new_understanding" in w for w in clean_outcome.advisory_warnings)

    # Evidence/grounding warnings must not affect controller geometry, scores, or selection.
    assert len(warn_rec.realized_returns) == 1
    assert list(warn_rec.realized_returns.values()) == list(clean_rec.realized_returns.values())
    assert warn_rec.values == clean_rec.values
    assert warn_rec.uncertainties == clean_rec.uncertainties
    assert warn_rec.ucb_scores == clean_rec.ucb_scores
    assert warn_rec.selection_probabilities == clean_rec.selection_probabilities
    assert warn_rec.selected_parent_node_id == clean_rec.selected_parent_node_id

    # Clean row yields zero warnings.
    assert clean_row["evidence"] == ["(2m)^2 = 4m^2"]
    assert audit_node_content(ExecutorNodeCandidate(**clean_row)).warnings == ()


def test_deterministic_expansion_rejects_duplicate_transition_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dte_backend.expansion as expansion_module

    parent = completed_node(node_id="p", claim="parent")
    graph = EpisodeGraph(nodes=[parent])

    def fixed_expand(p, count, iteration, spec=None):
        return [
            completed_node(
                node_id="fixed-child",
                parent_ids=[p.node_id],
                claim="fixed deterministic child",
                retrospective_method="fixed derivation",
                epistemic_change_kind="sharper_unknown",
                epistemic_change="narrowed fixed case",
            )
        ]

    monkeypatch.setattr(expansion_module, "expand_node", fixed_expand)
    expand_frontier(
        graph.nodes,
        {"p": 1},
        iteration=1,
        episode_graph=graph,
        run_id="dup-test",
    )
    assert len(graph.execution_transitions) == 1
    snapshot_before = [r.model_copy(deep=True) for r in graph.execution_transitions]
    node_count_before = len(graph.nodes)
    # Reopen the parent to simulate a caller reusing the same EpisodeGraph/iteration.
    parent.status = "frontier"
    parent.expansion_budget = 1
    with pytest.raises(ValueError, match="duplicate execution transition ID"):
        expand_frontier(
            graph.nodes,
            {"p": 1},
            iteration=1,
            episode_graph=graph,
            run_id="dup-test",
        )
    assert graph.execution_transitions == snapshot_before
    assert len(graph.nodes) == node_count_before


def test_validation_rejects_selection_quantile_without_source(tmp_path: Path) -> None:
    run_dir = tmp_path / "missing-q-source"
    provider = HashEmbeddingProvider(dim=8)
    app_driver.create_app_run(
        run_dir,
        _spec(dim=8, max_iterations=2),
        [completed_node(node_id="r0", claim="root 0"), completed_node(node_id="r1", claim="root 1")],
    )
    app_driver.next_app_episode(run_dir, embedding_provider=provider, selection_quantile=0.25)
    state_path = run_dir / "app_run_state.json"
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    raw["controller_iteration_records"][0]["selection_quantile_source"] = None
    state_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match="selection_quantile_source"):
        app_driver.load_app_run(run_dir)


@pytest.mark.parametrize("boundary", ["adapter", "episode"])
@pytest.mark.parametrize("prefix", ["待确认：", "尚需确认的是"])
def test_substantive_chinese_uncertainty_prefix_is_accepted(
    boundary: str,
    prefix: str,
) -> None:
    parent = completed_node(node_id="p", claim="哪些实对称矩阵可以同时正交对角化？")
    row = dict(
        node_id="c",
        parent_ids=["p"],
        claim="若两个实对称矩阵同时正交对角化，则它们可交换。",
        rationale="在同一正交基下两个矩阵均为对角矩阵，故乘积与次序无关。换回原基后等式仍成立。",
        retrospective_method="我把乘积换到共同的对角基，再把交换关系换回原基。",
        epistemic_change_kind="sharper_unknown",
        epistemic_change=(
            prefix
            + "可交换性是否也充分，特别是第一个矩阵有重特征值时，第二个矩阵是否保持每个特征子空间。"
        ),
    )
    if boundary == "adapter":
        accepted = validate_adapter_output(parent, 1, [row])
        assert accepted[0].epistemic_change == row["epistemic_change"]
    else:
        graph = EpisodeGraph(nodes=[parent])
        req = build_executor_episode_request(
            graph,
            parent,
            run_id="demo",
            iteration=1,
            max_returned_children=1,
            objective="Study the converse.",
        )
        outcome = commit_episode_result(
            graph, req, _episode_result(req, [ExecutorNodeCandidate(**row)])
        )
        assert outcome.accepted, outcome


def test_broken_advisory_logging_handler_does_not_reject_valid_child() -> None:
    import dte_backend.adapter as adapter_module

    class BrokenSink(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            raise OSError("advisory sink unavailable")

    parent = completed_node(node_id="p", claim="Which even squares are odd?")
    child = dict(
        node_id="c",
        parent_ids=["p"],
        claim="An even square is divisible by four.",
        rationale="The square of 2k is 4k squared.",
        retrospective_method="I squared the representation 2k.",
        epistemic_change_kind="new_understanding",
        epistemic_change="An even square is divisible by four.",
    )
    assert adapter_module.validate_adapter_output(parent, 1, [child])[0].node_id == "c"

    sink = BrokenSink()
    old_level = adapter_module.logger.level
    adapter_module.logger.setLevel(logging.WARNING)
    adapter_module.logger.addHandler(sink)
    try:
        assert adapter_module.validate_adapter_output(parent, 1, [child])[0].node_id == "c"
    finally:
        adapter_module.logger.removeHandler(sink)
        adapter_module.logger.setLevel(old_level)
