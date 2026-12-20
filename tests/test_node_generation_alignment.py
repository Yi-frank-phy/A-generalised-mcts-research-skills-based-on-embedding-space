"""Regression tests for node-generation alignment, content sufficiency, and cleanup."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import dte_backend.app_driver as app_driver
from dte_backend.adapter import validate_adapter_output
from dte_backend.embedding import HashEmbeddingProvider
from dte_backend.episode_adapter import build_executor_episode_request
from dte_backend.episode_commit import EpisodeGraph, commit_episode_result
from dte_backend.episode_models import (
    EpisodeResult,
    ExecutorEpisodeOutput,
    ExecutorNodeCandidate,
    ExecutorParentContext,
    RuntimeDiagnostics,
    compute_output_hash,
)
from dte_backend.merge import apply_relation_equivalent_merge
from dte_backend.models import BudgetSpec, DTERunSpec, SearchNode
from dte_backend.prompt_builder import PROMPT_FILES, build_cached_subagent_prompt
from dte_backend.reference_atlas import packaged_reference_nodes
from dte_backend.seed_transitions import seed_frontier
from dte_backend.transition_state import (
    EXECUTOR_NODE_GENERATION_REQUIREMENTS,
    audit_node_content_sufficiency,
    canonical_transition_text,
)
from tests.helpers import completed_candidate, completed_node


ROOT = Path(__file__).resolve().parents[1]


def _spec() -> DTERunSpec:
    return DTERunSpec(
        problem="Determine whether a symmetric operator admits a finite invariant subspace.",
        goal="Separate constructive routes from boundary counterexamples.",
        constraints=["preserve unitarity", "finite dimension", "no hidden gauge choice", "explicit domain"],
        budget=BudgetSpec(
            max_iterations=2,
            allocation_mass_per_iteration=1,
            max_children_per_iteration=2,
            max_relation_enrichment_pairs=0,
        ),
        embedding_provider="hash",
        embedding_dimension=8,
    )


def test_executor_models_reject_whitespace_only_required_fields() -> None:
    base_parent = dict(
        node_id="p1",
        claim="valid claim",
        retrospective_method="direct derivation",
        epistemic_change_kind="sharper_unknown",
        epistemic_change="narrowed the open premise",
    )
    for field in ("node_id", "claim", "retrospective_method", "epistemic_change"):
        with pytest.raises(ValidationError, match="blank or whitespace-only"):
            ExecutorParentContext(**{**base_parent, field: "   "})
        with pytest.raises(ValidationError, match="blank or whitespace-only"):
            ExecutorNodeCandidate(**{**base_parent, field: " \t\n"})


def test_create_app_run_rejects_initial_node_without_completed_transition(tmp_path: Path) -> None:
    incomplete = SearchNode(node_id="seed", claim="missing transition triple")
    with pytest.raises(ValueError, match="completed transition"):
        app_driver.create_app_run(tmp_path / "run", _spec(), [incomplete])


def test_validate_adapter_output_rejects_blank_claim_and_missing_transition() -> None:
    parent = completed_node(node_id="parent", claim="parent claim")
    with pytest.raises(ValueError, match="claim must be non-empty"):
        validate_adapter_output(
            parent,
            child_count=1,
            raw_output={
                "nodes": [
                    {
                        "node_id": "c1",
                        "claim": "   ",
                        "parent_ids": ["parent"],
                        "retrospective_method": "direct check",
                        "epistemic_change_kind": "sharper_unknown",
                        "epistemic_change": "exposed a missing premise",
                    }
                ]
            },
        )
    with pytest.raises(ValueError, match="completed transition"):
        validate_adapter_output(
            parent,
            child_count=1,
            raw_output={"nodes": [{"node_id": "c2", "claim": "valid", "parent_ids": ["parent"]}]},
        )


def test_commit_episode_result_defensively_rejects_bypassed_candidate() -> None:
    parent = completed_node(node_id="parent", claim="parent claim")
    graph = EpisodeGraph(nodes=[parent])
    request = build_executor_episode_request(
        graph,
        parent,
        run_id="r1",
        iteration=1,
        max_returned_children=1,
        objective="expand parent",
    )
    bypassed = ExecutorNodeCandidate.model_construct(
        node_id="child-bypass",
        node_type="candidate",
        claim="valid child claim",
        rationale="derived step",
        assumptions=["a1"],
        evidence=[],
        risks=["r1"],
        parent_ids=["parent"],
        coverage_ids=[],
        confidence=0.5,
        retrospective_method="   ",
        epistemic_change_kind="sharper_unknown",
        epistemic_change="narrowed risk",
        status="frontier",
    )
    output = ExecutorEpisodeOutput.model_construct(
        nodes=[bypassed],
        episode_summary="",
        unresolved_questions=[],
        epistemic_contributions=None,
    )
    result = EpisodeResult(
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
            transport_name="test",
            profile="native-autonomous",
        ),
        output_hash=compute_output_hash(output, request.output_schema_version),
        schema_version=request.output_schema_version,
    )
    outcome = commit_episode_result(graph, request, result)
    assert not outcome.accepted
    reason = outcome.rejection_reason or ""
    assert "retrospective_method" in reason or "completed transition" in reason


def test_executor_request_injects_and_deduplicates_node_generation_requirements() -> None:
    parent = completed_node(node_id="parent", claim="parent claim")
    graph = EpisodeGraph(nodes=[parent])
    first = build_executor_episode_request(
        graph,
        parent,
        run_id="r1",
        iteration=1,
        max_returned_children=1,
        objective="expand parent",
    )
    for requirement in EXECUTOR_NODE_GENERATION_REQUIREMENTS:
        assert requirement in first.coverage_requirements

    retried = build_executor_episode_request(
        graph,
        parent,
        run_id="r1",
        iteration=1,
        max_returned_children=1,
        objective="expand parent",
        coverage_requirements=list(first.coverage_requirements),
    )
    assert retried.coverage_requirements == first.coverage_requirements
    assert len(retried.coverage_requirements) == len(set(retried.coverage_requirements))


def test_seed_frontier_is_problem_grounded_sufficient_and_non_colliding() -> None:
    spec = _spec()
    nodes, audit = seed_frontier(spec)
    assert audit == {
        "seed_coordinate": "completed_method_epistemic_transition",
        "seed_count": len(nodes),
    }
    assert len({node.rationale for node in nodes}) == len(nodes)
    packaged_keys = {canonical_transition_text(cell) for cell in packaged_reference_nodes()}
    for node in nodes:
        assert all(constraint in node.assumptions for constraint in spec.constraints)
        assert node.risks
        assert audit_node_content_sufficiency(node) == []
        key = canonical_transition_text(node)
        assert key not in packaged_keys
        assert spec.problem not in key
        assert spec.goal not in key


def test_audit_node_content_sufficiency_flags_hollow_nodes() -> None:
    hollow = SearchNode(
        node_id="hollow",
        claim="same text",
        rationale="   ",
        retrospective_method="fixture method for hollow",
        epistemic_change_kind="new_understanding",
        epistemic_change="same text",
    )
    issues = audit_node_content_sufficiency(hollow)
    codes = {item.split(":", 1)[0] for item in issues}
    assert {
        "missing_rationale",
        "placeholder_retrospective_method",
        "epistemic_change_copies_claim",
        "ungrounded_new_understanding",
    }.issubset(codes)

    good = completed_node(
        node_id="good",
        claim="Rank obstruction rules out cyclic shift for odd dimension.",
        rationale="Evaluated the determinant constraint for odd d and obtained a sign contradiction.",
        assumptions=["finite odd dimension"],
        risks=["does not cover even dimension"],
        retrospective_method="small-dimension determinant obstruction check",
        epistemic_change_kind="new_understanding",
        epistemic_change="Ruled out odd-dimensional cyclic-shift candidates via a determinant sign contradiction.",
    )
    assert audit_node_content_sufficiency(good) == []


def test_progress_controller_pins_atlas_roots_across_equivalent_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    initial = [
        completed_node(
            node_id="seed-a",
            claim="route A",
            retrospective_method="seed-a method",
            epistemic_change_kind="sharper_unknown",
            epistemic_change="seed-a isolated premise",
        ),
        completed_node(
            node_id="seed-b",
            claim="route B",
            retrospective_method="seed-b method",
            epistemic_change_kind="sharper_unknown",
            epistemic_change="seed-b isolated premise",
        ),
    ]
    child = completed_node(
        node_id="child-1",
        claim="route A continuation",
        parent_ids=["seed-a"],
        retrospective_method="child-1 distinct method",
        epistemic_change_kind="new_understanding",
        epistemic_change="child-1 changed structure",
    )
    state = app_driver.create_app_run(tmp_path / "run", _spec(), initial)
    # Simulate an equivalent merge clearing internal parents so child becomes parent_ids=[]
    nodes = [state.nodes[0].model_copy(deep=True), child.model_copy(deep=True)]
    revs = {"seed-a": 0, "child-1": 0}
    apply_relation_equivalent_merge(
        nodes,
        revs,
        source_node_ids=["seed-a", "child-1"],
        relation_record_id="rel-1",
        applied_graph_revision=1,
        applied_at="2026-09-01T00:00:00+00:00",
    )
    merged_root = next(n for n in nodes if n.node_id == "child-1")
    assert merged_root.parent_ids == []

    captured: dict[str, object] = {}

    class Stop(RuntimeError):
        pass

    def spy_estimate(arg_nodes, cache=None, provider=None, **kwargs):
        captured["reference_roots"] = kwargs.get("reference_roots")
        raise Stop

    monkeypatch.setattr(app_driver, "estimate_frontier_kde_state", spy_estimate)
    state.nodes = [merged_root, state.nodes[1].model_copy(deep=True)]
    with pytest.raises(Stop):
        app_driver._progress_controller(
            tmp_path / "run",
            state,
            embedding_provider=HashEmbeddingProvider(dim=8),
        )
    roots = captured["reference_roots"]
    assert isinstance(roots, list)
    assert [n.node_id for n in roots] == ["seed-a", "seed-b"]


def test_prompts_skill_examples_and_dead_code_cleanup() -> None:
    assert "judge" not in PROMPT_FILES
    assert set(PROMPT_FILES) == {"executor", "relation"}

    executor_prompt = build_cached_subagent_prompt("executor", {"parent": {"node_id": "p"}})
    for token in (
        "retrospective_method",
        "epistemic_change_kind",
        "epistemic_change",
        "No evidence ratcheting",
    ):
        assert token in executor_prompt

    for relative in (
        "SKILL.md",
        "prompts/DTE_STATIC_PREFIX.md",
        "prompts/executor_subagent.md",
        "prompts/strategy_generator.md",
        "docs/CODEX_APP_WORKFLOW.md",
        "hooks/dte_prompt_guard.py",
        "hooks/README.md",
    ):
        text = (ROOT / relative).read_text(encoding="utf-8")
        for forbidden in (
            "prompts/judge_oracle.md",
            "--judge-command",
            "mock_judge_adapter.py",
            "codex_judge_adapter.py",
            "dte_guard.py judge",
            "role=judge",
        ):
            assert forbidden not in text, f"{forbidden!r} found in {relative}"

    for rel in (
        "examples/frontier_nodes.json",
        "examples/executor_parent.json",
        "examples/executor_output.json",
        "examples/subagent_transcripts/executor_call.json",
    ):
        data = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        if isinstance(data, list):
            nodes = [SearchNode.model_validate(item) for item in data]
        elif "nodes" in data:
            nodes = [SearchNode.model_validate(item) for item in data["nodes"]]
        elif "subagent_response" in data:
            nodes = [
                SearchNode.model_validate(data["dynamic_payload"]["parent"]),
                *[SearchNode.model_validate(item) for item in data["subagent_response"]["nodes"]],
            ]
        else:
            nodes = [SearchNode.model_validate(data)]
        for node in nodes:
            assert audit_node_content_sufficiency(node) == [], f"{rel}: {node.node_id}"

    assert not (ROOT / "src" / "dte_nextgen").exists()
    assert not (ROOT / "scripts" / "remove_generic_judge_phase1.py").exists()
    assert not (ROOT / "scripts" / "remove_generic_judge_phase2.py").exists()
    assert not (ROOT / "examples" / "judge_output.json").exists()
    assert not (ROOT / "prompts" / "executor.md").exists()
    assert (ROOT / "src" / "dte_backend" / "app_state_validation.py").is_file()
