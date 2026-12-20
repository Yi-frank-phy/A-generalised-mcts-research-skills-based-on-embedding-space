"""Typed data models for the DTE skill backend.

These models are intentionally small and explicit. They are the machine-facing
contract between Codex/Kimi/OpenClaw executor episodes and the DTE controller.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any, Literal
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator


class DTEBaseModel(BaseModel):
    """Strict base model for DTE machine-facing contracts."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class CompletedTransitionSnapshot(DTEBaseModel):
    """Immutable completed-transition triple captured at commit time."""

    retrospective_method: str = Field(min_length=1)
    epistemic_change_kind: Literal[
        "new_understanding",
        "sharper_unknown",
        "no_material_change",
    ]
    epistemic_change: str = Field(min_length=1)


def stable_execution_transition_id(
    *,
    run_id: str | None,
    episode_id: str | None,
    parent_node_id: str,
    child_node_id: str,
) -> str:
    """Return a deterministic execution-transition record ID."""

    digest = hashlib.sha256(
        "\x1f".join([run_id or "", episode_id or "", parent_node_id, child_node_id]).encode("utf-8")
    ).hexdigest()
    return f"exectrans-{digest[:24]}"


class ExecutionTransitionRecord(DTEBaseModel):
    """Committed parent-to-child execution transition for history/feedback."""

    schema_version: Literal["dte-execution-transition.v1"] = "dte-execution-transition.v1"
    transition_id: str = Field(min_length=1)
    run_id: str | None = None
    episode_id: str | None = None
    attempt_id: str | None = None
    output_hash: str | None = None
    graph_revision_before: int | None = Field(default=None, ge=0)
    graph_revision_after: int | None = Field(default=None, ge=0)
    parent_node_id: str = Field(min_length=1)
    child_node_id: str = Field(min_length=1)
    parent_transition: CompletedTransitionSnapshot
    child_transition: CompletedTransitionSnapshot
    provenance_status: Literal[
        "committed_execution",
        "legacy_inferred_unverified",
    ] = "committed_execution"
    committed_at: str | None = None


class BudgetSpec(DTEBaseModel):
    """Hard budget limits for one DTE run."""

    max_committed_search_nodes: int = Field(default=20, ge=1, le=100)
    max_iterations: int = Field(default=10, ge=1, le=20)
    allocation_mass_per_iteration: int = Field(default=3, ge=1, le=50)
    max_children_per_iteration: int = Field(default=5, ge=1, le=50)
    max_relation_pairs_per_episode: int = Field(default=3, ge=1, le=20)
    max_relation_enrichment_pairs: int = Field(default=3, ge=0, le=100)
    max_research_iterations: int = Field(default=1, ge=0, le=5)
    min_iterations_before_synthesis: int = Field(default=2, ge=1, le=20)
    entropy_change_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    entropy_plateau_confirmations: int = Field(default=2, ge=1, le=10)
    continuation_policy: Literal[
        "legacy_entropy_v1",
        "bounded_node_yield_v1",
    ] = "bounded_node_yield_v1"
    allocation_policy: Literal[
        "one_action_boltzmann_v1",
        "batch_quota_compat_v1",
    ] = "one_action_boltzmann_v1"
    t_max: float = Field(default=1.0, gt=0.0, le=10.0)
    controller_graph_k: int = Field(default=2, ge=1, le=32)
    volume_bandwidth: float = Field(default=1.0, gt=0.0)

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_allocation_mass(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        values = dict(data)
        legacy_name = "total_child_budget"
        canonical_name = "allocation_mass_per_iteration"
        if legacy_name not in values:
            return values
        if canonical_name in values and values[canonical_name] != values[legacy_name]:
            raise ValueError(
                "total_child_budget conflicts with allocation_mass_per_iteration; "
                "provide equal values or only the canonical field"
            )
        values.setdefault(canonical_name, values[legacy_name])
        del values[legacy_name]
        return values


class OperatorPolicy(DTEBaseModel):
    """Narrow delegation policy for privileged controller commands."""

    main_agent_may_request_synthesis: bool = True


class CoverageObligation(DTEBaseModel):
    """Structured, domain-neutral synthesis coverage required by a run."""

    coverage_id: str = Field(min_length=1)
    description: str = ""
    required: bool = True


class DTERunSpec(DTEBaseModel):
    """Top-level run specification."""

    problem: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    constraints: list[str] = Field(default_factory=list)
    mode: Literal["mandatory_frontier"] = "mandatory_frontier"
    budget: BudgetSpec = Field(default_factory=BudgetSpec)
    operator_policy: OperatorPolicy = Field(default_factory=OperatorPolicy)
    allow_self_organized_executor: bool = True
    require_final_synthesis: bool = True
    embedding_provider: Literal["hash", "gemini-embedding-2"] = "hash"
    embedding_dimension: int = Field(default=3072, ge=8, le=3072)
    coverage_obligations: list[CoverageObligation] = Field(default_factory=list)
    material_provenance_policy: Literal[
        "terminal_disclosure",
        "strict_repair",
    ] = "terminal_disclosure"
    role_isolation_mode: Literal[
        "strict_fresh_context",
        "shared_context_single_agent",
        "legacy_unverified",
    ] = "legacy_unverified"

    @model_validator(mode="after")
    def validate_coverage_obligations(self) -> "DTERunSpec":
        coverage_ids = [item.coverage_id for item in self.coverage_obligations]
        if len(coverage_ids) != len(set(coverage_ids)):
            raise ValueError("coverage obligation IDs must be unique")
        return self


class SearchNode(DTEBaseModel):
    """A node in the DTE search graph/frontier."""

    node_id: str
    node_type: Literal[
        "candidate",
        "evidence",
        "counterexample",
        "merge",
        "synthesis",
    ] = "candidate"
    claim: str = Field(min_length=1)
    rationale: str = Field(default="")
    assumptions: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    parent_ids: list[str] = Field(default_factory=list)
    coverage_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    # New-line canonical completed-transition state. Optional at the persistence
    # model boundary for legacy artifact readability; the new controller fails
    # closed whenever an active node lacks a complete triple.
    retrospective_method: str | None = None
    epistemic_change_kind: Literal[
        "new_understanding",
        "sharper_unknown",
        "no_material_change",
    ] | None = None
    epistemic_change: str | None = None

    local_embedding: list[float] | None = None

    score: float | None = Field(default=None, ge=0.0, le=1.0)
    density: float | None = None
    uncertainty: float | None = Field(default=None, ge=0.0)
    ucb_score: float | None = None
    expansion_budget: int = Field(default=0, ge=0)
    # Controller-owned execution provenance; never accepted from executors.
    executed_parent_id: str | None = None
    execution_parent_recorded: bool = False
    status: Literal["frontier", "closed", "archived", "merged", "synthesis"] = "frontier"


class AllocationResult(DTEBaseModel):
    node_id: str
    score: float
    uncertainty: float
    ucb_score: float
    expansion_budget: int


class ExpansionRequest(DTEBaseModel):
    parent: SearchNode
    child_count: int = Field(ge=1, le=50, validation_alias=AliasChoices("child_count", "count"))
    iteration: int = Field(ge=1)
    spec: DTERunSpec | None = None


class MergeProposal(DTEBaseModel):
    merge_type: Literal["equivalent_merge", "complementary_merge", "conflict_merge"]
    source_node_ids: list[str] = Field(min_length=2)
    target_node_id: str | None = None
    rationale: str
    merged_node: SearchNode | None = None
    absorbed_node_ids: list[str] = Field(default_factory=list)


class SynthesisControlRequest(DTEBaseModel):
    action: Literal["force_synthesis_after_current_task"]
    requested_by: Literal["user", "main_agent"]
    reason: str = Field(min_length=1)
    scope: Literal["all", "node_ids"] = "all"
    node_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_scope(self) -> "SynthesisControlRequest":
        if self.scope == "node_ids" and not self.node_ids:
            raise ValueError("scope='node_ids' requires at least one node_id")
        if self.scope == "all" and self.node_ids:
            raise ValueError("scope='all' must not include node_ids")
        return self


class ForcedSynthesisRecord(DTEBaseModel):
    stop_reason: Literal["user_interrupted_for_synthesis", "main_agent_requested_synthesis"]
    requested_by: Literal["user", "main_agent"]
    reason: str
    scope: Literal["all", "node_ids"]
    node_ids: list[str] = Field(default_factory=list)
    left_unexplored_node_ids: list[str] = Field(default_factory=list)
    control_path: str | None = None
