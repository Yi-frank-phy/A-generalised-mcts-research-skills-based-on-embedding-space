"""Persistent backend protocol driven by the current Codex App main agent.

This module never launches Codex. It grants bounded logical episodes, persists
attempt lifecycle, accepts a complete structured result, and commits only
through :func:`commit_episode_result`.
"""

from __future__ import annotations

import json
import hashlib
import hmac
import math
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field, model_validator

from .control import authorize_synthesis_control
from .continuation import (
    ContinuationGateRecord,
    count_committed_search_nodes,
    epistemic_record_ids,
    evaluate_continuation_gate,
    expected_continuation_decision,
    remaining_search_node_slots,
)
from .embedding import EmbeddingProvider, get_embedding_provider
from .entropy import evaluate_entropy_state
from .epistemic_commit import EpistemicReferenceContext
from .epistemic_models import (
    EpistemicLedgerV1,
    stable_epistemic_id,
)
from .episode_adapter import build_executor_episode_request, build_relation_episode_request
from .episode_commit import CONTROLLER_OWNED_FIELDS, EpisodeGraph, commit_episode_result
from .episode_models import CommitOutcome, EpisodeRequest, EpisodeResult, ExecutorEpisodeOutput, RoleIsolationAttestation, RuntimeLimits, bind_role_execution_contract, canonical_json_bytes, compute_role_context_manifest_hash, compute_output_hash
from .file_cache import FileDTECache
from .math_engine import (
    allocate_frontier,
    allocate_one_action_frontier,
    boltzmann_probabilities,
    calculate_ucb,
    derive_selection_quantile,
)
from .merge import (
    resolve_merge_aliases,
    validate_merge_application_relation_provenance,
)
from .models import (
    CompletedTransitionSnapshot,
    DTEBaseModel,
    DTERunSpec,
    ExecutionTransitionRecord,
    SearchNode,
    SynthesisControlRequest,
    stable_execution_transition_id,
)
from .novelty import estimate_frontier_kde_state
from .transition_state import snapshot_completed_transition
from .relation_candidates import (
    expected_relation_candidate_id,
    generate_blocking_relation_obligations,
    generate_relation_enrichment_candidates,
    refresh_relation_candidates,
    relation_record_covers_candidate,
    select_node_disjoint_relation_batch,
)
from .relation_models import (
    MergeApplicationRecord,
    ProvisionalSynthesisSelection,
    RelationCandidate,
    RelationEpisodeOutput,
    RelationRecord,
    SynthesisReadinessRecord,
    UnselectedNodeDisposition,
    stable_relation_id,
)
from .relation_readiness import evaluate_synthesis_readiness
from .synthesis import select_provisional_synthesis_nodes
from .telemetry import EpisodeEventLog
from .app_state_validation import (
    _validate_initial_nodes,
    _validate_loaded_state,
    _validate_persisted_epistemic_ledger,
    _validate_terminal_intent_provenance,
)


AttemptStatus = Literal[
    "granted",
    "in_progress",
    "completed_uncommitted",
    "committed",
    "rejected",
    "failed",
    "cancelled",
    "expired",
    "superseded",
]
ControllerAction = Literal[
    "episode_required",
    "continue_controller",
    "await_operator_decision",
    "ready_for_synthesis",
    "run_complete",
    "run_cancelled",
]


class ExecutionContract(DTEBaseModel):
    """Versioned authority boundary for persistent App-run mutations."""

    mode: Literal["hook_enforced_v1", "direct_legacy"] = "direct_legacy"
    enforcement_session_id: str | None = None
    activation_source: Literal["explicit", "main_agent"] | None = None
    manifest_identity_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    driver_protocol_version: str | None = None
    capability_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    skill_bundle_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    hook_content_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_enforced_fields(self) -> "ExecutionContract":
        required = (
            self.enforcement_session_id,
            self.activation_source,
            self.manifest_identity_hash,
            self.driver_protocol_version,
            self.capability_hash,
        )
        bundle_fields = (self.skill_bundle_hash, self.hook_content_hash)
        if any(value is None for value in bundle_fields) and any(
            value is not None for value in bundle_fields
        ):
            raise ValueError("execution contract bundle and hook hashes must be paired")
        if self.mode == "hook_enforced_v1" and any(value is None for value in required):
            raise ValueError("hook_enforced_v1 requires a complete execution contract")
        if self.mode == "direct_legacy" and any(
            value is not None for value in (*required, *bundle_fields)
        ):
            raise ValueError("direct_legacy cannot carry hook enforcement authority")
        return self


class DriverExecutionContext(DTEBaseModel):
    """Single-use proof presented by the deterministic hook driver."""

    session_id: str
    manifest_identity_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    capability: str = Field(min_length=32)


class RoleSessionRecord(DTEBaseModel):
    episode_id: str
    attempt_id: str
    role: Literal["executor", "seed", "relation", "synthesis"]
    isolation_mode: Literal[
        "strict_fresh_context",
        "shared_context_single_agent",
        "legacy_unverified",
    ]
    role_session_id: str | None = None
    context_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    context_manifest_version: str
    isolation_attestation_source: str
    isolation_verified: bool


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime | None = None) -> str:
    return (value or _now()).isoformat()


def _parse_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid persisted timestamp: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"persisted timestamp must include a UTC offset: {value!r}")
    return parsed


def _validate_artifact_component(value: str, label: str) -> None:
    """Reject persisted identities which could be interpreted as filesystem paths."""

    if (
        not value.strip()
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or ":" in value
        or "\x00" in value
        or Path(value).is_absolute()
        or Path(value).name != value
    ):
        raise ValueError(f"unsafe {label} for attempt artifact path")


def _episode_request_hash(request: EpisodeRequest) -> str:
    return hashlib.sha256(canonical_json_bytes(request)).hexdigest()


def _run_spec_hash(spec: DTERunSpec) -> str:
    return hashlib.sha256(canonical_json_bytes(spec)).hexdigest()


def _initial_nodes_hash(nodes: list[SearchNode]) -> str:
    payload = [node.model_dump(mode="json") for node in nodes]
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


class EpisodeAttemptRecord(DTEBaseModel):
    attempt_id: str
    attempt_number: int = Field(ge=1)
    status: AttemptStatus
    request: EpisodeRequest
    request_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    granted_at: str
    deadline_at: str | None = None
    submitted_at: str | None = None
    result_hash: str | None = None
    committed_result: EpisodeResult | None = None
    commit_outcome: CommitOutcome | None = None
    failure_reason: str | None = None
    superseded_from_status: AttemptStatus | None = None
    retry_exhaustion_released: bool = False
    canonical_node_id_map: dict[str, str] = Field(default_factory=dict)
    repair_count: int = Field(default=0, ge=0)
    repair_diagnostics: list[str] = Field(default_factory=list)


class EpisodeLifecycleRecord(DTEBaseModel):
    episode_id: str
    run_id: str
    role: Literal["executor", "seed", "relation", "synthesis"]
    attempts: list[EpisodeAttemptRecord]
    committed_attempt_id: str | None = None


class PendingTelemetryEvent(DTEBaseModel):
    """A committed fact waiting to be idempotently appended to telemetry."""

    event_id: str
    event_type: str
    fields: dict[str, Any]


class TerminalRecord(DTEBaseModel):
    """Immutable audit record for the first controller terminal transition."""

    action: Literal["ready_for_synthesis", "run_complete"]
    source: Literal[
        "authorized_synthesis",
        "max_iterations",
        "max_search_nodes",
        "continuation_gate",
        "controller_stop",
    ]
    reason: str
    graph_revision: int = Field(ge=0)
    controller_iteration: int = Field(ge=0)
    committed_at: str
    completeness: Literal["complete", "degraded"] = "complete"
    degradation_reason_codes: list[str] = Field(default_factory=list)
    unresolved_coverage_ids: list[str] = Field(default_factory=list)
    provenance_incomplete_node_ids: list[str] = Field(default_factory=list)


class RunCancellationRecord(DTEBaseModel):
    """Immutable audit record for an explicitly cancelled run."""

    reason: str = Field(min_length=1)
    requested_by: Literal["user", "main_agent"]
    graph_revision: int = Field(ge=0)
    cancelled_at: str


class ControllerIterationRecord(DTEBaseModel):
    """Durable proof that one deterministic allocation transition occurred."""

    iteration: int = Field(ge=1)
    input_graph_revision: int = Field(ge=0)
    output_graph_revision: int = Field(ge=1)
    frontier_node_ids: list[str]
    node_revisions_before: dict[str, int]
    allocations: dict[str, int]
    ucb_scores: dict[str, float]
    # Compatibility name: on `new` these are canonical completed-transition
    # embeddings captured for replay, not SearchNode.local_embedding semantic vectors.
    local_embeddings: dict[str, list[float]]
    densities: dict[str, float]
    uncertainties: dict[str, float]
    spatial_entropy: float
    entropy_delta: float | None = Field(default=None, ge=0.0)
    normalized_temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    plateau_signal: bool = False
    consecutive_plateau_count: int = Field(default=0, ge=0)
    effective_child_cap: int | None = Field(default=None, ge=0)
    atlas_identity: str | None = None
    allocation_policy: Literal["one_action_boltzmann_v1", "batch_quota_compat_v1"] | None = None
    values: dict[str, float] = Field(default_factory=dict)
    realized_returns: dict[str, float] = Field(default_factory=dict)
    effective_temperature: float | None = Field(default=None, ge=0.0)
    selection_probabilities: dict[str, float] = Field(default_factory=dict)
    selection_quantile: float | None = Field(default=None, ge=0.0, lt=1.0)
    selection_quantile_source: Literal["explicit", "deterministic_hash_v1"] | None = None
    selected_parent_node_id: str | None = None


class AppRunState(DTEBaseModel):
    state_schema_version: Literal["app-run-state.v3"] = "app-run-state.v3"
    legacy_provenance_compatibility: bool = False
    run_id: str
    execution_contract: ExecutionContract = Field(default_factory=ExecutionContract)
    spec: DTERunSpec
    spec_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    initial_nodes: list[SearchNode]
    initial_nodes_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    nodes: list[SearchNode]
    graph_revision: int = Field(ge=0)
    node_revisions: dict[str, int]
    episodes: list[EpisodeLifecycleRecord] = Field(default_factory=list)
    active_episode_id: str | None = None
    active_attempt_id: str | None = None
    controller_action: ControllerAction = "continue_controller"
    synthesis_request: SynthesisControlRequest | None = None
    controller_iteration: int = Field(default=0, ge=0)
    controller_iteration_records: list[ControllerIterationRecord] = Field(
        default_factory=list
    )
    continuation_gate_records: list[ContinuationGateRecord] = Field(
        default_factory=list
    )
    role_session_registry: list[RoleSessionRecord] = Field(default_factory=list)
    correlated_error_risk: bool = False
    hook_trigger_source: str | None = None
    hook_invocation_key: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    replay_of_run_id: str | None = None
    source_episode_result_hashes: list[str] = Field(default_factory=list)
    model_execution_disposition: Literal["reused", "rerun", "unknown"] | None = None
    previous_spatial_entropy: float | None = None
    relation_candidates: list[RelationCandidate] = Field(default_factory=list)
    relation_ledger: list[RelationRecord] = Field(default_factory=list)
    merge_applications: list[MergeApplicationRecord] = Field(default_factory=list)
    execution_transitions: list[ExecutionTransitionRecord] = Field(default_factory=list)
    epistemic_ledger: EpistemicLedgerV1 = Field(default_factory=EpistemicLedgerV1)
    provisional_synthesis_selection: ProvisionalSynthesisSelection | None = None
    unselected_node_dispositions: list[UnselectedNodeDisposition] = Field(
        default_factory=list
    )
    provenance_incomplete_node_ids: list[str] = Field(default_factory=list)
    provenance_repair_attempted_node_ids: list[str] = Field(default_factory=list)
    provenance_repair_exhausted_node_ids: list[str] = Field(default_factory=list)
    synthesis_readiness: SynthesisReadinessRecord | None = None
    relation_readiness_status: Literal["not_evaluated", "evaluated", "legacy_unchecked"] = "not_evaluated"
    pending_terminal_action: Literal["ready_for_synthesis", "run_complete"] | None = None
    pending_terminal_reason: str | None = None
    pending_terminal_source: Literal[
        "authorized_synthesis",
        "max_iterations",
        "max_search_nodes",
        "continuation_gate",
        "controller_stop",
    ] | None = None
    pending_terminal_gate_evaluated: bool = False
    terminal_record: TerminalRecord | None = None
    run_cancellation: RunCancellationRecord | None = None
    pending_telemetry_events: list[PendingTelemetryEvent] = Field(default_factory=list)
    created_at: str
    updated_at: str

    def graph(self) -> EpisodeGraph:
        return EpisodeGraph(
            nodes=[node.model_copy(deep=True) for node in self.nodes],
            revision=self.graph_revision,
            node_revisions=dict(self.node_revisions),
            relation_candidates=[item.model_copy(deep=True) for item in self.relation_candidates],
            relation_ledger=[item.model_copy(deep=True) for item in self.relation_ledger],
            merge_applications=[item.model_copy(deep=True) for item in self.merge_applications],
            execution_transitions=[item.model_copy(deep=True) for item in self.execution_transitions],
            epistemic_ledger=self.epistemic_ledger.model_copy(deep=True),
        )

    def replace_graph(self, graph: EpisodeGraph) -> None:
        self.nodes = [node.model_copy(deep=True) for node in graph.nodes]
        self.graph_revision = graph.revision
        self.node_revisions = dict(graph.node_revisions)
        self.relation_candidates = [item.model_copy(deep=True) for item in graph.relation_candidates]
        self.relation_ledger = [item.model_copy(deep=True) for item in graph.relation_ledger]
        self.merge_applications = [item.model_copy(deep=True) for item in graph.merge_applications]
        self.execution_transitions = [item.model_copy(deep=True) for item in graph.execution_transitions]
        self.epistemic_ledger = graph.epistemic_ledger.model_copy(deep=True)


class NextEpisodeOutcome(DTEBaseModel):
    run_id: str
    controller_action: ControllerAction
    request: EpisodeRequest | None = None
    resumed_existing_attempt: bool = False
    reason: str | None = None


class SubmitEpisodeOutcome(DTEBaseModel):
    run_id: str
    episode_id: str
    attempt_id: str
    commit_outcome: CommitOutcome
    next_controller_action: ControllerAction
    repair_required: bool = False
    repair_exhausted: bool = False
    repair_count: int = Field(default=0, ge=0)


class TransitionOutcome(DTEBaseModel):
    run_id: str
    episode_id: str
    attempt_id: str
    status: AttemptStatus
    controller_action: ControllerAction
    request: EpisodeRequest | None = None
    reason: str | None = None


def _state_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / "app_run_state.json"


def _event_log(run_dir: str | Path) -> EpisodeEventLog:
    return EpisodeEventLog(Path(run_dir) / "episode_events.jsonl")


def _app_cache_path(run_dir: str | Path) -> Path:
    """Stable run-scoped cache artifact; it is not part of graph state."""

    return Path(run_dir) / "dte_cache.json"


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _capability_hash(capability: str) -> str:
    return hashlib.sha256(capability.encode("utf-8")).hexdigest()


def _authorize_mutation(
    state: AppRunState,
    execution_context: DriverExecutionContext | None,
) -> None:
    """Reject direct mutation of a hook-enforced run before any state change."""

    contract = state.execution_contract
    if contract.mode == "direct_legacy":
        return
    if execution_context is None:
        raise PermissionError(
            "hook_enforced_v1 run requires the deterministic hook-driver boundary"
        )
    context = DriverExecutionContext.model_validate(
        execution_context.model_dump(mode="json")
    )
    if not hmac.compare_digest(
        context.session_id,
        contract.enforcement_session_id or "",
    ):
        raise PermissionError("driver session does not own this enforced run")
    if not hmac.compare_digest(
        context.manifest_identity_hash,
        contract.manifest_identity_hash or "",
    ):
        raise PermissionError("driver manifest identity does not match the enforced run")
    if not hmac.compare_digest(
        _capability_hash(context.capability),
        contract.capability_hash or "",
    ):
        raise PermissionError("driver capability is missing, stale, or invalid")
    object.__setattr__(state, "_driver_capability_proof", context.capability)


class _BufferedEpisodeEvents:
    """Collect commit-boundary events until authoritative state is durable."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def emit(self, event_type: str, **fields: Any) -> None:
        self.events.append((event_type, dict(fields)))


def _queue_event(state: AppRunState, event_type: str, **fields: Any) -> None:
    state.pending_telemetry_events.append(
        PendingTelemetryEvent(
            event_id=str(uuid.uuid4()),
            event_type=event_type,
            fields=dict(fields),
        )
    )


def _queue_buffered_events(state: AppRunState, buffered: _BufferedEpisodeEvents) -> None:
    for event_type, fields in buffered.events:
        _queue_event(state, event_type, **fields)


def _emit_best_effort(log: EpisodeEventLog, event_type: str, **fields: Any) -> None:
    try:
        log.emit(event_type, **fields)
    except Exception:
        return


def _flush_pending_events(run_dir: str | Path, state: AppRunState) -> None:
    """Best-effort outbox flush with idempotent event IDs.

    The state containing the outbox has already been atomically installed. A
    telemetry or second state-write failure therefore cannot roll back or make
    the controller commit ambiguous; the durable outbox is retried on load.
    """

    if not state.pending_telemetry_events:
        return
    original = list(state.pending_telemetry_events)
    published_ids: set[str] = set()
    log = _event_log(run_dir)
    for event in original:
        try:
            log.emit(event.event_type, event_id=event.event_id, **event.fields)
        except Exception:
            break
        published_ids.add(event.event_id)
    if not published_ids:
        return
    state.pending_telemetry_events = [
        event for event in original if event.event_id not in published_ids
    ]
    try:
        _write_json_atomic(_state_path(run_dir), state.model_dump(mode="json"))
    except Exception:
        # Disk still contains the original outbox. Event IDs make replay safe.
        state.pending_telemetry_events = original


def _save_state(run_dir: str | Path, state: AppRunState) -> None:
    if state.execution_contract.mode == "hook_enforced_v1":
        proof = getattr(state, "_driver_capability_proof", None)
        if not isinstance(proof, str) or not hmac.compare_digest(
            _capability_hash(proof),
            state.execution_contract.capability_hash or "",
        ):
            raise PermissionError(
                "hook-enforced state persistence requires a validated driver capability"
            )
    state.updated_at = _iso()
    # Treat every persistence call as another machine-facing boundary.  This
    # catches invalid values introduced through assignment on nested Pydantic
    # instances before they can brick the next restart.
    canonical = AppRunState.model_validate(state.model_dump(mode="json"))
    _validate_loaded_state(canonical)
    _write_json_atomic(_state_path(run_dir), canonical.model_dump(mode="json"))
    try:
        _write_relation_artifacts(run_dir, canonical)
        _write_epistemic_artifact(run_dir, canonical)
    except Exception:
        # Relation and epistemic mirrors are derived from AppRunState and are
        # retried on the next save/load. They are never authoritative facts.
        pass
    _repair_attempt_artifacts(run_dir, canonical)
    _flush_pending_events(run_dir, canonical)
    # Keep the caller-visible object aligned with the durable outbox after a
    # successful or partially successful best-effort flush.
    state.pending_telemetry_events = [
        event.model_copy(deep=True) for event in canonical.pending_telemetry_events
    ]


def _write_relation_artifacts(run_dir: str | Path, state: AppRunState) -> None:
    relation_dir = Path(run_dir) / "relations"
    enrichment_committed = _relation_enrichment_pairs_committed(state)
    enrichment_remaining = max(
        0, state.spec.budget.max_relation_enrichment_pairs - enrichment_committed
    )
    _write_json_atomic(
        relation_dir / "candidates.json",
        {
            "schema_version": "relation-candidates.v2",
            "run_id": state.run_id,
            "blocking_candidate_count": sum(
                item.scheduling_class == "blocking" for item in state.relation_candidates
            ),
            "enrichment_candidate_count": sum(
                item.scheduling_class == "enrichment" for item in state.relation_candidates
            ),
            "candidates": [item.model_dump(mode="json") for item in state.relation_candidates],
        },
    )
    _write_json_atomic(
        relation_dir / "relation_ledger.json",
        {
            "schema_version": "relation-ledger.v2",
            "run_id": state.run_id,
            "enrichment_budget_limit": state.spec.budget.max_relation_enrichment_pairs,
            "enrichment_pairs_committed": enrichment_committed,
            "enrichment_pairs_remaining": enrichment_remaining,
            "records": [item.model_dump(mode="json") for item in state.relation_ledger],
            "merge_applications": [item.model_dump(mode="json") for item in state.merge_applications],
        },
    )
    _write_json_atomic(
        relation_dir / "synthesis_readiness.json",
        {
            "schema_version": "synthesis-readiness-artifact.v2",
            "run_id": state.run_id,
            "status": state.relation_readiness_status,
            "selection": (
                None
                if state.provisional_synthesis_selection is None
                else state.provisional_synthesis_selection.model_dump(mode="json")
            ),
            "readiness": (
                None if state.synthesis_readiness is None else state.synthesis_readiness.model_dump(mode="json")
            ),
        },
    )


def _write_epistemic_artifact(run_dir: str | Path, state: AppRunState) -> None:
    """Refresh the non-authoritative mirror from AppRunState."""

    _write_json_atomic(
        Path(run_dir) / "epistemic" / "ledger.json",
        {
            "schema_version": "dte-epistemic-ledger-mirror.v1",
            "run_id": state.run_id,
            "authoritative_source": "app_run_state.json#epistemic_ledger",
            "ledger": state.epistemic_ledger.model_dump(mode="json"),
        },
    )


def _relation_enrichment_pairs_committed(state: AppRunState) -> int:
    """Rebuild the run-level successful enrichment spend from durable ledger facts."""

    return len(
        {
            record.candidate_id
            for record in state.relation_ledger
            if record.scheduling_class == "enrichment"
        }
    )


def _upgrade_legacy_spec_budget(
    raw: dict[str, Any],
    raw_spec: dict[str, Any],
    *,
    error_message: str,
    include_material_provenance_policy: bool = False,
) -> None:
    raw_budget = raw_spec.get("budget")
    missing_material_policy = (
        include_material_provenance_policy
        and "material_provenance_policy" not in raw_spec
    )
    budget_is_dict = isinstance(raw_budget, dict)
    missing_max_nodes = budget_is_dict and "max_committed_search_nodes" not in raw_budget
    missing_allocation_policy = budget_is_dict and "allocation_policy" not in raw_budget
    needs_upgrade = (
        missing_material_policy
        or (include_material_provenance_policy and not budget_is_dict)
        or missing_max_nodes
        or missing_allocation_policy
    )
    if not needs_upgrade:
        return

    # Validate the immutable pre-upgrade spec before inserting compatibility defaults.
    old_hash = hashlib.sha256(canonical_json_bytes(raw_spec)).hexdigest()
    if raw.get("spec_hash") != old_hash:
        raise ValueError(error_message)

    if include_material_provenance_policy:
        raw_spec.setdefault("material_provenance_policy", "terminal_disclosure")
    if budget_is_dict:
        if missing_max_nodes:
            initial_count = sum(
                item.get("node_type") != "synthesis"
                for item in raw.get("initial_nodes", [])
                if isinstance(item, dict)
            )
            current_count = sum(
                item.get("node_type") != "synthesis"
                for item in raw.get("nodes", [])
                if isinstance(item, dict)
            )
            legacy_envelope = initial_count + (
                int(raw_budget.get("max_iterations", 2))
                * int(raw_budget.get("max_children_per_iteration", 5))
            )
            raw_budget["max_committed_search_nodes"] = min(
                100,
                max(1, current_count, legacy_envelope),
            )
            raw_budget["entropy_plateau_confirmations"] = 1
            raw_budget["continuation_policy"] = "legacy_entropy_v1"
        if missing_allocation_policy:
            raw_budget["allocation_policy"] = "batch_quota_compat_v1"
    raw["spec_hash"] = _run_spec_hash(DTERunSpec.model_validate(raw_spec))


def _legacy_transition_snapshot_dict(raw_node: Any) -> dict[str, Any] | None:
    if not isinstance(raw_node, Mapping):
        return None
    try:
        snapshot = CompletedTransitionSnapshot(
            retrospective_method=" ".join(
                str(raw_node.get("retrospective_method") or "").split()
            ),
            epistemic_change_kind=raw_node.get("epistemic_change_kind"),  # type: ignore[arg-type]
            epistemic_change=" ".join(
                str(raw_node.get("epistemic_change") or "").split()
            ),
        )
    except Exception:
        return None
    return snapshot.model_dump(mode="json")


def _backfill_execution_transitions_in_memory(raw: dict[str, Any]) -> None:
    """Deterministically reconstruct execution transitions in memory for legacy states."""

    if "execution_transitions" in raw:
        return
    run_id = raw.get("run_id")
    initial_nodes_by_id = {
        str(item["node_id"]): item
        for item in raw.get("initial_nodes", [])
        if isinstance(item, dict) and isinstance(item.get("node_id"), str)
    }
    raw_nodes_by_id = {
        str(item["node_id"]): item
        for item in raw.get("nodes", [])
        if isinstance(item, dict) and isinstance(item.get("node_id"), str)
    }
    transitions: list[dict[str, Any]] = []
    seen_transition_ids: set[str] = set()
    executed_parent_by_child: dict[str, str] = {}

    for episode in raw.get("episodes", []):
        if not isinstance(episode, dict) or episode.get("role") != "executor":
            continue
        committed_attempt_id = episode.get("committed_attempt_id")
        if not isinstance(committed_attempt_id, str) or not committed_attempt_id:
            continue
        attempt = next(
            (
                item
                for item in episode.get("attempts", [])
                if isinstance(item, dict)
                and item.get("attempt_id") == committed_attempt_id
                and item.get("status") == "committed"
            ),
            None,
        )
        if not isinstance(attempt, dict):
            continue
        request = attempt.get("request")
        result = attempt.get("committed_result")
        if not isinstance(request, dict) or not isinstance(result, dict):
            continue
        parent_id = request.get("parent_node_id")
        structured_output = result.get("structured_output")
        if not isinstance(parent_id, str) or not isinstance(structured_output, dict):
            continue
        executor_payload = request.get("executor_payload")
        parent_snapshot = (
            _legacy_transition_snapshot_dict(executor_payload.get("parent"))
            if isinstance(executor_payload, dict)
            else None
        )
        if parent_snapshot is None:
            parent_snapshot = _legacy_transition_snapshot_dict(
                initial_nodes_by_id.get(parent_id)
            )
        if parent_snapshot is None:
            parent_snapshot = _legacy_transition_snapshot_dict(
                raw_nodes_by_id.get(parent_id)
            )
        if parent_snapshot is None:
            continue
        episode_id = episode.get("episode_id")
        attempt_id = attempt.get("attempt_id")
        output_hash = attempt.get("result_hash") or result.get("output_hash")
        outcome = attempt.get("commit_outcome")
        rev_before = (
            outcome.get("graph_revision_before") if isinstance(outcome, dict) else None
        )
        rev_after = (
            outcome.get("graph_revision_after") if isinstance(outcome, dict) else None
        )
        for candidate in structured_output.get("nodes", []):
            if not isinstance(candidate, dict):
                continue
            child_id = candidate.get("node_id")
            if not isinstance(child_id, str) or not child_id:
                continue
            child_snapshot = _legacy_transition_snapshot_dict(candidate)
            if child_snapshot is None:
                continue
            transition_id = stable_execution_transition_id(
                run_id=run_id if isinstance(run_id, str) else None,
                episode_id=episode_id if isinstance(episode_id, str) else None,
                parent_node_id=parent_id,
                child_node_id=child_id,
            )
            if transition_id not in seen_transition_ids:
                seen_transition_ids.add(transition_id)
                transitions.append(
                    {
                        "schema_version": "dte-execution-transition.v1",
                        "transition_id": transition_id,
                        "run_id": run_id,
                        "episode_id": episode_id,
                        "attempt_id": attempt_id,
                        "output_hash": output_hash,
                        "graph_revision_before": rev_before,
                        "graph_revision_after": rev_after,
                        "parent_node_id": parent_id,
                        "child_node_id": child_id,
                        "parent_transition": parent_snapshot,
                        "child_transition": child_snapshot,
                        "provenance_status": "committed_execution",
                        "committed_at": attempt.get("submitted_at"),
                    }
                )
            executed_parent_by_child[child_id] = parent_id

    for node in raw.get("nodes", []):
        if not isinstance(node, dict):
            continue
        node_id = node.get("node_id")
        if not isinstance(node_id, str):
            continue
        if node_id in executed_parent_by_child:
            node["executed_parent_id"] = executed_parent_by_child[node_id]
            node["execution_parent_recorded"] = True
        elif node_id not in initial_nodes_by_id:
            child_snapshot = _legacy_transition_snapshot_dict(node)
            if child_snapshot is None:
                continue
            for parent_id in node.get("parent_ids", []):
                if not isinstance(parent_id, str):
                    continue
                parent_snapshot = _legacy_transition_snapshot_dict(
                    raw_nodes_by_id.get(parent_id)
                )
                if parent_snapshot is None:
                    continue
                transition_id = stable_execution_transition_id(
                    run_id=run_id if isinstance(run_id, str) else None,
                    episode_id=None,
                    parent_node_id=parent_id,
                    child_node_id=node_id,
                )
                if transition_id not in seen_transition_ids:
                    seen_transition_ids.add(transition_id)
                    transitions.append(
                        {
                            "schema_version": "dte-execution-transition.v1",
                            "transition_id": transition_id,
                            "run_id": run_id,
                            "episode_id": None,
                            "attempt_id": None,
                            "output_hash": None,
                            "graph_revision_before": None,
                            "graph_revision_after": None,
                            "parent_node_id": parent_id,
                            "child_node_id": node_id,
                            "parent_transition": parent_snapshot,
                            "child_transition": child_snapshot,
                            "provenance_status": "legacy_inferred_unverified",
                            "committed_at": None,
                        }
                    )
                    raw["legacy_provenance_compatibility"] = True

    raw["execution_transitions"] = transitions


def _upgrade_v2_state_payload(raw: dict[str, Any]) -> None:
    """Upgrade a hash-verified v2 payload without trusting inserted defaults."""

    if raw.get("state_schema_version") != "app-run-state.v2":
        return
    raw_spec = raw.get("spec")
    if not isinstance(raw_spec, dict):
        raise ValueError("persisted v2 App state lacks its RunSpec")
    _upgrade_legacy_spec_budget(
        raw,
        raw_spec,
        error_message="persisted v2 RunSpec disagrees with its immutable run hash",
        include_material_provenance_policy=True,
    )

    migrated_context_hashes: dict[tuple[str, str], str] = {}
    for episode in raw.get("episodes", []):
        if not isinstance(episode, dict):
            continue
        for attempt in episode.get("attempts", []):
            if not isinstance(attempt, dict):
                continue
            request = attempt.get("request")
            if not isinstance(request, dict):
                continue
            contract = request.get("role_execution_contract")
            needs_request_upgrade = (
                isinstance(contract, dict)
                and "fresh_context_required" not in contract
            )
            if not needs_request_upgrade:
                continue
            old_request_hash = hashlib.sha256(
                canonical_json_bytes(request)
            ).hexdigest()
            if attempt.get("request_hash") != old_request_hash:
                raise ValueError(
                    "persisted v2 episode request disagrees with its durable grant hash"
                )
            if isinstance(contract, dict):
                strict = contract.get("isolation_mode") == "strict_fresh_context"
                contract["fresh_context_required"] = strict
                contract["isolation_verified"] = False
                contract["isolation_attestation_source"] = "legacy_unverified"
            parsed_request = EpisodeRequest.model_validate(request)
            parsed_request.role_execution_contract.context_manifest_hash = (
                compute_role_context_manifest_hash(parsed_request)
            )
            migrated_request = parsed_request.model_dump(mode="json")
            attempt["request"] = migrated_request
            attempt["request_hash"] = _episode_request_hash(parsed_request)
            migrated_context_hashes[
                (str(episode.get("episode_id")), str(attempt.get("attempt_id")))
            ] = parsed_request.role_execution_contract.context_manifest_hash

    for record in raw.get("role_session_registry", []):
        if not isinstance(record, dict):
            continue
        identity = (str(record.get("episode_id")), str(record.get("attempt_id")))
        if identity in migrated_context_hashes:
            record["context_manifest_hash"] = migrated_context_hashes[identity]

    raw["state_schema_version"] = "app-run-state.v3"
    raw["legacy_provenance_compatibility"] = True


def _upgrade_initial_snapshot_in_memory(raw: dict[str, Any]) -> None:
    """Recognize the pre-execution-history snapshot only after validating its original bytes."""
    rows = raw.get("initial_nodes")
    if "execution_transitions" in raw or not isinstance(rows, list) or not rows:
        return
    history_fields = {"executed_parent_id", "execution_parent_recorded"}
    if any(not isinstance(row, dict) or history_fields.intersection(row) for row in rows):
        return
    old_digest = hashlib.sha256(canonical_json_bytes(rows)).hexdigest()
    if raw.get("initial_nodes_hash") != old_digest:
        raise ValueError("persisted initial node snapshot disagrees with its immutable hash")
    nodes = [SearchNode.model_validate(row) for row in rows]
    raw["initial_nodes_hash"] = _initial_nodes_hash(nodes)


def load_app_run(run_dir: str | Path) -> AppRunState:
    raw = json.loads(_state_path(run_dir).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        _upgrade_v2_state_payload(raw)
        raw_spec = raw.get("spec")
        if isinstance(raw_spec, dict):
            _upgrade_legacy_spec_budget(
                raw,
                raw_spec,
                error_message="persisted legacy RunSpec disagrees with its immutable run hash",
                include_material_provenance_policy=False,
            )
        _upgrade_initial_snapshot_in_memory(raw)
        _backfill_execution_transitions_in_memory(raw)
    state = AppRunState.model_validate(raw)
    _validate_loaded_state(state)
    _flush_pending_events(run_dir, state)
    try:
        _write_relation_artifacts(run_dir, state)
        _write_epistemic_artifact(run_dir, state)
    except Exception:
        pass
    _repair_attempt_artifacts(run_dir, state)
    return state



def create_app_run(
    run_dir: str | Path,
    spec: DTERunSpec,
    initial_nodes: list[SearchNode],
    *,
    run_id: str | None = None,
    execution_contract: ExecutionContract | None = None,
    creation_capability: str | None = None,
    hook_trigger_source: str | None = None,
    hook_invocation_key: str | None = None,
    replay_of_run_id: str | None = None,
    source_episode_result_hashes: list[str] | None = None,
    model_execution_disposition: Literal["reused", "rerun", "unknown"] | None = None,
) -> AppRunState:
    """Create committed state for an App-driven run without starting a runtime."""

    path = _state_path(run_dir)
    if path.exists():
        raise FileExistsError(f"App run already exists: {path}")
    validated_spec = DTERunSpec.model_validate(spec.model_dump(mode="json"))
    validated_initial_nodes = _validate_initial_nodes(initial_nodes)
    by_id = {node.node_id: node for node in validated_initial_nodes}
    coverage_cache: dict[str, set[str]] = {}

    def seed_coverage(node_id: str) -> set[str]:
        if node_id in coverage_cache:
            return coverage_cache[node_id]
        node = by_id[node_id]
        value = {
            *node.coverage_ids,
            f"seed:{node.node_id}",
            *(
                coverage_id
                for parent_id in node.parent_ids
                for coverage_id in seed_coverage(parent_id)
            ),
        }
        coverage_cache[node_id] = value
        return value

    for node in validated_initial_nodes:
        node.coverage_ids = sorted(seed_coverage(node.node_id))
    initial_search_node_count = count_committed_search_nodes(validated_initial_nodes)
    if initial_search_node_count > validated_spec.budget.max_committed_search_nodes:
        raise ValueError(
            "initial committed search nodes exceed max_committed_search_nodes"
        )
    graph = EpisodeGraph(nodes=validated_initial_nodes)
    created = _iso()
    state = AppRunState(
        run_id=run_id or str(uuid.uuid4()),
        execution_contract=(
            ExecutionContract()
            if execution_contract is None
            else ExecutionContract.model_validate(
                execution_contract.model_dump(mode="json")
            )
        ),
        spec=validated_spec,
        spec_hash=_run_spec_hash(validated_spec),
        initial_nodes=[node.model_copy(deep=True) for node in validated_initial_nodes],
        initial_nodes_hash=_initial_nodes_hash(validated_initial_nodes),
        nodes=graph.nodes,
        graph_revision=graph.revision,
        node_revisions=graph.node_revisions,
        controller_action="continue_controller",
        correlated_error_risk=(
            validated_spec.role_isolation_mode
            == "shared_context_single_agent"
        ),
        created_at=created,
        updated_at=created,
        hook_trigger_source=hook_trigger_source,
        hook_invocation_key=hook_invocation_key,
        replay_of_run_id=replay_of_run_id,
        source_episode_result_hashes=source_episode_result_hashes or [],
        model_execution_disposition=model_execution_disposition,
    )
    if state.execution_contract.mode == "hook_enforced_v1":
        if (
            creation_capability is None
            or _capability_hash(creation_capability)
            != state.execution_contract.capability_hash
        ):
            raise PermissionError(
                "hook-enforced run creation requires its initial driver capability"
            )
        object.__setattr__(state, "_driver_capability_proof", creation_capability)
    _queue_event(
        state,
        "run_created",
        run_id=state.run_id,
        status="created",
        input_graph_revision=state.graph_revision,
        usage_source="unavailable",
    )
    _save_state(run_dir, state)
    return state


def _find_episode(state: AppRunState, episode_id: str) -> EpisodeLifecycleRecord:
    episode = next((item for item in state.episodes if item.episode_id == episode_id), None)
    if episode is None:
        raise KeyError(f"unknown episode_id: {episode_id}")
    return episode


def _find_attempt(episode: EpisodeLifecycleRecord, attempt_id: str) -> EpisodeAttemptRecord:
    attempt = next((item for item in episode.attempts if item.attempt_id == attempt_id), None)
    if attempt is None:
        raise KeyError(f"unknown attempt_id: {attempt_id}")
    return attempt


def _active_attempt(state: AppRunState) -> tuple[EpisodeLifecycleRecord, EpisodeAttemptRecord] | None:
    if state.active_episode_id is None or state.active_attempt_id is None:
        return None
    episode = _find_episode(state, state.active_episode_id)
    return episode, _find_attempt(episode, state.active_attempt_id)


def _attempt_expired(
    attempt: EpisodeAttemptRecord,
    *,
    at: datetime | None = None,
) -> bool:
    observed_at = at or _now()
    return (
        attempt.deadline_at is not None
        and observed_at >= _parse_time(attempt.deadline_at)
    )


def _release_relation_grants(state: AppRunState, request: EpisodeRequest) -> None:
    """Return an uncommitted Relation grant to schedulable durable state."""

    if request.role != "relation" or request.relation_payload is None:
        return
    candidate_ids = {pair.candidate_id for pair in request.relation_payload.candidate_pairs}
    for candidate in state.relation_candidates:
        if (
            candidate.candidate_id in candidate_ids
            and candidate.status == "granted"
            and candidate.granted_episode_id == request.episode_id
            and candidate.granted_attempt_id == request.attempt_id
        ):
            candidate.status = "pending"
            candidate.granted_episode_id = None
            candidate.granted_attempt_id = None
    state.pending_terminal_gate_evaluated = False
    state.provisional_synthesis_selection = None
    state.synthesis_readiness = None
    state.relation_readiness_status = "not_evaluated"


def _mark_expired(run_dir: str | Path, state: AppRunState, attempt: EpisodeAttemptRecord) -> None:
    attempt.status = "expired"
    attempt.failure_reason = "attempt deadline elapsed before submission"
    state.active_episode_id = None
    state.active_attempt_id = None
    state.controller_action = "await_operator_decision"
    _release_relation_grants(state, attempt.request)
    _queue_event(
        state,
        "episode_expired",
        run_id=state.run_id,
        episode_id=attempt.request.episode_id,
        attempt_id=attempt.attempt_id,
        role=attempt.request.role,
        status="expired",
        input_graph_revision=attempt.request.input_graph_revision,
        rejection_reason=attempt.failure_reason,
        usage_source="unavailable",
    )


def _validate_selection_quantile(value: float | None) -> float | None:
    if value is None:
        return None
    q = float(value)
    if not math.isfinite(q) or not (0.0 <= q < 1.0):
        raise ValueError("selection_quantile must be finite and lie in [0, 1)")
    return q


def _select_executor_parent(state: AppRunState) -> SearchNode | None:
    eligible = [
        node
        for node in state.nodes
        if node.status == "frontier" and node.expansion_budget > 0
    ]
    if not eligible:
        return None
    if state.controller_iteration_records:
        latest = state.controller_iteration_records[-1]
        if (
            latest.allocation_policy == "one_action_boltzmann_v1"
            and latest.selected_parent_node_id is not None
        ):
            match = next(
                (
                    node
                    for node in eligible
                    if node.node_id == latest.selected_parent_node_id
                ),
                None,
            )
            if match is not None:
                return match
    return sorted(
        eligible,
        key=lambda node: (
            -(node.ucb_score if node.ucb_score is not None else float("-inf")),
            node.node_id,
        ),
    )[0]


def _ensure_nonterminal(state: AppRunState, operation: str) -> None:
    if state.controller_action in {"ready_for_synthesis", "run_complete", "run_cancelled"}:
        raise ValueError(
            f"cannot {operation}: controller terminal action {state.controller_action!r} is sticky"
        )


def _has_synthesis_safe_checkpoint(state: AppRunState) -> bool:
    if state.controller_iteration > 0:
        return True
    return any(
        episode.role == "executor" and episode.committed_attempt_id is not None
        for episode in state.episodes
    )


def _canonicalize_synthesis_request(
    state: AppRunState,
    request: SynthesisControlRequest,
) -> SynthesisControlRequest:
    request = SynthesisControlRequest.model_validate(request.model_dump(mode="json"))
    if request.scope == "all":
        return request
    nodes_by_id = {node.node_id: node for node in state.nodes}
    missing = [node_id for node_id in request.node_ids if node_id not in nodes_by_id]
    if missing:
        raise ValueError(
            "synthesis request references unknown node IDs: " + ", ".join(missing)
        )
    aliases = resolve_merge_aliases(
        state.merge_applications,
        committed_node_ids=set(nodes_by_id),
    )
    canonical_ids: list[str] = []
    for requested_id in request.node_ids:
        canonical_id = aliases.get(requested_id, requested_id)
        node = nodes_by_id[canonical_id]
        if node.status not in {"frontier", "closed"} or node.node_type == "synthesis":
            raise ValueError(
                f"synthesis request target is not an eligible committed node: {requested_id}"
            )
        if canonical_id not in canonical_ids:
            canonical_ids.append(canonical_id)
    if not canonical_ids:
        raise ValueError("targeted synthesis requires a non-empty effective node selection")
    return request.model_copy(update={"node_ids": canonical_ids})


def _progress_controller(
    run_dir: str | Path,
    state: AppRunState,
    *,
    embedding_provider: EmbeddingProvider | None = None,
    selection_quantile: float | None = None,
) -> tuple[ControllerAction, str]:
    """Run one complete deterministic geometry/entropy/UCB/allocation transition."""

    validated_quantile = _validate_selection_quantile(selection_quantile)
    terminal_action: ControllerAction = (
        "ready_for_synthesis" if state.spec.require_final_synthesis else "run_complete"
    )

    frontier = [node for node in state.nodes if node.status == "frontier"]
    if not frontier:
        return terminal_action, "no expandable frontier remains"
    if (
        state.spec.budget.continuation_policy == "bounded_node_yield_v1"
        and count_committed_search_nodes(state.nodes)
        >= state.spec.budget.max_committed_search_nodes
    ):
        return terminal_action, "maximum committed search nodes reached"
    if state.controller_iteration >= state.spec.budget.max_iterations:
        return terminal_action, "maximum controller iterations reached"

    next_nodes = [node.model_copy(deep=True) for node in state.nodes]
    provider = embedding_provider or get_embedding_provider(
        state.spec.embedding_provider,
        dim=state.spec.embedding_dimension,
    )
    next_frontier, kde_state = estimate_frontier_kde_state(
        next_nodes,
        cache=FileDTECache(_app_cache_path(run_dir)),
        provider=provider,
        expected_dimension=state.spec.embedding_dimension,
        graph_k=state.spec.budget.controller_graph_k,
        volume_bandwidth=state.spec.budget.volume_bandwidth,
        reference_roots=state.initial_nodes,
        execution_transitions=state.execution_transitions,
    )
    for node, log_density, uncertainty in zip(
        next_frontier,
        kde_state.log_density,
        kde_state.uncertainty,
    ):
        node.density = math.exp(log_density)
        node.uncertainty = uncertainty

    current_ucb_scores = [float(value) for value in kde_state.ucb_scores]

    iteration = state.controller_iteration + 1
    previous_plateau_count = (
        state.controller_iteration_records[-1].consecutive_plateau_count
        if state.controller_iteration_records
        else 0
    )
    entropy_state = evaluate_entropy_state(
        spatial_entropy=kde_state.spatial_entropy,
        frontier_size=len(next_frontier),
        ucb_scores=current_ucb_scores,
        previous_entropy=state.previous_spatial_entropy,
        iteration=iteration,
        min_iterations=state.spec.budget.min_iterations_before_synthesis,
        entropy_change_threshold=state.spec.budget.entropy_change_threshold,
        previous_plateau_count=previous_plateau_count,
        plateau_confirmations=state.spec.budget.entropy_plateau_confirmations,
        t_max=state.spec.budget.t_max,
    )
    remaining_slots = remaining_search_node_slots(
        next_nodes,
        state.spec.budget.max_committed_search_nodes,
    )
    policy = state.spec.budget.allocation_policy
    resolved_quantile: float | None
    quantile_source: Literal["explicit", "deterministic_hash_v1"] | None
    selected_parent_node_id: str | None
    if policy == "one_action_boltzmann_v1":
        effective_child_cap = min(
            1,
            state.spec.budget.max_children_per_iteration,
            remaining_slots,
        )
        if validated_quantile is not None:
            resolved_quantile = validated_quantile
            quantile_source = "explicit"
        else:
            resolved_quantile = derive_selection_quantile(
                run_id=state.run_id,
                iteration=iteration,
                graph_revision=state.graph_revision,
            )
            quantile_source = "deterministic_hash_v1"
        allocations, prob_by_id, selected_parent_node_id = (
            allocate_one_action_frontier(
                next_nodes,
                max_children_per_iteration=effective_child_cap,
                temperature=entropy_state.effective_temperature,
                selection_quantile=resolved_quantile,
            )
        )
    elif policy == "batch_quota_compat_v1":
        effective_child_cap = min(
            state.spec.budget.max_children_per_iteration,
            remaining_slots,
        )
        allocations = allocate_frontier(
            next_nodes,
            allocation_mass_per_iteration=state.spec.budget.allocation_mass_per_iteration,
            max_children_per_iteration=effective_child_cap,
            temperature=entropy_state.effective_temperature,
        )
        probs = boltzmann_probabilities(
            current_ucb_scores,
            entropy_state.effective_temperature,
        )
        prob_by_id = {
            node.node_id: float(p) for node, p in zip(next_frontier, probs)
        }
        resolved_quantile = None
        quantile_source = None
        selected_parent_node_id = None
    else:  # pragma: no cover - RunSpec validates allocation_policy.
        raise ValueError(f"unsupported allocation_policy: {policy!r}")
    allocation_by_id = {allocation.node_id: allocation for allocation in allocations}
    next_revisions = dict(state.node_revisions)
    revisions_before = {
        node.node_id: state.node_revisions[node.node_id] for node in next_frontier
    }
    for node in next_frontier:
        allocation = allocation_by_id[node.node_id]
        node.ucb_score = allocation.ucb_score
        node.expansion_budget = allocation.expansion_budget
        next_revisions[node.node_id] += 1

    input_graph_revision = state.graph_revision
    state.controller_iteration_records.append(
        ControllerIterationRecord(
            iteration=iteration,
            input_graph_revision=input_graph_revision,
            output_graph_revision=input_graph_revision + 1,
            frontier_node_ids=[node.node_id for node in next_frontier],
            node_revisions_before=revisions_before,
            allocations={
                node.node_id: allocation_by_id[node.node_id].expansion_budget
                for node in next_frontier
            },
            ucb_scores={
                node.node_id: allocation_by_id[node.node_id].ucb_score
                for node in next_frontier
            },
            local_embeddings={
                node.node_id: [float(item) for item in embedding]
                for node, embedding in zip(next_frontier, kde_state.transition_embeddings)
            },
            densities={node.node_id: node.density or 0.0 for node in next_frontier},
            uncertainties={
                node.node_id: node.uncertainty or 0.0 for node in next_frontier
            },
            spatial_entropy=kde_state.spatial_entropy,
            entropy_delta=entropy_state.entropy_delta,
            normalized_temperature=entropy_state.normalized_temperature,
            plateau_signal=entropy_state.plateau_signal,
            consecutive_plateau_count=entropy_state.consecutive_plateau_count,
            effective_child_cap=effective_child_cap,
            atlas_identity=kde_state.atlas_identity or None,
            allocation_policy=policy,
            values={
                node.node_id: float(val)
                for node, val in zip(next_frontier, kde_state.values)
            },
            realized_returns={
                tid: float(ret)
                for tid, ret in zip(
                    kde_state.realized_return_transition_ids,
                    kde_state.realized_returns.tolist(),
                )
            },
            effective_temperature=float(entropy_state.effective_temperature),
            selection_probabilities=prob_by_id,
            selection_quantile=resolved_quantile,
            selection_quantile_source=quantile_source,
            selected_parent_node_id=selected_parent_node_id,
        )
    )
    state.nodes = next_nodes
    state.node_revisions = next_revisions
    state.graph_revision += 1
    state.controller_iteration = iteration
    state.previous_spatial_entropy = kde_state.spatial_entropy
    _queue_event(
        state,
        "allocation_recorded",
        run_id=state.run_id,
        status="committed",
        input_graph_revision=state.graph_revision - 1,
        selected_node_count=len(next_frontier),
        allocated_child_count=sum(allocation.expansion_budget for allocation in allocations),
        spatial_entropy=kde_state.spatial_entropy,
        usage_source="unavailable",
    )
    if state.spec.budget.continuation_policy == "bounded_node_yield_v1":
        synthesis_request = state.synthesis_request
        if synthesis_request is not None:
            synthesis_request = _canonicalize_synthesis_request(state, synthesis_request)
        provisional = select_provisional_synthesis_nodes(
            state.nodes,
            graph_revision=state.graph_revision,
            synthesis_request=synthesis_request,
            required_coverage_ids=_required_coverage_ids(state),
        )
        previous_record = (
            state.controller_iteration_records[-2]
            if len(state.controller_iteration_records) > 1
            else None
        )
        previous_gate = (
            state.continuation_gate_records[-1]
            if state.continuation_gate_records
            else None
        )
        considered_epistemic_ids = {
            record_id
            for record in state.continuation_gate_records
            for record_id in record.considered_epistemic_record_ids
        }
        gate = evaluate_continuation_gate(
            iteration=iteration,
            graph_revision=state.graph_revision,
            nodes=state.nodes,
            max_committed_search_nodes=state.spec.budget.max_committed_search_nodes,
            entropy_delta=entropy_state.entropy_delta,
            consecutive_plateau_count=entropy_state.consecutive_plateau_count,
            plateau_confirmed=entropy_state.plateau_signal,
            allocations={
                node.node_id: allocation_by_id[node.node_id].expansion_budget
                for node in next_frontier
            },
            previous_frontier_node_ids=(
                set(previous_record.frontier_node_ids)
                if previous_record is not None
                else set()
            ),
            previous_positive_allocation_node_ids=(
                {
                    node_id
                    for node_id, budget in previous_record.allocations.items()
                    if budget > 0
                }
                if previous_record is not None
                else set()
            ),
            previous_provisional_synthesis_node_ids=(
                set(previous_gate.provisional_synthesis_node_ids)
                if previous_gate is not None
                else set()
            ),
            provisional_synthesis_node_ids=provisional.selected_node_ids,
            ledger=state.epistemic_ledger,
            previously_considered_epistemic_ids=considered_epistemic_ids,
            legacy_process_yield_allowed=(
                state.spec.role_isolation_mode == "legacy_unverified"
            ),
        )
        state.continuation_gate_records.append(gate)
        _queue_event(
            state,
            "continuation_gate_evaluated",
            run_id=state.run_id,
            status="committed",
            input_graph_revision=input_graph_revision,
            graph_revision=state.graph_revision,
            controller_iteration=iteration,
            committed_search_node_count=gate.committed_search_node_count,
            remaining_search_node_slots=gate.remaining_search_node_slots,
            canonical_frontier_count=gate.canonical_frontier_count,
            entropy_delta=gate.entropy_delta,
            consecutive_plateau_count=gate.consecutive_plateau_count,
            material_yield_signals=gate.material_yield_signals,
            continuation_target_node_ids=gate.continuation_target_node_ids,
            decision=gate.decision,
            reason=gate.reason,
            usage_source="unavailable",
        )
        if gate.trigger_signals:
            _queue_event(
                state,
                (
                    "continuation_granted"
                    if gate.decision == "continue"
                    else "early_synthesis_selected"
                ),
                run_id=state.run_id,
                status=gate.decision,
                input_graph_revision=input_graph_revision,
                graph_revision=state.graph_revision,
                controller_iteration=iteration,
                trigger_signals=gate.trigger_signals,
                material_yield_signals=gate.material_yield_signals,
                continuation_target_node_ids=gate.continuation_target_node_ids,
                usage_source="unavailable",
            )
        if gate.decision == "prepare_synthesis":
            return terminal_action, gate.reason
    elif entropy_state.plateau_signal:
        return terminal_action, entropy_state.stop_reason or "entropy stopping policy reached"
    if any(allocation.expansion_budget > 0 for allocation in allocations):
        return "continue_controller", "deterministic controller progression assigned expansion budget"
    return terminal_action, "controller produced no positive expandable frontier allocation"


def _required_coverage_ids(state: AppRunState) -> list[str]:
    explicit = {
        item.coverage_id
        for item in state.spec.coverage_obligations
        if item.required
    }
    if state.spec.role_isolation_mode == "legacy_unverified":
        return sorted(explicit)
    return sorted({*explicit, *(f"seed:{node.node_id}" for node in state.initial_nodes)})


def _build_unselected_dispositions(
    state: AppRunState,
    selection: ProvisionalSynthesisSelection,
) -> list[UnselectedNodeDisposition]:
    material = set(selection.material_scope_node_ids)
    material_nodes = [
        node for node in state.nodes if node.node_id in material
    ]

    def normalized(values: list[str]) -> set[str]:
        return {
            " ".join(value.casefold().strip().split())
            for value in values
            if value.strip()
        }

    retained_claims = normalized([node.claim for node in material_nodes])
    retained_coverage = {
        value for node in material_nodes for value in node.coverage_ids
    }
    retained_assumptions = normalized(
        [value for node in material_nodes for value in node.assumptions]
    )
    retained_evidence = normalized(
        [value for node in material_nodes for value in node.evidence]
    )
    retained_limitations = normalized(
        [value for node in material_nodes for value in node.risks]
    )
    retained_statement_text = {
        statement.statement_type: normalized(
            [
                item.text
                for item in state.epistemic_ledger.statements
                if item.target_node_id in material
                and item.statement_type == statement.statement_type
            ]
        )
        for statement in state.epistemic_ledger.statements
    }
    dispositions: list[UnselectedNodeDisposition] = []
    for node in sorted(state.nodes, key=lambda item: item.node_id):
        if (
            node.node_id in material
            or node.status not in {"frontier", "closed"}
            or node.node_type == "synthesis"
        ):
            continue
        score = node.confidence
        unique_coverage = sorted(set(node.coverage_ids) - retained_coverage)
        unique_assumptions = sorted(normalized(node.assumptions) - retained_assumptions)
        unique_evidence = sorted(normalized(node.evidence) - retained_evidence)
        unique_limitations = sorted(normalized(node.risks) - retained_limitations)
        for statement in state.epistemic_ledger.statements:
            if statement.target_node_id != node.node_id:
                continue
            retained = retained_statement_text.get(statement.statement_type, set())
            text = " ".join(statement.text.casefold().strip().split())
            if text in retained:
                continue
            if statement.statement_type == "assumption":
                unique_assumptions.append(text)
            elif statement.statement_type == "evidence":
                unique_evidence.append(text)
            elif statement.statement_type == "failure_mode":
                unique_limitations.append(text)
        unique_dependency_refs: set[str] = set()
        unique_conflict_refs: set[str] = set()
        node_ref = f"node-claim:{node.node_id}"
        for edge in state.epistemic_ledger.edges:
            if node_ref not in {edge.source_ref, edge.target_ref}:
                continue
            ref = f"epistemic:{edge.edge_id}"
            if edge.relation_type in {"requires", "derived_from"}:
                unique_dependency_refs.add(ref)
            if edge.relation_type in {"challenges", "contradicts"}:
                unique_conflict_refs.add(ref)
        for item in state.epistemic_ledger.path_dispositions:
            if item.target_node_id == node.node_id:
                unique_conflict_refs.add(f"epistemic:{item.disposition_id}")
        if node.node_type == "counterexample":
            unique_conflict_refs.add(f"node-claim:{node.node_id}")
        distinct_claim = (
            " ".join(node.claim.casefold().strip().split())
            not in retained_claims
        )
        unique_assumptions = sorted(set(unique_assumptions))
        unique_evidence = sorted(set(unique_evidence))
        unique_limitations = sorted(set(unique_limitations))
        marginally_distinct = bool(
            unique_coverage
            or unique_assumptions
            or unique_evidence
            or unique_limitations
            or unique_dependency_refs
            or unique_conflict_refs
            or distinct_claim
        )
        high_value = score >= 0.9
        if high_value or marginally_distinct:
            disposition = "unresolved_high_value"
        elif score < 0.5:
            disposition = "future_work_unverified"
        else:
            disposition = "budget_excluded"
        dispositions.append(
            UnselectedNodeDisposition(
                node_id=node.node_id,
                node_revision=state.node_revisions[node.node_id],
                disposition=disposition,
                basis_refs=[f"node-claim:{node.node_id}"],
                backend_facts=[
                    "eligible committed node",
                    f"confidence={score:.6f}",
                    "marginal contribution compared by exact structured set difference",
                ],
                omission_changes_coverage=bool(unique_coverage),
                omission_changes_assumptions=bool(unique_assumptions),
                omission_changes_evidence=bool(unique_evidence),
                omission_changes_limitations=bool(unique_limitations),
                omission_changes_conflicts=bool(unique_conflict_refs),
                omission_changes_dependencies=bool(unique_dependency_refs),
                omission_changes_distinct_claim=distinct_claim,
                unique_coverage_ids=unique_coverage,
                unique_assumptions=unique_assumptions,
                unique_evidence=unique_evidence,
                unique_limitations=unique_limitations,
                unique_dependency_refs=sorted(unique_dependency_refs),
                unique_conflict_refs=sorted(unique_conflict_refs),
                disclosure_required=high_value or marginally_distinct,
                counterfactual_material=high_value or bool(unique_conflict_refs),
            )
        )
    return dispositions


def _material_relation_review_pool_ids(
    state: AppRunState,
    selection: ProvisionalSynthesisSelection,
    dispositions: list[UnselectedNodeDisposition],
) -> list[str]:
    material = set(selection.material_scope_node_ids)
    if state.spec.role_isolation_mode != "legacy_unverified":
        material.update(
            item.node_id for item in dispositions if item.counterfactual_material
        )
    return sorted(material)


def _explicit_blocking_relation_pairs(state: AppRunState) -> set[tuple[str, str]]:
    """Project only durable node-to-node challenge/dependency declarations."""

    blocking_relations = {"challenges", "contradicts"}
    pairs: set[tuple[str, str]] = set()
    for edge in state.epistemic_ledger.edges:
        if edge.relation_type not in blocking_relations:
            continue
        if not (
            edge.source_ref.startswith("node-claim:")
            and edge.target_ref.startswith("node-claim:")
        ):
            continue
        left = edge.source_ref.removeprefix("node-claim:")
        right = edge.target_ref.removeprefix("node-claim:")
        if left != right:
            pairs.add(tuple(sorted((left, right))))
    return pairs


def _provenance_incomplete_material_nodes(
    state: AppRunState,
    selection: ProvisionalSynthesisSelection,
) -> list[str]:
    if (
        state.spec.role_isolation_mode == "legacy_unverified"
        and not state.spec.coverage_obligations
    ):
        return []
    covered: set[str] = set()
    for statement in state.epistemic_ledger.statements:
        if statement.statement_type in {
            "assumption",
            "evidence",
            "failure_mode",
        }:
            covered.add(statement.target_node_id)
    for disposition in state.epistemic_ledger.path_dispositions:
        covered.add(disposition.target_node_id)
    for edge in state.epistemic_ledger.edges:
        if edge.relation_type not in {
            "supports",
            "challenges",
            "requires",
            "qualifies",
            "contradicts",
            "derived_from",
        }:
            continue
        for ref in (edge.source_ref, edge.target_ref):
            if ref.startswith("node-claim:"):
                covered.add(ref.removeprefix("node-claim:"))
    return sorted(set(selection.material_scope_node_ids) - covered)


def _evaluate_relation_gate(
    run_dir: str | Path,
    state: AppRunState,
    *,
    entropy_plateau: bool,
) -> SynthesisReadinessRecord:
    if state.synthesis_request is not None:
        state.synthesis_request = _canonicalize_synthesis_request(
            state,
            state.synthesis_request,
        )
    selection = select_provisional_synthesis_nodes(
        state.nodes,
        graph_revision=state.graph_revision,
        synthesis_request=state.synthesis_request,
        required_coverage_ids=_required_coverage_ids(state),
    )
    state.unselected_node_dispositions = _build_unselected_dispositions(
        state, selection
    )
    state.provenance_incomplete_node_ids = _provenance_incomplete_material_nodes(
        state, selection
    )
    relation_review_pool_ids = _material_relation_review_pool_ids(
        state,
        selection,
        state.unselected_node_dispositions,
    )
    blocking_inventory = generate_blocking_relation_obligations(
        state.nodes,
        node_revisions=state.node_revisions,
        graph_revision=state.graph_revision,
        provisional_synthesis_node_ids=relation_review_pool_ids,
        include_material_review_pool=(
            state.spec.role_isolation_mode != "legacy_unverified"
        ),
        explicit_blocking_pairs=_explicit_blocking_relation_pairs(state),
    )
    previous_ids = {candidate.candidate_id for candidate in state.relation_candidates}
    state.relation_candidates = refresh_relation_candidates(
        state.relation_candidates,
        blocking_inventory,
        nodes=state.nodes,
        node_revisions=state.node_revisions,
        relation_ledger=state.relation_ledger,
    )
    enrichment = generate_relation_enrichment_candidates(
        state.nodes,
        node_revisions=state.node_revisions,
        graph_revision=state.graph_revision,
        provisional_synthesis_node_ids=relation_review_pool_ids,
        existing=state.relation_candidates,
        relation_ledger=state.relation_ledger,
        entropy_plateau=entropy_plateau,
        max_candidates=max(16, state.spec.budget.max_relation_pairs_per_episode * 4),
    )
    state.relation_candidates = refresh_relation_candidates(
        state.relation_candidates,
        enrichment,
        nodes=state.nodes,
        node_revisions=state.node_revisions,
        relation_ledger=state.relation_ledger,
    )
    added_count = sum(candidate.candidate_id not in previous_ids for candidate in state.relation_candidates)
    enrichment_committed = _relation_enrichment_pairs_committed(state)
    eligible_enrichment_ids = [
        candidate.candidate_id
        for candidate in state.relation_candidates
        if candidate.scheduling_class == "enrichment"
        and candidate.priority == "high"
        and candidate.status == "pending"
    ]
    readiness = evaluate_synthesis_readiness(
        graph_revision=state.graph_revision,
        provisional_selected_node_ids=selection.material_scope_node_ids,
        candidates=state.relation_candidates,
        relation_ledger=state.relation_ledger,
        merge_applications=state.merge_applications,
        evaluated_at=_iso(),
        blocking_inventory_candidate_ids=[item.candidate_id for item in blocking_inventory],
        blocking_inventory_complete=True,
        enrichment_budget_limit=state.spec.budget.max_relation_enrichment_pairs,
        enrichment_pairs_committed=enrichment_committed,
        eligible_enrichment_candidate_ids=eligible_enrichment_ids,
        material_scope_node_ids=selection.material_scope_node_ids,
        presentation_headline_node_ids=selection.selected_node_ids,
        unresolved_coverage_ids=selection.unresolved_coverage_ids,
        undisposed_material_node_ids=[],
        provenance_incomplete_node_ids=state.provenance_incomplete_node_ids,
        budget_skipped_enrichment_pair_ids=(
            eligible_enrichment_ids
            if enrichment_committed >= state.spec.budget.max_relation_enrichment_pairs
            else []
        ),
    )
    state.provisional_synthesis_selection = selection
    state.synthesis_readiness = readiness
    state.relation_readiness_status = "evaluated"
    if added_count:
        _queue_event(
            state,
            "relation_candidates_generated",
            run_id=state.run_id,
            status="committed",
            input_graph_revision=state.graph_revision,
            selected_pair_count=added_count,
            blocking_candidate_count=len(readiness.blocking_candidate_ids),
            enrichment_candidate_count=len(readiness.eligible_enrichment_candidate_ids),
            usage_source="unavailable",
        )
    inventory_fields = dict(
        run_id=state.run_id,
        role="relation",
        status="complete" if readiness.blocking_inventory_complete else "incomplete",
        input_graph_revision=state.graph_revision,
        graph_revision=state.graph_revision,
        selected_node_count=len(selection.selected_node_ids),
        provisional_selected_node_count=len(selection.selected_node_ids),
        blocking_pair_count=readiness.blocking_pair_count,
        resolved_blocking_pair_count=readiness.resolved_blocking_pair_count,
        unresolved_blocking_pair_count=readiness.unresolved_blocking_pair_count,
        blocking_inventory_complete=readiness.blocking_inventory_complete,
        enrichment_candidate_count=len(readiness.eligible_enrichment_candidate_ids),
        enrichment_pairs_committed=readiness.enrichment_pairs_committed,
        enrichment_pairs_remaining=readiness.enrichment_pairs_remaining,
        selected_pair_count=readiness.blocking_pair_count,
        usage_source="unavailable",
    )
    _queue_event(state, "relation_blocking_inventory_evaluated", **inventory_fields)
    if readiness.blocking_inventory_complete:
        _queue_event(state, "relation_blocking_inventory_completed", **inventory_fields)
    _queue_event(
        state,
        "synthesis_readiness_evaluated",
        run_id=state.run_id,
        status="ready" if readiness.ready else "blocked",
        input_graph_revision=state.graph_revision,
        selected_node_count=len(selection.selected_node_ids),
        blocking_candidate_count=len(readiness.blocking_candidate_ids),
        material_conflict_count=len(readiness.unresolved_material_conflicts),
        graph_revision=state.graph_revision,
        provisional_selected_node_count=len(selection.selected_node_ids),
        blocking_pair_count=readiness.blocking_pair_count,
        resolved_blocking_pair_count=readiness.resolved_blocking_pair_count,
        unresolved_blocking_pair_count=readiness.unresolved_blocking_pair_count,
        blocking_inventory_complete=readiness.blocking_inventory_complete,
        enrichment_candidate_count=len(readiness.eligible_enrichment_candidate_ids),
        enrichment_pairs_committed=readiness.enrichment_pairs_committed,
        enrichment_pairs_remaining=readiness.enrichment_pairs_remaining,
        role="relation",
        usage_source="unavailable",
    )
    if not readiness.ready:
        _queue_event(
            state,
            "synthesis_blocked_by_relation",
            run_id=state.run_id,
            status="blocked",
            input_graph_revision=state.graph_revision,
            blocking_candidate_count=(
                len(readiness.blocking_candidate_ids)
                + len(readiness.unresolved_material_conflicts)
            ),
            usage_source="unavailable",
        )
    return readiness


def _prepare_terminal_or_relation(
    run_dir: str | Path,
    state: AppRunState,
    *,
    terminal_action: Literal["ready_for_synthesis", "run_complete"],
    terminal_reason: str,
    terminal_source: Literal[
        "authorized_synthesis",
        "max_iterations",
        "max_search_nodes",
        "continuation_gate",
        "controller_stop",
    ],
    runtime_limits: RuntimeLimits,
    profile: Literal["legacy-explicit", "native-guided", "native-autonomous"],
    entropy_plateau: bool = False,
) -> NextEpisodeOutcome:
    """Run the Relation gate before committing a new sticky terminal action."""

    state.pending_terminal_action = terminal_action
    state.pending_terminal_reason = terminal_reason
    state.pending_terminal_source = terminal_source
    readiness = _evaluate_relation_gate(run_dir, state, entropy_plateau=entropy_plateau)
    state.pending_terminal_gate_evaluated = True
    blocking_ids = set(readiness.blocking_candidate_ids)
    pending = [
        candidate
        for candidate in state.relation_candidates
        if candidate.candidate_id in blocking_ids and candidate.status == "pending"
    ]
    ordered_pending = sorted(
        pending,
        key=lambda candidate: (
            {"critical": 0, "high": 1, "medium": 2, "low": 3}[candidate.priority],
            candidate.left_node_id,
            candidate.right_node_id,
        ),
    )
    pending = select_node_disjoint_relation_batch(
        ordered_pending,
        max_pairs=state.spec.budget.max_relation_pairs_per_episode,
        maximize_material_priority=(
            state.spec.role_isolation_mode != "legacy_unverified"
        ),
    )
    if pending:
        assert state.provisional_synthesis_selection is not None
        request = build_relation_episode_request(
            state.graph(),
            pending,
            run_id=state.run_id,
            problem=state.spec.problem,
            goal=state.spec.goal,
            constraints=list(state.spec.constraints),
            provisional_synthesis_node_ids=state.provisional_synthesis_selection.selected_node_ids,
            max_relation_pairs_per_episode=state.spec.budget.max_relation_pairs_per_episode,
            native_orchestration_allowed=True,
            runtime_limits=runtime_limits,
            transport_hints={"profile": profile, "runtime": "current-codex-app"},
            isolation_mode=state.spec.role_isolation_mode,
            previous_role_session_ids=[
                item.role_session_id
                for item in state.role_session_registry
                if item.role_session_id is not None
            ],
        )
        for candidate in pending:
            candidate.status = "granted"
            candidate.granted_episode_id = request.episode_id
            candidate.granted_attempt_id = request.attempt_id
        return _grant_new_episode(run_dir, state, request, profile=profile)

    degradation_codes: list[str] = []
    if not readiness.ready:
        relation_clear = (
            readiness.blocking_inventory_complete
            and readiness.unresolved_blocking_pair_count == 0
            and not readiness.undisposed_material_node_ids
        )
        missing_provenance = set(readiness.provenance_incomplete_node_ids)
        if (
            relation_clear
            and missing_provenance
            and state.spec.material_provenance_policy == "strict_repair"
        ):
            # Generic Judge repair was removed from the production workflow.
            # Until a dedicated evidence/falsification mechanism exists, the
            # legacy strict-repair policy degrades explicitly rather than
            # spawning an LLM-as-a-Judge episode.
            state.provenance_repair_attempted_node_ids = sorted(missing_provenance)
            state.provenance_repair_exhausted_node_ids = sorted(missing_provenance)
            degradation_codes.append("material_provenance_repair_exhausted")
        elif (
            relation_clear
            and missing_provenance
            and state.spec.material_provenance_policy == "terminal_disclosure"
        ):
            degradation_codes.append("material_provenance_disclosed")

        if (
            relation_clear
            and readiness.unresolved_coverage_ids
            and terminal_source == "authorized_synthesis"
        ):
            degradation_codes.append("authorized_incomplete_coverage")

        allowed_deficits = bool(degradation_codes) and relation_clear
        coverage_allowed = (
            not readiness.unresolved_coverage_ids
            or "authorized_incomplete_coverage" in degradation_codes
        )
        provenance_allowed = (
            not readiness.provenance_incomplete_node_ids
            or any(
                code
                in {
                    "material_provenance_disclosed",
                    "material_provenance_repair_exhausted",
                }
                for code in degradation_codes
            )
        )
        if not (allowed_deficits and coverage_allowed and provenance_allowed):
            state.controller_action = "await_operator_decision"
            _save_state(run_dir, state)
            return NextEpisodeOutcome(
                run_id=state.run_id,
                controller_action="await_operator_decision",
                reason=readiness.reason,
            )

    enrichment_ids = set(readiness.eligible_enrichment_candidate_ids)
    enrichment_pending = [
        candidate
        for candidate in state.relation_candidates
        if candidate.candidate_id in enrichment_ids and candidate.status == "pending"
    ]
    enrichment_pending = sorted(
        enrichment_pending,
        key=lambda candidate: (
            candidate.left_node_id,
            candidate.right_node_id,
            candidate.candidate_reason,
        ),
    )
    enrichment_pending = select_node_disjoint_relation_batch(
        enrichment_pending,
        max_pairs=min(
            state.spec.budget.max_relation_pairs_per_episode,
            readiness.enrichment_pairs_remaining,
        ),
        maximize_material_priority=(
            state.spec.role_isolation_mode != "legacy_unverified"
        ),
    )
    if readiness.enrichment_pending and enrichment_pending:
        assert state.provisional_synthesis_selection is not None
        request = build_relation_episode_request(
            state.graph(),
            enrichment_pending,
            run_id=state.run_id,
            problem=state.spec.problem,
            goal=state.spec.goal,
            constraints=list(state.spec.constraints),
            provisional_synthesis_node_ids=state.provisional_synthesis_selection.selected_node_ids,
            max_relation_pairs_per_episode=state.spec.budget.max_relation_pairs_per_episode,
            native_orchestration_allowed=True,
            runtime_limits=runtime_limits,
            transport_hints={"profile": profile, "runtime": "current-codex-app"},
            isolation_mode=state.spec.role_isolation_mode,
            previous_role_session_ids=[
                item.role_session_id
                for item in state.role_session_registry
                if item.role_session_id is not None
            ],
        )
        for candidate in enrichment_pending:
            candidate.status = "granted"
            candidate.granted_episode_id = request.episode_id
            candidate.granted_attempt_id = request.attempt_id
        return _grant_new_episode(run_dir, state, request, profile=profile)

    if readiness.enrichment_pairs_remaining == 0:
        _queue_event(
            state,
            "relation_enrichment_budget_exhausted",
            run_id=state.run_id,
            role="relation",
            status="exhausted",
            input_graph_revision=state.graph_revision,
            graph_revision=state.graph_revision,
            provisional_selected_node_count=len(readiness.provisional_selected_node_ids),
            blocking_pair_count=readiness.blocking_pair_count,
            resolved_blocking_pair_count=readiness.resolved_blocking_pair_count,
            unresolved_blocking_pair_count=readiness.unresolved_blocking_pair_count,
            blocking_inventory_complete=readiness.blocking_inventory_complete,
            enrichment_candidate_count=len(readiness.eligible_enrichment_candidate_ids),
            enrichment_pairs_committed=readiness.enrichment_pairs_committed,
            enrichment_pairs_remaining=0,
            selected_pair_count=0,
            usage_source="unavailable",
        )

    committed_terminal_source = terminal_source
    state.pending_terminal_action = None
    state.pending_terminal_reason = None
    state.pending_terminal_source = None
    state.pending_terminal_gate_evaluated = False
    if state.terminal_record is None:
        state.terminal_record = TerminalRecord(
            action=terminal_action,
            source=committed_terminal_source,
            reason=terminal_reason,
            graph_revision=state.graph_revision,
            controller_iteration=state.controller_iteration,
            committed_at=_iso(),
            completeness=("degraded" if degradation_codes else "complete"),
            degradation_reason_codes=sorted(set(degradation_codes)),
            unresolved_coverage_ids=list(readiness.unresolved_coverage_ids),
            provenance_incomplete_node_ids=list(
                readiness.provenance_incomplete_node_ids
            ),
        )
        if terminal_action == "run_complete":
            _queue_event(
                state,
                "run_completed",
                run_id=state.run_id,
                status="completed",
                input_graph_revision=state.graph_revision,
                graph_revision=state.graph_revision,
                usage_source="unavailable",
            )
    state.controller_action = terminal_action
    _save_state(run_dir, state)
    return NextEpisodeOutcome(
        run_id=state.run_id,
        controller_action=terminal_action,
        reason=terminal_reason,
    )


def _request_artifact_path(run_dir: str | Path, request: EpisodeRequest) -> Path:
    return _attempt_artifact_dir(run_dir, request) / "request.json"


def _status_artifact_path(run_dir: str | Path, request: EpisodeRequest) -> Path:
    return _attempt_artifact_dir(run_dir, request) / "status.json"


def _attempt_artifact_dir(run_dir: str | Path, request: EpisodeRequest) -> Path:
    """Resolve one attempt mirror below the run without trusting persisted IDs as paths."""

    for label, value in (
        ("episode_id", request.episode_id),
        ("attempt_id", request.attempt_id),
    ):
        _validate_artifact_component(value, label)
    root = (Path(run_dir) / "episodes").resolve()
    target = (root / request.episode_id / request.attempt_id).resolve()
    if root not in target.parents:
        raise ValueError("attempt artifact path escapes the App run directory")
    return target


def _epistemic_reference_context(
    run_dir: str | Path,
    state: AppRunState,
) -> EpistemicReferenceContext:
    """Snapshot safe pre-commit identities without creating any artifact."""

    root = Path(run_dir).resolve()
    reserved_files = {
        "app_run_state.json",
        "episode_events.jsonl",
        "dte_cache.json",
        "epistemic/ledger.json",
        "epistemic/researcher_learning.jsonl",
        "observability/feedback.jsonl",
    }
    artifact_paths: set[str] = set()
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(root).as_posix()
        if (
            relative in reserved_files
            or relative.startswith("dte_cache.transitions.sqlite3")
            or relative.startswith("episodes/")
            or relative.startswith("relations/")
            or relative.startswith("epistemic/")
            or relative.startswith("observability/")
        ):
            continue
        artifact_paths.add(relative)

    return EpistemicReferenceContext(
        committed_episode_attempts={
            (episode.episode_id, attempt.attempt_id)
            for episode in state.episodes
            for attempt in episode.attempts
            if attempt.status == "committed"
            and episode.committed_attempt_id == attempt.attempt_id
        },
        artifact_paths=artifact_paths,
    )


def _write_attempt_artifacts(run_dir: str | Path, attempt: EpisodeAttemptRecord) -> None:
    _write_json_atomic(_request_artifact_path(run_dir, attempt.request), attempt.request.model_dump(mode="json"))
    _write_json_atomic(_status_artifact_path(run_dir, attempt.request), attempt.model_dump(mode="json"))


def _repair_attempt_artifacts(run_dir: str | Path, state: AppRunState) -> None:
    """Best-effort reconstruction of non-authoritative request/status mirrors."""

    for episode in state.episodes:
        for attempt in episode.attempts:
            try:
                _write_attempt_artifacts(run_dir, attempt)
            except Exception:
                # AppRunState is authoritative. A later save or restart retries
                # the mirror without changing any controller lifecycle fact.
                continue


def _grant_new_episode(
    run_dir: str | Path,
    state: AppRunState,
    request: EpisodeRequest,
    *,
    profile: str,
) -> NextEpisodeOutcome:
    # Re-parse even builder-produced Pydantic instances.  Pydantic does not
    # revalidate nested model instances by default, and assignment validation
    # is intentionally not relied on at this machine-facing boundary.
    canonical_node_id_map = dict(request._canonical_node_id_map)
    request = EpisodeRequest.model_validate(request.model_dump(mode="json"))
    if request.run_id != state.run_id:
        raise ValueError("episode grant run_id does not match App run state")
    if _active_attempt(state) is not None:
        raise ValueError("cannot grant a second episode while an attempt is active")
    if any(episode.episode_id == request.episode_id for episode in state.episodes):
        raise ValueError("episode grant reuses an existing episode_id")
    if any(
        attempt.attempt_id == request.attempt_id
        for episode in state.episodes
        for attempt in episode.attempts
    ):
        raise ValueError("episode grant reuses an existing attempt_id")
    granted_at = _now()
    deadline = None
    if request.runtime_limits.wall_clock_seconds is not None:
        deadline = granted_at + timedelta(seconds=request.runtime_limits.wall_clock_seconds)
    attempt = EpisodeAttemptRecord(
        attempt_id=request.attempt_id,
        attempt_number=1,
        status="in_progress",
        request=request,
        request_hash=_episode_request_hash(request),
        granted_at=_iso(granted_at),
        deadline_at=None if deadline is None else _iso(deadline),
        canonical_node_id_map=canonical_node_id_map,
    )
    state.episodes.append(
        EpisodeLifecycleRecord(
            episode_id=request.episode_id,
            run_id=state.run_id,
            role=request.role,
            attempts=[attempt],
        )
    )
    state.active_episode_id = request.episode_id
    state.active_attempt_id = request.attempt_id
    state.controller_action = "episode_required"
    common = dict(
        run_id=state.run_id,
        episode_id=request.episode_id,
        attempt_id=request.attempt_id,
        role=request.role,
        adapter_name="codex-app-main-agent",
        transport_name="current-app-runtime",
        profile=profile,
        input_graph_revision=request.input_graph_revision,
        selected_node_count=len(request.selected_node_revisions),
        usage_source="unavailable",
    )
    _queue_event(state, "episode_granted", status="granted", **common)
    _queue_event(state, "episode_started", status="in_progress", **common)
    if request.role == "relation":
        granted_candidate_ids = {
            pair.candidate_id
            for pair in (
                request.relation_payload.candidate_pairs
                if request.relation_payload
                else []
            )
        }
        scheduling_classes = {
            candidate.scheduling_class
            for candidate in state.relation_candidates
            if candidate.candidate_id in granted_candidate_ids
        }
        _queue_event(
            state,
            "relation_episode_granted",
            status="granted",
            selected_pair_count=(
                0 if request.relation_payload is None else len(request.relation_payload.candidate_pairs)
            ),
            **common,
        )
        if scheduling_classes == {"enrichment"}:
            committed = _relation_enrichment_pairs_committed(state)
            _queue_event(
                state,
                "relation_enrichment_granted",
                status="granted",
                selected_pair_count=len(request.relation_payload.candidate_pairs),
                graph_revision=state.graph_revision,
                provisional_selected_node_count=len(
                    []
                    if state.provisional_synthesis_selection is None
                    else state.provisional_synthesis_selection.selected_node_ids
                ),
                blocking_pair_count=(
                    None if state.synthesis_readiness is None else state.synthesis_readiness.blocking_pair_count
                ),
                resolved_blocking_pair_count=(
                    None
                    if state.synthesis_readiness is None
                    else state.synthesis_readiness.resolved_blocking_pair_count
                ),
                unresolved_blocking_pair_count=(
                    None
                    if state.synthesis_readiness is None
                    else state.synthesis_readiness.unresolved_blocking_pair_count
                ),
                blocking_inventory_complete=(
                    None
                    if state.synthesis_readiness is None
                    else state.synthesis_readiness.blocking_inventory_complete
                ),
                enrichment_candidate_count=len(state.synthesis_readiness.eligible_enrichment_candidate_ids),
                enrichment_pairs_committed=committed,
                enrichment_pairs_remaining=max(
                    0, state.spec.budget.max_relation_enrichment_pairs - committed
                ),
                **common,
            )
    _save_state(run_dir, state)
    try:
        _write_attempt_artifacts(run_dir, attempt)
    except Exception:
        pass
    return NextEpisodeOutcome(
        run_id=state.run_id,
        controller_action="episode_required",
        request=request,
    )


def next_app_episode(
    run_dir: str | Path,
    *,
    runtime_limits: RuntimeLimits | None = None,
    profile: Literal["legacy-explicit", "native-guided", "native-autonomous"] = "native-autonomous",
    embedding_provider: EmbeddingProvider | None = None,
    execution_context: DriverExecutionContext | None = None,
    selection_quantile: float | None = None,
) -> NextEpisodeOutcome:
    """Grant or resume one episode; never invoke a model runtime or subprocess."""

    validated_quantile = _validate_selection_quantile(selection_quantile)
    state = load_app_run(run_dir)
    _authorize_mutation(state, execution_context)
    active = _active_attempt(state)
    if active is not None:
        _, attempt = active
        if _attempt_expired(attempt):
            _mark_expired(run_dir, state, attempt)
            _save_state(run_dir, state)
            try:
                _write_attempt_artifacts(run_dir, attempt)
            except Exception:
                pass
            return NextEpisodeOutcome(
                run_id=state.run_id,
                controller_action="await_operator_decision",
                reason=attempt.failure_reason,
            )
        return NextEpisodeOutcome(
            run_id=state.run_id,
            controller_action="episode_required",
            request=attempt.request,
            resumed_existing_attempt=True,
        )

    source_limits = runtime_limits or RuntimeLimits(max_retries=1)
    limits = RuntimeLimits.model_validate(source_limits.model_dump(mode="json"))
    if state.controller_action in {"ready_for_synthesis", "run_complete", "run_cancelled"}:
        return NextEpisodeOutcome(
            run_id=state.run_id,
            controller_action=state.controller_action,
            reason=(
                state.terminal_record.reason
                if state.terminal_record is not None
                else "controller terminal action is sticky"
            ),
        )
    if state.controller_action == "await_operator_decision":
        return NextEpisodeOutcome(
            run_id=state.run_id,
            controller_action="await_operator_decision",
            reason="the previous attempt requires an explicit retry or operator decision",
        )
    previous_role_session_ids = [
        item.role_session_id
        for item in state.role_session_registry
        if item.role_session_id is not None
    ]
    # The loop consumes backend-only transitions. It never asks the App main
    # agent to interpret `continue_controller` or run controller mathematics.
    while True:
        parent = _select_executor_parent(state)
        if parent is not None:
            remaining_slots = remaining_search_node_slots(
                state.nodes,
                state.spec.budget.max_committed_search_nodes,
            )
            request = build_executor_episode_request(
                state.graph(),
                parent,
                run_id=state.run_id,
                iteration=max(1, state.controller_iteration),
                max_returned_children=min(
                    parent.expansion_budget,
                    state.spec.budget.max_children_per_iteration,
                    remaining_slots,
                ),
                objective=f"{state.spec.goal}: expand {parent.claim}",
                constraints=list(state.spec.constraints),
                native_orchestration_allowed=state.spec.allow_self_organized_executor,
                runtime_limits=limits,
                transport_hints={"profile": profile, "runtime": "current-codex-app"},
                isolation_mode=state.spec.role_isolation_mode,
                previous_role_session_ids=previous_role_session_ids,
            )
            return _grant_new_episode(run_dir, state, request, profile=profile)

        if state.pending_terminal_action is not None:
            return _prepare_terminal_or_relation(
                run_dir,
                state,
                terminal_action=state.pending_terminal_action,
                terminal_reason=state.pending_terminal_reason or "controller intends to terminate",
                terminal_source=state.pending_terminal_source or "controller_stop",
                runtime_limits=limits,
                profile=profile,
            )

        if state.synthesis_request is not None and _has_synthesis_safe_checkpoint(state):
            return _prepare_terminal_or_relation(
                run_dir,
                state,
                terminal_action="ready_for_synthesis",
                terminal_reason="authorized synthesis request is pending",
                terminal_source="authorized_synthesis",
                runtime_limits=limits,
                profile=profile,
            )

        if (
            state.spec.budget.continuation_policy == "bounded_node_yield_v1"
            and count_committed_search_nodes(state.nodes)
            >= state.spec.budget.max_committed_search_nodes
        ):
            terminal_action = (
                "ready_for_synthesis" if state.spec.require_final_synthesis else "run_complete"
            )
            _queue_event(
                state,
                "search_node_budget_exhausted",
                run_id=state.run_id,
                status="exhausted",
                input_graph_revision=state.graph_revision,
                graph_revision=state.graph_revision,
                controller_iteration=state.controller_iteration,
                committed_search_node_count=count_committed_search_nodes(state.nodes),
                remaining_search_node_slots=0,
                usage_source="unavailable",
            )
            return _prepare_terminal_or_relation(
                run_dir,
                state,
                terminal_action=terminal_action,
                terminal_reason="maximum committed search nodes reached",
                terminal_source="max_search_nodes",
                runtime_limits=limits,
                profile=profile,
            )

        # The iteration cap prevents another controller allocation. It does
        # not revoke already-authorized Executor output.
        if state.controller_iteration >= state.spec.budget.max_iterations:
            terminal_action: ControllerAction = (
                "ready_for_synthesis" if state.spec.require_final_synthesis else "run_complete"
            )
            return _prepare_terminal_or_relation(
                run_dir,
                state,
                terminal_action=terminal_action,
                terminal_reason="maximum controller iterations reached",
                terminal_source="max_iterations",
                runtime_limits=limits,
                profile=profile,
            )

        action, reason = _progress_controller(
            run_dir,
            state,
            embedding_provider=embedding_provider,
            selection_quantile=validated_quantile,
        )
        terminal_intent: tuple[
            Literal["ready_for_synthesis", "run_complete"],
            str,
            Literal[
                "authorized_synthesis",
                "max_iterations",
                "max_search_nodes",
                "continuation_gate",
                "controller_stop",
            ],
        ] | None = None
        if state.synthesis_request is not None and _has_synthesis_safe_checkpoint(state):
            terminal_intent = (
                "ready_for_synthesis",
                "authorized synthesis request is pending",
                "authorized_synthesis",
            )
        elif action != "continue_controller":
            if reason == "maximum committed search nodes reached":
                source = "max_search_nodes"
            elif reason == "maximum controller iterations reached":
                source = "max_iterations"
            elif (
                state.continuation_gate_records
                and state.continuation_gate_records[-1].decision == "prepare_synthesis"
                and reason == state.continuation_gate_records[-1].reason
            ):
                source = "continuation_gate"
            else:
                source = "controller_stop"
            terminal_intent = (action, reason, source)  # type: ignore[assignment]
        if terminal_intent is not None:
            terminal_action, terminal_reason, terminal_source = terminal_intent
            if _select_executor_parent(state) is not None:
                state.pending_terminal_action = terminal_action
                state.pending_terminal_reason = terminal_reason
                state.pending_terminal_source = terminal_source
                state.pending_terminal_gate_evaluated = False
                state.controller_action = "continue_controller"
                _save_state(run_dir, state)
                continue
            return _prepare_terminal_or_relation(
                run_dir,
                state,
                terminal_action=terminal_action,
                terminal_reason=terminal_reason,
                terminal_source=terminal_source,
                runtime_limits=limits,
                profile=profile,
                entropy_plateau="entropy" in reason.casefold(),
            )
        state.controller_action = action
        _save_state(run_dir, state)


def _result_payload(raw_result: Any) -> dict[str, Any]:
    """Materialize one JSON-safe result snapshot for the whole transaction.

    A caller-provided ``model_dump`` implementation is untrusted and may be
    stateful.  Calling it again after lifecycle validation would make the
    graph commit, result artifact, and recorded hash observe different values.
    """

    if isinstance(raw_result, EpisodeResult):
        dumped: Any = raw_result.model_dump(mode="json")
    elif isinstance(raw_result, Mapping):
        dumped = dict(raw_result)
    else:
        model_dump = getattr(raw_result, "model_dump", None)
        if not callable(model_dump):
            raise TypeError("episode result must be a mapping or a model with model_dump()")
        dumped = model_dump(mode="json")
    if not isinstance(dumped, Mapping):
        raise TypeError("episode result model_dump() must return a mapping")
    detached = json.loads(
        json.dumps(
            dict(dumped),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    if not isinstance(detached, dict):
        raise TypeError("episode result JSON payload must be an object")
    return detached


def _result_identity_hint(raw_result: Any) -> dict[str, Any]:
    """Extract only audit identity without invoking an untrusted dumper twice."""

    hint: dict[str, Any] = {}
    for field_name in ("episode_id", "attempt_id"):
        try:
            value = (
                raw_result.get(field_name)
                if isinstance(raw_result, Mapping)
                else getattr(raw_result, field_name, None)
            )
        except Exception:
            value = None
        if isinstance(value, str):
            hint[field_name] = value
    return hint


def _rejection_outcome(state: AppRunState, request: EpisodeRequest, reason: str) -> CommitOutcome:
    return CommitOutcome(
        accepted=False,
        episode_id=request.episode_id,
        graph_revision_before=state.graph_revision,
        graph_revision_after=state.graph_revision,
        rejection_reason=reason,
    )


def _validate_role_isolation(
    state: AppRunState,
    request: EpisodeRequest,
    payload: Mapping[str, Any],
) -> tuple[RoleIsolationAttestation, str | None]:
    contract = request.role_execution_contract
    if contract.context_manifest_hash != compute_role_context_manifest_hash(request):
        return RoleIsolationAttestation(), "request context manifest hash is inconsistent"
    try:
        result = EpisodeResult.model_validate(payload)
    except Exception as exc:
        return RoleIsolationAttestation(), f"episode result schema validation failed: {exc}"
    attestation = result.role_isolation_attestation
    if contract.isolation_mode == "strict_fresh_context":
        if (
            attestation.isolation_mode != "strict_fresh_context"
            or not attestation.isolation_verified
            or attestation.context_manifest_hash != contract.context_manifest_hash
            or attestation.context_manifest_version != contract.context_manifest_version
            or not attestation.role_session_id
            or attestation.isolation_attestation_source != "runtime_reported"
        ):
            return attestation, "strict role isolation attestation is missing or mismatched"
        used = {
            item.role_session_id
            for item in state.role_session_registry
            if item.role_session_id is not None
        }
        if attestation.role_session_id in used:
            return attestation, "strict role isolation reused role_session_id"
    else:
        if attestation.isolation_attestation_source == "backend_verified":
            return (
                attestation,
                "model/runtime result payload cannot self-assert backend_verified",
            )
        if (
            contract.isolation_mode == "shared_context_single_agent"
            and attestation == RoleIsolationAttestation()
        ):
            attestation = RoleIsolationAttestation(
                isolation_mode="shared_context_single_agent",
                isolation_attestation_source="backend_fallback",
                isolation_verified=False,
            )
        if attestation.isolation_mode != contract.isolation_mode:
            return attestation, "role isolation fallback mode is mismatched"
        if attestation.isolation_verified:
            return (
                attestation,
                "shared or legacy role context cannot claim verified isolation",
            )
    return attestation, None


def _canonicalize_blinded_contract(
    request: EpisodeRequest,
    payload: Mapping[str, Any],
    canonical_node_id_map: Mapping[str, str],
) -> tuple[EpisodeRequest, dict[str, Any]]:
    """Reattach backend-only node identities after blind role execution."""

    if not canonical_node_id_map:
        return request, dict(payload)
    request_payload = request.model_dump(mode="json")
    request_payload["selected_node_revisions"] = {
        canonical_node_id_map.get(node_id, node_id): revision
        for node_id, revision in request_payload["selected_node_revisions"].items()
    }
    if request.role == "relation":
        for pair in request_payload["relation_payload"]["candidate_pairs"]:
            pair["left"]["node_id"] = canonical_node_id_map[pair["left"]["node_id"]]
            pair["right"]["node_id"] = canonical_node_id_map[pair["right"]["node_id"]]
    canonical_request = EpisodeRequest.model_validate(request_payload)

    result_payload = json.loads(
        json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, allow_nan=False)
    )
    original = EpisodeResult.model_validate(result_payload)
    if original.output_hash != compute_output_hash(
        original.structured_output, original.schema_version
    ):
        raise ValueError("output hash mismatch before blinded identity reattachment")
    result_payload["selected_node_revisions"] = {
        canonical_node_id_map.get(node_id, node_id): revision
        for node_id, revision in result_payload["selected_node_revisions"].items()
    }
    output = result_payload.get("structured_output")
    def canonical_ref(value: str) -> str:
        prefix = "node-claim:"
        if value.startswith(prefix):
            node_id = value.removeprefix(prefix)
            return prefix + canonical_node_id_map.get(node_id, node_id)
        return value

    if isinstance(output, dict):
        contributions = output.get("epistemic_contributions")
        if isinstance(contributions, dict):
            for statement in contributions.get("statements", []):
                statement["target_node_id"] = canonical_node_id_map.get(
                    statement["target_node_id"], statement["target_node_id"]
                )
                statement["basis_refs"] = [
                    canonical_ref(ref) for ref in statement.get("basis_refs", [])
                ]
            for edge in contributions.get("edges", []):
                edge["source_ref"] = canonical_ref(edge["source_ref"])
                edge["target_ref"] = canonical_ref(edge["target_ref"])
                edge["basis_refs"] = [
                    canonical_ref(ref) for ref in edge.get("basis_refs", [])
                ]
            for disposition in contributions.get("path_dispositions", []):
                disposition["target_node_id"] = canonical_node_id_map.get(
                    disposition["target_node_id"], disposition["target_node_id"]
                )
                disposition["basis_refs"] = [
                    canonical_ref(ref)
                    for ref in disposition.get("basis_refs", [])
                ]
    if request.role == "relation" and isinstance(output, dict):
        for observation in output.get("observations", []):
            observation["left_node_id"] = canonical_node_id_map[
                observation["left_node_id"]
            ]
            observation["right_node_id"] = canonical_node_id_map[
                observation["right_node_id"]
            ]
    canonical_result = EpisodeResult.model_validate(
        {
            **result_payload,
            "output_hash": compute_output_hash(
                EpisodeResult.model_validate(
                    {
                        **result_payload,
                        "output_hash": original.output_hash,
                    }
                ).structured_output,
                original.schema_version,
            ),
        }
    )
    result_payload = canonical_result.model_dump(mode="json")
    return canonical_request, result_payload


def _identity_rejection(
    run_dir: str | Path,
    state: AppRunState,
    payload: Mapping[str, Any],
    reason: str,
) -> SubmitEpisodeOutcome:
    episode_value = payload.get("episode_id")
    attempt_value = payload.get("attempt_id")
    episode_id = episode_value if isinstance(episode_value, str) else ""
    attempt_id = attempt_value if isinstance(attempt_value, str) else ""
    outcome = CommitOutcome(
        accepted=False,
        episode_id=episode_id,
        graph_revision_before=state.graph_revision,
        graph_revision_after=state.graph_revision,
        rejection_reason=reason,
    )
    _emit_best_effort(
        _event_log(run_dir),
        "output_rejected",
        run_id=state.run_id,
        episode_id=episode_id or None,
        attempt_id=attempt_id or None,
        status="rejected",
        input_graph_revision=state.graph_revision,
        accepted_node_count=0,
        rejection_reason=reason,
        schema_valid=False,
        usage_source="unavailable",
    )
    return SubmitEpisodeOutcome(
        run_id=state.run_id,
        episode_id=episode_id,
        attempt_id=attempt_id,
        commit_outcome=outcome,
        next_controller_action=state.controller_action,
    )


def submit_app_episode_result(
    run_dir: str | Path,
    raw_result: Any,
    *,
    execution_context: DriverExecutionContext | None = None,
) -> SubmitEpisodeOutcome:
    """Validate lifecycle plus result, then commit through the sole graph boundary."""

    state = load_app_run(run_dir)
    _authorize_mutation(state, execution_context)
    try:
        payload = _result_payload(raw_result)
    except Exception as exc:
        return _identity_rejection(
            run_dir,
            state,
            _result_identity_hint(raw_result),
            f"episode result JSON detachment failed: {exc}",
        )
    if state.controller_action in {"ready_for_synthesis", "run_complete", "run_cancelled"}:
        episode_value = payload.get("episode_id")
        attempt_value = payload.get("attempt_id")
        episode_id = episode_value if isinstance(episode_value, str) else ""
        attempt_id = attempt_value if isinstance(attempt_value, str) else ""
        outcome = CommitOutcome(
            accepted=False,
            episode_id=episode_id,
            graph_revision_before=state.graph_revision,
            graph_revision_after=state.graph_revision,
            rejection_reason="controller terminal action is sticky",
        )
        return SubmitEpisodeOutcome(
            run_id=state.run_id,
            episode_id=episode_id,
            attempt_id=attempt_id,
            commit_outcome=outcome,
            next_controller_action=state.controller_action,
        )
    for field_name in ("episode_id", "attempt_id"):
        value = payload.get(field_name)
        if not isinstance(value, str) or not value.strip():
            return _identity_rejection(
                run_dir,
                state,
                payload,
                f"episode result is missing a non-empty {field_name}",
            )
    episode_id = payload["episode_id"]
    attempt_id = payload["attempt_id"]
    try:
        episode = _find_episode(state, episode_id)
        attempt = _find_attempt(episode, attempt_id)
    except KeyError as exc:
        detail = exc.args[0] if exc.args else str(exc)
        return _identity_rejection(
            run_dir,
            state,
            payload,
            f"episode identity lookup failed: {detail}",
        )
    result_path = _attempt_artifact_dir(run_dir, attempt.request) / "result.json"
    submitted_at = _now()
    wall_clock_ms = max(0, round((submitted_at - _parse_time(attempt.granted_at)).total_seconds() * 1000))
    raw_output = payload.get("structured_output")
    returned_node_count = None
    returned_observation_count = None
    if isinstance(raw_output, Mapping):
        if isinstance(raw_output.get("nodes"), list):
            returned_node_count = len(raw_output["nodes"])
        if isinstance(raw_output.get("observations"), list):
            returned_observation_count = len(raw_output["observations"])
    _queue_event(
        state,
        "episode_submitted",
        run_id=state.run_id,
        episode_id=episode_id,
        attempt_id=attempt_id,
        role=episode.role,
        adapter_name="codex-app-main-agent",
        transport_name="current-app-runtime",
        wall_clock_ms=wall_clock_ms,
        retry_count=attempt.attempt_number - 1,
        status="submitted",
        input_graph_revision=attempt.request.input_graph_revision,
        selected_node_count=len(attempt.request.selected_node_revisions),
        returned_node_count=returned_node_count,
        returned_observation_count=returned_observation_count,
        usage_source="unavailable",
    )

    invalid_lifecycle = attempt.status not in {"granted", "in_progress", "completed_uncommitted"}
    not_active = state.active_episode_id != episode_id or state.active_attempt_id != attempt_id
    already_committed = episode.committed_attempt_id is not None
    if _attempt_expired(attempt, at=submitted_at) and not invalid_lifecycle:
        _mark_expired(run_dir, state, attempt)
        reason = "expired attempt cannot commit"
    elif invalid_lifecycle or not_active or already_committed:
        reason = f"attempt lifecycle forbids commit: status={attempt.status}"
    else:
        reason = ""
    if reason and (invalid_lifecycle or not_active or already_committed):
        return _identity_rejection(run_dir, state, payload, reason)
    if not reason:
        expected_envelope = {
            "run_id": attempt.request.run_id,
            "role": attempt.request.role,
            "input_graph_revision": attempt.request.input_graph_revision,
            "selected_node_revisions": attempt.request.selected_node_revisions,
            "schema_version": attempt.request.output_schema_version,
        }
        for field_name, expected in expected_envelope.items():
            if field_name in payload and payload[field_name] != expected:
                reason = {
                    "run_id": "run ID mismatch",
                    "role": "role mismatch",
                    "input_graph_revision": "stale graph revision",
                    "selected_node_revisions": "selected node revisions mismatch",
                    "schema_version": "output schema version mismatch",
                }[field_name]
                break
    if not reason and _contains_backend_authority_forgery(payload):
        reason = "result contains controller-owned or forged backend authority fields"
    attestation = RoleIsolationAttestation()
    if not reason:
        attestation, isolation_error = _validate_role_isolation(
            state, attempt.request, payload
        )
        if isolation_error is not None:
            reason = isolation_error
        else:
            payload["role_isolation_attestation"] = attestation.model_dump(
                mode="json"
            )

    if reason:
        if _repairable_submission_reason(reason):
            return _record_repair_required(
                run_dir,
                state,
                episode,
                attempt,
                reason,
                payload,
            )
        outcome = _rejection_outcome(state, attempt.request, reason)
        if attempt.commit_outcome is None:
            attempt.commit_outcome = outcome
        if attempt.status != "expired":
            attempt.status = "rejected"
            attempt.submitted_at = _iso(submitted_at)
        attempt.failure_reason = reason
        state.active_episode_id = None
        state.active_attempt_id = None
        state.controller_action = "await_operator_decision"
        rejected_path = result_path.with_name(f"rejected_result_{uuid.uuid4().hex}.json")
        _write_json_atomic(rejected_path, payload)
        _queue_event(
            state,
            "output_rejected",
            run_id=state.run_id,
            episode_id=episode_id,
            attempt_id=attempt_id,
            role=episode.role,
            status="rejected",
            input_graph_revision=attempt.request.input_graph_revision,
            accepted_node_count=0,
            selected_node_count=len(attempt.request.selected_node_revisions),
            returned_observation_count=returned_observation_count,
            accepted_observation_count=0 if episode.role in {"judge", "relation"} else None,
            rejection_reason=reason,
            schema_valid=None,
            usage_source="unavailable",
        )
        if episode.role == "relation":
            _queue_event(
                state,
                "relation_result_rejected",
                run_id=state.run_id,
                episode_id=episode_id,
                attempt_id=attempt_id,
                role=episode.role,
                status="rejected",
                input_graph_revision=attempt.request.input_graph_revision,
                selected_pair_count=(
                    0
                    if attempt.request.relation_payload is None
                    else len(attempt.request.relation_payload.candidate_pairs)
                ),
                returned_observation_count=returned_observation_count,
                accepted_observation_count=0,
                rejection_reason=reason,
                schema_valid=None,
                usage_source="unavailable",
            )
        _save_state(run_dir, state)
        try:
            _write_attempt_artifacts(run_dir, attempt)
        except Exception:
            pass
        return SubmitEpisodeOutcome(
            run_id=state.run_id,
            episode_id=episode_id,
            attempt_id=attempt_id,
            commit_outcome=outcome,
            next_controller_action=state.controller_action,
        )

    epistemic_context = _epistemic_reference_context(run_dir, state)
    try:
        commit_request, commit_payload = _canonicalize_blinded_contract(
            attempt.request,
            payload,
            attempt.canonical_node_id_map,
        )
    except Exception as exc:
        commit_request = attempt.request
        commit_payload = payload
        outcome = _rejection_outcome(
            state,
            attempt.request,
            f"blinded identity reattachment failed: {exc}",
        )
        if _repairable_submission_reason(outcome.rejection_reason or ""):
            return _record_repair_required(
                run_dir,
                state,
                episode,
                attempt,
                outcome.rejection_reason or "result preparation failed",
                payload,
            )
        attempt.commit_outcome = outcome
        attempt.status = "rejected"
        attempt.submitted_at = _iso(submitted_at)
        state.active_episode_id = None
        state.active_attempt_id = None
        state.controller_action = "await_operator_decision"
        _save_state(run_dir, state)
        return SubmitEpisodeOutcome(
            run_id=state.run_id,
            episode_id=episode_id,
            attempt_id=attempt_id,
            commit_outcome=outcome,
            next_controller_action=state.controller_action,
        )
    graph = state.graph()
    buffered_events = _BufferedEpisodeEvents()
    outcome = commit_episode_result(
        graph,
        commit_request,
        commit_payload,
        telemetry=buffered_events,  # type: ignore[arg-type]
        epistemic_context=epistemic_context,
    )
    if (
        not outcome.accepted
        and _repairable_submission_reason(outcome.rejection_reason or "")
    ):
        return _record_repair_required(
            run_dir,
            state,
            episode,
            attempt,
            outcome.rejection_reason or "result preparation failed",
            payload,
        )
    attempt.submitted_at = _iso(submitted_at)
    attempt.status = "completed_uncommitted"
    _write_json_atomic(result_path, payload)
    attempt.commit_outcome = outcome
    if outcome.accepted:
        state.replace_graph(graph)
        if state.synthesis_request is not None:
            state.synthesis_request = _canonicalize_synthesis_request(
                state,
                state.synthesis_request,
            )
        attempt.status = "committed"
        episode.committed_attempt_id = attempt_id
        parsed = EpisodeResult.model_validate(commit_payload)
        attempt.result_hash = parsed.output_hash
        attempt.committed_result = parsed.model_copy(deep=True)
        state.role_session_registry.append(
            RoleSessionRecord(
                episode_id=episode_id,
                attempt_id=attempt_id,
                role=episode.role,
                isolation_mode=attempt.request.role_execution_contract.isolation_mode,
                role_session_id=attestation.role_session_id,
                context_manifest_hash=(
                    attempt.request.role_execution_contract.context_manifest_hash
                ),
                context_manifest_version=(
                    attempt.request.role_execution_contract.context_manifest_version
                ),
                isolation_attestation_source=(
                    attestation.isolation_attestation_source
                    if attestation.role_session_id is not None
                    else attempt.request.role_execution_contract.isolation_attestation_source
                ),
                isolation_verified=attestation.isolation_verified,
            )
        )
        if not attestation.isolation_verified:
            state.correlated_error_risk = True
        state.active_episode_id = None
        state.active_attempt_id = None
        state.controller_action = "continue_controller"
        _queue_buffered_events(state, buffered_events)
        _queue_event(
            state,
            "episode_completed",
            run_id=state.run_id,
            episode_id=episode_id,
            attempt_id=attempt_id,
            role=episode.role,
            adapter_name="codex-app-main-agent",
            transport_name="current-app-runtime",
            wall_clock_ms=wall_clock_ms,
            retry_count=attempt.attempt_number - 1,
            status="committed",
            input_graph_revision=attempt.request.input_graph_revision,
            selected_node_count=len(attempt.request.selected_node_revisions),
            returned_node_count=outcome.accepted_node_count if episode.role == "executor" else None,
            accepted_node_count=outcome.accepted_node_count,
            returned_observation_count=(
                outcome.accepted_node_count if episode.role in {"judge", "relation"} else None
            ),
            accepted_observation_count=(
                outcome.accepted_node_count if episode.role in {"judge", "relation"} else None
            ),
            usage_source="unavailable",
            schema_valid=True,
        )
        if episode.role == "relation" and attempt.request.relation_payload is not None:
            granted_candidate_ids = {
                pair.candidate_id
                for pair in attempt.request.relation_payload.candidate_pairs
            }
            enrichment_count = sum(
                candidate.scheduling_class == "enrichment"
                for candidate in state.relation_candidates
                if candidate.candidate_id in granted_candidate_ids
            )
            if enrichment_count:
                committed = _relation_enrichment_pairs_committed(state)
                readiness = state.synthesis_readiness
                _queue_event(
                    state,
                    "relation_enrichment_committed",
                    run_id=state.run_id,
                    episode_id=episode_id,
                    attempt_id=attempt_id,
                    role="relation",
                    status="committed",
                    input_graph_revision=attempt.request.input_graph_revision,
                    graph_revision=state.graph_revision,
                    provisional_selected_node_count=len(
                        []
                        if state.provisional_synthesis_selection is None
                        else state.provisional_synthesis_selection.selected_node_ids
                    ),
                    blocking_pair_count=(None if readiness is None else readiness.blocking_pair_count),
                    resolved_blocking_pair_count=(
                        None if readiness is None else readiness.resolved_blocking_pair_count
                    ),
                    unresolved_blocking_pair_count=(
                        None if readiness is None else readiness.unresolved_blocking_pair_count
                    ),
                    blocking_inventory_complete=(
                        None if readiness is None else readiness.blocking_inventory_complete
                    ),
                    enrichment_candidate_count=enrichment_count,
                    enrichment_pairs_committed=committed,
                    enrichment_pairs_remaining=max(
                        0, state.spec.budget.max_relation_enrichment_pairs - committed
                    ),
                    selected_pair_count=enrichment_count,
                    usage_source="unavailable",
                )
        if episode.role == "relation":
            state.pending_terminal_gate_evaluated = False
            state.provisional_synthesis_selection = None
            state.synthesis_readiness = None
            state.relation_readiness_status = "not_evaluated"
    else:
        attempt.status = "rejected"
        state.active_episode_id = None
        state.active_attempt_id = None
        state.controller_action = "await_operator_decision"
        _queue_buffered_events(state, buffered_events)
    _save_state(run_dir, state)
    try:
        _write_attempt_artifacts(run_dir, attempt)
    except Exception:
        pass
    return SubmitEpisodeOutcome(
        run_id=state.run_id,
        episode_id=episode_id,
        attempt_id=attempt_id,
        commit_outcome=outcome,
        next_controller_action=state.controller_action,
    )


def _transition_attempt(
    run_dir: str | Path,
    episode_id: str,
    attempt_id: str,
    *,
    status: Literal["failed", "cancelled"],
    reason: str,
    execution_context: DriverExecutionContext | None = None,
) -> TransitionOutcome:
    state = load_app_run(run_dir)
    _authorize_mutation(state, execution_context)
    _ensure_nonterminal(state, f"mark an episode {status}")
    episode = _find_episode(state, episode_id)
    attempt = _find_attempt(episode, attempt_id)
    if attempt.status not in {"granted", "in_progress", "completed_uncommitted"}:
        raise ValueError(f"cannot mark attempt {status} from status={attempt.status}")
    if state.active_episode_id != episode_id or state.active_attempt_id != attempt_id:
        raise ValueError("only the active attempt may transition")
    attempt.status = status
    attempt.failure_reason = reason
    state.active_episode_id = None
    state.active_attempt_id = None
    state.controller_action = "await_operator_decision"
    _release_relation_grants(state, attempt.request)
    _queue_event(
        state,
        "episode_failed" if status == "failed" else "episode_cancelled",
        run_id=state.run_id,
        episode_id=episode_id,
        attempt_id=attempt_id,
        role=episode.role,
        status=status,
        input_graph_revision=attempt.request.input_graph_revision,
        rejection_reason=reason,
        usage_source="unavailable",
    )
    _save_state(run_dir, state)
    try:
        _write_attempt_artifacts(run_dir, attempt)
    except Exception:
        pass
    return TransitionOutcome(
        run_id=state.run_id,
        episode_id=episode_id,
        attempt_id=attempt_id,
        status=status,
        controller_action=state.controller_action,
    )


def fail_app_episode(
    run_dir: str | Path,
    episode_id: str,
    attempt_id: str,
    reason: str,
    *,
    execution_context: DriverExecutionContext | None = None,
) -> TransitionOutcome:
    return _transition_attempt(
        run_dir,
        episode_id,
        attempt_id,
        status="failed",
        reason=reason,
        execution_context=execution_context,
    )


def cancel_app_episode(
    run_dir: str | Path,
    episode_id: str,
    attempt_id: str,
    reason: str,
    *,
    execution_context: DriverExecutionContext | None = None,
) -> TransitionOutcome:
    return _transition_attempt(
        run_dir,
        episode_id,
        attempt_id,
        status="cancelled",
        reason=reason,
        execution_context=execution_context,
    )


def _contains_backend_authority_forgery(payload: Mapping[str, Any]) -> bool:
    """Detect fields whose presence is an authority violation, not a typo."""

    output = payload.get("structured_output")

    def authority_visit(value: Any) -> bool:
        if isinstance(value, Mapping):
            for key, child in value.items():
                if key == "source_type" and child in {"backend_derived", "human_confirmed"}:
                    return True
                if authority_visit(child):
                    return True
        elif isinstance(value, list):
            return any(authority_visit(item) for item in value)
        return False

    if authority_visit(payload.get("role_isolation_attestation")) or authority_visit(output):
        return True
    if not isinstance(output, Mapping):
        return False
    if payload.get("role") == "executor":
        for node in output.get("nodes", []):
            if not isinstance(node, Mapping):
                continue
            if CONTROLLER_OWNED_FIELDS.intersection(node):
                return True
            if node.get("status", "frontier") != "frontier":
                return True
            if node.get("node_type") == "synthesis":
                return True
    elif payload.get("role") == "judge":
        for observation in output.get("observations", []):
            if isinstance(observation, Mapping) and (
                (CONTROLLER_OWNED_FIELDS - {"score"}).intersection(observation)
            ):
                return True
    elif payload.get("role") == "relation":
        for observation in output.get("observations", []):
            if isinstance(observation, Mapping) and CONTROLLER_OWNED_FIELDS.intersection(
                observation
            ):
                return True
    return False


def _contains_repository_reference(value: Any) -> bool:
    if isinstance(value, str):
        return value.startswith("repository:")
    if isinstance(value, Mapping):
        return any(_contains_repository_reference(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_repository_reference(item) for item in value)
    return False


def _repairable_submission_reason(reason: str) -> bool:
    return reason.startswith("episode result schema validation failed:") or any(
        marker in reason
        for marker in (
            "output hash mismatch",
            "episode result hash validation failed",
            "unknown local epistemic reference",
            "unknown epistemic reference",
            "unsafe epistemic artifact reference",
            "external_artifact_backed epistemic records require",
            "learning: references are not part",
        )
    )


def _record_repair_required(
    run_dir: str | Path,
    state: AppRunState,
    episode: EpisodeLifecycleRecord,
    attempt: EpisodeAttemptRecord,
    reason: str,
    payload: Any,
) -> SubmitEpisodeOutcome:
    if state.active_episode_id != episode.episode_id or state.active_attempt_id != attempt.attempt_id:
        raise ValueError("repair may only target the active attempt")
    if attempt.status not in {"granted", "in_progress", "completed_uncommitted"}:
        raise ValueError("repair may only target an active attempt lifecycle")
    if _contains_repository_reference(payload):
        reason = (
            "repository: references are not accepted by the epistemic ledger; "
            "use a safe artifact: reference, an explicit external: reference, "
            "or remove the nonessential contribution"
        )
    attempt.repair_count += 1
    attempt.repair_diagnostics.append(reason)
    outcome = _rejection_outcome(state, attempt.request, reason)
    exhausted = attempt.repair_count > 2
    if exhausted:
        attempt.status = "rejected"
        attempt.submitted_at = _iso()
        attempt.failure_reason = reason
        attempt.commit_outcome = outcome
        state.active_episode_id = None
        state.active_attempt_id = None
        state.controller_action = "await_operator_decision"
    else:
        state.controller_action = "episode_required"
    _queue_event(
        state,
        "episode_repair_exhausted" if exhausted else "episode_repair_required",
        run_id=state.run_id,
        episode_id=episode.episode_id,
        attempt_id=attempt.attempt_id,
        role=episode.role,
        status="rejected" if exhausted else "repair_required",
        input_graph_revision=attempt.request.input_graph_revision,
        accepted_node_count=0,
        rejection_reason=reason,
        repair_count=attempt.repair_count,
        usage_source="unavailable",
    )
    repair_path = _attempt_artifact_dir(run_dir, attempt.request) / (
        f"repair_{attempt.repair_count:02d}.json"
    )
    _write_json_atomic(repair_path, {"diagnostic": reason, "payload": payload})
    _save_state(run_dir, state)
    try:
        _write_attempt_artifacts(run_dir, attempt)
    except Exception:
        pass
    return SubmitEpisodeOutcome(
        run_id=state.run_id,
        episode_id=episode.episode_id,
        attempt_id=attempt.attempt_id,
        commit_outcome=outcome,
        next_controller_action=state.controller_action,
        repair_required=not exhausted,
        repair_exhausted=exhausted,
        repair_count=attempt.repair_count,
    )


def record_app_episode_repair_required(
    run_dir: str | Path,
    episode_id: str,
    attempt_id: str,
    reason: str,
    *,
    payload: Any = None,
    execution_context: DriverExecutionContext | None = None,
) -> SubmitEpisodeOutcome:
    """Record one bounded format repair when transport JSON cannot be parsed."""

    state = load_app_run(run_dir)
    _authorize_mutation(state, execution_context)
    _ensure_nonterminal(state, "record an episode repair")
    episode = _find_episode(state, episode_id)
    attempt = _find_attempt(episode, attempt_id)
    return _record_repair_required(run_dir, state, episode, attempt, reason, payload)


def cancel_app_run(
    run_dir: str | Path,
    reason: str,
    *,
    requested_by: Literal["user", "main_agent"] = "main_agent",
    execution_context: DriverExecutionContext | None = None,
) -> AppRunState:
    """Terminate a run while preserving its graph and complete audit history."""

    if not reason.strip():
        raise ValueError("cancel-run requires a non-empty reason")
    state = load_app_run(run_dir)
    _authorize_mutation(state, execution_context)
    if state.controller_action == "run_cancelled":
        return state
    _ensure_nonterminal(state, "cancel the run")
    active = _active_attempt(state)
    if active is not None:
        episode, attempt = active
        attempt.status = "cancelled"
        attempt.failure_reason = reason
        _release_relation_grants(state, attempt.request)
        _queue_event(
            state,
            "episode_cancelled",
            run_id=state.run_id,
            episode_id=episode.episode_id,
            attempt_id=attempt.attempt_id,
            role=episode.role,
            status="cancelled",
            input_graph_revision=attempt.request.input_graph_revision,
            rejection_reason=reason,
            usage_source="unavailable",
        )
    state.active_episode_id = None
    state.active_attempt_id = None
    state.pending_terminal_action = None
    state.pending_terminal_reason = None
    state.pending_terminal_source = None
    state.pending_terminal_gate_evaluated = False
    state.provisional_synthesis_selection = None
    state.synthesis_readiness = None
    state.relation_readiness_status = "not_evaluated"
    cancelled_at = _iso()
    state.run_cancellation = RunCancellationRecord(
        reason=reason,
        requested_by=requested_by,
        graph_revision=state.graph_revision,
        cancelled_at=cancelled_at,
    )
    state.controller_action = "run_cancelled"
    _queue_event(
        state,
        "run_cancelled",
        run_id=state.run_id,
        status="cancelled",
        input_graph_revision=state.graph_revision,
        graph_revision=state.graph_revision,
        rejection_reason=reason,
        requested_by=requested_by,
        usage_source="unavailable",
    )
    _save_state(run_dir, state)
    return state


def retry_app_episode(
    run_dir: str | Path,
    episode_id: str,
    *,
    selected_by: Literal["user", "main_agent", "run_default"] = "main_agent",
    wall_clock_seconds: int | None = None,
    execution_context: DriverExecutionContext | None = None,
) -> TransitionOutcome:
    """Retry one explicitly terminal, non-committed attempt."""

    state = load_app_run(run_dir)
    _authorize_mutation(state, execution_context)
    _ensure_nonterminal(state, "retry an episode")
    active = _active_attempt(state)
    if active is not None:
        raise ValueError(
            "an active attempt cannot be retried; use fail-attempt or "
            "cancel-attempt first"
        )
    episode = _find_episode(state, episode_id)
    if episode.committed_attempt_id is not None:
        raise ValueError("a committed episode cannot be retried")
    previous = episode.attempts[-1]
    previous_status = previous.status
    if previous_status not in {"rejected", "failed", "cancelled", "expired"}:
        raise ValueError(
            "retry requires a rejected, failed, cancelled, or expired attempt; "
            f"status={previous_status}"
        )
    if previous.attempt_number > previous.request.runtime_limits.max_retries:
        # A failed retry request must not invalidate work which is still
        # legitimately active and submittable.  A non-active rejected
        # Relation attempt, on the other hand, has no future commit path once
        # its retry budget is exhausted, so release that durable grant.
        if active is None and previous.request.role == "relation":
            _release_relation_grants(state, previous.request)
            previous.retry_exhaustion_released = True
            # Relation is a mandatory readiness obligation. Once this logical
            # episode has no remaining retry, return its candidates to the
            # controller so a fresh bounded Relation episode can be granted;
            # leaving await_operator_decision here has no general continue API
            # and can deadlock policies that disallow synthesis commands.
            state.controller_action = "continue_controller"
            _save_state(run_dir, state)
            return TransitionOutcome(
                run_id=state.run_id,
                episode_id=episode_id,
                attempt_id=previous.attempt_id,
                status=previous.status,
                controller_action="continue_controller",
                reason="episode retry limit exhausted; Relation grants released",
            )
        raise ValueError("episode retry limit exhausted")
    previous.status = "superseded"
    previous.superseded_from_status = previous_status
    state.active_episode_id = None
    state.active_attempt_id = None

    graph = state.graph()
    limits_payload = previous.request.runtime_limits.model_dump(mode="json")
    limits_payload["selected_by"] = selected_by
    if wall_clock_seconds is not None:
        limits_payload["wall_clock_seconds"] = wall_clock_seconds
    limits = RuntimeLimits.model_validate(limits_payload)
    if previous.request.role == "executor":
        parent_id = previous.request.parent_node_id
        if parent_id is None:
            raise ValueError("Executor retry is missing parent_node_id")
        parent = graph.node_by_id(parent_id)
        if parent is None or parent.status != "frontier":
            raise ValueError("retry parent is no longer an expandable committed node")
        request = build_executor_episode_request(
            graph,
            parent,
            run_id=state.run_id,
            iteration=previous.request.executor_payload.iteration if previous.request.executor_payload else 1,
            max_returned_children=previous.request.max_returned_children or 0,
            objective=previous.request.objective,
            constraints=(previous.request.executor_payload.constraints if previous.request.executor_payload else []),
            coverage_requirements=list(previous.request.coverage_requirements),
            allowed_output_types=list(previous.request.allowed_output_types),
            native_orchestration_allowed=previous.request.native_orchestration_allowed,
            runtime_limits=limits,
            tool_policy=previous.request.tool_policy,
            transport_hints=previous.request.transport_hints,
            isolation_mode=state.spec.role_isolation_mode,
            previous_role_session_ids=[
                item.role_session_id
                for item in state.role_session_registry
                if item.role_session_id is not None
            ],
        )
    elif previous.request.role == "relation":
        if previous.request.relation_payload is None:
            raise ValueError("Relation retry is missing relation_payload")
        candidate_ids = {
            pair.candidate_id for pair in previous.request.relation_payload.candidate_pairs
        }
        candidates_by_id = {
            candidate.candidate_id: candidate
            for candidate in state.relation_candidates
            if candidate.candidate_id in candidate_ids
            and candidate.status in {"pending", "granted"}
        }
        candidates = [
            candidates_by_id[pair.candidate_id]
            for pair in previous.request.relation_payload.candidate_pairs
            if pair.candidate_id in candidates_by_id
        ]
        if len(candidates) != len(candidate_ids):
            raise ValueError("Relation retry candidates are no longer current grants")
        retry_cap = state.spec.budget.max_relation_pairs_per_episode
        if all(candidate.scheduling_class == "enrichment" for candidate in candidates):
            retry_cap = min(
                retry_cap,
                max(
                    0,
                    state.spec.budget.max_relation_enrichment_pairs
                    - _relation_enrichment_pairs_committed(state),
                ),
            )
        retry_candidates = select_node_disjoint_relation_batch(
            candidates,
            max_pairs=retry_cap,
            maximize_material_priority=(
                state.spec.role_isolation_mode != "legacy_unverified"
            ),
        )
        if not retry_candidates:
            raise ValueError("Relation retry has no node-disjoint candidates within remaining budget")
        request = build_relation_episode_request(
            graph,
            retry_candidates,
            run_id=state.run_id,
            problem=state.spec.problem,
            goal=state.spec.goal,
            constraints=list(state.spec.constraints),
            provisional_synthesis_node_ids=(
                []
                if state.provisional_synthesis_selection is None
                else state.provisional_synthesis_selection.selected_node_ids
            ),
            max_relation_pairs_per_episode=state.spec.budget.max_relation_pairs_per_episode,
            rubric_version=previous.request.relation_payload.rubric_version,
            native_orchestration_allowed=previous.request.native_orchestration_allowed,
            runtime_limits=limits,
            tool_policy=previous.request.tool_policy,
            transport_hints=previous.request.transport_hints,
            isolation_mode=state.spec.role_isolation_mode,
            previous_role_session_ids=[
                item.role_session_id
                for item in state.role_session_registry
                if item.role_session_id is not None
            ],
        )
        retry_candidate_ids = {candidate.candidate_id for candidate in retry_candidates}
        for candidate in candidates:
            if candidate.candidate_id not in retry_candidate_ids:
                candidate.status = "pending"
                candidate.granted_episode_id = None
                candidate.granted_attempt_id = None
    else:
        raise ValueError(f"retry is not implemented for role={previous.request.role}")
    # A retry is another attempt of the same logical episode.
    request.episode_id = episode_id
    bind_role_execution_contract(
        request,
        isolation_mode=state.spec.role_isolation_mode,
        previous_role_session_ids=[
            item.role_session_id
            for item in state.role_session_registry
            if item.role_session_id is not None
        ],
    )
    if request.role == "relation":
        assert request.relation_payload is not None
        retry_candidate_ids = {
            pair.candidate_id for pair in request.relation_payload.candidate_pairs
        }
        for candidate in state.relation_candidates:
            if candidate.candidate_id in retry_candidate_ids:
                candidate.status = "granted"
                candidate.granted_episode_id = episode_id
                candidate.granted_attempt_id = request.attempt_id
    granted_at = _now()
    deadline = None
    if limits.wall_clock_seconds is not None:
        deadline = granted_at + timedelta(seconds=limits.wall_clock_seconds)
    attempt = EpisodeAttemptRecord(
        attempt_id=request.attempt_id,
        attempt_number=previous.attempt_number + 1,
        status="in_progress",
        request=request,
        request_hash=_episode_request_hash(request),
        granted_at=_iso(granted_at),
        deadline_at=None if deadline is None else _iso(deadline),
        canonical_node_id_map=dict(request._canonical_node_id_map),
    )
    episode.attempts.append(attempt)
    state.active_episode_id = episode_id
    state.active_attempt_id = attempt.attempt_id
    state.controller_action = "episode_required"
    _queue_event(
        state,
        "episode_superseded",
        run_id=state.run_id,
        episode_id=episode_id,
        attempt_id=previous.attempt_id,
        role=episode.role,
        status="superseded",
        input_graph_revision=previous.request.input_graph_revision,
        usage_source="unavailable",
    )
    for event_type, status in (("episode_granted", "granted"), ("episode_started", "in_progress")):
        _queue_event(
            state,
            event_type,
            run_id=state.run_id,
            episode_id=episode_id,
            attempt_id=attempt.attempt_id,
            role=episode.role,
            adapter_name="codex-app-main-agent",
            transport_name="current-app-runtime",
            retry_count=attempt.attempt_number - 1,
            status=status,
            input_graph_revision=request.input_graph_revision,
            usage_source="unavailable",
        )
    _save_state(run_dir, state)
    try:
        _write_attempt_artifacts(run_dir, previous)
        _write_attempt_artifacts(run_dir, attempt)
    except Exception:
        pass
    return TransitionOutcome(
        run_id=state.run_id,
        episode_id=episode_id,
        attempt_id=attempt.attempt_id,
        status="in_progress",
        controller_action="episode_required",
        request=request,
    )


def request_app_synthesis(
    run_dir: str | Path,
    request: SynthesisControlRequest,
    *,
    execution_context: DriverExecutionContext | None = None,
) -> AppRunState:
    """Apply the existing OperatorPolicy authorization without committing synthesis."""

    state = load_app_run(run_dir)
    _authorize_mutation(state, execution_context)
    _ensure_nonterminal(state, "request synthesis")
    if _active_attempt(state) is not None:
        raise ValueError("synthesis cannot be requested while an episode attempt is active")
    for episode in state.episodes:
        if episode.committed_attempt_id is not None:
            continue
        latest = episode.attempts[-1]
        if (
            latest.status in {"rejected", "failed", "cancelled", "expired"}
            and not latest.retry_exhaustion_released
        ):
            role_label = "Relation " if episode.role == "relation" else ""
            raise ValueError(
                f"unresolved {role_label}attempt must be retried before synthesis can be requested"
            )
    request = SynthesisControlRequest.model_validate(request.model_dump(mode="json"))
    authorize_synthesis_control(state.spec, request)
    request = _canonicalize_synthesis_request(state, request)
    state.synthesis_request = request
    if state.pending_terminal_action is not None:
        # A previously pending algorithmic ``run_complete`` may be waiting on
        # Relation recovery.  A newly authorized synthesis command changes the
        # intended terminal action, but only once a pending safe-boundary gate
        # already exists; a brand-new run must still reach its first Judge and
        # controller checkpoint.
        state.pending_terminal_action = "ready_for_synthesis"
        state.pending_terminal_reason = "authorized synthesis request is pending"
        state.pending_terminal_source = "authorized_synthesis"
    # The authorization records stop intent.  `next-episode` performs the
    # Relation readiness gate before a new sticky terminal action is committed.
    state.controller_action = "continue_controller"
    _save_state(run_dir, state)
    return state


def rotate_app_execution_capability(
    run_dir: str | Path,
    execution_context: DriverExecutionContext,
    next_capability: str,
) -> AppRunState:
    """Rotate only the enforcement capability after validating current authority."""

    if len(next_capability) < 32:
        raise ValueError("next capability must contain at least 32 characters")
    state = load_app_run(run_dir)
    _authorize_mutation(state, execution_context)
    if state.execution_contract.mode != "hook_enforced_v1":
        raise ValueError("capability rotation applies only to hook-enforced runs")
    state.execution_contract.capability_hash = _capability_hash(next_capability)
    object.__setattr__(state, "_driver_capability_proof", next_capability)
    _save_state(run_dir, state)
    return state


def rebind_app_execution_contract(
    run_dir: str | Path,
    execution_context: DriverExecutionContext,
    *,
    next_session_id: str,
    next_manifest_identity_hash: str,
    next_capability: str,
    driver_protocol_version: str,
) -> AppRunState:
    """Transfer one nonterminal enforced run to a replacement Codex session."""

    if not next_session_id:
        raise ValueError("next enforcement session_id is required")
    if len(next_capability) < 32:
        raise ValueError("next capability must contain at least 32 characters")
    if len(next_manifest_identity_hash) != 64:
        raise ValueError("next manifest identity hash must be sha256")
    state = load_app_run(run_dir)
    _authorize_mutation(state, execution_context)
    _ensure_nonterminal(state, "resume an enforced run in another session")
    if state.execution_contract.mode != "hook_enforced_v1":
        raise ValueError("session transfer applies only to hook-enforced runs")
    previous_session_id = state.execution_contract.enforcement_session_id
    state.execution_contract.enforcement_session_id = next_session_id
    state.execution_contract.manifest_identity_hash = next_manifest_identity_hash
    state.execution_contract.capability_hash = _capability_hash(next_capability)
    state.execution_contract.driver_protocol_version = driver_protocol_version
    object.__setattr__(state, "_driver_capability_proof", next_capability)
    _queue_event(
        state,
        "driver_session_rebound",
        run_id=state.run_id,
        status="resumed",
        previous_session_id=previous_session_id,
        next_session_id=next_session_id,
        input_graph_revision=state.graph_revision,
        graph_revision=state.graph_revision,
        usage_source="unavailable",
    )
    _save_state(run_dir, state)
    return state


def app_run_status(
    run_dir: str | Path,
    *,
    execution_context: DriverExecutionContext | None = None,
) -> AppRunState:
    state = load_app_run(run_dir)
    active = _active_attempt(state)
    if active is not None and _attempt_expired(active[1]):
        _authorize_mutation(state, execution_context)
    if active is not None and _attempt_expired(active[1]):
        _mark_expired(run_dir, state, active[1])
        _save_state(run_dir, state)
        try:
            _write_attempt_artifacts(run_dir, active[1])
        except Exception:
            pass
    if (
        state.controller_action in {"ready_for_synthesis", "run_complete"}
        and state.synthesis_readiness is None
    ):
        # Persisted pre-Relation terminal runs remain sticky and are never
        # migrated or reopened.  The status response labels the missing gate.
        state.relation_readiness_status = "legacy_unchecked"
    return state
