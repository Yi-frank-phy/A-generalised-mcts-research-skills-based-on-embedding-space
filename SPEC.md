# DTE `new` Release Specification

## 1. Authority and scope

This specification defines the executable contract of the `new` release line.

Normative authority is intentionally split by responsibility:

1. `docs/PHYSICS.md` — mathematical/controller physics. It is the only authority for the meaning of geometry, proper volume, value, occupancy, entropy, uncertainty, UCB, and allocation temperature.
2. `docs/DESIGN.md` — release architecture and product-line boundaries.
3. `SPEC.md` — executable data, lifecycle, persistence, packaging, and CI requirements.

If prose elsewhere conflicts with these files on branch `new`, these three files win in the order appropriate to their responsibility. Ordinary engineering changes must not reinterpret `docs/PHYSICS.md` or `docs/DESIGN.md`.

The parallel branch `old` preserves the direct-node-embedding/RBF-KDE controller. `new` and `old` are independent release lines; neither is conceptually subordinate to `main`.

## 2. Canonical searchable state

Every actively searchable node on `new` must contain one completed research transition with all of:

```text
retrospective_method: non-empty string
epistemic_change_kind: new_understanding | sharper_unknown | no_material_change
epistemic_change: non-empty string
```

The canonical controller embedding (`METHOD_EPISTEMIC_TRANSITION_V2`) is derived only from `(retrospective_method, epistemic_change)` as defined in `docs/PHYSICS.md`; `epistemic_change_kind` remains required structured metadata on every active node and is excluded from the canonical scoring embedding.

The following fields are not part of canonical controller embedding:

```text
epistemic_change_kind (required node metadata; excluded from canonical scoring embedding)
claim
rationale
question/context Q
Judge score
parent identifiers
UCB/allocation telemetry
runtime/session metadata
```

Seed producers and Executor outputs must provide completed-transition data directly. Active producer boundaries (`create_app_run` / `hook-driver init`, `validate_adapter_output`, and `commit_episode_result`) fail closed when an active node lacks a valid, non-blank completed transition; they must not reconstruct it from claim text as a compatibility fallback.

Default seed scope differs by entrypoint: standalone `runner.py` fallback seeds (`seed_transitions.py`) supply problem-independent cold-start transitions only when `initial_nodes` are omitted. App-native `hook-driver init` / `create_app_run` uses caller-supplied, problem-grounded `initial_nodes`, whose transitions may vary across problems while the packaged reference atlas remains fixed and merges with each run's unique initial transitions.

## 3. Frontier lifecycle

The active frontier contains completed transitions that are available for continuation.

For a selected parent:

1. the parent remains in immutable history/provenance;
2. the parent leaves the active frontier after its continuation is committed;
3. committed completed children enter the frontier according to the granted expansion contract;
4. continuation therefore replaces consumed frontier state rather than appending an indefinitely reusable parent.

Under the default single-step `one_action_boltzmann_v1` policy on `new`, each Executor authorization selects 1 parent for at most 1 completed child transition (`max_returned_children = 1`, clipped by remaining node budget). Every accepted Executor commit retires the executed parent, inserts the committed child (if any), records any realized execution transition, and forces full controller recomputation on the replaced frontier before authorizing the next Executor episode.

Failure, retry, empty, and stopping rules:

- Rejected, failed, cancelled, or expired attempts do not retire the parent, consume budget, or create realized execution returns.
- Retries of the same episode never double-count committed nodes, budget, or execution returns.
- Empty Executor commits (`nodes=[]`) retire the parent without creating a child transition or realized return.
- Hard caps (`max_committed_search_nodes`, `max_iterations`), the continuation gate, or an empty active frontier terminate cleanly before the next allocation.

## 4. Controller ownership

`src/dte_backend/**` is the production controller implementation on `new`.

The backend alone may:

- freeze/reconstruct the reference atlas;
- embed canonical completed transitions;
- compute intrinsic distances and proper-volume observables;
- reconstruct realized parent→child returns and local `V`;
- compute live occupancy, entropy-matched reward uncertainty `SD`, and `U = V + SD`;
- determine allocation temperature and expansion allocation;
- enforce hard run/node/episode budgets;
- commit graph-state transitions;
- decide whether another iteration, relation work, or synthesis is permitted.

External model runtimes may perform bounded Seed, Executor, Relation, or Synthesis episodes, but they cannot directly mutate controller state or allocate search budget.

Realized returns `R` are measured exclusively from immutable committed execution transition records (`ExecutionTransitionRecord`: executed parent ID, committed child ID, and canonical three-field snapshots captured at commit time). Execution edges remain distinct from semantic reference `parent_ids` and equivalent-merge ancestry rewrites. Format, protocol, and execution integrity checks stay separate from mathematical-truth review; scientific or truth judgment never enters controller eligibility, reward `R`, `V`, `SD`, `U`, or parent selection.

No production runtime on `new` may depend on `src/dte_nextgen/**`.

## 5. Frozen reference atlas

A run uses the frozen-atlas contract in `docs/PHYSICS.md` and `docs/DESIGN.md`.

The release provides a problem-independent geometry-only reference atlas. At run initialization, the backend combines the packaged reference cells with the run's initial completed transitions and freezes the embedding/geometry/volume identity required by the controller.

Reference cells:

- are never live frontier nodes;
- are never realized research evidence;
- do not count as UCB visits;
- do not receive Judge scores;
- exist only to define geometry and measure.

Within one run, the atlas identity and volume gauge are fixed. Raw transition edges are durable evidence; numeric returns from a different atlas identity must not be reused without remeasurement.

## 6. Episode boundary

The normative external execution boundary is transport-neutral:

```text
EpisodeRequest -> EpisodeResult
```

The backend owns request grants, revisions, role, parent selection, maximum returned children, allowed output schema, deadlines, and commit validation.

Executor grants explicitly require completed-transition data plus substantive `claim`, `rationale`, `assumptions`, `evidence`, `risks`, and anti-ratchet discipline for every proposed child. Active producer boundaries reject missing or blank required fields, and model-authored results cannot pre-authorize controller metrics or graph revisions. Specifically, newly submitted Executor children validated through `validate_adapter_output` and `commit_episode_result` fail closed when `claim`, `rationale`, `retrospective_method`, or `epistemic_change` is blank or unambiguous placeholder-only boilerplate (including Unicode punctuation-only strings, matched ASCII/Unicode wrappers, and obvious multilingual fillers); softer diagnostics (such as verbatim `claim`/`epistemic_change` duplication, `new_understanding` without populated `assumptions`/`evidence`/`risks`, or placeholder items in optional lists) are emitted as nonblocking advisory warnings (surfaced via `CommitOutcome.advisory_warnings` and `nodes_committed` telemetry, and logged by `validate_adapter_output`) without affecting eligibility or controller scores. Legitimate negative results, honest `no_material_change`, ordinary non-English prose, valid technical uses of words such as `"placeholder"`, the canonical three-field transition embedding, and historical persisted runs remain preserved.

Runtime thread IDs, response IDs, subagent traces, and compaction summaries are observability metadata rather than graph facts.

## 7. Budgets and allocation

Hard resource limits remain outside the UCB objective. Cost or quota penalties must not be added to `U` unless `docs/PHYSICS.md` is intentionally changed.

The backend enforces the configured run contracts for at least:

```text
max_committed_search_nodes
max_iterations
allocation_mass_per_iteration
max_children_per_iteration
max_relation_pairs_per_episode
max_relation_enrichment_pairs
```

Committed-node budget is non-renewable. Merge or archival may reduce current graph complexity but does not refund already-spent node budget.

Allocation uses the controller output defined in `docs/PHYSICS.md` and is then clipped by hard remaining budgets at request and commit boundaries.

The default allocation contract on `new` is `BudgetSpec.allocation_policy = "one_action_boltzmann_v1"`:

- **Parents per authorization**: 1 parent chosen from the active frontier via Boltzmann probabilities `p_i ∝ exp(U_i / T)` (with `T` entropy-matched to `H_frontier`) and categorical quantile selection `select_next_index(p, q)` using an explicit or deterministically derived audited quantile `q ∈ [0, 1)`. (Setting a child cap to 1 with argmax does NOT implement quantile selection.)
- **Children per authorization**: at most 1 completed child transition (`max_returned_children = 1`, clipped by hard remaining node budget).
- **Recomputation boundary**: every accepted Executor commit retires the executed parent, inserts the committed child, records the realized execution transition, and forces full controller recomputation on the replaced frontier before authorizing the next Executor episode.
- **Failure / retry / empty / stopping handling**: rejected, failed, cancelled, or expired attempts do not retire the parent, consume budget, or create execution returns; retries of the same episode never double-count; empty Executor commits (`nodes=[]`) retire the parent without creating a child or realized return; hard caps (`max_committed_search_nodes`, `max_iterations`, continuation gate, empty frontier) terminate cleanly before the next allocation.
- **Explicit batch compatibility mode (`batch_quota_compat_v1`)**: opt-in only via `BudgetSpec.allocation_policy`, explicitly named and recorded on every `ControllerIterationRecord` and observability summary for separate comparison.

## 8. Persistence and replay

Persistent state must retain enough information to reconstruct the same controller semantics after restart, including:

- completed transition fields;
- graph and node revisions;
- immutable committed execution transition records (`ExecutionTransitionRecord`: executed parent ID, committed child ID, and canonical three-field snapshots captured at commit time), kept distinct from semantic reference `parent_ids` and equivalent-merge ancestry rewrites;
- initial completed transitions needed by the frozen-atlas contract;
- embedding provider/model/dimension or equivalent provider identity;
- controller configuration that participates in atlas identity (and the active `allocation_policy`);
- episode and provenance ledgers required for accepted commits.

Realized returns `R` are measured exclusively from committed `ExecutionTransitionRecord` entries produced by accepted Executor outputs; retries never double-count. When the frozen atlas changes, returns are remeasured from the persisted raw canonical three-field snapshots rather than reusing numeric returns from a different atlas. Valid pre-execution-history persisted runs (missing `execution_transitions` and `allocation_policy`, such as #56/#57 runs) verify their original `initial_nodes` digest before upgrading `initial_nodes_hash` in memory, preserve `batch_quota_compat_v1` without rewriting disk bytes on load, and fail closed on altered snapshots. Unrestorable legacy execution history is explicitly tagged `legacy_inferred_unverified` and never silently represented as verified execution provenance.

Format, protocol, and execution integrity checks remain separate from mathematical-truth review; scientific or truth judgment never enters controller eligibility, reward `R`, `V`, `SD`, `U`, or parent selection.

Compatibility telemetry names may survive migration only when their `new` meaning is explicit. A legacy field name must never silently restore legacy controller physics.

## 9. Synthesis and relation boundaries

Relation/Merge and Synthesis remain bounded semantic graph operations. They do not redefine controller reward, uncertainty, or UCB.

Relation output may classify semantic relationships and propose graph-maintenance actions, but backend validation/commit remains authoritative. Synthesis consumes the terminal handoff selected by backend readiness logic; it does not retroactively alter historical controller evidence.

## 10. Packaging and release

`new` must be independently releasable as:

- the repository Skill bundle; and
- the backend wheel.

The production Skill bundle inventory is generated from the current release tree by `scripts/generate_bundle_manifest.py`. CI regenerates the manifest before verification and package installation, then synchronizes the managed-template copy. Installed bundles remain tamper-checked against their generated manifest.

A release candidate is gated by the repository CI matrix across supported Linux/Windows Python versions, full `pytest`, smoke workflow, wheel installation outside the checkout, repository Skill-bundle installation, and manifest/tamper verification.

Direct pushes to `new` and `old` must trigger CI in addition to pull-request CI.

## 11. Repository hygiene

Production code lives under `src/dte_backend/**`.

`delete/**` is a temporary manual-review quarantine and is not authority, runtime code, or production bundle content. Files there may be removed after owner review.

The final `new` tree should not retain active development handoffs, intermediate theory drafts, superseded nextgen controller implementations, or duplicate mathematical authorities.

## 12. Superseded semantics

On branch `new`, the following must not regain production authority without an explicit theory change to `docs/PHYSICS.md`:

- direct claim embedding as controller state;
- embedding `epistemic_change_kind` inside the canonical scoring vector (`METHOD_EPISTEMIC_TRANSITION_V1`);
- neural-network-predicted `SD` / learned Gaussian-SD critic heads (`SD` must always be computed deterministically from proper-volume geometry);
- ordinary RBF-KDE `1/sqrt(N rho)` uncertainty;
- Judge score as `V`;
- MMD return as canonical `V` evidence;
- `V + T log 2` as UCB;
- node-local `[0,1]` proper-volume normalization;
- required tangent/metric-tensor/value-gradient machinery;
- hidden compatibility fallbacks that reconstruct missing transition state from claim text.

## 13. Change policy

A normal code change may update implementation, tests, operational docs, generated release metadata, or this executable specification when behavior is clarified without changing controller physics.

A theory-affecting change must be explicit: update `docs/PHYSICS.md`, `docs/DESIGN.md`, relevant tests, and the theory-lock digests together, with the reason/evidence recorded in the change itself. Silent mathematical drift is a release failure.
