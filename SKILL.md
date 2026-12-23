---
name: evolving-frontier-research
description: "Use when running structured frontier-search research for deep mathematical, physical, academic, proof, derivation, or conceptual questions through the backend-controlled DTE protocol and Codex App native episode loop."
---

# Evolving Frontier Research Skill

This file is the primary runtime instruction for slash-command usage. A Codex agent invoking this skill should not require the user to read separate docs before the first run.

The old internal shorthand may appear in Python module names such as `dte_backend`, but the public skill name is **Evolving Frontier Research Skill**.

## Slash-command intent

Use this skill when the user invokes a structured deep-research command, asks for extreme-depth research, wants a Codex-backed research agent, or wants a structured mathematical/physical/academic exploration rather than a direct one-shot answer.

Typical invocation:

```text
/evolving-frontier-research <research task>
```

On invocation in Codex App / Work, use the App-native driver loop below. The current main agent performs bounded episodes itself and may use opaque native subagents. Do not use the flexible `run` helper or spawn a second Codex process to simulate native orchestration. `strict-run --mode real` remains the compatible headless/legacy entrypoint.

## Codex App native driver loop

The normal enforced App path is:

```text
hook-driver activate/init
-> hook-driver step
-> perform the bounded request in the current App runtime
-> hook-driver submit one strict EpisodeResult
-> inspect verified receipt/CommitOutcome/controller action
-> repeat -> hook-driver handoff
```

Production App commands:

```bash
python -m dte_backend hook-driver activate
python -m dte_backend hook-driver init --spec <spec.json> --nodes <committed-nodes.json>
python -m dte_backend hook-driver step [--selection-quantile <q>]
python -m dte_backend hook-driver request --chunk-index <n>
python -m dte_backend hook-driver resume --run-id <run-id>
python -m dte_backend hook-driver submit --result <result.json>
python -m dte_backend hook-driver control --action retry|fail-attempt|cancel-attempt|cancel-run|request-synthesis
python -m dte_backend hook-driver status
python -m dte_backend hook-driver handoff
```

Before a production App run, the installed lifecycle definition must pass the
static installer check, be trusted in `/hooks`, survive a full App restart, and
pass the two live event-delivery probes documented in `hooks/README.md`.
`install_dte_hooks.py --verify` alone is not proof that the running App delivered
`UserPromptSubmit` or `PreToolUse`. A probe never creates a DTE manifest. If the
probe is absent, stop as an App-integration failure; do not fall back to direct
mutators or present an uncommitted research run as DTE output.
The trusted handler must pin both the dispatcher content hash and the exact
supplying Skill root. During an active run, do not modify any file under that
Skill's `src/dte_backend`; both `python -m dte_backend` and `dte-backend`
entrypoints are subject to the same production-path restrictions.

`step` returns a compact request reference; read every immutable UTF-8 chunk with
`hook-driver request --chunk-index N`. Re-reading or repeating `step`, `request`,
or `status` never consumes an attempt or rotates capability. Use `resume` only
after `init` returns `resume_available` for the same invocation in a new session.
Optional `--selection-quantile <q>` (`q ∈ [0, 1)`) on `hook-driver step` or
compatibility `next-episode` supplies an explicit audited quantile for
categorical Boltzmann selection without changing controller physics.

Use `hook-driver control` for explicit retry, attempt failure/cancellation, run
cancellation, and synthesis requests. An active attempt cannot be retried:
record `fail-attempt` or `cancel-attempt` first. `cancel-run` terminates the run;
the legacy `cancel` spelling is only a compatibility alias. Late output from
cancelled, expired, failed, superseded, rejected, or committed attempts cannot
be resubmitted as success. Direct App mutator CLIs are legacy/development
interfaces and fail closed for `hook_enforced_v1` runs.

JSON/schema, recomputable output-hash, and malformed epistemic-reference errors
receive at most two `repair_required` responses on the same attempt. A third
invalid submission enters operator decision. `repository:` is not a ledger
prefix; replace it with a safe `artifact:`, explicit `external:`, or remove the
nonessential contribution. Identity, revision, authority, forged backend fields,
and stale/late submissions remain hard failures.

Every request carries a versioned role execution contract. Payload filtering is
not context isolation. In `strict_fresh_context`, execute Executor,
Relation, and any natural-language Synthesis in a genuinely fresh role session
and return the runtime-reported session ID plus the exact request manifest hash.
The request states a requirement and never pre-claims verification.
Model-authored output may use host `runtime_reported` attestation, but must
never self-assert `backend_verified`; DTE cannot prove hidden provider-internal
isolation when the host exposes no stronger primitive.
Missing, mismatched, or reused proof must be submitted as failure; do not retry
it as shared isolation. The current App main conversation is
`shared_context_single_agent`: it may be used only when that fallback is
explicit in the RunSpec, must return `isolation_verified=false`, and must be
reported as correlated-error risk rather than independent review.

The main agent may reason, use tools, and delegate native subagents inside the request. For a sufficiently complex episode, it should decompose work according to the problem, parallelize independent routes, avoid redundant internal branches, reconcile disagreements, and return one integrated role-valid result. No fixed subagent count or topology is required. It must not choose global allocation, hand-fill controller fields, directly edit graph state, skip submit validation, or substitute a chat/Markdown answer for committed output. Keep progress concise. Do not expose or reconstruct internal subagent names, routing, transcripts, hidden reasoning, tokens, quota, or a complete hidden topology. Aggregate runtime diagnostics may be used only when the provider/runtime or main agent explicitly reports them; otherwise they remain `null` with source `unavailable`.

Keep episode purposes isolated:

- Executor develops the backend-granted branch and may explore independent routes internally, returning structured child nodes with completed transitions, without scoring or allocating.
- Relation compares only granted pairs, does not verify correctness, and does not select a scientific winner.

## Node generation & completed-transition contract

Every active node supplied to `hook-driver init` or returned by an Executor must carry:

- a valid, non-blank completed research transition: `retrospective_method`, `epistemic_change_kind` (`new_understanding | sharper_unknown | no_material_change`), and `epistemic_change` describing the **actual executed move** and observed epistemic shift (never a future plan, placeholder, or fixture boilerplate);
- a specific, falsifiable `claim` stating a result, hypothesis, or counterexample rather than paraphrasing the parent;
- a concrete, non-empty `rationale` tracing the derivation, check, or reasoning chain from the parent state and executed method to `claim`;
- explicit `assumptions`, `evidence`, and `risks` — a `new_understanding` node must be grounded by at least one non-empty assumption, evidence item, or risk, and expected/speculative claims must never be upgraded to observed evidence without new support (no evidence ratcheting);
- accurate `node_type` (`candidate`, `evidence`, `counterexample`, `merge`) and honest `no_material_change` when execution produced no genuine epistemic shift.

On the `new` release line, the controller embeds **only** `(retrospective_method, epistemic_change)` (`METHOD_EPISTEMIC_TRANSITION_V2`) against the frozen reference atlas; `epistemic_change_kind` remains required structured metadata on the node and is excluded from the scoring vector. Keep those fields crisp and distinct from `claim` (do not copy `claim` verbatim into `epistemic_change`). Active producer boundaries (`hook-driver init` / `create_app_run`, `validate_adapter_output`, and `commit_episode_result`) fail closed on missing or blank completed transitions. Default seed scope differs by entrypoint: standalone `runner.py` fallback seeds are problem-independent when `initial_nodes` are omitted, whereas App-native runs pass problem-grounded initial nodes via `--nodes`.

Relation v2 receives only blinded node material and direct evidence; never
reconstruct or request backend selection, materiality, priority, or
candidate-reason fields. The backend reattaches those scheduling facts after
classification.

Material Synthesis scope is not the same as the maximum-eight presentation
headline scope. Omitted-node dispositions use marginal coverage, assumptions,
evidence, limitations, counterexamples, dependencies, conflicts, and distinct
claims. Empty `epistemic_contributions` may be
valid: default policy discloses missing material provenance at degraded
terminal; strict policy grants one provenance-only repair and then discloses
exhaustion. Natural synthesis remains coverage-blocked, while an authorized
forced synthesis at a safe boundary records unresolved coverage and stops.

`hook-driver init` is idempotent for a stable invocation key. Use
`--replay-of-run-id <run-id>` for an explicit rerun; add
`--invocation-nonce <nonce>` only when the caller intentionally needs a
distinct invocation. A replay must retain its source lineage and is not a new
independent verification.

Executor episodes may return optional `epistemic_contributions` only when they
carry high-signal information. Do not fill the schema with generic assumptions.
Prefer critical prerequisites, substantive support/challenge evidence, explicit
counterexamples, important unresolved dependencies, transferable failure modes,
and heuristics. Internal facts use machine references; external support must use
an explicit `external:` reference or safe run-local `artifact:` reference. Keep
`agent_reported`, `external_artifact_backed`, and `backend_derived` distinct.
Agent episodes may submit only the first two, and may never claim that the
backend verified scientific truth. The persisted `external_artifact_backed`
token means only that the record references an artifact; human-readable output
uses `artifact_referenced`. DTE does not check the artifact, its assumptions,
applicability, or scientific claim. Existing free-text
`assumptions` and `evidence` remain readable context but are not formal dependency
edges.

After each valid episode submit, call `hook-driver step` again: under the
default `one_action_boltzmann_v1` policy, the backend embeds completed
transitions against the frozen reference atlas, computes continuous
proper-volume displacement, local value `V`, occupancy-derived entropy,
Boltzmann reward `SD`, and `U = V + SD`, selects 1 parent by Boltzmann
categorical quantile (honoring optional `--selection-quantile <q>` as audited
input) for up to 1 completed child, recomputes on the replaced frontier after
every commit, and records immutable execution transitions separately from
semantic `parent_ids` and merges before returning the next Executor grant or
terminal controller action. `batch_quota_compat_v1` remains available only as
an explicit opt-in compatibility mode via `BudgetSpec.allocation_policy`. Normal
App operation must not require the main agent to interpret
`continue_controller`.

Before a new Synthesis terminal action, `hook-driver step` may return `role=relation`. Inspect only the granted bounded `relation_payload.candidate_pairs`; one Relation episode contains only node-disjoint pairs, so each node ID appears at most once. Classify each pair exactly once as `equivalent`, `complementary`, `conflict`, or `independent`; return one strict Relation result; submit it; and inspect the backend outcome. The payload marks each pair as blocking or enrichment, but both use the same four semantic outputs. Do not add ungranted pairs, scan the full graph, apply a merge, choose a canonical node, edit Relation artifacts, set readiness, return a correctness/pass/fail verdict, or claim final synthesis. Node-disjointness is a transactional merge-safety invariant, not a verification rule. The backend completely inventories selected-set blockers before readiness and may then schedule only a run-budgeted set of high-value enrichment pairs. `DiscriminatorTaskProposal` is metadata only and is not executed by this workflow.

## Terminal observability, epistemic handoff, and explicit feedback

When the backend returns `ready_for_synthesis` or `run_complete`, call the deterministic handoff:

```bash
python -m dte_backend hook-driver handoff
```

The command atomically materializes `observability-summary.json`,
`epistemic-summary.json`, and `terminal-handoff.json`. Read all three before the
main-agent report.

Read the operational summary, material/headline selection, every unselected-node
disposition, isolation facts, replay lineage, Relation disclosures, and
epistemic handoff before reporting. The handoff covers material claims,
dependencies, and explicit disclosures; it excludes undisclosed nonmaterial
node content. It is not an audited final natural-language answer, and this App
path does not require a final Synthesis episode. Give the user a compact
epistemic section in this order:

- current most credible conclusion;
- key dependency assumptions;
- main supporting, challenging, and conditional evidence with source labels;
- the most dangerous unverified assumptions and unresolved questions;
- important failed/abandoned routes, distinguishing not-searched or low-priority
  paths from routes with actual counterexamples or contradictions;
- heuristics and failure modes reported by episodes for possible researcher use,
  without claiming the user learned them or that capability was transferred;
- correlated-error risk indicators, never a correctness or reliability score.

Also give a compact DTE execution summary containing:

- Executor and Relation episode/attempt counts;
- initial → committed → provisional-selected node counts;
- major parent allocations and committed-child outcomes;
- merges, material conflicts, and disclosure obligations;
- rejections, retries, terminal reason, and missing observability data.

Do not derive formal metrics ad hoc from raw `episode_events.jsonl`. Distinguish
internal process proxies (allocation yield, selected-descendant yield, merge or
conflict discovery, retry/rejection, latency, readiness cost) from external
effectiveness (actual usefulness, novelty, avoided false progress, comparison to
a baseline, or later use in research). A normal run is not evidence that the
architecture has been proven effective.

When the user explicitly evaluates a run, node, or decision, the main agent may
append feedback, for example:

```bash
python -m dte_backend record-feedback \
  --run-dir <run-dir> \
  --target-type run \
  --metric architecture_effectiveness \
  --score 0.8 \
  --source user \
  --comment "发现了此前没有考虑的有效路线"
```

Never label a main-agent inference as `source=user`, and never generate positive
feedback from user silence or simple acceptance. The feedback ledger is
append-only evaluation metadata; it does not modify graph state,
allocation, stopping, or telemetry history.

DTE preserves provenance and uncertainty; it does not verify scientific truth.
External tools, artifacts, literature checks, independent proofs, and the
user's final research judgment remain outside DTE authority. The deprecated
`epistemic/researcher_learning.jsonl` file, if present in an old run, is ignored
and must not be read, migrated, repaired, exported, or modified. Explicit run
evaluation continues to use `record-feedback`, which is never an epistemic
verifier or controller input.

## Critical real-run rule

Mock adapters are smoke-test tools only. They are not research Relation Oracles or Executors, and are not acceptable for real slash-command runs.

Forbidden in real research runs:

```bash
--relation-command "python examples/mock_relation_adapter.py"
```

The mock adapters are blocked by default and only run when `DTE_ALLOW_MOCK_ADAPTER=1` is set by smoke tests. If a real Codex Relation/Executor subagent is unavailable, Codex must either:

1. run only a clearly labelled `--mode smoke` or `--mode dry-run`; or
2. stop and tell the user that the real oracle layer is not available.

It must not present mock-oracle output as research judgment.

## Headless strict-run compatibility protocol

1. Read this `SKILL.md`, then `AGENTS.md` when repository-specific operating rules are needed.
2. If not installed, run `python -m pip install -e .[dev]`.
3. Run `python scripts/smoke_workflow.py` once before serious use or after repo changes. This is the only default place where mock adapters are allowed.
4. Convert the user task into a run specification.
5. Use `embedding_provider=gemini-embedding-2` and `embedding_dimension=3072` for real mode. Hash embedding is allowed only in `--mode smoke` or `--mode dry-run`.
6. Always provide `--cache-path .dte_cache/cache.json` outside smoke mode.
7. For a headless real research run, call `python -m dte_backend strict-run --mode real` with real geometry and cache. This legacy subprocess route is not the Codex App native path.
8. Summarize these artifacts after each run:
   - `main_agent_status.md`
   - `frontier.md`
   - `entropy_trace.md`
   - `relation_candidates.md`
   - `human_questions.md`
   - `report.md`
   - `strict_run_status.json`
9. If `human_questions.md` asks the user a branch question, ask it in chat instead of guessing.
10. Final answer must come from validated synthesis, not directly from any subagent.

## Strict run modes

### Smoke mode

Use only to verify machinery:

```bash
python -m dte_backend strict-run \
  --mode smoke \
  --spec examples/run_spec.json \
  --out-dir artifacts/smoke-strict
```

Smoke results are not research judgments.

### Dry-run mode

Use when real Gemini geometry is unavailable. Dry-run output must be labelled as degraded:

```bash
python -m dte_backend strict-run \
  --mode dry-run \
  --spec examples/run_spec.json \
  --out-dir artifacts/dry-run \
  --cache-path .dte_cache/cache.json
```

### Real mode

Use for actual headless research runs:

```bash
python -m dte_backend strict-run \
  --mode real \
  --spec <run_spec.json> \
  --out-dir artifacts/session \
  --cache-path .dte_cache/cache.json
```

Real mode refuses mock adapters, hash geometry, missing cache path, or missing Gemini key when Gemini geometry is selected.

### Strict-run visibility and operator commands

For strict-run sessions, the main agent is a user-delegated operator proxy. It may monitor DTE artifacts, start and supervise the backend, and submit a synthesis request through the validated control interface when `DTERunSpec.operator_policy.main_agent_may_request_synthesis` is true. It may not directly mutate graph state, controller fields, allocation, stop metadata, or the synthesis result.

```text
observation != authority
delegation + policy + validated command = authority
```

Base any recommendation on DTE-generated task state, not on a free-form hunch. Use the latest available `checkpoint_summary.md` / task summary, including the run objective, iteration, entropy state, frontier claims, uncertainty, UCB/allocation, risks, relation candidates, and unresolved human questions.

`strict-run` polls `<out-dir>/strict_run_control.json` by default; an external caller/operator may select another location with `--control-path <path>`. A request by the main-agent operator proxy is:

```json
{
  "action": "force_synthesis_after_current_task",
  "requested_by": "main_agent",
  "reason": "checkpoint has sufficient coverage for synthesis",
  "scope": "all"
}
```

For targeted synthesis, use `"scope": "node_ids"` with a non-empty `"node_ids"` list. The backend reads this file only after the complete current controller checkpoint or after an already-started node expansion has returned complete output and passed Executor validation. It does not kill an in-flight oracle subprocess or consume partial output.

`requested_by` identifies the actor for audit; `operator_policy` determines whether that actor is authorized. The field does not authenticate the writer or create permission by itself. The current protocol trusts the root/operator execution context invoking the backend; stronger actor/capability isolation is deferred to a future external DTE Driver.

Record the two actors distinctly:

```json
"stop_reason": "main_agent_requested_synthesis"
```

or `user_interrupted_for_synthesis` for a direct user request. Neither is `entropy_plateau` or algorithmic convergence. The final report must cite the checkpoint/task summary used for the decision and state which frontier branches may have been left unexplored.

## Real Gemini geometry

Use max geometry by default:

```json
"embedding_provider": "gemini-embedding-2",
"embedding_dimension": 3072
```

Manual check:

```bash
python scripts/gemini_smoke.py
```

Only run Gemini smoke when `GEMINI_API_KEY` or `GOOGLE_API_KEY` is set. Respect free-tier limits by embedding only node summaries and always using `--cache-path`.

## Default budget profile

When the user has not specified a stricter or cheaper budget, use this balanced research profile:

```json
"budget": {
  "max_committed_search_nodes": 20,
  "max_iterations": 10,
  "min_iterations_before_synthesis": 2,
  "entropy_change_threshold": 0.01,
  "entropy_plateau_confirmations": 2,
  "continuation_policy": "bounded_node_yield_v1"
}
```

`max_committed_search_nodes` is the primary non-renewable search budget; merged
nodes still count. `max_iterations` is only a pathological-loop safety cap.
`allocation_policy` defaults to `one_action_boltzmann_v1` (1 parent selected by
Boltzmann categorical quantile for up to 1 completed child, full recomputation
after every commit); `batch_quota_compat_v1` is opt-in only for separate
comparison. Keep `allocation_mass_per_iteration` and
`max_children_per_iteration` explicit for the task.
`min_iterations_before_synthesis` is the earliest iteration at which the entropy
trigger may participate in the continuation gate; it is not a promise to spend
that many iterations. A gate decision or reasoning-effort change cannot enlarge
or reset either hard cap.

## Runtime reasoning-effort guidance

Keep backend budget and model routing separate. When the runtime exposes profile
selection, or when the main agent must recommend a profile:

- Default to Sol High. Native self-organized subagents remain available when
  their bounded, non-overlapping work materially improves an episode.
- Recommend XHigh or Max for one isolated, explicit hard proof kernel or
  contradiction that benefits from extended single-track reasoning.
- Recommend Ultra when there are multiple genuinely independent workstreams
  requiring autonomous decomposition, cross-attack, and reconciliation.
- Apply escalation only to the current bottleneck. It does not expand the DTE
  node cap, iteration cap, allocation, child grant, or episode scope.
- Do not escalate merely because a prompt is long, open-ended, or admits more
  variations. Prefer a tighter episode obligation and deterministic verification
  when those address the bottleneck.
- Do not automatically downgrade research episodes to Terra. Do not claim that
  reasoning effort changed when the current runtime exposes no switching
  interface; report a recommendation instead.

## V1 repository evolution policy

The current protocol is feature-complete for v1. Use real runs to evaluate it;
do not pre-emptively expand the architecture with a native final Synthesis
episode, verifier or human-approval gate, dormant-node state, or additional
reward/convergence/reliability/control metrics. These are not routine backlog
items. Reconsider one only when a reproducible real-run failure, comparative
outcome evidence, or a concrete protocol requirement shows that the existing
main-agent terminal report, frontier semantics, or read-only observability
contract is insufficient. A proposed metric remains observability unless an
explicitly reviewed protocol change grants it controller authority.

## Prefix-cache rule for Codex backend LLM calls

LLM backend prefix caches require stable prompt prefixes. Do not optimize by making every subagent prompt a different shortest summary.

For every Executor, Relation, or future Synthesis subagent call, build the prompt in this exact order:

```text
prompts/DTE_STATIC_PREFIX.md
↓
role-specific prompt
↓
dynamic JSON input
```

Role-specific prompts:

```text
prompts/executor_subagent.md
prompts/relation_oracle.md
```

Never put user task text, SearchNode content, retrieved documents, repo status, timestamps, git SHAs, file paths, stdout/stderr, tool logs, or scratchpad summaries before `prompts/DTE_STATIC_PREFIX.md`.

Use this helper when possible:

```python
from dte_backend.prompt_builder import build_cached_subagent_prompt
```

## Backend semantic cache rule

This is separate from LLM prefix cache. The backend caches canonical transition embeddings using the canonical transition pair (`retrospective_method`, `epistemic_change`) (`METHOD_EPISTEMIC_TRANSITION_V2`); `epistemic_change_kind` stays required node metadata and is excluded from the scoring vector.

Preserve in SearchNodes:

- claim;
- rationale;
- explicit assumptions;
- evidence;
- counterexamples;
- risks;
- discriminator questions;
- completed transition (`retrospective_method`, `epistemic_change_kind`, `epistemic_change`).

Do not include volatile material in semantic identity:

- parent ids;
- controller metrics;
- score;
- UCB;
- expansion budget;
- status;
- timestamps;
- logs;
- paths;
- transient summaries.

## Required research flow

For Codex App production this flow is owned by `hook-driver`; `strict-run --mode real` owns only the explicitly headless legacy path.

1. Generate or ingest initial SearchNodes with valid completed transitions.
2. Validate all SearchNodes against schema and completed-transition requirements.
3. The controller embeds completed transitions against the frozen reference atlas and computes proper-volume displacement, local value `V`, occupancy-derived entropy, Boltzmann reward `SD`, `U = V + SD`, temperature, and expansion budgets.
4. Executor expands selected frontier nodes into structured child SearchNodes carrying substantive content and completed transitions.
5. Validate executor output before adding it to the graph.
6. Render `relation_candidates.md`.
7. Relation Oracle classifies only selected candidate pairs, not every pair.
8. Convert validated relation output into `MergeProposal` or discriminator task through backend helpers.
9. Produce final synthesis/report from the terminal handoff.

## Oracle definitions

Oracle means a bounded external/subagent judgment function. It is not the controller.

- Relation Oracle: `SearchNodes -> equivalent|complementary|conflict|independent`.
- Executor: `ExpansionRequest / EpisodeRequest -> child SearchNodes with completed transitions`.

Oracles must return machine-readable JSON and must pass validators.

## Relation adapter development

`relation_candidates.md` is observable backend state. In production, only a backend-controlled Relation adapter may consume a candidate and return a result to the DTE state machine. Until that integration is backend-enforced, the main agent must report unresolved candidates rather than manually extending the run and presenting the result as DTE synthesis. Do not use the mock Relation adapter for research judgment.

For adapter development and smoke validation, convert a validated relation result to machine artifacts with:

```bash
python -m dte_backend relation-artifacts \
  --nodes <nodes.json> \
  --relation-output <relation_output.json> \
  --out-dir artifacts/relation
```

Outputs:

```text
relation_proposals.json
discriminator_tasks.json
```

Relation Oracle output must not directly mutate the graph.

## Validation hooks

The repository includes guard commands for machine-facing outputs:

```bash
python hooks/dte_guard.py spec examples/run_spec.json
python hooks/dte_guard.py relation --nodes examples/frontier_nodes.json --output <relation_output.json>
python hooks/dte_guard.py executor --parent <parent.json> --output <executor_output.json> --child-count <n>
```

`hook-driver` and the backend commit boundary perform the production App checks. The standalone guard commands are for adapter development, fixtures, and smoke validation; they are not manual production prerequisites and do not define a second real-run mode.

## Compile behavior

Compile is not a mandatory Distiller phase. Codex or subagents may compile their own local context when useful, but compilation must happen after the stable prompt prefix and must preserve assumptions, evidence, counterexamples, branch conflicts, and uncertainty.

Do not restore a mandatory Distiller role.

## Output contract

The final answer/report must include:

- answer or research report;
- selected search path;
- key rejected alternatives;
- assumptions;
- confidence levels;
- unresolved risks;
- reproducibility metadata: run spec, budget, strict mode (`real`, `smoke`, or `dry-run`), embedding provider, Executor/Relation backends, cache path, and whether any dry-run fallback was used.
- if an operator requested synthesis before natural convergence: the actor-specific stop reason, the checkpoint/task summary used, and the frontier branches left unexplored.

## Prohibited behavior

- Do not use the flexible `run` helper or a model-orchestrated manual harness as the App slash-command entrypoint; use `hook-driver`. Use `strict-run` only for explicitly headless compatibility runs.
- Do not use mock adapters for real research judgment.
- Do not return a final answer directly from an executor episode.
- Do not silently skip controller or Relation stages.
- Do not let a subagent decide entropy convergence, UCB, allocation, or the stop condition.
- Do not call user- or main-agent-requested synthesis `entropy_plateau`.
- Do not let the main agent infer authority from checkpoint access or directly mutate controller-owned state; require `OperatorPolicy` and a validated controller command.
- Do not invent a separate HIL workflow when the user is already supervising the main agent through chat interruption.
- Do not replace role isolation with a single all-in-one agent.
- Do not modify UCB to be cost-aware by default.
- Do not rely on free-form Markdown as machine truth.
- Do not let executor adapters return synthesis nodes, missing/blank completed transitions, or pre-filled controller metrics.
- Do not let relation-oracle output directly rewrite graph state before validation.
- Do not place dynamic content before `prompts/DTE_STATIC_PREFIX.md` in subagent prompts.
- In Codex App / Work, do not launch `codex exec`, SDK/App Server, or another Codex process as the normal native episode path; the current App main agent performs the episode.
- Do not require hidden App subagent topology, traces, token usage, or quota before accepting an otherwise valid structured result.
