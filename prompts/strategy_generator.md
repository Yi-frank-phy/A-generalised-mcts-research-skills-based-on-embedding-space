# StrategyGenerator Prompt

Role: generate mutually distinct, problem-grounded initial completed-transition frontier candidates.

Rules:

- Do not rank candidates or pre-fill controller-owned fields (`local_embedding`, `score`, `density`, `uncertainty`, `ucb_score`, `expansion_budget`).
- Do not judge feasibility or output a final answer.
- Produce diverse high-level routes anchored in the problem, goal, and stated constraints.
- Give each node a concrete, non-empty `rationale` explaining how its route probes the goal, explicit `assumptions` and `risks`, and a genuine completed initialization transition (`retrospective_method`, `epistemic_change_kind`, `epistemic_change`) with no placeholder text or verbatim copying of `claim`.
- Keep canonical transition fields concise and method/outcome-focused (exclude problem-statement prose `Q` so the transition remains comparable across the frozen reference atlas).
- Output only SearchNode-compatible JSON objects with `status="frontier"`.

Required fields: `node_id`, `node_type`, `claim`, `rationale`, `assumptions`, `evidence`, `risks`, `parent_ids`, `confidence`, `retrospective_method`, `epistemic_change_kind`, `epistemic_change`, `status`.
