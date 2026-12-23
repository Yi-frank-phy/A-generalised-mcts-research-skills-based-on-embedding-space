"""Fallback cold-start completed transitions for the `new` release line.

These four problem-independent transitions serve as fallback convenience seeds
for standalone ``runner.py`` when no ``initial_nodes`` are provided. App-native
``hook-driver init`` / ``create_app_run`` accepts caller-supplied
problem-specific ``initial_nodes``, and the frozen reference atlas combines the
packaged 128 cells with each run's unique initial transitions.
"""

from __future__ import annotations
from .models import DTERunSpec, SearchNode


def seed_frontier(spec: DTERunSpec) -> tuple[list[SearchNode], dict[str, object]]:
    """Create four fallback completed initialization transitions, not prospective states.

    Used by standalone ``runner.py`` when no ``initial_nodes`` are supplied.
    App-native ``hook-driver init`` / ``create_app_run`` accepts caller-supplied
    problem-specific ``initial_nodes``, and the frozen reference atlas combines
    the packaged 128 cells with each run's unique initial transitions. Canonical
    transition fields remain problem-independent so the packaged reference atlas
    stays reusable across tasks, while claim, rationale, assumptions, and risks
    ground each route in the current problem and goal.
    """

    base_constraints = list(spec.constraints)
    rows = [
        (
            "seed-direct",
            "Direct constructive route",
            f"Construct an explicit solution path directly from the stated constraints to advance: {spec.goal}.",
            "The stated constraints admit a direct constructive derivation without an auxiliary reformulation.",
            "Direct construction can stall or silently assume an implicit regularity condition if constraints conflict.",
            "direct constraint-first constructive initialization",
            "sharper_unknown",
            "Framed whether the stated constraints directly determine a constructive path or expose a missing premise.",
        ),
        (
            "seed-counter",
            "Boundary-first route",
            f"Probe limiting, degenerate, and low-dimensional cases first to falsify brittle routes toward: {spec.goal}.",
            "Boundary and small-case behavior retains diagnostic signal for the full problem regime.",
            "An overly narrow boundary case may pass trivially or fail for reasons that do not generalize.",
            "boundary-case and counterexample initialization",
            "sharper_unknown",
            "Isolated the boundary regimes where a plausible route could break before investing in full derivation.",
        ),
        (
            "seed-formalism",
            "Alternative-formalism route",
            f"Recast the problem in an equivalent representation to surface hidden invariants or obstructions relevant to: {spec.goal}.",
            "A faithful change of representation preserves the governing constraints while simplifying structure.",
            "An unverified reformulation may drop edge cases or turn a straightforward constraint into notation drift.",
            "alternative-formalism initialization",
            "sharper_unknown",
            "Identified whether switching representations simplifies the core obstruction without losing constraint equivalence.",
        ),
        (
            "seed-relations",
            "Relation-discriminator route",
            f"Separate equivalent, complementary, and conflicting continuation hypotheses upfront to guide: {spec.goal}.",
            "Distinct candidate continuations can be compared via explicit discriminators rather than merged implicitly.",
            "Early partitioning can miss hybrid routes or over-separate formulations that are secretly equivalent.",
            "relation and discriminator initialization",
            "new_understanding",
            "Separated equivalent, complementary, and conflicting continuation classes into distinct testable cases.",
        ),
    ]
    nodes = [
        SearchNode(
            node_id=node_id,
            claim=f"{label} for: {spec.problem}",
            rationale=rationale,
            assumptions=[*base_constraints, route_assumption],
            risks=[route_risk],
            confidence=0.5,
            retrospective_method=method,
            epistemic_change_kind=kind,
            epistemic_change=change,
        )
        for node_id, label, rationale, route_assumption, route_risk, method, kind, change in rows
    ]
    return nodes, {
        "seed_coordinate": "completed_method_epistemic_transition",
        "seed_count": len(nodes),
    }
