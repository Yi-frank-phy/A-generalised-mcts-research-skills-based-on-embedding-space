"""Canonical completed research-transition state for the new release line."""

from __future__ import annotations

from collections.abc import Sequence
import re

import numpy as np

from .models import CompletedTransitionSnapshot, SearchNode

_ALLOWED_CHANGE_KINDS = {
    "new_understanding",
    "sharper_unknown",
    "no_material_change",
}

_PLACEHOLDER_PATTERNS = (
    re.compile(r"\bfixture method\b", re.IGNORECASE),
    re.compile(r"\bfixture epistemic change\b", re.IGNORECASE),
    re.compile(r"\bplaceholder\b", re.IGNORECASE),
    re.compile(r"\btodo\b", re.IGNORECASE),
    re.compile(r"\btbd\b", re.IGNORECASE),
)

EXECUTOR_NODE_GENERATION_REQUIREMENTS: tuple[str, ...] = (
    "every returned node must include a completed research transition: non-empty retrospective_method, epistemic_change_kind in {new_understanding, sharper_unknown, no_material_change}, and non-empty epistemic_change describing the actual executed move and observed epistemic shift (not a future plan or placeholder)",
    "claim must state a specific, falsifiable research claim, result, or counterexample rather than paraphrasing the parent",
    "rationale must provide the concrete derivation, reasoning chain, or check connecting the parent state and executed method to claim",
    "assumptions, evidence, and risks must explicitly carry critical dependencies, grounded observations (never silently upgrading expected or speculative claims to observed evidence without new support), and concrete failure modes",
    "use no_material_change honestly when execution produced no real epistemic shift, and choose node_type (candidate, evidence, counterexample, merge) accurately",
)


def _clean(value: str | None) -> str:
    return " ".join(str(value or "").split())


def require_completed_transition(node: SearchNode) -> tuple[str, str, str]:
    method = _clean(getattr(node, "retrospective_method", None))
    kind = _clean(getattr(node, "epistemic_change_kind", None))
    change = _clean(getattr(node, "epistemic_change", None))
    if not method or kind not in _ALLOWED_CHANGE_KINDS or not change:
        raise ValueError(
            f"active node {node.node_id!r} lacks a valid completed transition"
        )
    return method, kind, change


def audit_node_content_sufficiency(node: SearchNode) -> list[str]:
    """Return deterministic deficiency codes/messages for shallow or hollow nodes."""

    issues: list[str] = []
    try:
        method, kind, change = require_completed_transition(node)
    except ValueError as exc:
        issues.append(f"invalid_completed_transition: {exc}")
        method = _clean(getattr(node, "retrospective_method", None))
        kind = _clean(getattr(node, "epistemic_change_kind", None))
        change = _clean(getattr(node, "epistemic_change", None))

    rationale = _clean(getattr(node, "rationale", None))
    if not rationale:
        issues.append("missing_rationale: rationale must explain how the executed move leads to claim")

    for field_name, value in (
        ("retrospective_method", method),
        ("epistemic_change", change),
    ):
        if value and any(pattern.search(value) for pattern in _PLACEHOLDER_PATTERNS):
            issues.append(
                f"placeholder_{field_name}: {field_name} contains placeholder or fixture boilerplate"
            )

    claim = _clean(getattr(node, "claim", None))
    if claim and change and claim.casefold() == change.casefold():
        issues.append(
            "epistemic_change_copies_claim: epistemic_change must describe the epistemic shift, not copy claim verbatim"
        )

    if kind == "new_understanding":
        assumptions = [_clean(item) for item in getattr(node, "assumptions", ()) if _clean(item)]
        evidence = [_clean(item) for item in getattr(node, "evidence", ()) if _clean(item)]
        risks = [_clean(item) for item in getattr(node, "risks", ()) if _clean(item)]
        if not assumptions and not evidence and not risks:
            issues.append(
                "ungrounded_new_understanding: new_understanding requires at least one non-empty assumption, evidence item, or risk"
            )

    return issues


def canonical_transition_text_from_fields(
    retrospective_method: str,
    epistemic_change_kind: str,
    epistemic_change: str,
) -> str:
    method = _clean(retrospective_method)
    kind = _clean(epistemic_change_kind)
    change = _clean(epistemic_change)
    if not method or kind not in _ALLOWED_CHANGE_KINDS or not change:
        raise ValueError("completed transition fields are missing or invalid")
    return (
        "METHOD_EPISTEMIC_TRANSITION_V1\n"
        f"RETROSPECTIVE_METHOD:\n{method}\n\n"
        f"EPISTEMIC_CHANGE_KIND:\n{kind}\n\n"
        f"EPISTEMIC_CHANGE:\n{change}"
    )


def canonical_transition_text_from_snapshot(snapshot: CompletedTransitionSnapshot) -> str:
    return canonical_transition_text_from_fields(
        snapshot.retrospective_method,
        snapshot.epistemic_change_kind,
        snapshot.epistemic_change,
    )


def snapshot_completed_transition(node: object) -> CompletedTransitionSnapshot:
    method, kind, change = require_completed_transition(node)  # type: ignore[arg-type]
    return CompletedTransitionSnapshot(
        retrospective_method=method,
        epistemic_change_kind=kind,
        epistemic_change=change,
    )


def canonical_transition_text(node: SearchNode) -> str:
    method, kind, change = require_completed_transition(node)
    return canonical_transition_text_from_fields(method, kind, change)


def embed_transition_texts(texts: Sequence[str], provider: object) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=float)
    raw = provider.embed_texts(list(texts))  # type: ignore[attr-defined]
    vectors = np.asarray(raw, dtype=float)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] == 0:
        raise ValueError("embedding provider returned an invalid transition batch")
    if not np.isfinite(vectors).all():
        raise ValueError("transition embeddings must be finite")
    return vectors


def embed_transition_nodes(nodes: Sequence[SearchNode], provider: object) -> np.ndarray:
    if not nodes:
        return np.empty((0, 0), dtype=float)
    texts = [canonical_transition_text(node) for node in nodes]
    return embed_transition_texts(texts, provider)
