"""Canonical completed research-transition state for the new release line."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Any

import numpy as np

from .models import SearchNode

_ALLOWED_CHANGE_KINDS = {
    "new_understanding",
    "sharper_unknown",
    "no_material_change",
}

_EDGE_PUNCTUATION = ":;.,!?-\u2013\u2014_~* \t\n\r"
_OUTER_WRAPPERS = (
    ("[", "]"),
    ("(", ")"),
    ("<", ">"),
    ("{", "}"),
    ('"', '"'),
    ("'", "'"),
    ("`", "`"),
)
_PUNCTUATION_ONLY_RE = re.compile(r"[\s.\-_?~*!/:;()\[\]{}<>`'\"+=|,\\]+")

_UNAMBIGUOUS_PLACEHOLDER_PATTERNS = (
    re.compile(
        r"^(?:todo|tbd|tba|fixme|xxx|wip|placeholder|n/?a|none|null|nil|stub|dummy|pending|empty|untitled)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:todo|tbd|tba|fixme|xxx)\s*(?:[:\-\u2013\u2014]+\s*)?(?:fill(?:\s+in)?|add|complete|replace|update|write|finish|expand|tbd|tba|later|here|me|this|details?)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:todo|tbd|tba|fixme)\s*[:\-\u2013\u2014]\s*\S+.*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^placeholder(?:\s+(?:text|value|content|claim|rationale|method|change|epistemic\s+change|entry|node|summary|description|string|item|output|result))?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^to\s+be\s+(?:determined|decided|filled(?:\s+in)?|added|completed|written|done|supplied|provided|confirmed)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:fill|insert|add|put|replace|write)\s+(?:in\s+)?(?:this|here|me|later|content|text|claim|rationale|method|epistemic\s+change|details?|placeholder)(?:\s+(?:here|later))?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:coming\s+soon|lorem\s+ipsum(?:\s+dolor\s+sit\s+amet)?|not\s+applicable|no\s+content|nothing\s+here)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^fixture\s+(?:method|epistemic\s+change)(?:\s+for\b.*)?$",
        re.IGNORECASE,
    ),
)

EXECUTOR_NODE_GENERATION_REQUIREMENTS: tuple[str, ...] = (
    "every returned node must include a completed research transition: non-empty retrospective_method, epistemic_change_kind in {new_understanding, sharper_unknown, no_material_change}, and non-empty epistemic_change describing the actual executed move and observed epistemic shift (not a future plan or placeholder)",
    "claim must state a specific, falsifiable research claim, result, or counterexample rather than paraphrasing the parent",
    "rationale must provide the concrete derivation, reasoning chain, or check connecting the parent state and executed method to claim",
    "assumptions, evidence, and risks must explicitly carry critical dependencies, grounded observations (never silently upgrading expected or speculative claims to observed evidence without new support), and concrete failure modes",
    "use no_material_change honestly when execution produced no real epistemic shift, and choose node_type (candidate, evidence, counterexample, merge) accurately",
)


@dataclass(frozen=True)
class NodeContentAudit:
    """Structured separation between fatal submission errors and advisory warnings."""

    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def all_issues(self) -> list[str]:
        return [*self.errors, *self.warnings]


def _clean(value: str | None) -> str:
    return " ".join(str(value or "").split())


def _normalize_placeholder_candidate(value: str | None) -> str:
    candidate = _clean(value)
    while candidate:
        unwrapped = candidate
        for left, right in _OUTER_WRAPPERS:
            if len(unwrapped) >= 2 and unwrapped.startswith(left) and unwrapped.endswith(right):
                unwrapped = _clean(unwrapped[len(left) : -len(right)])
        if unwrapped == candidate:
            break
        candidate = unwrapped
    return _clean(candidate.strip(_EDGE_PUNCTUATION))


def is_unambiguous_placeholder(value: str | None) -> bool:
    """Return True only for unambiguous placeholder-only or punctuation-only boilerplate."""

    cleaned = _clean(value)
    if not cleaned:
        return False
    if _PUNCTUATION_ONLY_RE.fullmatch(cleaned):
        return True
    normalized = _normalize_placeholder_candidate(cleaned)
    if not normalized:
        return True
    return any(pattern.fullmatch(normalized) for pattern in _UNAMBIGUOUS_PLACEHOLDER_PATTERNS)


def require_completed_transition(node: SearchNode) -> tuple[str, str, str]:
    method = _clean(getattr(node, "retrospective_method", None))
    kind = _clean(getattr(node, "epistemic_change_kind", None))
    change = _clean(getattr(node, "epistemic_change", None))
    if not method or kind not in _ALLOWED_CHANGE_KINDS or not change:
        raise ValueError(
            f"active node {node.node_id!r} lacks a valid completed transition"
        )
    return method, kind, change


def audit_node_content(node: Any) -> NodeContentAudit:
    """Classify node content deficiencies into fatal submission errors and advisory warnings."""

    errors: list[str] = []
    warnings: list[str] = []
    try:
        method, kind, change = require_completed_transition(node)
    except ValueError as exc:
        errors.append(f"invalid_completed_transition: {exc}")
        method = _clean(getattr(node, "retrospective_method", None))
        kind = _clean(getattr(node, "epistemic_change_kind", None))
        change = _clean(getattr(node, "epistemic_change", None))

    claim = _clean(getattr(node, "claim", None))
    if not claim:
        errors.append("missing_claim: claim must be non-empty")

    rationale = _clean(getattr(node, "rationale", None))
    if not rationale:
        errors.append("missing_rationale: rationale must explain how the executed move leads to claim")

    for field_name, value in (
        ("claim", claim),
        ("rationale", rationale),
        ("retrospective_method", method),
        ("epistemic_change", change),
    ):
        if value and is_unambiguous_placeholder(value):
            errors.append(
                f"placeholder_{field_name}: {field_name} contains unambiguous placeholder or fixture boilerplate"
            )

    if claim and change and claim.casefold() == change.casefold():
        warnings.append(
            "epistemic_change_copies_claim: epistemic_change must describe the epistemic shift, not copy claim verbatim"
        )

    if kind == "new_understanding":
        assumptions = [_clean(item) for item in getattr(node, "assumptions", ()) if _clean(item)]
        evidence = [_clean(item) for item in getattr(node, "evidence", ()) if _clean(item)]
        risks = [_clean(item) for item in getattr(node, "risks", ()) if _clean(item)]
        if not assumptions and not evidence and not risks:
            warnings.append(
                "ungrounded_new_understanding: new_understanding has no populated assumptions, evidence, or risks"
            )

    for list_field in ("assumptions", "evidence", "risks"):
        items = getattr(node, list_field, ())
        if any(is_unambiguous_placeholder(item) for item in items):
            warnings.append(
                f"placeholder_{list_field}: {list_field} contains unambiguous placeholder item"
            )

    return NodeContentAudit(errors=tuple(errors), warnings=tuple(warnings))


def audit_node_content_sufficiency(node: Any) -> list[str]:
    """Return deterministic deficiency codes/messages for shallow or hollow nodes."""

    return audit_node_content(node).all_issues()


def require_substantive_child_content(node: Any) -> NodeContentAudit:
    """Enforce fatal content checks for newly generated child submissions."""

    audit = audit_node_content(node)
    if audit.errors:
        node_id = getattr(node, "node_id", "<unknown>")
        raise ValueError(
            f"child {node_id!r} failed content validation: {'; '.join(audit.errors)}"
        )
    return audit


def canonical_transition_text(node: SearchNode) -> str:
    method, kind, change = require_completed_transition(node)
    return (
        "METHOD_EPISTEMIC_TRANSITION_V1\n"
        f"RETROSPECTIVE_METHOD:\n{method}\n\n"
        f"EPISTEMIC_CHANGE_KIND:\n{kind}\n\n"
        f"EPISTEMIC_CHANGE:\n{change}"
    )


def embed_transition_nodes(nodes: Sequence[SearchNode], provider: object) -> np.ndarray:
    if not nodes:
        return np.empty((0, 0), dtype=float)
    texts = [canonical_transition_text(node) for node in nodes]
    raw = provider.embed_texts(texts)  # type: ignore[attr-defined]
    vectors = np.asarray(raw, dtype=float)
    if vectors.ndim != 2 or vectors.shape[0] != len(nodes) or vectors.shape[1] == 0:
        raise ValueError("embedding provider returned an invalid transition batch")
    if not np.isfinite(vectors).all():
        raise ValueError("transition embeddings must be finite")
    return vectors
