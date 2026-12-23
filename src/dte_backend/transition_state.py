"""Canonical completed research-transition state for the new release line."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
import unicodedata
from typing import Any

import numpy as np

from .models import CompletedTransitionSnapshot, SearchNode

_ALLOWED_CHANGE_KINDS = {
    "new_understanding",
    "sharper_unknown",
    "no_material_change",
}

_OUTER_WRAPPERS = (
    ("[", "]"),
    ("(", ")"),
    ("<", ">"),
    ("{", "}"),
    ('"', '"'),
    ("'", "'"),
    ("`", "`"),
    ("\uff08", "\uff09"),  # （）
    ("\u3010", "\u3011"),  # 【】
    ("\uff3b", "\uff3d"),  # ［］
    ("\uff5b", "\uff5d"),  # ｛｝
    ("\u300a", "\u300b"),  # 《》
    ("\u3008", "\u3009"),  # 〈〉
    ("\u300c", "\u300d"),  # 「」
    ("\u300e", "\u300f"),  # 『』
    ("\u201c", "\u201d"),  # “”
    ("\u2018", "\u2019"),  # ‘’
)
_WRAPPER_CHARS = frozenset(ch for pair in _OUTER_WRAPPERS for ch in pair)
_SYMBOL_FILLERS = frozenset("~+=<>`|\uff5e^")
_SEP_CLASS = r"[:\uff1a\-\u2013\u2014\uff0d]"

# An uncertainty label can introduce a specific open question.
_FILLER_SUFFIX = r"(?:\u7a0d\u540e\u586b\u5199|\u7a0d\u540e\u8865\u5145|\u5f85\u8865\u5145|\u5f85\u586b\u5199|\u5f85\u5b8c\u5584|\u5f85\u5b9a|\u8865\u9f50|(?i:todo|tbd))"

_UNAMBIGUOUS_PLACEHOLDER_PATTERNS = (
    re.compile(
        r"^(?:todo|tbd|tba|fixme|xxx|wip|placeholder|n/?a|none|null|nil|stub|dummy|pending|empty|untitled)$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^(?:todo|tbd|tba|fixme|xxx)\s*(?:{_SEP_CLASS}+\s*)?(?:fill(?:\s+in)?|add|complete|replace|update|write|finish|expand|tbd|tba|later|here|me|this|details?)?$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^(?:todo|tbd|tba|fixme)\s*{_SEP_CLASS}\s*\S+.*$",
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
    re.compile(
        r"^\u5f85(?:\u8865\u5145|\u5b8c\u5584|\u586b\u5199|\u586b\u5145|\u5b8c\u6210|\u8865|\u5199|\u5b9a|\u786e\u8ba4|\u7eed)(?:\u5185\u5bb9|\u8bf4\u660e|\u7ec6\u8282|\u7406\u7531|\u65b9\u6cd5|\u7ed3\u8bba)?$",
    ),
    re.compile(
        rf"^\u5f85(?:\u8865\u5145|\u5b8c\u5584|\u586b\u5199|\u586b\u5145|\u5b8c\u6210|\u8865|\u5199|\u5b9a|\u786e\u8ba4|\u7eed)\s*{_SEP_CLASS}\s*{_FILLER_SUFFIX}$",
    ),
    re.compile(
        r"^(?:\u5360\u4f4d(?:\u7b26|\u6587\u672c|\u5185\u5bb9|\u9879|\u5b57\u6bb5)?|\u6682\u7565|\u4ece\u7565|\u7565|\u6682\u65e0(?:\u5185\u5bb9|\u8bf4\u660e|\u6570\u636e|\u7ed3\u8bba|\u4f9d\u636e)?|\u65e0\u5185\u5bb9|\u672a\u586b\u5199|\u672a\u5b8c\u6210|\u672a\u5b9a|\u7a7a\u767d)$",
    ),
    re.compile(
        rf"^\u5360\u4f4d(?:\u7b26|\u6587\u672c|\u5185\u5bb9)?\s*{_SEP_CLASS}\s*{_FILLER_SUFFIX}$",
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


def _is_punctuation_or_filler_char(ch: str) -> bool:
    return (
        ch.isspace()
        or unicodedata.category(ch).startswith("P")
        or ch in _SYMBOL_FILLERS
    )


def _strip_edge_non_wrapper_punct(value: str) -> str:
    start = 0
    end = len(value)
    while (
        start < end
        and value[start] not in _WRAPPER_CHARS
        and _is_punctuation_or_filler_char(value[start])
    ):
        start += 1
    while (
        end > start
        and value[end - 1] not in _WRAPPER_CHARS
        and _is_punctuation_or_filler_char(value[end - 1])
    ):
        end -= 1
    return _clean(value[start:end])


def _normalize_placeholder_candidate(value: str | None) -> str:
    candidate = _clean(value)
    while candidate:
        next_candidate = _strip_edge_non_wrapper_punct(candidate)
        for left, right in _OUTER_WRAPPERS:
            if (
                len(next_candidate) >= len(left) + len(right)
                and next_candidate.startswith(left)
                and next_candidate.endswith(right)
            ):
                next_candidate = _clean(next_candidate[len(left) : -len(right)])
                break
        if next_candidate == candidate:
            break
        candidate = next_candidate
    return candidate


def is_unambiguous_placeholder(value: str | None) -> bool:
    """Return True only for unambiguous placeholder-only or punctuation-only boilerplate."""

    cleaned = _clean(value)
    if not cleaned:
        return False
    if all(_is_punctuation_or_filler_char(ch) for ch in cleaned):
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
