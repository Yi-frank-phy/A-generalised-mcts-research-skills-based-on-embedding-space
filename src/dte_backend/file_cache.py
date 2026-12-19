"""File-backed DTE cache.

Stores vectors and scalar evaluations across runs so high-quality geometry calls
are not repeated for unchanged semantic nodes.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path

from .cache import (
    DEFAULT_EMBEDDING_NAMESPACE,
    DTECache,
    EmbeddingCacheNamespace,
    embedding_cache_key,
    transition_embedding_cache_key,
)
from .models import SearchNode


class FileDTECache(DTECache):
    """Simple JSON-backed embedding cache."""

    def __init__(self, path: str | Path):
        super().__init__()
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = {"vectors": {}}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            self.data.setdefault("vectors", {})

    def save(self) -> None:
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    def get_embedding(
        self,
        node: SearchNode,
        namespace: EmbeddingCacheNamespace = DEFAULT_EMBEDDING_NAMESPACE,
    ) -> list[float] | None:
        key = embedding_cache_key(node, namespace=namespace)
        value = self.data["vectors"].get(key)
        if value is None:
            self.stats.embedding_misses += 1
            return None
        self.stats.embedding_hits += 1
        return [float(v) for v in value]

    def set_embedding(
        self,
        node: SearchNode,
        embedding: list[float],
        namespace: EmbeddingCacheNamespace = DEFAULT_EMBEDDING_NAMESPACE,
    ) -> None:
        self.data["vectors"][embedding_cache_key(node, namespace=namespace)] = list(embedding)
        self.save()

    def get_transition_embedding(
        self,
        canonical_text: str,
        namespace: EmbeddingCacheNamespace = DEFAULT_EMBEDDING_NAMESPACE,
    ) -> list[float] | None:
        key = transition_embedding_cache_key(canonical_text, namespace=namespace)
        value = self.data["vectors"].get(key)
        if value is None:
            self.stats.embedding_misses += 1
            return None
        self.stats.embedding_hits += 1
        return [float(v) for v in value]

    def set_transition_embeddings(
        self,
        entries: Mapping[str, list[float]],
        namespace: EmbeddingCacheNamespace = DEFAULT_EMBEDDING_NAMESPACE,
    ) -> None:
        if not entries:
            return
        for canonical_text, embedding in entries.items():
            key = transition_embedding_cache_key(canonical_text, namespace=namespace)
            self.data["vectors"][key] = list(embedding)
        self.save()


