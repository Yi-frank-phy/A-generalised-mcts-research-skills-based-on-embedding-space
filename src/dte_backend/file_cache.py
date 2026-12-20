"""File-backed DTE cache.

Stores vectors and scalar evaluations across runs so high-quality geometry calls
are not repeated for unchanged semantic nodes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sqlite3

import numpy as np

from .cache import (
    DEFAULT_EMBEDDING_NAMESPACE,
    DTECache,
    EmbeddingCacheNamespace,
    embedding_cache_key,
    transition_embedding_cache_key,
)
from .models import SearchNode

_SQLITE_IN_CHUNK = 500


class FileDTECache(DTECache):
    """JSON-backed semantic cache with a companion SQLite binary transition store."""

    def __init__(self, path: str | Path):
        super().__init__()
        self.path = Path(path)
        self.transition_db_path = self.path.with_suffix(".transitions.sqlite3")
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

    def _open_transition_db(self, *, create: bool) -> sqlite3.Connection | None:
        if not create and not self.transition_db_path.exists():
            return None
        return sqlite3.connect(
            str(self.transition_db_path),
            timeout=30.0,
            isolation_level=None,
        )

    def _write_transition_rows(
        self,
        conn: sqlite3.Connection,
        rows: Sequence[tuple[str, int, bytes]],
    ) -> None:
        conn.executemany(
            "INSERT OR REPLACE INTO transition_vectors (cache_key, dim, vector) VALUES (?, ?, ?)",
            rows,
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

    def get_transition_embeddings(
        self,
        canonical_texts: Sequence[str],
        namespace: EmbeddingCacheNamespace = DEFAULT_EMBEDDING_NAMESPACE,
    ) -> dict[str, list[float]]:
        if not canonical_texts:
            return {}
        unique_texts = list(dict.fromkeys(canonical_texts))
        text_to_key = {
            text: transition_embedding_cache_key(text, namespace=namespace)
            for text in unique_texts
        }
        all_keys = list(text_to_key.values())
        sqlite_rows: dict[str, list[float]] = {}
        conn = self._open_transition_db(create=False)
        if conn is not None:
            try:
                has_table = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='transition_vectors'"
                ).fetchone()
                if has_table is not None:
                    for start in range(0, len(all_keys), _SQLITE_IN_CHUNK):
                        chunk = all_keys[start : start + _SQLITE_IN_CHUNK]
                        placeholders = ",".join("?" * len(chunk))
                        cursor = conn.execute(
                            f"SELECT cache_key, dim, vector FROM transition_vectors WHERE cache_key IN ({placeholders})",
                            chunk,
                        )
                        for cache_key, dim, blob in cursor.fetchall():
                            arr = np.frombuffer(blob, dtype="<f8")
                            if arr.size == int(dim):
                                sqlite_rows[str(cache_key)] = arr.tolist()
            finally:
                conn.close()

        found: dict[str, list[float]] = {}
        legacy_vectors = self.data.get("vectors", {})
        for text in unique_texts:
            key = text_to_key[text]
            vec = sqlite_rows.get(key)
            if vec is None:
                raw_legacy = legacy_vectors.get(key)
                if raw_legacy is not None:
                    vec = [float(v) for v in raw_legacy]
            if vec is None:
                self.stats.embedding_misses += 1
            else:
                self.stats.embedding_hits += 1
                found[text] = vec
        return found

    def get_transition_embedding(
        self,
        canonical_text: str,
        namespace: EmbeddingCacheNamespace = DEFAULT_EMBEDDING_NAMESPACE,
    ) -> list[float] | None:
        return self.get_transition_embeddings([canonical_text], namespace=namespace).get(
            canonical_text
        )

    def set_transition_embeddings(
        self,
        entries: Mapping[str, list[float]],
        namespace: EmbeddingCacheNamespace = DEFAULT_EMBEDDING_NAMESPACE,
    ) -> None:
        if not entries:
            return
        rows: list[tuple[str, int, bytes]] = []
        for canonical_text, embedding in entries.items():
            key = transition_embedding_cache_key(canonical_text, namespace=namespace)
            arr = np.asarray(embedding, dtype="<f8")
            rows.append((key, int(arr.size), arr.tobytes()))
        conn = self._open_transition_db(create=True)
        assert conn is not None
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS transition_vectors ("
                    "cache_key TEXT PRIMARY KEY, "
                    "dim INTEGER NOT NULL, "
                    "vector BLOB NOT NULL)"
                )
                self._write_transition_rows(conn, rows)
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                raise
        finally:
            conn.close()


