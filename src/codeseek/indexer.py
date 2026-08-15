"""Incremental, self-maintaining code index -- CodeSeek's headline feature.

Naive RAG re-embeds the whole codebase every run. That is slow and wasteful. CodeIndex
instead keeps a **persistent** vector store plus a **manifest** (file -> content hash),
and on every ``sync()`` it does the minimum work:

    unchanged file  -> skip (not even hashed, thanks to an mtime/size fast path)
    added file      -> chunk + embed
    changed file    -> delete stale chunks, re-embed only this file
    deleted file    -> drop its chunks

This is ordinary cache-invalidation engineering -- the same idea a build system uses --
applied to embeddings. The result: run #1 builds the index; run #2+ is near-instant and
only touches code that actually changed. Everything here works offline (a custom
embedding function can be injected), which is what makes it unit-testable without a key.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

log = logging.getLogger("codeseek")

# File types worth indexing for a code Q&A agent.
_INDEXABLE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".java", ".go", ".rs", ".rb",
        ".php", ".c", ".h", ".cpp", ".hpp", ".cc", ".cs", ".kt", ".swift", ".scala",
        ".md", ".rst", ".txt", ".toml", ".yaml", ".yml", ".json", ".cfg", ".ini",
        ".sh", ".bash", ".html", ".css", ".scss", ".sql", ".dockerfile",
    }
)

# Directories we never descend into.
_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git", ".venv", "venv", "env", "__pycache__", "node_modules", ".codeseek_index",
        "dist", "build", "wheels", ".pytest_cache", ".mypy_cache", ".ruff_cache",
        ".idea", ".vscode", ".chroma", ".tox", ".next", "target",
    }
)

_MAX_FILE_BYTES = 1_000_000  # skip files larger than ~1 MB (generated / vendored)
_CHUNK_LINES = 60
_CHUNK_OVERLAP = 10
_ADD_BATCH = 256


# --------------------------------------------------------------------------------------
# Embedding functions
# --------------------------------------------------------------------------------------
class HashingEmbeddingFunction:
    """A deterministic, dependency-free embedding function.

    Not semantically strong, but reproducible and offline -- ideal for tests, where we
    care about *which* files get re-embedded, not embedding quality. The real agent uses
    ChromaDB's default (MiniLM) embeddings instead.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002 (chroma API name)
        return [self._embed(text) for text in input]

    # ChromaDB 1.5.x embeds documents and queries through separate hooks; both delegate
    # to __call__ so this stays a single, dependency-free implementation.
    def embed_documents(self, input: list[str]) -> list[list[float]]:  # noqa: A002
        return self(input)

    def embed_query(self, input: list[str]) -> list[list[float]]:  # noqa: A002
        return self(input)

    @staticmethod
    def name() -> str:
        return "hashing-256"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        token = ""
        for ch in text.lower():
            if ch.isalnum():
                token += ch
            elif token:
                self._bump(vec, token)
                token = ""
        if token:
            self._bump(vec, token)
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def _bump(self, vec: list[float], token: str) -> None:
        bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
        vec[bucket] += 1.0


def _default_embedding_function():
    """ChromaDB's built-in embedding function (downloads a small model on first use)."""
    from chromadb.utils import embedding_functions

    return embedding_functions.DefaultEmbeddingFunction()


# --------------------------------------------------------------------------------------
# Result types
# --------------------------------------------------------------------------------------
@dataclass
class SyncStats:
    """What a single ``sync()`` did -- the numbers that prove the index is incremental."""

    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    chunks_added: int = 0
    chunks_deleted: int = 0
    duration_s: float = 0.0

    @property
    def reindexed(self) -> list[str]:
        """Files that were actually (re)embedded this sync."""
        return self.added + self.updated

    def summary(self) -> str:
        return (
            f"index sync: +{len(self.added)} new, ~{len(self.updated)} changed, "
            f"={len(self.unchanged)} unchanged, -{len(self.deleted)} removed "
            f"({self.chunks_added} chunks embedded, {self.chunks_deleted} dropped) "
            f"in {self.duration_s:.2f}s"
        )


@dataclass
class SearchHit:
    """A lightweight pointer into the code -- not the full text (just-in-time retrieval)."""

    path: str
    start_line: int
    end_line: int
    snippet: str
    distance: float

    def as_line(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}  (score {1 / (1 + self.distance):.2f})  {self.snippet}"


# --------------------------------------------------------------------------------------
# The index
# --------------------------------------------------------------------------------------
class CodeIndex:
    """A persistent, incrementally-maintained semantic index over a workspace."""

    def __init__(
        self,
        workspace: Path,
        index_dir: Path,
        embedding_function: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        import chromadb

        self.workspace = Path(workspace).resolve()
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        # The index must never index itself (it may live inside the workspace).
        self._index_dir_resolved = self.index_dir.resolve()

        # Separate collections/manifests per workspace so one index dir can hold several.
        key = hashlib.sha1(str(self.workspace).encode()).hexdigest()[:12]
        self._manifest_path = self.index_dir / f"manifest_{key}.json"
        self._manifest: dict[str, dict] = self._load_manifest()

        ef = embedding_function or _default_embedding_function()
        self._client = chromadb.PersistentClient(path=str(self.index_dir))
        self._collection = self._client.get_or_create_collection(
            name=f"code_{key}", embedding_function=ef
        )

    # ---- persistence -----------------------------------------------------------------
    def _load_manifest(self) -> dict[str, dict]:
        if self._manifest_path.exists():
            try:
                return json.loads(self._manifest_path.read_text("utf-8"))
            except (json.JSONDecodeError, OSError):
                log.warning("manifest unreadable; rebuilding from scratch")
        return {}

    def _save_manifest(self) -> None:
        self._manifest_path.write_text(json.dumps(self._manifest, indent=2), "utf-8")

    # ---- scanning --------------------------------------------------------------------
    def _iter_files(self):
        for path in sorted(self.workspace.rglob("*")):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if resolved == self._index_dir_resolved or self._index_dir_resolved in resolved.parents:
                continue  # never index our own store/manifest
            if any(part in _SKIP_DIRS for part in path.relative_to(self.workspace).parts):
                continue
            if path.suffix.lower() not in _INDEXABLE_SUFFIXES:
                continue
            try:
                if path.stat().st_size > _MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            yield path

    @staticmethod
    def _read_text(path: Path) -> str | None:
        try:
            data = path.read_bytes()
        except OSError:
            return None
        if b"\x00" in data:  # binary file
            return None
        return data.decode("utf-8", errors="replace")

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _chunk(self, rel: str, text: str) -> tuple[list[str], list[str], list[dict]]:
        """Split a file into overlapping line-windows -> (ids, documents, metadatas)."""
        lines = text.splitlines()
        ids: list[str] = []
        docs: list[str] = []
        metas: list[dict] = []
        step = _CHUNK_LINES - _CHUNK_OVERLAP
        for start in range(0, max(len(lines), 1), step):
            window = lines[start : start + _CHUNK_LINES]
            if not window and start > 0:
                break
            body = "\n".join(window)
            start_line = start + 1
            end_line = start + len(window)
            snippet = next((ln.strip() for ln in window if ln.strip()), "")[:120]
            ids.append(f"{rel}#{start_line}-{end_line}")
            # Prefix with the path so lexical/semantic search can match on file names too.
            docs.append(f"# {rel} (lines {start_line}-{end_line})\n{body}")
            metas.append(
                {
                    "path": rel,
                    "start_line": start_line,
                    "end_line": end_line,
                    "snippet": snippet,
                }
            )
        return ids, docs, metas

    # ---- the incremental core --------------------------------------------------------
    def sync(self) -> SyncStats:
        """Bring the index up to date, touching only files that changed."""
        t0 = time.perf_counter()
        stats = SyncStats()

        seen: set[str] = set()
        to_add_ids: list[str] = []
        to_add_docs: list[str] = []
        to_add_metas: list[dict] = []
        to_delete_ids: list[str] = []

        for path in self._iter_files():
            rel = str(path.relative_to(self.workspace))
            seen.add(rel)
            st = path.stat()
            prev = self._manifest.get(rel)

            # Fast path: unchanged mtime + size -> skip without reading or hashing.
            if prev and prev.get("mtime") == st.st_mtime and prev.get("size") == st.st_size:
                stats.unchanged.append(rel)
                continue

            text = self._read_text(path)
            if text is None:
                continue
            digest = self._hash(text)

            if prev and prev.get("hash") == digest:
                # "Touched" (mtime changed, content identical) -> refresh metadata only.
                prev["mtime"] = st.st_mtime
                prev["size"] = st.st_size
                stats.unchanged.append(rel)
                continue

            # New or genuinely changed content -> (re)embed this file only.
            if prev and prev.get("chunk_ids"):
                to_delete_ids.extend(prev["chunk_ids"])
                stats.chunks_deleted += len(prev["chunk_ids"])
            ids, docs, metas = self._chunk(rel, text)
            to_add_ids.extend(ids)
            to_add_docs.extend(docs)
            to_add_metas.extend(metas)
            self._manifest[rel] = {
                "hash": digest,
                "mtime": st.st_mtime,
                "size": st.st_size,
                "chunk_ids": ids,
            }
            (stats.updated if prev else stats.added).append(rel)

        # Files that vanished from disk -> remove their chunks.
        for rel in list(self._manifest):
            if rel not in seen:
                chunk_ids = self._manifest[rel].get("chunk_ids", [])
                to_delete_ids.extend(chunk_ids)
                stats.chunks_deleted += len(chunk_ids)
                stats.deleted.append(rel)
                del self._manifest[rel]

        # Apply deletes before adds (a changed file's old chunks must go first).
        if to_delete_ids:
            self._collection.delete(ids=to_delete_ids)
        for i in range(0, len(to_add_ids), _ADD_BATCH):
            self._collection.add(
                ids=to_add_ids[i : i + _ADD_BATCH],
                documents=to_add_docs[i : i + _ADD_BATCH],
                metadatas=to_add_metas[i : i + _ADD_BATCH],
            )
        stats.chunks_added = len(to_add_ids)

        self._save_manifest()
        stats.duration_s = time.perf_counter() - t0
        return stats

    # ---- query -----------------------------------------------------------------------
    def count(self) -> int:
        return self._collection.count()

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Return up to ``k`` pointers (path + line range + snippet), ranked by meaning."""
        total = self._collection.count()
        if total == 0:
            return []
        res = self._collection.query(query_texts=[query], n_results=min(k, total))
        hits: list[SearchHit] = []
        metas = res.get("metadatas") or [[]]
        dists = res.get("distances") or [[]]
        for meta, dist in zip(metas[0], dists[0]):
            hits.append(
                SearchHit(
                    path=meta.get("path", "?"),
                    start_line=int(meta.get("start_line", 0)),
                    end_line=int(meta.get("end_line", 0)),
                    snippet=meta.get("snippet", ""),
                    distance=float(dist),
                )
            )
        return hits
