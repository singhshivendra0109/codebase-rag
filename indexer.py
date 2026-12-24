"""Incremental repository indexing pipeline using ingest.py and store.py."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import config
import ingest
import store

EMBED_BATCH_SIZE = 32

EmbedFn = Callable[[list[str]], list[list[float]]]
ProgressFn = Callable[[int, int, str], None]

# Lazily loaded SentenceTransformer instance.
_embedder: Any = None


def _get_embedder() -> Any:
    """Load and cache the local BAAI/bge-small-en-v1.5 embedding model."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    return _embedder


def _embed_texts(texts: list[str], embed_fn: EmbedFn | None = None) -> list[list[float]]:
    """Embed texts in batches of 32 with L2 normalization."""
    if not texts:
        return []

    if embed_fn is not None:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start : start + EMBED_BATCH_SIZE]
            vectors.extend(embed_fn(batch))
        return vectors

    model = _get_embedder()
    encoded = model.encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [row.tolist() for row in encoded]


def index_repo(
    repo_path: str | Path,
    repo_name: str,
    force: bool = False,
    *,
    embed_fn: EmbedFn | None = None,
    on_progress: ProgressFn | None = None,
    on_error: Callable[[str, Exception], None] | None = None,
) -> dict[str, Any]:
    """Incrementally index a repository into Qdrant.

    Returns counts for indexed, skipped, deleted, and failed files, plus chunks
    upserted and an errors list of (file_path, message) tuples.
    """
    root = Path(repo_path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository path does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Repository path is not a folder: {root}")

    store.ensure_collection()
    existing_hashes = store.get_file_hashes(repo_name)

    files = ingest.walk_files(root)
    total_files = len(files)
    seen_paths: set[str] = set()

    indexed = 0
    skipped = 0
    deleted = 0
    failed = 0
    total_chunks = 0
    errors: list[tuple[str, str]] = []

    for idx, file_path in enumerate(files, start=1):
        rel_path = file_path.relative_to(root).as_posix()
        seen_paths.add(rel_path)

        try:
            file_hash = ingest.hash_file(file_path)

            if not force and existing_hashes.get(rel_path) == file_hash:
                skipped += 1
                if on_progress:
                    on_progress(idx, total_files, f"Skipped {rel_path}")
                continue

            chunks = ingest.chunk_file(file_path, root, repo_name)
            texts = [chunk["text"] for chunk in chunks]
            vectors = _embed_texts(texts, embed_fn=embed_fn)

            if len(vectors) != len(chunks):
                raise ValueError(
                    f"Embedder returned {len(vectors)} vectors for {len(chunks)} chunks."
                )

            # Only remove old chunks after chunking + embedding succeed.
            if rel_path in existing_hashes:
                store.delete_file(repo_name, rel_path)

            if chunks:
                store.upsert_chunks(chunks, vectors)
                total_chunks += len(chunks)

            indexed += 1
            if on_progress:
                on_progress(idx, total_files, f"Indexed {rel_path}")

        except Exception as exc:
            failed += 1
            errors.append((rel_path, str(exc)))
            if on_error:
                on_error(rel_path, exc)
            if on_progress:
                on_progress(idx, total_files, f"Failed {rel_path}")

    # Delete chunks for files that were removed or are now ignored.
    stale_paths = sorted(set(existing_hashes) - seen_paths)
    for stale_path in stale_paths:
        try:
            store.delete_file(repo_name, stale_path)
            deleted += 1
        except Exception as exc:
            failed += 1
            errors.append((stale_path, f"Delete failed: {exc}"))
            if on_error:
                on_error(stale_path, exc)

    return {
        "indexed": indexed,
        "skipped": skipped,
        "deleted": deleted,
        "failed": failed,
        "chunks": total_chunks,
        "errors": errors,
    }
