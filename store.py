"""Qdrant vector store wrapper for indexing and searching code chunks."""

import uuid
from typing import Any

from qdrant_client import QdrantClient, models

import config

PAYLOAD_FIELDS = (
    "text",
    "repo_name",
    "language",
    "file_path",
    "start_line",
    "end_line",
    "symbol_name",
    "file_hash",
)
UPSERT_BATCH_SIZE = 100
INDEXED_FIELDS = ("repo_name", "language", "file_path")

# Cached client instance so local Qdrant doesn't reopen the folder lock on every call.
_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    """Return a Qdrant client connected to QDRANT_URL or local disk storage."""
    global _client
    if _client is not None:
        return _client

    if config.QDRANT_URL:
        _client = QdrantClient(
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY or None,
        )
    else:
        _client = QdrantClient(path=config.QDRANT_PATH)
    return _client


def close_client() -> None:
    """Close and clear the cached Qdrant client."""
    global _client
    if _client is not None:
        _client.close()
        _client = None


def _build_point_id(chunk: dict[str, Any]) -> str:
    """Build a deterministic UUID5 from a chunk's location and symbol."""
    key = (
        f"{chunk['repo_name']}|"
        f"{chunk['file_path']}|"
        f"{chunk['start_line']}|"
        f"{chunk['symbol_name']}"
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def _build_filter(
    repo_name: str | None = None,
    language: str | None = None,
    file_path: str | None = None,
) -> models.Filter | None:
    """Build a Qdrant AND filter for the provided metadata values."""
    conditions: list[models.FieldCondition] = []
    if repo_name:
        conditions.append(
            models.FieldCondition(
                key="repo_name",
                match=models.MatchValue(value=repo_name),
            )
        )
    if language:
        conditions.append(
            models.FieldCondition(
                key="language",
                match=models.MatchValue(value=language),
            )
        )
    if file_path:
        conditions.append(
            models.FieldCondition(
                key="file_path",
                match=models.MatchValue(value=file_path),
            )
        )
    if not conditions:
        return None
    return models.Filter(must=conditions)


def ensure_collection() -> None:
    """Create the collection if missing and never delete existing data.

    Adds keyword payload indexes only in server mode (when QDRANT_URL is set).
    """
    client = get_client()
    collection = config.QDRANT_COLLECTION

    if not client.collection_exists(collection):
        client.create_collection(
            collection_name=collection,
            vectors_config={
                "dense": models.VectorParams(
                    size=config.VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(),
            },
        )

    if config.QDRANT_URL:
        for field in INDEXED_FIELDS:
            client.create_payload_index(
                collection_name=collection,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )


def upsert_chunks(
    chunks: list[dict[str, Any]],
    vectors: list[list[float]],
) -> int:
    """Upsert code chunks and their dense vectors in batches of 100."""
    if len(chunks) != len(vectors):
        raise ValueError(
            f"chunks ({len(chunks)}) and vectors ({len(vectors)}) must have the same length."
        )
    if not chunks:
        return 0

    client = get_client()
    collection = config.QDRANT_COLLECTION
    total = 0

    for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
        batch_chunks = chunks[start : start + UPSERT_BATCH_SIZE]
        batch_vectors = vectors[start : start + UPSERT_BATCH_SIZE]
        points: list[models.PointStruct] = []

        for chunk, vector in zip(batch_chunks, batch_vectors):
            payload = {field: chunk[field] for field in PAYLOAD_FIELDS}
            points.append(
                models.PointStruct(
                    id=_build_point_id(chunk),
                    vector={"dense": vector},
                    payload=payload,
                )
            )

        client.upsert(collection_name=collection, points=points)
        total += len(points)

    return total


def get_file_hashes(repo_name: str) -> dict[str, str]:
    """Return {file_path: file_hash} for a repo by scrolling all result pages."""
    client = get_client()
    repo_filter = _build_filter(repo_name=repo_name)
    file_hashes: dict[str, str] = {}
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=config.QDRANT_COLLECTION,
            scroll_filter=repo_filter,
            with_payload=["file_path", "file_hash"],
            with_vectors=False,
            limit=256,
            offset=offset,
        )
        for point in points:
            payload = point.payload or {}
            file_path = payload.get("file_path")
            file_hash = payload.get("file_hash")
            if file_path is not None and file_hash is not None:
                file_hashes[file_path] = file_hash

        if offset is None:
            break

    return file_hashes


def delete_file(repo_name: str, file_path: str) -> None:
    """Delete all stored chunks belonging to a single file in a repository."""
    client = get_client()
    target_filter = _build_filter(repo_name=repo_name, file_path=file_path)
    client.delete(
        collection_name=config.QDRANT_COLLECTION,
        points_selector=models.FilterSelector(filter=target_filter),
    )


def search_code(
    query_vec: list[float],
    top_k: int = 5,
    filters: dict[str, str] | None = None,
    query_text: str | None = None,
) -> list[dict[str, Any]]:
    """Search dense code vectors and return matching payloads with scores.

    filters may contain "repo_name" and/or "language".
    query_text is reserved for future hybrid search and is currently unused.
    """
    _ = query_text
    client = get_client()
    repo_name = filters.get("repo_name") if filters else None
    language = filters.get("language") if filters else None
    query_filter = _build_filter(repo_name=repo_name, language=language)

    response = client.query_points(
        collection_name=config.QDRANT_COLLECTION,
        query=query_vec,
        using="dense",
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
    )

    results: list[dict[str, Any]] = []
    for point in response.points:
        item = dict(point.payload or {})
        item["score"] = point.score
        results.append(item)
    return results
