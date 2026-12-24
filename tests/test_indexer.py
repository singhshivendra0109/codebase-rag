"""Tests for indexer.py using a temporary repo, temporary Qdrant, and fake embedder."""

import pytest

import config
import indexer
import store


def _fake_embedder(texts: list[str]) -> list[list[float]]:
    """Return deterministic 384-dim unit-like vectors without loading a real model."""
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * config.VECTOR_SIZE
        vec[len(text) % config.VECTOR_SIZE] = 1.0
        vectors.append(vec)
    return vectors


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    """Create a temporary repo and point store.py at a temporary Qdrant folder."""
    store.close_client()
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(config, "QDRANT_PATH", str(tmp_path / "qdrant_test"))
    monkeypatch.setattr(config, "QDRANT_COLLECTION", "test_indexer_chunks")
    yield repo_dir
    store.close_client()


def test_first_run_unchanged_rerun_changed_and_deleted_file(isolated_env):
    file_a = isolated_env / "a.py"
    file_b = isolated_env / "b.py"
    file_a.write_text("def alpha():\n    return 1\n", encoding="utf-8")
    file_b.write_text("def beta():\n    return 2\n", encoding="utf-8")

    # 1. First run: both files indexed.
    first = indexer.index_repo(isolated_env, "demo", embed_fn=_fake_embedder)
    assert first["indexed"] == 2
    assert first["skipped"] == 0
    assert first["deleted"] == 0
    assert first["failed"] == 0
    assert first["chunks"] >= 2
    assert set(store.get_file_hashes("demo")) == {"a.py", "b.py"}

    # 2. Unchanged re-run: both files skipped.
    second = indexer.index_repo(isolated_env, "demo", embed_fn=_fake_embedder)
    assert second["indexed"] == 0
    assert second["skipped"] == 2
    assert second["deleted"] == 0
    assert second["failed"] == 0
    assert second["chunks"] == 0

    # 3. Changed file: only a.py re-indexed, b.py skipped.
    file_a.write_text("def alpha():\n    return 999\n", encoding="utf-8")
    third = indexer.index_repo(isolated_env, "demo", embed_fn=_fake_embedder)
    assert third["indexed"] == 1
    assert third["skipped"] == 1
    assert third["deleted"] == 0
    assert third["failed"] == 0

    results = store.search_code(
        _fake_embedder(["File: a.py | Symbol: alpha\ndef alpha():\n    return 999"])[0],
        top_k=5,
        filters={"repo_name": "demo"},
    )
    assert any("return 999" in r["text"] for r in results)
    assert all("return 1" not in r["text"] for r in results)

    # 4. Deleted file: b.py removed from Qdrant, a.py skipped.
    file_b.unlink()
    fourth = indexer.index_repo(isolated_env, "demo", embed_fn=_fake_embedder)
    assert fourth["indexed"] == 0
    assert fourth["skipped"] == 1
    assert fourth["deleted"] == 1
    assert fourth["failed"] == 0
    assert set(store.get_file_hashes("demo")) == {"a.py"}


def test_failed_file_keeps_old_chunks_and_continues(isolated_env):
    file_a = isolated_env / "a.py"
    file_b = isolated_env / "b.py"
    file_a.write_text("def keep_me():\n    return 1\n", encoding="utf-8")
    file_b.write_text("def ok():\n    return 2\n", encoding="utf-8")

    indexer.index_repo(isolated_env, "demo", embed_fn=_fake_embedder)
    old_hash_a = store.get_file_hashes("demo")["a.py"]

    # Modify both files, make embedding fail only for a.py.
    file_a.write_text("def keep_me():\n    return 999\n", encoding="utf-8")
    file_b.write_text("def ok():\n    return 3\n", encoding="utf-8")

    def flaky_embedder(texts: list[str]) -> list[list[float]]:
        if any("keep_me" in t for t in texts):
            raise RuntimeError("boom")
        return _fake_embedder(texts)

    stats = indexer.index_repo(isolated_env, "demo", embed_fn=flaky_embedder)
    assert stats["failed"] == 1
    assert stats["indexed"] == 1
    # Old chunk hash for a.py must still be intact.
    assert store.get_file_hashes("demo")["a.py"] == old_hash_a
