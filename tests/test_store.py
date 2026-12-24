"""Tests for store.py using a temporary local Qdrant directory."""

import pytest

import config
import store


def _fake_vector(primary_index: int = 0) -> list[float]:
    """Create a deterministic 384-dim unit vector."""
    vec = [0.0] * config.VECTOR_SIZE
    vec[primary_index % config.VECTOR_SIZE] = 1.0
    return vec


def _make_chunk(
    repo_name: str = "demo-repo",
    language: str = "python",
    file_path: str = "auth/jwt.py",
    start_line: int = 1,
    end_line: int = 10,
    symbol_name: str = "verify_token",
    file_hash: str = "hash-v1",
    text: str = "def verify_token(): pass",
) -> dict:
    return {
        "text": text,
        "repo_name": repo_name,
        "language": language,
        "file_path": file_path,
        "start_line": start_line,
        "end_line": end_line,
        "symbol_name": symbol_name,
        "file_hash": file_hash,
    }


@pytest.fixture()
def temp_store(tmp_path, monkeypatch):
    """Point store.py at an isolated temporary folder for each test."""
    store.close_client()
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(config, "QDRANT_PATH", str(tmp_path / "qdrant_test"))
    monkeypatch.setattr(config, "QDRANT_COLLECTION", "test_codebase_chunks")
    store.ensure_collection()
    yield
    store.close_client()


def test_upsert_twice_does_not_create_duplicates(temp_store):
    chunk = _make_chunk()
    vec = _fake_vector(0)

    store.upsert_chunks([chunk], [vec])
    # Second upsert with the same key fields should overwrite, not duplicate.
    updated_chunk = _make_chunk(text="def verify_token(): return True", file_hash="hash-v2")
    store.upsert_chunks([updated_chunk], [vec])

    count = store.get_client().count(
        collection_name=config.QDRANT_COLLECTION,
        exact=True,
    ).count
    assert count == 1

    results = store.search_code(vec, top_k=5)
    assert len(results) == 1
    assert results[0]["file_hash"] == "hash-v2"
    assert results[0]["text"] == "def verify_token(): return True"
    assert "score" in results[0]


def test_search_filters_by_repo_and_language(temp_store):
    chunks = [
        _make_chunk(repo_name="repo-a", language="python", file_path="a.py", symbol_name="fn_a"),
        _make_chunk(repo_name="repo-a", language="javascript", file_path="a.js", symbol_name="fn_b"),
        _make_chunk(repo_name="repo-b", language="python", file_path="b.py", symbol_name="fn_c"),
    ]
    vectors = [_fake_vector(0), _fake_vector(0), _fake_vector(0)]
    store.upsert_chunks(chunks, vectors)

    by_repo = store.search_code(_fake_vector(0), top_k=5, filters={"repo_name": "repo-a"})
    assert {r["file_path"] for r in by_repo} == {"a.py", "a.js"}

    by_lang = store.search_code(_fake_vector(0), top_k=5, filters={"language": "python"})
    assert {r["file_path"] for r in by_lang} == {"a.py", "b.py"}

    by_both = store.search_code(
        _fake_vector(0),
        top_k=5,
        filters={"repo_name": "repo-a", "language": "javascript"},
    )
    assert [r["file_path"] for r in by_both] == ["a.js"]


def test_get_file_hashes_returns_all_files_for_repo(temp_store):
    chunks = [
        _make_chunk(repo_name="repo-a", file_path="one.py", start_line=1, symbol_name="f1", file_hash="h1"),
        _make_chunk(repo_name="repo-a", file_path="one.py", start_line=20, symbol_name="f2", file_hash="h1"),
        _make_chunk(repo_name="repo-a", file_path="two.py", start_line=1, symbol_name="f3", file_hash="h2"),
        _make_chunk(repo_name="repo-b", file_path="other.py", start_line=1, symbol_name="f4", file_hash="h4"),
    ]
    vectors = [_fake_vector(i) for i in range(len(chunks))]
    store.upsert_chunks(chunks, vectors)

    assert store.get_file_hashes("repo-a") == {"one.py": "h1", "two.py": "h2"}
    assert store.get_file_hashes("repo-b") == {"other.py": "h4"}
    assert store.get_file_hashes("missing-repo") == {}


def test_delete_file_removes_only_target_file(temp_store):
    chunks = [
        _make_chunk(repo_name="repo-a", file_path="keep.py", symbol_name="keep_fn"),
        _make_chunk(repo_name="repo-a", file_path="drop.py", start_line=1, symbol_name="drop_fn1"),
        _make_chunk(repo_name="repo-a", file_path="drop.py", start_line=10, symbol_name="drop_fn2"),
        _make_chunk(repo_name="repo-b", file_path="drop.py", symbol_name="other_repo_fn"),
    ]
    vectors = [_fake_vector(i) for i in range(len(chunks))]
    store.upsert_chunks(chunks, vectors)

    store.delete_file("repo-a", "drop.py")

    assert store.get_file_hashes("repo-a") == {"keep.py": "hash-v1"}
    assert store.get_file_hashes("repo-b") == {"drop.py": "hash-v1"}
