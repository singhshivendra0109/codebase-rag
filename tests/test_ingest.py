"""Tests for ingest.py covering walking, AST chunking, line numbers, and token limits."""

from pathlib import Path

import ingest


def test_walk_files_respects_ignores_and_nested_gitignore(tmp_path):
    # Root .gitignore ignores *.log
    (tmp_path / ".gitignore").write_text("*.log\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("def main(): pass\n", encoding="utf-8")
    (tmp_path / "debug.log").write_text("log\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
    (tmp_path / "bundle.min.js").write_text("var a=1;\n", encoding="utf-8")
    (tmp_path / "package-lock.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "binary.py").write_bytes(b"\x00\x01\x02binary")

    # Ignored directories
    for d in (".git", ".venv", "node_modules", "__pycache__", "dist", "build", ".next", "qdrant_data"):
        ignored_dir = tmp_path / d
        ignored_dir.mkdir()
        (ignored_dir / "skip.py").write_text("x = 1\n", encoding="utf-8")

    # Nested .gitignore
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / ".gitignore").write_text("generated.ts\n", encoding="utf-8")
    (sub / "keep.ts").write_text("export function ok() { return 1; }\n", encoding="utf-8")
    (sub / "generated.ts").write_text("export const x = 1;\n", encoding="utf-8")

    # File over 1 MB
    (tmp_path / "huge.py").write_text("a = 1\n" * 200_000, encoding="utf-8")

    found = [p.relative_to(tmp_path).as_posix() for p in ingest.walk_files(tmp_path)]
    assert found == ["app.py", "sub/keep.ts"]


def test_chunk_python_decorated_class_methods_and_imports(tmp_path):
    code = """import os

def cache(fn):
    return fn

@cache
def greet(name):
    return f"hi {name}"

class Service:
    version = 1

    def start(self):
        return True

    def stop(self):
        return False

VALUE = 42
"""
    file_path = tmp_path / "service.py"
    file_path.write_text(code, encoding="utf-8")

    chunks = ingest.chunk_file(file_path, tmp_path, "demo")
    by_symbol = {c["symbol_name"]: c for c in chunks}

    assert "imports" in by_symbol
    assert "cache" in by_symbol
    assert "greet" in by_symbol
    assert "Service" in by_symbol
    assert "Service.start" in by_symbol
    assert "Service.stop" in by_symbol
    assert "module" in by_symbol

    # Decorated function keeps its decorator and exact lines
    assert "@cache" in by_symbol["greet"]["text"]
    assert by_symbol["greet"]["start_line"] == 6
    assert by_symbol["greet"]["end_line"] == 8

    # Class header must not duplicate method bodies
    assert "def start" not in by_symbol["Service"]["text"]
    assert "def stop" not in by_symbol["Service"]["text"]
    assert by_symbol["Service.start"]["start_line"] == 13
    assert by_symbol["Service.start"]["end_line"] == 14

    # Header format and schema check
    for c in chunks:
        assert c["text"].startswith(f"File: service.py | Symbol: {c['symbol_name']}\n")
        assert c["repo_name"] == "demo"
        assert c["language"] == "python"
        assert c["file_path"] == "service.py"
        assert c["file_hash"] == ingest.hash_file(file_path)


def test_chunk_js_and_ts_exports_and_arrow_functions(tmp_path):
    js_code = """import fs from 'fs';

export function loadData(path) {
  return fs.readFileSync(path, 'utf8');
}

export const add = (a, b) => a + b;
"""
    js_path = tmp_path / "utils.js"
    js_path.write_text(js_code, encoding="utf-8")

    js_chunks = ingest.chunk_file(js_path, tmp_path, "demo")
    js_names = [c["symbol_name"] for c in js_chunks]
    assert js_names == ["imports", "loadData", "add"]
    assert js_chunks[1]["start_line"] == 3
    assert js_chunks[2]["start_line"] == 7

    ts_code = """export class AuthService {
  private secret = 'x';

  verify(token: string): boolean {
    return token.length > 0;
  }
}
"""
    ts_path = tmp_path / "auth.ts"
    ts_path.write_text(ts_code, encoding="utf-8")

    ts_chunks = ingest.chunk_file(ts_path, tmp_path, "demo")
    ts_by_name = {c["symbol_name"]: c for c in ts_chunks}
    assert "AuthService" in ts_by_name
    assert "AuthService.verify" in ts_by_name
    assert "verify(" not in ts_by_name["AuthService"]["text"]
    assert ts_by_name["AuthService.verify"]["start_line"] == 4


def test_token_limit_splits_long_function_with_correct_lines(tmp_path):
    body_lines = [f"    value_{i} = 'token_word_{i}_example_content'" for i in range(120)]
    code = "def big_fn():\n" + "\n".join(body_lines) + "\n    return 0\n"
    file_path = tmp_path / "big.py"
    file_path.write_text(code, encoding="utf-8")

    chunks = ingest.chunk_file(file_path, tmp_path, "demo")
    assert len(chunks) > 1
    for c in chunks:
        assert ingest.count_tokens(c["text"]) <= ingest.MAX_TOKENS
        assert c["start_line"] >= 1
        assert c["end_line"] >= c["start_line"]
    # First chunk starts at line 1 and last ends at the final line.
    assert chunks[0]["start_line"] == 1
    assert chunks[-1]["end_line"] == len(code.splitlines())


def test_fallback_for_docs_and_parse_errors(tmp_path):
    md_path = tmp_path / "README.md"
    md_path.write_text("\n".join(f"Line {i}" for i in range(1, 90)), encoding="utf-8")
    md_chunks = ingest.chunk_file(md_path, tmp_path, "demo")
    assert len(md_chunks) >= 2
    assert md_chunks[0]["start_line"] == 1
    assert md_chunks[0]["language"] == "markdown"
    # Second chunk should overlap the first.
    assert md_chunks[1]["start_line"] < md_chunks[0]["end_line"]

    broken_py = tmp_path / "broken.py"
    broken_py.write_text("def oops(:\n    pass\n", encoding="utf-8")
    broken_chunks = ingest.chunk_file(broken_py, tmp_path, "demo")
    assert len(broken_chunks) == 1
    assert broken_chunks[0]["symbol_name"] == "chunk_1"
