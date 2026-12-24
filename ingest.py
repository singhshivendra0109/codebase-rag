"""Repository walker, file hasher, and AST-aware code chunker.

This module intentionally does NOT call Qdrant or Gemini.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pathspec
from transformers import AutoTokenizer
from tree_sitter_language_pack import get_parser

import config

MAX_FILE_SIZE_BYTES = 1024 * 1024  # 1 MB
MAX_TOKENS = 512
FALLBACK_CHUNK_LINES = 60
FALLBACK_OVERLAP_LINES = 10

SUPPORTED_EXTENSIONS = set(config.CODE_EXTENSIONS) | set(config.FALLBACK_EXTENSIONS)
FALLBACK_LANGUAGE_MAP = {
    ".md": "markdown",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
}

# Build once from config.IGNORE_PATTERNS.
_BASE_IGNORE_SPEC = pathspec.PathSpec.from_lines("gitignore", config.IGNORE_PATTERNS)

# Cached lazily so importing ingest.py stays fast.
_tokenizer: Any = None


def _get_tokenizer() -> Any:
    """Load and cache the embedding model's tokenizer."""
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL)
    return _tokenizer


def count_tokens(text: str) -> int:
    """Return the token count using the embedding model's tokenizer."""
    tokenizer = _get_tokenizer()
    return len(tokenizer.encode(text, add_special_tokens=True))


def _is_env_file(name: str) -> bool:
    """Return True for .env and all .env.* variants."""
    return name == ".env" or name.startswith(".env.")


def _is_binary_file(path: Path) -> bool:
    """Heuristic binary check: look for a null byte in the first 8 KB."""
    try:
        with path.open("rb") as f:
            sample = f.read(8192)
        return b"\x00" in sample
    except OSError:
        return True


def _load_gitignore(directory: Path) -> pathspec.PathSpec | None:
    """Load a .gitignore file from directory if present."""
    gitignore_path = directory / ".gitignore"
    if not gitignore_path.is_file() or gitignore_path.is_symlink():
        return None
    try:
        lines = gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None
    return pathspec.PathSpec.from_lines("gitignore", lines)


def _is_ignored(
    target: Path,
    root: Path,
    is_dir: bool,
    gitignore_specs: dict[Path, pathspec.PathSpec],
) -> bool:
    """Check base ignore patterns and all ancestor .gitignore files."""
    rel_root = target.relative_to(root).as_posix()
    check_root = f"{rel_root}/" if is_dir else rel_root
    if _BASE_IGNORE_SPEC.match_file(check_root):
        return True

    for base_dir, spec in gitignore_specs.items():
        try:
            rel_base = target.relative_to(base_dir).as_posix()
        except ValueError:
            continue
        check_base = f"{rel_base}/" if is_dir else rel_base
        if spec.match_file(check_base):
            return True

    return False


def walk_files(repo_path: str | Path) -> list[Path]:
    """Walk repo_path and return supported, non-ignored, safe text file paths."""
    root = Path(repo_path).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository path is not a directory: {root}")

    gitignore_specs: dict[Path, pathspec.PathSpec] = {}
    collected: list[Path] = []

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current_dir = Path(dirpath)

        spec = _load_gitignore(current_dir)
        if spec is not None:
            gitignore_specs[current_dir] = spec

        # Prune ignored directories and symlinked directories in-place.
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            dir_path = current_dir / d
            if dir_path.is_symlink():
                continue
            if _is_ignored(dir_path, root, is_dir=True, gitignore_specs=gitignore_specs):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            if _is_env_file(filename):
                continue
            file_path = current_dir / filename
            if file_path.is_symlink():
                continue
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            if _is_ignored(file_path, root, is_dir=False, gitignore_specs=gitignore_specs):
                continue
            try:
                if file_path.stat().st_size > MAX_FILE_SIZE_BYTES:
                    continue
            except OSError:
                continue
            if _is_binary_file(file_path):
                continue
            collected.append(file_path)

    return collected


def hash_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _detect_language(path: Path) -> str:
    """Return the normalized language name for a supported file."""
    ext = path.suffix.lower()
    if ext in config.CODE_EXTENSIONS:
        return config.CODE_EXTENSIONS[ext]
    return FALLBACK_LANGUAGE_MAP.get(ext, ext.lstrip("."))


def _format_chunk_text(rel_path: str, symbol_name: str, body: str) -> str:
    """Prepend the required context header to a chunk body."""
    return f"File: {rel_path} | Symbol: {symbol_name}\n{body}"


def _make_chunk(
    rel_path: str,
    repo_name: str,
    language: str,
    file_hash: str,
    symbol_name: str,
    start_line: int,
    end_line: int,
    body: str,
) -> dict[str, Any]:
    """Create a chunk dictionary matching the store.py payload schema."""
    return {
        "text": _format_chunk_text(rel_path, symbol_name, body),
        "repo_name": repo_name,
        "language": language,
        "file_path": rel_path,
        "start_line": start_line,
        "end_line": end_line,
        "symbol_name": symbol_name,
        "file_hash": file_hash,
    }


def _split_long_line(
    line: str,
    header_prefix: str,
    max_tokens: int,
) -> list[str]:
    """Split a single overly long line into pieces that fit within max_tokens."""
    tokenizer = _get_tokenizer()
    header_tokens = len(tokenizer.encode(header_prefix, add_special_tokens=True))
    budget = max(1, max_tokens - header_tokens)

    token_ids = tokenizer.encode(line, add_special_tokens=False)
    pieces: list[str] = []
    for i in range(0, len(token_ids), budget):
        piece_text = tokenizer.decode(token_ids[i : i + budget], skip_special_tokens=True)
        # Re-check exact encoded length including special tokens & header.
        if count_tokens(header_prefix + piece_text) > max_tokens and len(piece_text) > 1:
            mid = len(piece_text) // 2
            pieces.extend(_split_long_line(piece_text[:mid], header_prefix, max_tokens))
            pieces.extend(_split_long_line(piece_text[mid:], header_prefix, max_tokens))
        else:
            pieces.append(piece_text)
    return pieces


def _enforce_token_limit(
    rel_path: str,
    repo_name: str,
    language: str,
    file_hash: str,
    symbol_name: str,
    start_line: int,
    end_line: int,
    body: str,
    max_tokens: int = MAX_TOKENS,
) -> list[dict[str, Any]]:
    """Split a chunk if its text (including header) exceeds max_tokens."""
    full_text = _format_chunk_text(rel_path, symbol_name, body)
    if count_tokens(full_text) <= max_tokens:
        return [
            _make_chunk(
                rel_path, repo_name, language, file_hash,
                symbol_name, start_line, end_line, body,
            )
        ]

    header_prefix = f"File: {rel_path} | Symbol: {symbol_name}\n"
    raw_lines = body.splitlines()
    if not raw_lines:
        return []

    chunks: list[dict[str, Any]] = []
    buf_lines: list[str] = []
    buf_start = start_line

    def flush(end_ln: int) -> None:
        if not buf_lines:
            return
        chunk_body = "\n".join(buf_lines)
        chunks.append(
            _make_chunk(
                rel_path, repo_name, language, file_hash,
                symbol_name, buf_start, end_ln, chunk_body,
            )
        )

    for offset, line in enumerate(raw_lines):
        current_line_no = start_line + offset
        candidate = "\n".join(buf_lines + [line])

        if count_tokens(header_prefix + candidate) <= max_tokens:
            if not buf_lines:
                buf_start = current_line_no
            buf_lines.append(line)
            continue

        # Flush what we have so far before placing the current line.
        if buf_lines:
            flush(current_line_no - 1)
            buf_lines = []

        # Single line itself fits with header?
        if count_tokens(header_prefix + line) <= max_tokens:
            buf_start = current_line_no
            buf_lines = [line]
        else:
            for piece in _split_long_line(line, header_prefix, max_tokens):
                chunks.append(
                    _make_chunk(
                        rel_path, repo_name, language, file_hash,
                        symbol_name, current_line_no, current_line_no, piece,
                    )
                )

    if buf_lines:
        flush(start_line + len(raw_lines) - 1)

    return chunks


def _node_text(source_bytes: bytes, node: Any) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _node_name(source_bytes: bytes, node: Any, fallback: str = "anonymous") -> str:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _node_text(source_bytes, name_node)
    return fallback


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    """Slice 1-based inclusive line numbers from a list of lines."""
    return "\n".join(lines[start_line - 1 : end_line])


def _extract_python_spans(
    root_node: Any,
    source_bytes: bytes,
    lines: list[str],
) -> list[tuple[str, int, int, str]]:
    """Return (symbol_name, start_line, end_line, body) spans for Python."""
    spans: list[tuple[str, int, int, str]] = []
    pending_imports: list[tuple[int, int]] = []
    pending_module: list[tuple[int, int]] = []

    def flush_group(group: list[tuple[int, int]], name: str) -> None:
        if not group:
            return
        s_line = group[0][0]
        e_line = group[-1][1]
        body = _slice_lines(lines, s_line, e_line)
        if body.strip():
            spans.append((name, s_line, e_line, body))
        group.clear()

    def handle_class(class_node: Any, outer_start_line: int) -> None:
        class_name = _node_name(source_bytes, class_node, "Class")
        class_end_line = class_node.end_point[0] + 1
        body_node = class_node.child_by_field_name("body")

        methods: list[tuple[Any, Any, int]] = []
        if body_node is not None:
            for child in body_node.children:
                if child.type == "function_definition":
                    methods.append((child, child, child.start_point[0] + 1))
                elif child.type == "decorated_definition":
                    inner = child.child_by_field_name("definition")
                    if inner is not None and inner.type == "function_definition":
                        methods.append((child, inner, child.start_point[0] + 1))

        if not methods:
            body = _slice_lines(lines, outer_start_line, class_end_line)
            if body.strip():
                spans.append((class_name, outer_start_line, class_end_line, body))
            return

        # Header chunk: everything from class start (incl. decorators) up to first method.
        first_method_start = methods[0][2]
        if first_method_start > outer_start_line:
            header_end = first_method_start - 1
            header_body = _slice_lines(lines, outer_start_line, header_end)
            if header_body.strip():
                spans.append((class_name, outer_start_line, header_end, header_body))

        # Emit each method separately as ClassName.method.
        for outer_m, inner_m, m_start in methods:
            m_name = _node_name(source_bytes, inner_m, "method")
            m_end = outer_m.end_point[0] + 1
            m_body = _slice_lines(lines, m_start, m_end)
            if m_body.strip():
                spans.append((f"{class_name}.{m_name}", m_start, m_end, m_body))

        # Include any trailing non-method lines after the last method.
        last_method_end = methods[-1][0].end_point[0] + 1
        if last_method_end < class_end_line:
            tail_start = last_method_end + 1
            tail_body = _slice_lines(lines, tail_start, class_end_line)
            if tail_body.strip():
                spans.append((f"{class_name}.body", tail_start, class_end_line, tail_body))

    for child in root_node.children:
        c_start = child.start_point[0] + 1
        c_end = child.end_point[0] + 1

        if child.type in ("import_statement", "import_from_statement"):
            flush_group(pending_module, "module")
            pending_imports.append((c_start, c_end))
        elif child.type == "function_definition":
            flush_group(pending_imports, "imports")
            flush_group(pending_module, "module")
            fn_name = _node_name(source_bytes, child, "function")
            spans.append((fn_name, c_start, c_end, _slice_lines(lines, c_start, c_end)))
        elif child.type == "class_definition":
            flush_group(pending_imports, "imports")
            flush_group(pending_module, "module")
            handle_class(child, c_start)
        elif child.type == "decorated_definition":
            flush_group(pending_imports, "imports")
            flush_group(pending_module, "module")
            inner = child.child_by_field_name("definition")
            if inner is not None and inner.type == "class_definition":
                handle_class(inner, c_start)
            elif inner is not None and inner.type == "function_definition":
                fn_name = _node_name(source_bytes, inner, "function")
                spans.append((fn_name, c_start, c_end, _slice_lines(lines, c_start, c_end)))
            else:
                pending_module.append((c_start, c_end))
        else:
            flush_group(pending_imports, "imports")
            pending_module.append((c_start, c_end))

    flush_group(pending_imports, "imports")
    flush_group(pending_module, "module")
    return spans


def _extract_js_ts_arrow_name(node: Any, source_bytes: bytes) -> str | None:
    """If node is a var/let/const declaration of an arrow/function expression, return its name."""
    if node.type not in ("lexical_declaration", "variable_declaration"):
        return None
    for child in node.children:
        if child.type == "variable_declarator":
            value = child.child_by_field_name("value")
            if value is not None and value.type in ("arrow_function", "function_expression", "function"):
                name_node = child.child_by_field_name("name")
                if name_node is not None:
                    return _node_text(source_bytes, name_node)
    return None


def _extract_js_ts_spans(
    root_node: Any,
    source_bytes: bytes,
    lines: list[str],
) -> list[tuple[str, int, int, str]]:
    """Return (symbol_name, start_line, end_line, body) spans for JS/TS/TSX."""
    spans: list[tuple[str, int, int, str]] = []
    pending_imports: list[tuple[int, int]] = []
    pending_module: list[tuple[int, int]] = []

    def flush_group(group: list[tuple[int, int]], name: str) -> None:
        if not group:
            return
        s_line = group[0][0]
        e_line = group[-1][1]
        body = _slice_lines(lines, s_line, e_line)
        if body.strip():
            spans.append((name, s_line, e_line, body))
        group.clear()

    def handle_class(class_node: Any, outer_start_line: int, outer_end_line: int) -> None:
        class_name = _node_name(source_bytes, class_node, "Class")
        body_node = class_node.child_by_field_name("body")

        methods: list[Any] = []
        if body_node is not None:
            for child in body_node.children:
                if child.type == "method_definition":
                    methods.append(child)

        if not methods:
            body = _slice_lines(lines, outer_start_line, outer_end_line)
            if body.strip():
                spans.append((class_name, outer_start_line, outer_end_line, body))
            return

        first_method_start = methods[0].start_point[0] + 1
        if first_method_start > outer_start_line:
            header_end = first_method_start - 1
            header_body = _slice_lines(lines, outer_start_line, header_end)
            if header_body.strip():
                spans.append((class_name, outer_start_line, header_end, header_body))

        for method in methods:
            m_name = _node_name(source_bytes, method, "method")
            m_start = method.start_point[0] + 1
            m_end = method.end_point[0] + 1
            m_body = _slice_lines(lines, m_start, m_end)
            if m_body.strip():
                spans.append((f"{class_name}.{m_name}", m_start, m_end, m_body))

        last_method_end = methods[-1].end_point[0] + 1
        if last_method_end < outer_end_line:
            tail_start = last_method_end + 1
            tail_body = _slice_lines(lines, tail_start, outer_end_line)
            if tail_body.strip():
                spans.append((f"{class_name}.body", tail_start, outer_end_line, tail_body))

    for child in root_node.children:
        c_start = child.start_point[0] + 1
        c_end = child.end_point[0] + 1
        node = child

        if child.type == "import_statement":
            flush_group(pending_module, "module")
            pending_imports.append((c_start, c_end))
            continue

        # Unwrap export statements while keeping export keywords in line span.
        if child.type == "export_statement":
            decl = child.child_by_field_name("declaration")
            if decl is not None:
                node = decl

        if node.type in ("function_declaration", "generator_function_declaration"):
            flush_group(pending_imports, "imports")
            flush_group(pending_module, "module")
            fn_name = _node_name(source_bytes, node, "default")
            spans.append((fn_name, c_start, c_end, _slice_lines(lines, c_start, c_end)))
        elif node.type == "class_declaration":
            flush_group(pending_imports, "imports")
            flush_group(pending_module, "module")
            handle_class(node, c_start, c_end)
        elif (arrow_name := _extract_js_ts_arrow_name(node, source_bytes)) is not None:
            flush_group(pending_imports, "imports")
            flush_group(pending_module, "module")
            spans.append((arrow_name, c_start, c_end, _slice_lines(lines, c_start, c_end)))
        else:
            flush_group(pending_imports, "imports")
            pending_module.append((c_start, c_end))

    flush_group(pending_imports, "imports")
    flush_group(pending_module, "module")
    return spans


def _fallback_line_spans(lines: list[str]) -> list[tuple[str, int, int, str]]:
    """Split lines into overlapping fixed-size line windows."""
    if not lines:
        return []
    spans: list[tuple[str, int, int, str]] = []
    step = max(1, FALLBACK_CHUNK_LINES - FALLBACK_OVERLAP_LINES)
    total = len(lines)
    idx = 0
    chunk_num = 1

    while idx < total:
        end_idx = min(total, idx + FALLBACK_CHUNK_LINES)
        body = "\n".join(lines[idx:end_idx])
        if body.strip():
            spans.append((f"chunk_{chunk_num}", idx + 1, end_idx, body))
            chunk_num += 1
        if end_idx >= total:
            break
        idx += step

    return spans


def chunk_file(
    path: str | Path,
    repo_path: str | Path,
    repo_name: str,
) -> list[dict[str, Any]]:
    """Parse and chunk a single file into token-limited metadata dicts."""
    file_path = Path(path).resolve()
    root = Path(repo_path).resolve()
    rel_path = file_path.relative_to(root).as_posix()
    language = _detect_language(file_path)
    file_hash = hash_file(file_path)

    source_bytes = file_path.read_bytes()
    text = source_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if not lines:
        return []

    spans: list[tuple[str, int, int, str]] | None = None
    ext = file_path.suffix.lower()

    if ext in config.CODE_EXTENSIONS:
        try:
            parser = get_parser(language)
            tree = parser.parse(source_bytes)
            if not tree.root_node.has_error:
                if language == "python":
                    spans = _extract_python_spans(tree.root_node, source_bytes, lines)
                else:
                    spans = _extract_js_ts_spans(tree.root_node, source_bytes, lines)
        except Exception:
            spans = None

    if spans is None:
        spans = _fallback_line_spans(lines)

    chunks: list[dict[str, Any]] = []
    for symbol_name, start_line, end_line, body in spans:
        chunks.extend(
            _enforce_token_limit(
                rel_path=rel_path,
                repo_name=repo_name,
                language=language,
                file_hash=file_hash,
                symbol_name=symbol_name,
                start_line=start_line,
                end_line=end_line,
                body=body,
            )
        )
    return chunks
