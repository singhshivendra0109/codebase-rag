# Codebase Q&A RAG CLI

Index local Python, JavaScript, and TypeScript repositories into Qdrant using Tree-sitter AST chunking and local embeddings (`BAAI/bge-small-en-v1.5`), then ask grounded questions answered by Gemini with exact `file_path:start_line-end_line` citations.

## Features

- **AST-aware chunking** using `tree-sitter` + `tree-sitter-language-pack==0.13.0` for `.py`, `.js`, `.jsx`, `.mjs`, `.ts`, and `.tsx`, with overlapping line-window fallback for `.md`, `.json`, `.yaml`/`.yml`, and files with syntax errors.
- **No duplicate class code**: classes are split into a header chunk (`ClassName`) and separate method chunks (`ClassName.method`).
- **Token-safe chunks**: counts tokens with `BAAI/bge-small-en-v1.5`'s own tokenizer (including the `File: <path> | Symbol: <name>` header) and splits long chunks so none exceed 512 tokens.
- **Incremental indexing**: tracks SHA-256 file hashes in Qdrant, skips unchanged files, re-indexes only modified files, and deletes chunks for removed or newly ignored files.
- **Local-first storage & embeddings**: runs embeddings locally (384-dim, zero embedding API cost) and stores vectors locally in `./qdrant_data` unless `QDRANT_URL` is configured.
- **Grounded Gemini Q&A**: sends only the top-5 retrieved chunks to `gemini-3.8-flash` (`google-genai` SDK) with strict citation instructions and friendly error handling.
- **Evaluation harness**: measures **Hit Rate@5** without calling Gemini, and optionally verifies citation line ranges with `--with-llm`.

## Architecture

```text
Repo on disk
   │
   ▼  ingest.py (pathspec + nested .gitignore, SHA-256, Tree-sitter AST, <=512 tokens)
Chunks
   │
   ▼  indexer.py (SentenceTransformer BAAI/bge-small-en-v1.5, normalized, batch=32)
Vectors + Payloads
   │
   ▼  store.py (Qdrant local ./qdrant_data or QDRANT_URL, uuid5 IDs, dense + sparse slots)
Qdrant Collection
   │
   ▼  query.py (BGE query prefix -> top-k search -> google-genai Gemini with citations)
cli.py (rag index / rag ask)          eval.py (Hit Rate@5 + citation check -> eval_results.json)
```

> **Privacy note:** Embedding and vector storage run locally by default, but when you run `rag ask` (or `eval.py --with-llm`), the **retrieved code chunks and your question are sent to the Gemini API**. Do not query repositories containing secrets or code you are not permitted to share with an external API.

## Setup

1. Create and activate a virtual environment (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies and the `rag` CLI:
   ```powershell
   pip install -r requirements.txt
   pip install -e .
   ```
3. Configure environment variables:
   ```powershell
   copy .env.example .env
   ```
   Open `.env` and set `GEMINI_API_KEY`. Leave `QDRANT_URL` empty to use local storage in `./qdrant_data` (or set `QDRANT_URL` and `QDRANT_API_KEY` for Qdrant Cloud/server mode).

## Commands

### Index a repository
```powershell
rag index <repo_path> [--name NAME] [--force]
```
- `--name`: Repository name stored in Qdrant (defaults to the folder name).
- `--force`: Re-index all files even when SHA-256 hashes match.

### Ask a question
```powershell
rag ask "<question>" [--repo NAME] [--lang python|javascript|typescript]
```
- `--repo`: Restrict search to a specific indexed repository.
- `--lang`: Filter by language (`python`, `javascript`, or `typescript`).

### Evaluate retrieval & citations
1. Replace the template entries in `eval_questions.json` with your real questions and expected file paths.
2. Run retrieval-only evaluation (does not call Gemini):
   ```powershell
   python eval.py --repo <repo_name>
   ```
3. Run retrieval + citation verification (calls Gemini with retry on rate limits / temporary 503s):
   ```powershell
   python eval.py --repo <repo_name> --with-llm
   ```
Results (with UTC date and model name) are saved to `eval_results.json`.

### Run unit tests
```powershell
pytest -v
```

## Key Design Decisions

- **Deterministic `uuid5` point IDs** (`repo_name|file_path|start_line|symbol_name`) prevent duplicates on re-upsert.
- **Swap-after-embed safety**: `indexer.py` deletes a modified file's old chunks only *after* chunking and embedding succeed, so a failed file keeps its previous index.
- **Named `"dense"` + reserved `"sparse"` vectors** prepare the Qdrant collection for future hybrid search without rebuilding storage later.
- **BGE query prefix only on questions**: `query.py` prepends `"Represent this sentence for searching relevant passages: "` to queries only, as recommended for `BAAI/bge-small-en-v1.5`.
- **Server-only payload indexes**: keyword indexes on `repo_name`, `language`, and `file_path` are created only when `QDRANT_URL` is set.

## Limitations

- **Dense-only search right now**: the `"sparse"` vector slot is reserved, but hybrid keyword + dense search is not implemented yet.
- **No `rag status` command yet**: only `rag index` and `rag ask` are implemented in `cli.py`.
- **`.tsx` filter option**: `.tsx` files are indexed with language `"tsx"`, while `rag ask --lang` currently accepts `python`, `javascript`, or `typescript`.
- **Files over 1 MB, binaries, symlinks, and all `.env*` files are skipped.**
- **Evaluation results are not recorded yet** — run `python eval.py --repo <repo_name>` after populating `eval_questions.json` to generate `eval_results.json`.
- **Gemini API availability**: answers depend on external API rate limits and temporary server availability (e.g., `503 UNAVAILABLE`).
