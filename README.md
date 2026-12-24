<div align="center">

# Codebase Q&A RAG CLI

**Index Python & JS/TS repositories locally with Tree-sitter AST chunking and Qdrant — then ask grounded questions answered by Gemini with exact `file:line` citations.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-DC244C?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![Embeddings](https://img.shields.io/badge/Embeddings-bge--small--en--v1.5-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/BAAI/bge-small-en-v1.5)
[![Gemini](https://img.shields.io/badge/LLM-Gemini%203.8%20Flash-4285F4?logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![CLI](https://img.shields.io/badge/CLI-Typer%20%2B%20Rich-009688)](https://typer.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Tests-25%20passed-2EA44F)](#testing)

[Features](#-features) •
[Architecture](#-architecture) •
[Workflow](#-end-to-end-workflow) •
[Quick Start](#-quick-start) •
[Commands](#-commands-reference) •
[Project Structure](#-project-structure) •
[Evaluation](#-evaluation) •
[FAQ & Troubleshooting](#-faq--troubleshooting)

</div>

---

## Table of Contents

- [Why This Project?](#-why-this-project)
- [Features](#-features)
- [Architecture](#-architecture)
- [End-to-End Workflow](#-end-to-end-workflow)
- [Quick Start](#-quick-start)
- [Commands Reference](#-commands-reference)
- [Configuration](#-configuration)
- [Project Structure](#-project-structure)
- [How Each Module Works](#-how-each-module-works)
- [Key Design Decisions](#-key-design-decisions)
- [Evaluation](#-evaluation)
- [Testing](#-testing)
- [Privacy & Security](#-privacy--security)
- [Limitations & Roadmap](#-limitations--roadmap)
- [FAQ & Troubleshooting](#-faq--troubleshooting)

---

## 💡 Why This Project?

Reading a new codebase by grepping keywords is slow. Standard character-sliced RAG breaks functions in half and hallucinates line numbers.

**Codebase Q&A RAG CLI** solves this by:
- **Parsing code structurally (AST)** instead of slicing arbitrary character windows.
- **Keeping embeddings & storage local** (`BAAI/bge-small-en-v1.5` + local Qdrant) — zero embedding API cost.
- **Forcing grounded answers** from Gemini with exact `file_path:start_line-end_line` citations.
- **Re-indexing incrementally** via SHA-256 file hashes so unchanged files are never re-embedded.

---

## ✨ Features

| Category | What It Does |
| :--- | :--- |
| **AST-Aware Chunking** | Uses `tree-sitter` + `tree-sitter-language-pack==0.13.0` to extract functions (including Python `@decorators`), exported JS/TS functions, named arrow functions, imports, and top-level code. |
| **Zero Duplicate Class Code** | Splits classes into a header chunk (`ClassName`) and separate method chunks (`ClassName.method`). |
| **Token-Safe Splitting** | Counts tokens with `BAAI/bge-small-en-v1.5`'s own tokenizer (including the `File: <path> \| Symbol: <name>` header) so **no chunk exceeds 512 tokens**, while preserving exact line numbers. |
| **Incremental Sync** | Tracks SHA-256 hashes per file in Qdrant. Skips unchanged files, re-indexes only modified files, and deletes chunks for removed or newly ignored files. |
| **Fault-Tolerant Indexing** | Swaps a modified file's old chunks **only after** chunking and embedding succeed. If one file fails, its previous index is kept and the rest continue. |
| **Smart File Hygiene** | Respects root and nested `.gitignore` files via `pathspec`, and skips `.env*`, lockfiles, `*.min.js`, binaries, symlinks, files > 1 MB, and build/venv folders. |
| **Grounded Gemini Q&A** | Sends only the top-5 retrieved chunks to `gemini-3.8-flash` (`google-genai` SDK) with strict system rules: answer only from chunks, cite `file_path:start_line-end_line`, never invent files/lines, treat code as data. |
| **Rich Terminal UX** | Progress bars, summary tables, Markdown answer panels, retrieved-sources table, and friendly error messages (never leaks your API key or prints long tracebacks). |
| **Evaluation Harness** | `eval.py` measures **Hit Rate@5** without calling Gemini, and with `--with-llm` verifies that citations fall inside retrieved chunk line ranges (with exponential-backoff retry on `429`/`503`). |

---

## 🏗 Architecture

```mermaid
flowchart TB
    subgraph Local["Local Machine"]
        direction TB
        REPO["Target Repository<br/>(.py .js .jsx .mjs .ts .tsx .md .json .yaml .yml)"]
        INGEST["ingest.py<br/>pathspec + nested .gitignore<br/>SHA-256 + Tree-sitter AST + 512-tok cap"]
        INDEXER["indexer.py<br/>Incremental diff + batch=32<br/>swap-after-embed safety"]
        EMB["SentenceTransformer<br/>BAAI/bge-small-en-v1.5 (384-dim, normalized)"]
        STORE["store.py<br/>Qdrant wrapper (uuid5 IDs)<br/>dense + reserved sparse slots"]
        QDRANT[("Qdrant Vector DB<br/>./qdrant_data (local)<br/>or QDRANT_URL (cloud)")]
        QUERY["query.py<br/>BGE query prefix -> top-k search<br/>prompt builder + error formatter"]
        CLI["cli.py<br/>Typer + Rich<br/>rag index / rag ask / rag chat"]
        EVAL["eval.py<br/>Hit Rate@5 + citation check<br/>eval_results.json"]
    end

    subgraph External["External API"]
        GEMINI["Gemini API (google-genai)<br/>gemini-3.8-flash"]
    end

    CLI -->|"rag index"| INDEXER
    REPO --> INGEST --> INDEXER
    INDEXER --> EMB --> STORE
    INDEXER <-->|"get_file_hashes / delete_file / upsert"| STORE
    STORE <--> QDRANT

    CLI -->|"rag ask"| QUERY
    QUERY --> EMB
    QUERY -->|"search_code (top_k=5)"| STORE
    QUERY -->|"Question + top-5 chunks"| GEMINI
    GEMINI -->|"Cited Markdown answer"| CLI

    EVAL --> QUERY
    EVAL --> STORE
    EVAL -.->|"--with-llm (with retry)"| GEMINI
```

### Tech Stack

| Layer | Tool / Model | Purpose |
| :--- | :--- | :--- |
| **Vector Database** | `qdrant-client` | Local disk storage (`./qdrant_data`) by default, or Qdrant Cloud via `QDRANT_URL`. |
| **Embeddings** | `BAAI/bge-small-en-v1.5` | Local 384-dimensional cosine vectors via `sentence-transformers`. |
| **LLM** | `gemini-3.8-flash` | Grounded answer generation with citations via `google-genai`. |
| **Code Parsing** | `tree-sitter` + `tree-sitter-language-pack==0.13.0` | AST-aware chunking for Python and JS/TS/TSX. |
| **File Filtering** | `pathspec` | Root + nested `.gitignore` enforcement. |
| **CLI & UI** | `typer` + `rich` | Subcommands, progress bars, tables, and Markdown panels. |
| **Config** | `python-dotenv` | Loads `GEMINI_API_KEY` and optional Qdrant settings from `.env`. |
| **Testing** | `pytest` | 25 isolated unit tests (zero API calls, temporary folders). |

---

## 🔄 End-to-End Workflow

### 1. Indexing Flow (`rag index <repo_path>`)

```mermaid
sequenceDiagram
    actor User
    participant CLI as cli.py
    participant Idx as indexer.py
    participant Ing as ingest.py
    participant Emb as BGE-small (local)
    participant DB as store.py / Qdrant

    User->>CLI: rag index ./my-repo --name my-repo
    CLI->>Idx: index_repo(path, name, force)
    Idx->>DB: ensure_collection() + get_file_hashes(name)
    Idx->>Ing: walk_files(path)
    loop Each supported file
        Idx->>Ing: hash_file(file)
        alt Hash unchanged (and not --force)
            Idx-->>CLI: Skip file
        else New or modified file
            Idx->>Ing: chunk_file(file) (AST + <=512 tokens)
            Idx->>Emb: encode(chunks, batch=32, normalized=True)
            Note over Idx,DB: Only after embedding succeeds
            Idx->>DB: delete_file() (if previously indexed)
            Idx->>DB: upsert_chunks() (batches of 100, uuid5 IDs)
        end
    end
    Idx->>DB: delete_file() for removed / ignored files
    Idx-->>CLI: {indexed, skipped, deleted, failed, chunks}
    CLI-->>User: Rich summary table
```

### 2. Query Flow (`rag ask "<question>"`)

```mermaid
sequenceDiagram
    actor User
    participant CLI as cli.py
    participant Q as query.py
    participant Emb as BGE-small (local)
    participant DB as store.py / Qdrant
    participant LLM as Gemini API

    User->>CLI: rag ask "How does auth work?" --repo my-repo --lang python
    CLI->>Q: answer_question(question, repo, lang)
    Q->>Emb: encode("Represent this sentence...: " + question)
    Q->>DB: search_code(vec, top_k=5, filters)
    alt No chunks found
        Q-->>CLI: Tell user to run `rag index` (Gemini NOT called)
    else Chunks found
        Q->>LLM: Prompt (chunks labelled file:start-end) + strict system instruction
        LLM-->>Q: Grounded answer with citations
        Q-->>CLI: Answer + sources
    end
    CLI-->>User: Rich Markdown panel + Retrieved Sources table
```

---

## 🚀 Quick Start

### Prerequisites
- Python **3.10+**
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 1. Clone & create a virtual environment

<details open>
<summary><strong>Windows (PowerShell)</strong></summary>

```powershell
git clone https://github.com/singhshivendra0109/codebase-rag.git
cd codebase-rag
python -m venv .venv
.venv\Scripts\Activate.ps1
```
</details>

<details>
<summary><strong>macOS / Linux (Bash / Zsh)</strong></summary>

```bash
git clone https://github.com/singhshivendra0109/codebase-rag.git
cd codebase-rag
python3 -m venv .venv
source .venv/bin/activate
```
</details>

### 2. Install dependencies & the `rag` CLI

```powershell
pip install -r requirements.txt
pip install -e .
```

### 3. Configure `.env`

```powershell
copy .env.example .env    # macOS/Linux: cp .env.example .env
```

Open `.env` and add your key:

```env
GEMINI_API_KEY=your_api_key_here

# Leave QDRANT_URL empty for local disk storage (./qdrant_data).
# Set both below only if using Qdrant Cloud or a remote server.
QDRANT_URL=
QDRANT_API_KEY=
QDRANT_PATH=./qdrant_data
QDRANT_COLLECTION=codebase_chunks
```

### 4. Use It (Index → Chat → Ask)

Follow these 3 simple steps for **any** project:

```powershell
# Step 1: Load (index) the project once
rag index "C:\path\to\your-project" --name my-project

# Step 2: Start interactive chat (keeps the embedding model warm in memory!)
rag chat --repo my-project

# Step 3: Just type your questions at the prompt
# You > How does authentication work?
# You > Where is the database connected?
# You > exit
```

> **Tip:** To search across **all** indexed projects at once, run `rag chat` without `--repo`.  
> **For a single one-off question:**
> ```powershell
> rag ask "How does incremental indexing skip unchanged files?" --repo my-project --lang python
> ```
> **After editing code in your project:** just re-run Step 1 (`rag index ...`) — unchanged files are skipped automatically.

---

## 💻 Commands Reference

### `rag index`
Walks, chunks, embeds, and stores a repository in Qdrant.

```powershell
rag index <repo_path> [--name NAME] [--force]
```

| Argument / Flag | Default | Description |
| :--- | :--- | :--- |
| `<repo_path>` | *required* | Path to the repository folder to index. |
| `--name NAME` | folder name | Repository name stored in Qdrant payload metadata. |
| `--force` | `false` | Re-index all files even if their SHA-256 hashes match. |

### `rag chat` *(Recommended for multiple questions)*
Loads the embedding model, Qdrant client, and Gemini client **once**, then streams answers live with zero model reload time between questions.

```powershell
rag chat [--repo NAME] [--lang python|javascript|typescript]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--repo NAME` | all repos | Restrict search to one indexed repository. |
| `--lang LANG` | all languages | Filter by `python`, `javascript`, or `typescript`. |

Type `exit`, `quit`, `q`, or press `Ctrl+C` to leave the chat. Each answer shows the retrieved sources table and a compact timing line (`embed | search | gemini | total`).

### `rag ask`
Retrieves the top-5 matching chunks and answers a single question using Gemini (also prints `embed | search | gemini | total` timings).

```powershell
rag ask "<question>" [--repo NAME] [--lang python|javascript|typescript]
```

| Argument / Flag | Default | Description |
| :--- | :--- | :--- |
| `"<question>"` | *required* | Natural-language question about the codebase. |
| `--repo NAME` | all repos | Restrict search to one indexed repository. |
| `--lang LANG` | all languages | Filter by `python`, `javascript`, or `typescript`. |

### `python eval.py`
Measures retrieval quality (**Hit Rate@5**) and optional LLM citation accuracy.

```powershell
# Retrieval-only (does NOT call Gemini)
python eval.py --repo <repo_name>

# Retrieval + Gemini citation check (retries on 429 / 503)
python eval.py --repo <repo_name> --with-llm

# Custom paths
python eval.py --repo <repo_name> --questions my_qs.json --output my_results.json
```

---

## ⚙ Configuration

All settings live in [`config.py`](config.py) and are loaded from `.env` via `python-dotenv`:

| Setting | Default | Notes |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | `""` (from `.env`) | Required for `rag ask` and `eval.py --with-llm`. Never hardcoded or printed. |
| `GEMINI_MODEL` | `"gemini-3.8-flash"` | Easy to swap in one place. |
| `EMBEDDING_MODEL` | `"BAAI/bge-small-en-v1.5"` | Runs locally via `sentence-transformers`. |
| `VECTOR_SIZE` | `384` | Must match the embedding model output dimension. |
| `QDRANT_PATH` | `"./qdrant_data"` | Used when `QDRANT_URL` is empty. |
| `QDRANT_URL` | `""` | Optional Qdrant Cloud / server URL. |
| `QDRANT_COLLECTION` | `"codebase_chunks"` | Collection storing `"dense"` + reserved `"sparse"` vectors. |

---

## 📁 Project Structure

```text
codebase-rag/
├── config.py              # Central settings, model names, ignore patterns, extensions
├── ingest.py              # File walker (.gitignore), SHA-256 hasher, Tree-sitter chunker
├── store.py               # Qdrant client wrapper (local/cloud, uuid5 IDs, search/delete)
├── indexer.py             # Incremental indexing pipeline (chunk -> embed -> swap -> prune)
├── query.py               # BGE local-cache loader, query prefix, streaming, Gemini & timings
├── cli.py                 # Typer + Rich CLI (`rag index`, `rag chat`, `rag ask`)
├── eval.py                # Hit Rate@5 & citation verification harness
├── eval_questions.json    # Question benchmark template (replace with 15 real questions)
├── pyproject.toml         # Package metadata & `rag` console script entry point
├── requirements.txt       # Dependencies (pinned tree-sitter-language-pack==0.13.0)
├── .env.example           # Safe environment variable template
├── .gitignore             # Excludes .env, qdrant_data/, .venv/, caches
└── tests/
    ├── test_store.py      # Upsert idempotency, filters, hashes, delete
    ├── test_ingest.py     # Ignores, nested .gitignore, AST chunks, 512-token limit
    ├── test_indexer.py    # First run, skip, update, delete, fault isolation
    ├── test_query.py      # Query prefix, empty skip, prompt rules, key redaction
    └── test_eval.py       # Hit Rate@5, citation range checks, retry backoff
```

---

## 🔍 How Each Module Works

<details>
<summary><strong>1. <code>ingest.py</code> — Safe Walking & AST Chunking</strong></summary>

- **Supported extensions:** `.py`, `.js`, `.jsx`, `.mjs`, `.ts`, `.tsx` (AST) and `.md`, `.json`, `.yaml`, `.yml` (60-line fallback windows with 10-line overlap).
- **Always skipped:** `.git`, `.venv`, `node_modules`, `__pycache__`, `dist`, `build`, `.next`, `qdrant_data`, lockfiles, `*.min.js`, all `.env*` files, symlinks, binaries (null-byte check), and files > 1 MB.
- **Python AST:** Keeps `@decorator` lines with functions, groups consecutive imports as `imports`, groups top-level code as `module`, and splits classes into header (`ClassName`) + methods (`ClassName.method`).
- **JS/TS/TSX AST:** Unwraps `export` statements (preserving `export` text) and detects named arrow functions (`export const add = (a, b) => ...`).
- **Context header:** Every chunk starts with `File: <rel_path> | Symbol: <symbol_name>\n`.
- **Token cap:** Splits any chunk exceeding 512 tokens using the BGE tokenizer while preserving exact `start_line` and `end_line`.
</details>

<details>
<summary><strong>2. <code>store.py</code> — Qdrant Wrapper</strong></summary>

- Uses `QDRANT_URL` + `QDRANT_API_KEY` if set, otherwise local disk storage at `QDRANT_PATH` (`./qdrant_data`).
- Creates a collection with named `"dense"` (384-dim cosine) and reserved `"sparse"` vectors — **never deletes existing data**.
- Adds keyword payload indexes on `repo_name`, `language`, and `file_path` in server mode only.
- Uses deterministic `uuid5(repo_name|file_path|start_line|symbol_name)` IDs so re-upserts update instead of duplicating.
- Paginates `scroll()` in `get_file_hashes()` so large repos are read completely.
</details>

<details>
<summary><strong>3. <code>indexer.py</code> — Incremental Pipeline</strong></summary>

- Compares current disk SHA-256 hashes against stored hashes in Qdrant.
- Embeds only new or changed files in batches of 32 (`normalize_embeddings=True`).
- Deletes a file's old chunks **only after** embedding succeeds — failed files keep their previous index.
- Deletes stale chunks for files that were removed or newly ignored.
</details>

<details>
<summary><strong>4. <code>query.py</code> — Grounded Retrieval & Gemini</strong></summary>

- Prepends `"Represent this sentence for searching relevant passages: "` to the **question only** (as recommended for `BAAI/bge-small-en-v1.5`).
- Skips calling Gemini when no chunks match, telling the user to run `rag index`.
- Labels every chunk as `[file_path:start_line-end_line]` and instructs Gemini to cite every claim, admit insufficient context, and treat code strictly as data (prompt-injection protection).
- Redacts `GEMINI_API_KEY` if an upstream exception message ever echoes it.
</details>

<details>
<summary><strong>5. <code>eval.py</code> — Metrics & Retry Harness</strong></summary>

- Default mode: computes **Hit Rate@5** without calling Gemini, listing failed questions with expected vs. retrieved files.
- `--with-llm` mode: calls Gemini with exponential backoff on `429` / `503`, validates that every `file_path:start_line-end_line` citation falls strictly inside a retrieved chunk's line range, and counts answers without citations.
- Saves UTC date, model names, summary metrics, and per-question details to `eval_results.json`.
</details>

---

## 🧠 Key Design Decisions

1. **Deterministic `uuid5` IDs** prevent duplicate vectors when upserting the same chunk twice.
2. **Swap-after-embed safety** ensures an interrupted or failing embed never wipes a file's existing index.
3. **Reserved `"sparse"` vector slot** allows adding hybrid dense + keyword search later without recreating the collection.
4. **Query-only BGE prefix** matches how `BAAI/bge-small-en-v1.5` was trained for asymmetric retrieval.
5. **Strict payload schema** (`text`, `repo_name`, `language`, `file_path`, `start_line`, `end_line`, `symbol_name`, `file_hash`) keeps ingestion, storage, querying, and evaluation cleanly decoupled.

---

## 📊 Evaluation

1. Replace the 2 template entries in [`eval_questions.json`](eval_questions.json) with your real questions:
   ```json
   [
     {
       "question": "How does user authentication verify tokens?",
       "expected_files": ["auth/jwt.py"]
     }
   ]
   ```
2. Run retrieval-only evaluation:
   ```powershell
   python eval.py --repo <repo_name>
   ```
3. Run full evaluation with Gemini citation verification:
   ```powershell
   python eval.py --repo <repo_name> --with-llm
   ```

**Current recorded results:** *Not run yet — populate `eval_questions.json` and run `eval.py` to generate `eval_results.json`.*

---

## 🧪 Testing

All tests use temporary folders, fake vectors, and fake search/LLM callables — **no API calls and no changes to `./qdrant_data`**.

```powershell
pytest -v
```

| Test File | Coverage |
| :--- | :--- |
| `tests/test_store.py` | No duplicates on re-upsert, `repo_name`/`language` filters, file hashes, single-file delete |
| `tests/test_ingest.py` | Ignore rules + nested `.gitignore`, Python decorators/classes/imports, JS/TS exports/arrows, 512-token split, fallback chunking |
| `tests/test_indexer.py` | First run, unchanged skip, changed re-index, deleted cleanup, failed file preserves old chunks |
| `tests/test_query.py` | BGE prefix, filter forwarding, empty-search skip, streaming & timings, friendly errors, API key redaction |
| `tests/test_eval.py` | Path normalization, Hit Rate@5, citation line-range checks, retry backoff on `429` |

---

## 🔒 Privacy & Security

- **Local by default:** Embeddings and Qdrant vector storage run entirely on your machine.
- **External API disclosure:** When you run `rag chat`, `rag ask`, or `eval.py --with-llm`, **your question and the top-5 retrieved code chunks are sent to the Gemini API**. Do not query repositories containing secrets or code you are not allowed to share externally.
- **Secret hygiene:** `.env` and `qdrant_data/` are listed in `.gitignore`, all `.env*` files are skipped during indexing, and `GEMINI_API_KEY` is redacted from error messages.

---

## 🚧 Limitations & Roadmap

- [ ] **Hybrid search** (dense + sparse BM25/SPLADE — `"sparse"` slot is already reserved in Qdrant).
- [ ] **No `rag status` command yet** to list indexed repositories and file counts.
- [ ] **`--lang tsx` filter** in `cli.py` (`.tsx` files are already indexed under language `"tsx"`).
- [ ] **Automatic `503` retry** inside `query.py` (currently implemented in `eval.py`).
- [ ] **Benchmark results** — run `eval.py` on a real 15-question set and record results here.

---

## ❓ FAQ & Troubleshooting

<details>
<summary><strong><code>503 UNAVAILABLE</code> from Gemini</strong></summary>

This is a temporary traffic spike on Google's side for `gemini-3.8-flash`, not a bug in your setup. Wait a few seconds and retry the command. (`eval.py --with-llm` already retries automatically with exponential backoff.)
</details>

<details>
<summary><strong><code>HF_HUB_OFFLINE</code> error on first <code>rag index</code></strong></summary>

If you previously set `$env:HF_HUB_OFFLINE='1'` in PowerShell, clear it so `SentenceTransformer` can download `model.safetensors` once:
```powershell
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
rag index .
```
</details>

<details>
<summary><strong><code>source: command not found</code> on Windows</strong></summary>

PowerShell uses `.venv\Scripts\Activate.ps1` instead of `source .venv/bin/activate`.
</details>

<details>
<summary><strong>How do I switch from local Qdrant to Qdrant Cloud?</strong></summary>

Set `QDRANT_URL` and `QDRANT_API_KEY` in `.env` — `store.py` automatically switches to server mode and creates keyword payload indexes on `repo_name`, `language`, and `file_path`.
</details>
