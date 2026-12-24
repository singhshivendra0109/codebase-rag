"""Central configuration for the Codebase Q&A RAG CLI."""

import os
from dotenv import load_dotenv

# Load variables from .env into the environment (if the file exists).
load_dotenv()

# --- Gemini LLM ---
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = "gemini-3.5-flash-lite"

# --- Local Embeddings ---
EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
VECTOR_SIZE: int = 384

# --- Qdrant Vector Store ---
# Uses local disk storage (QDRANT_PATH) unless QDRANT_URL is set.
QDRANT_URL: str = os.getenv("QDRANT_URL", "").strip()
QDRANT_API_KEY: str = os.getenv("QDRANT_API_KEY", "").strip()
QDRANT_PATH: str = os.getenv("QDRANT_PATH", "./qdrant_data").strip()
QDRANT_COLLECTION: str = os.getenv("QDRANT_COLLECTION", "codebase_chunks").strip()

# --- Repository File Filtering ---
# Patterns ignored in addition to any .gitignore rules found in the target repo.
IGNORE_PATTERNS: list[str] = [
    # VCS & local data
    ".git/",
    "qdrant_data/",
    # Python
    ".venv/",
    "venv/",
    "__pycache__/",
    "*.pyc",
    "*.pyo",
    "*.pyd",
    "*.egg-info/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    # JavaScript / TypeScript
    "node_modules/",
    "dist/",
    "build/",
    ".next/",
    "coverage/",
    "*.min.js",
    "*.min.css",
    "*.map",
    # Lockfiles
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Pipfile.lock",
    "uv.lock",
    # Environment / secrets
    ".env",
    ".env.*",
    # OS / editor noise
    ".DS_Store",
    "Thumbs.db",
]

# File extensions routed to Tree-sitter AST chunking.
CODE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
}

# File extensions routed to fallback line/paragraph chunking.
FALLBACK_EXTENSIONS: set[str] = {".md", ".json", ".yaml", ".yml"}


def require_gemini_api_key() -> str:
    """Return the Gemini API key or raise a clear error if missing."""
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. Add it to your .env file before running queries."
        )
    return GEMINI_API_KEY
