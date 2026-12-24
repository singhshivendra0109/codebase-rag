"""Evaluation harness for measuring retrieval Hit Rate@5 and citation accuracy."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
import query
import store

CITATION_PATTERN = re.compile(r"([A-Za-z0-9_./\\-]+):(\d+)-(\d+)")
DEFAULT_QUESTIONS_PATH = "eval_questions.json"
DEFAULT_OUTPUT_PATH = "eval_results.json"
DEFAULT_TOP_K = 5
MAX_RETRIES = 3
RETRY_BASE_SECONDS = 2.0


def normalize_path(path: str) -> str:
    """Normalize path separators to forward slashes for reliable matching."""
    return path.replace("\\", "/").lstrip("./")


def extract_citations(answer: str) -> list[tuple[str, int, int]]:
    """Extract (file_path, start_line, end_line) citations from an LLM answer."""
    matches: list[tuple[str, int, int]] = []
    for raw_path, start_str, end_str in CITATION_PATTERN.findall(answer):
        start_line = int(start_str)
        end_line = int(end_str)
        if start_line <= end_line:
            matches.append((normalize_path(raw_path), start_line, end_line))
    return matches


def is_hit(expected_files: list[str], retrieved_chunks: list[dict[str, Any]]) -> bool:
    """Return True if at least one expected file appears in retrieved chunks."""
    expected_set = {normalize_path(p) for p in expected_files}
    retrieved_set = {normalize_path(c.get("file_path", "")) for c in retrieved_chunks}
    return bool(expected_set & retrieved_set)


def check_citations_in_chunks(
    citations: list[tuple[str, int, int]],
    retrieved_chunks: list[dict[str, Any]],
) -> tuple[int, int, list[str]]:
    """Check how many citations fall completely within a retrieved chunk's line range.

    Returns (valid_count, total_count, invalid_labels).
    """
    valid = 0
    invalid: list[str] = []

    for cited_path, cited_start, cited_end in citations:
        matched = False
        for chunk in retrieved_chunks:
            chunk_path = normalize_path(chunk.get("file_path", ""))
            chunk_start = int(chunk.get("start_line", 0))
            chunk_end = int(chunk.get("end_line", 0))
            if (
                chunk_path == cited_path
                and chunk_start <= cited_start
                and cited_end <= chunk_end
            ):
                matched = True
                break
        if matched:
            valid += 1
        else:
            invalid.append(f"{cited_path}:{cited_start}-{cited_end}")

    return valid, len(citations), invalid


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for rate-limit (429) or temporary availability (503) errors."""
    lower = str(exc).lower()
    return any(
        token in lower
        for token in (
            "429",
            "resource_exhausted",
            "rate limit",
            "quota",
            "503",
            "unavailable",
        )
    )


def call_with_retry(
    fn: Callable[[], Any],
    *,
    max_retries: int = MAX_RETRIES,
    base_delay: float = RETRY_BASE_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Call fn and retry with exponential backoff on rate limits / 503 spikes."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if not _is_retryable_error(exc) or attempt >= max_retries:
                raise
            sleep_fn(base_delay * (2**attempt))
    raise RuntimeError("Unreachable retry state")


def evaluate(
    questions: list[dict[str, Any]],
    repo: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    with_llm: bool = False,
    embed_fn: Callable[[str], list[float]] | None = None,
    search_fn: Callable[..., list[dict[str, Any]]] | None = None,
    generate_fn: Callable[[str, str, str], str] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run Hit Rate@5 evaluation and optional LLM citation verification."""
    search = search_fn or store.search_code
    embed = embed_fn or query.embed_question
    generator = generate_fn or query._call_gemini

    total = len(questions)
    hits = 0
    failed_questions: list[dict[str, Any]] = []
    answers_without_citations = 0
    total_citations = 0
    valid_citations = 0
    details: list[dict[str, Any]] = []

    for item in questions:
        question_text = item["question"]
        expected_files = item.get("expected_files", [])

        query_vec = embed(question_text)
        chunks = search(
            query_vec,
            top_k=top_k,
            filters={"repo_name": repo} if repo else None,
        )
        retrieved_files = [
            normalize_path(c.get("file_path", "")) for c in chunks
        ]
        hit = is_hit(expected_files, chunks)

        if hit:
            hits += 1
        else:
            failed_questions.append(
                {
                    "question": question_text,
                    "expected_files": expected_files,
                    "retrieved_files": retrieved_files,
                }
            )

        entry: dict[str, Any] = {
            "question": question_text,
            "expected_files": expected_files,
            "retrieved_files": retrieved_files,
            "hit": hit,
        }

        if with_llm:
            if not chunks:
                answer = query.NO_RESULTS_MESSAGE
                citations: list[tuple[str, int, int]] = []
                valid_c, total_c, invalid_c = 0, 0, []
            else:
                context = query.build_context(chunks)
                prompt = (
                    f"Question: {question_text}\n\n"
                    f"Retrieved code chunks:\n\n{context}\n\n"
                    "Answer the question strictly from these chunks and cite every claim as "
                    "file_path:start_line-end_line."
                )
                answer = call_with_retry(
                    lambda: generator(prompt, query.SYSTEM_INSTRUCTION, config.GEMINI_MODEL),
                    sleep_fn=sleep_fn,
                )
                citations = extract_citations(answer)
                valid_c, total_c, invalid_c = check_citations_in_chunks(citations, chunks)

            if total_c == 0:
                answers_without_citations += 1
            valid_citations += valid_c
            total_citations += total_c

            entry["answer"] = answer
            entry["citation_count"] = total_c
            entry["valid_citations"] = valid_c
            entry["invalid_citations"] = invalid_c

        details.append(entry)

    hit_rate = (hits / total) if total > 0 else 0.0
    citation_accuracy = (
        (valid_citations / total_citations) if total_citations > 0 else None
    )

    result: dict[str, Any] = {
        "date": datetime.now(timezone.utc).isoformat(),
        "repo": repo,
        "embedding_model": config.EMBEDDING_MODEL,
        "llm_model": config.GEMINI_MODEL if with_llm else None,
        "with_llm": with_llm,
        "top_k": top_k,
        "total_questions": total,
        "hits": hits,
        "hit_rate_at_5": round(hit_rate, 4),
        "failed_questions": failed_questions,
        "details": details,
    }

    if with_llm:
        result["answers_without_citations"] = answers_without_citations
        result["total_citations"] = total_citations
        result["valid_citations"] = valid_citations
        result["citation_accuracy"] = (
            round(citation_accuracy, 4) if citation_accuracy is not None else None
        )

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Codebase Q&A RAG retrieval and citations.")
    parser.add_argument("--repo", required=True, help="Repository name stored in Qdrant.")
    parser.add_argument(
        "--questions",
        default=DEFAULT_QUESTIONS_PATH,
        help=f"Path to questions JSON file (default: {DEFAULT_QUESTIONS_PATH}).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help=f"Path to save evaluation results JSON (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Also call Gemini to verify citations against retrieved chunks.",
    )
    args = parser.parse_args(argv)

    questions_path = Path(args.questions)
    if not questions_path.is_file():
        print(f"Error: questions file not found: {questions_path}")
        return 1

    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not questions:
        print("Error: questions JSON must be a non-empty list.")
        return 1

    results = evaluate(questions, repo=args.repo, with_llm=args.with_llm)

    output_path = Path(args.output)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Repo: {results['repo']}")
    print(f"Hit Rate@{results['top_k']}: {results['hits']}/{results['total_questions']} ({results['hit_rate_at_5']:.1%})")

    if args.with_llm:
        acc = results["citation_accuracy"]
        acc_str = f"{acc:.1%}" if acc is not None else "N/A (no citations)"
        print(
            f"Valid citations: {results['valid_citations']}/{results['total_citations']} ({acc_str})"
        )
        print(f"Answers without citations: {results['answers_without_citations']}")

    if results["failed_questions"]:
        print("\nFailed questions:")
        for failed in results["failed_questions"]:
            print(f"  - Q: {failed['question']}")
            print(f"    Expected:  {failed['expected_files']}")
            print(f"    Retrieved: {failed['retrieved_files']}")

    print(f"\nSaved results to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
