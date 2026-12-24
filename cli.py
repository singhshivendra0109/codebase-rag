"""Command-line interface for the Codebase Q&A RAG tool."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table

import indexer
import query
import store

ALLOWED_LANGS = ("python", "javascript", "typescript")

app = typer.Typer(
    name="rag",
    help="Index and query codebases with local embeddings, Qdrant, and Gemini.",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def main() -> None:
    """Codebase Q&A RAG CLI."""


@app.command("index")
def index_cmd(
    repo_path: str = typer.Argument(..., help="Path to the repository folder to index."),
    name: Optional[str] = typer.Option(
        None,
        "--name",
        help="Repository name stored in Qdrant (defaults to the folder name).",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Re-index all files even if their hashes have not changed.",
    ),
) -> None:
    """Walk, chunk, embed, and store a repository in Qdrant."""
    target = Path(repo_path).resolve()
    repo_name = name or target.name

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task(f"Indexing [bold]{repo_name}[/bold]...", total=None)

            def handle_progress(current: int, total: int, message: str) -> None:
                progress.update(
                    task_id,
                    total=total or 1,
                    completed=current,
                    description=message,
                )

            stats = indexer.index_repo(
                repo_path=target,
                repo_name=repo_name,
                force=force,
                on_progress=handle_progress,
            )

    except (FileNotFoundError, NotADirectoryError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from None
    except Exception as exc:
        console.print(f"[bold red]Indexing failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from None

    table = Table(title=f"Index Summary — {repo_name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Count", justify="right", style="bold")
    table.add_row("Indexed files", str(stats["indexed"]))
    table.add_row("Skipped files", str(stats["skipped"]))
    table.add_row("Deleted files", str(stats["deleted"]))
    table.add_row("Failed files", str(stats["failed"]))
    table.add_row("Chunks upserted", str(stats["chunks"]))
    console.print(table)

    if stats["errors"]:
        console.print("[bold yellow]Files that failed:[/bold yellow]")
        for rel_path, message in stats["errors"]:
            console.print(f"  - [red]{rel_path}[/red]: {message}")


@app.command("ask")
def ask_cmd(
    question: str = typer.Argument(..., help="Question to ask about the indexed codebase."),
    repo: Optional[str] = typer.Option(
        None,
        "--repo",
        help="Restrict search to a specific repository name.",
    ),
    lang: Optional[str] = typer.Option(
        None,
        "--lang",
        help="Filter by language: python, javascript, or typescript.",
    ),
) -> None:
    """Search indexed code chunks and answer a question with Gemini."""
    normalized_lang: str | None = None
    if lang is not None:
        normalized_lang = lang.strip().lower()
        if normalized_lang not in ALLOWED_LANGS:
            allowed = ", ".join(ALLOWED_LANGS)
            console.print(f"[bold red]Error:[/bold red] Invalid --lang '{lang}'. Choose one of: {allowed}.")
            raise typer.Exit(code=1)

    try:
        result = query.answer_question(question=question, repo=repo, lang=normalized_lang)
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {query.format_gemini_error(exc)}")
        raise typer.Exit(code=1) from None

    if not result["used_llm"]:
        console.print(f"[yellow]{result['answer']}[/yellow]")
        return

    console.print(Panel(Markdown(result["answer"]), title="Answer", border_style="green"))

    sources = result["sources"]
    _print_sources_table(sources)
    _print_timings(result.get("timings"))


def _print_sources_table(sources: list[dict]) -> None:
    table = Table(title="Retrieved Sources")
    table.add_column("Location", style="cyan")
    table.add_column("Symbol", style="magenta")
    table.add_column("Language", style="white")
    table.add_column("Score", justify="right", style="bold")
    for src in sources:
        location = f"{src['file_path']}:{src['start_line']}-{src['end_line']}"
        score = f"{src.get('score', 0.0):.3f}"
        table.add_row(location, src.get("symbol_name", ""), src.get("language", ""), score)
    console.print(table)


def _print_timings(timings: dict[str, float] | None) -> None:
    if not timings:
        return
    console.print(
        f"[dim]embed: {timings['embed_s']:.2f}s | "
        f"search: {timings['search_s']:.2f}s | "
        f"gemini: {timings['llm_s']:.2f}s | "
        f"total: {timings['total_s']:.2f}s[/dim]"
    )


def _validate_lang(lang: Optional[str]) -> str | None:
    if lang is None:
        return None
    normalized_lang = lang.strip().lower()
    if normalized_lang not in ALLOWED_LANGS:
        allowed = ", ".join(ALLOWED_LANGS)
        console.print(f"[bold red]Error:[/bold red] Invalid --lang '{lang}'. Choose one of: {allowed}.")
        raise typer.Exit(code=1)
    return normalized_lang


@app.command("chat")
def chat_cmd(
    repo: Optional[str] = typer.Option(
        None,
        "--repo",
        help="Restrict search to a specific repository name.",
    ),
    lang: Optional[str] = typer.Option(
        None,
        "--lang",
        help="Filter by language: python, javascript, or typescript.",
    ),
) -> None:
    """Interactive Q&A session that keeps the embedding model warm in memory."""
    normalized_lang = _validate_lang(lang)

    with console.status("Loading embedding model and vector store (one-time)..."):
        try:
            query._get_embedder()
            store.get_client()
        except Exception as exc:
            console.print(f"[bold red]Error:[/bold red] {query.format_gemini_error(exc)}")
            raise typer.Exit(code=1) from None

    scope = f"repo=[cyan]{repo}[/cyan]" if repo else "all repos"
    if normalized_lang:
        scope += f", lang=[cyan]{normalized_lang}[/cyan]"
    console.print(
        f"[bold green]Ready![/bold green] Asking against {scope}. "
        "Type [bold]exit[/bold] or press Ctrl+C to quit.\n"
    )

    while True:
        try:
            question = console.input("[bold cyan]You > [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye![/dim]")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            console.print("[dim]Bye![/dim]")
            break

        try:
            sources, stream, timings = query.stream_answer(
                question=question,
                repo=repo,
                lang=normalized_lang,
            )
            if not sources:
                console.print(f"[yellow]{query.NO_RESULTS_MESSAGE}[/yellow]\n")
                continue

            console.print("[bold green]Answer >[/bold green] ", end="")
            for chunk in stream:
                console.print(chunk, end="", markup=False, soft_wrap=True)
            console.print("\n")
            _print_sources_table(sources)
            _print_timings(timings)
            console.print()
        except Exception as exc:
            console.print(f"\n[bold red]Error:[/bold red] {query.format_gemini_error(exc)}\n")


if __name__ == "__main__":
    app()
