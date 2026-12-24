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


if __name__ == "__main__":
    app()
