import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("VERBOSITY", "ERROR")

import sys
import asyncio
import json
import argparse
from pathlib import Path
from typing import Union, Optional, List, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def cmd_view(args: argparse.Namespace) -> None:
    """Launch the Flask-based interactive viewer."""
    from src.viewer.app import launch_viewer

    annotated_dir = Path(args.dir).resolve()
    if not annotated_dir.exists():
        annotated_dir.mkdir(parents=True, exist_ok=True)
        print(f"[info] Created directory: {annotated_dir}")

    pdfs = list(annotated_dir.glob("*.pdf"))
    if not pdfs:
        print(f"[warn] No annotated PDFs found in: {annotated_dir}")
        print("  Run  python src/start.py annot --pdf <paper.pdf>  first.")

    launch_viewer(str(annotated_dir), port=args.port, open_browser=not args.no_browser)

CONFIG_FILE = Path.home() / ".glosser_config"


def _save_api_key(key: str) -> None:
    with open(CONFIG_FILE, "w") as f:
        json.dump({"GROQ_API_KEY": key}, f)


def _load_api_key() -> Optional[str]:
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r") as f:
            return json.load(f).get("GROQ_API_KEY")
    return None


def _make_progress():
    from rich.progress import (
        Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn,
    )
    from rich.console import Console
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(
            bar_width=36,
            style="grey35",
            complete_style="bold cyan",
            finished_style="bold cyan",
            pulse_style="cyan",
        ),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=Console(),
        transient=False,
    )


async def _run_annotate(args: argparse.Namespace) -> None:
    from rich.console import Console
    from rich.panel import Panel
    from rich.prompt import Prompt

    from src.engine.main import annotate

    console = Console()

    console.print(
        Panel.fit(
            "[bold white]glosser[/bold white]  [dim]: research paper annotator[/dim]\n"
            "[dim]Adds citation titles & abbreviation expansions to your PDF margins.[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )
    console.print()

    use_local_llm: bool = args.local
    groq_api_key: Optional[str] = args.api_key

    if use_local_llm:
        console.print("[yellow]![/yellow] Using local Ollama LLM.")
    else:
        if not groq_api_key:
            groq_api_key = _load_api_key()
        if not groq_api_key:
            groq_api_key = Prompt.ask(
                "[bold]Enter your GROQ API key[/bold]", password=True, console=console
            )
            _save_api_key(groq_api_key)
        else:
            console.print("[green]✓[/green] Using available GROQ API key.")

    console.print()

    pdf_path: str = args.pdf
    if not pdf_path:
        from rich.prompt import Prompt as _Prompt
        pdf_path = _Prompt.ask(
            r"[bold]PDF path[/bold] (e.g. D:\papers\paper.pdf)",
            console=console,
        )
    console.print()

    progress = _make_progress()
    with progress:
        task_ids: dict[str, int] = {}

        current_step: List[Optional[str]] = [None]

        def on_progress(step: str, done: int, total: int) -> None:
            tid = task_ids.get(step)
            if tid is None:
                tid = progress.add_task(step, total=100, visible=True)
                task_ids[step] = tid
            if current_step[0] and current_step[0] != step:
                progress.update(task_ids[current_step[0]], completed=100, visible=True)
            current_step[0] = step
            pct = int((done / total) * 100) if total else 100
            progress.update(tid, completed=pct, visible=True)

        try:
            result = await annotate(
                path=pdf_path,
                GROQ_API_KEY=groq_api_key,
                use_local_llm=use_local_llm,
                progress_callback=on_progress,
            )
            if current_step[0]:
                progress.update(task_ids[current_step[0]], completed=100, visible=True)
        except Exception as exc:
            console.print()
            console.print(f"[bold red]✗ Error:[/bold red] {exc}")
            import traceback
            traceback.print_exc()
            return

    out_path, annotations_added, _log = result
    console.print()
    console.print(
        Panel(
            f"[bold green]✓ Done![/bold green]  Added [bold]{annotations_added}[/bold] annotation(s).\n"
            f"[dim]Saved to:[/dim] [cyan]{out_path}[/cyan]\n\n"
            f"[dim]Launch the viewer with:[/dim]  "
            f"[bold]python src/start.py --dir \"{Path(out_path).parent}\"[/bold]",
            border_style="green",
            padding=(0, 2),
        )
    )


def cmd_annot(args: argparse.Namespace) -> None:
    asyncio.run(_run_annotate(args))

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="src/start.py",
        description=(
            "GlossVis – Visual Glossary Annotations for Scientific Papers\n\n"
            "Default mode  : launches the interactive viewer.\n"
            "Annotate mode : 'python src/start.py annot --pdf paper.pdf'"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    viewer_group = parser.add_argument_group("Viewer options (default mode)")
    viewer_group.add_argument(
        "--dir",
        metavar="ANNOTATED_DIR",
        default="./annotated_papers",
        help=(
            "Directory containing annotated PDFs and their sidecar JSON files. "
            "(default: ./annotated_papers)"
        ),
    )
    viewer_group.add_argument(
        "--port",
        type=int,
        default=5000,
        metavar="PORT",
        help="Port for the Flask server. (default: 5000)",
    )
    viewer_group.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the browser automatically.",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    ann_parser = subparsers.add_parser(
        "annot",
        help="Annotate a PDF with citations, abbreviations, and symbol definitions.",
        description="Annotate a research PDF and produce a glossed output.",
    )
    ann_parser.add_argument("--pdf", type=str, metavar="PATH", help="Path to the input PDF file.")

    llm_group = ann_parser.add_mutually_exclusive_group()
    llm_group.add_argument(
        "--local",
        dest="local",
        action="store_true",
        default=True,
        help="Use local Ollama LLM (default).",
    )
    llm_group.add_argument(
        "--api",
        dest="local",
        action="store_false",
        help="Use the remote GROQ API (requires an API key).",
    )

    ann_parser.add_argument(
        "--api-key",
        type=str,
        metavar="KEY",
        help="GROQ API key (if using --api). Saved to ~/.glosser_config for reuse.",
    )

    return parser

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "annot":
        cmd_annot(args)
    else:
        cmd_view(args)


if __name__ == "__main__":
    main()
