"""Command-line interface.

skill-agent                    interactive chat (same as `skill-agent chat`)
skill-agent ask "prompt"       one request, then exit (also --file and piped stdin)
skill-agent examples           sample prompts in English and Persian
skill-agent graph              print the LangGraph diagram as Mermaid
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from skill_agent import __version__
from skill_agent.cli.banner import BANNER_COLORS, banner_lines
from skill_agent.cli.examples import EXAMPLES
from skill_agent.cli.render import (
    DisplayFn,
    RtlFixUnavailableError,
    TraceRenderer,
    make_rtl_display,
)
from skill_agent.cli.theme import ERROR_STYLE, MUTED_STYLE, WARNING_STYLE
from skill_agent.config import MissingApiKeyError, Settings, get_settings
from skill_agent.graph import build_graph
from skill_agent.llm import ModelRoles
from skill_agent.logging_config import configure_logging

logger = logging.getLogger(__name__)
console = Console()

app = typer.Typer(
    name="skill-agent",
    help="Multi-skill agent: summarize, translate, calculate and chat in English or Persian.",
    add_completion=False,
    rich_markup_mode="rich",
)

CHAT_HELP = (
    "[bold]/help[/]      show this help\n"
    "[bold]/examples[/]  sample prompts to try\n"
    "[bold]/paste[/]     enter multi-line text, finish with [bold]/end[/] on its own line\n"
    "[bold]/trace[/]     turn the step-by-step trace on or off\n"
    "[bold]/graph[/]     print the LangGraph diagram (Mermaid)\n"
    "[bold]/exit[/]      quit (or Ctrl-D)"
)

# Options shared by `chat` and `ask`.
TraceFlag = Annotated[
    bool, typer.Option("--trace/--no-trace", help="Show every step of the graph.")
]
VerboseFlag = Annotated[bool, typer.Option("--verbose", "-v", help="Also print debug logs.")]
RtlFlag = Annotated[
    bool,
    typer.Option("--rtl-fix", help="Reorder Persian text for terminals without RTL support."),
]


def build_agent(settings: Settings) -> CompiledStateGraph:
    """Create the agent graph with OpenRouter models (patched in tests)."""
    return build_graph(ModelRoles.from_settings(settings))


@dataclass
class Session:
    """Everything needed to run prompts in this process."""

    graph: CompiledStateGraph
    renderer: TraceRenderer

    def run(self, text: str) -> dict[str, Any]:
        """Stream one request through the graph, rendering each step as it happens."""
        logger.info("request: %d characters", len(text))
        final_state: dict[str, Any] = {}
        self.renderer.begin()
        with console.status("Preprocessing…", spinner="dots") as status:
            stream = self.graph.stream(
                {"user_input": text}, stream_mode=["updates", "values"], subgraphs=True
            )
            for namespace, mode, chunk in stream:
                if mode == "values":
                    if not namespace:
                        final_state = chunk
                    continue
                for node, update in chunk.items():
                    self.renderer.handle(namespace, node, update)
                    if not namespace:
                        status.update(self.renderer.next_status(node, update))
        self.renderer.finish()
        return final_state


def _rtl_display(enabled: bool) -> DisplayFn | None:
    if not enabled:
        return None
    try:
        return make_rtl_display()
    except RtlFixUnavailableError as error:
        console.print(Text(f"⚠ {error}; showing text unchanged.", style=WARNING_STYLE))
        return None


def _start_session(*, trace: bool, verbose: bool, rtl_fix: bool) -> Session:
    """Load settings, configure logging and build the graph, or exit with a clear message."""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_file, console=verbose)
    try:
        graph = build_agent(settings)
    except MissingApiKeyError as error:
        console.print(Panel(str(error), title="Missing API key", border_style=ERROR_STYLE))
        raise typer.Exit(code=1) from error
    renderer = TraceRenderer(console, show_trace=trace, display=_rtl_display(rtl_fix))
    return Session(graph=graph, renderer=renderer)


def _run_safely(session: Session, text: str) -> dict[str, Any] | None:
    """Run a prompt; unexpected errors are shown instead of crashing the chat loop."""
    try:
        return session.run(text)
    except Exception as error:
        logger.exception("request failed")
        console.print(
            Panel(
                f"{type(error).__name__}: {error}\nDetails are in the log file.",
                title="Something went wrong",
                border_style=ERROR_STYLE,
            )
        )
        return None


def _print_banner() -> None:
    settings = get_settings()
    for index, line in enumerate(banner_lines(console.width)):
        console.print(Text(line, style=BANNER_COLORS[index % len(BANNER_COLORS)]), highlight=False)
    console.print(
        Text.assemble(
            ("Summarize · Translate · Calculate · Chat", "bold"),
            ("  in English and فارسی", "bold magenta"),
            (f"   v{__version__}", MUTED_STYLE),
        )
    )
    models = Table.grid(padding=(0, 2))
    models.add_column(style=MUTED_STYLE)
    models.add_column()
    models.add_row("router", settings.router_model)
    models.add_row("skills", settings.skill_model)
    models.add_row("escalation", settings.escalation_model)
    models.add_row("backup", settings.backup_model or "off")
    console.print(models)
    console.print(
        Text(
            "Each message is handled on its own (no memory). Type /help for commands.",
            style=MUTED_STYLE,
        )
    )


def _print_examples() -> None:
    table = Table(title="Try these", title_justify="left", show_lines=True)
    table.add_column("Shows", style="bold", no_wrap=True)
    table.add_column("Prompt")
    for label, prompt in EXAMPLES:
        table.add_row(label, prompt)
    console.print(table)


def _print_graph() -> None:
    graph = build_graph(ModelRoles.from_settings(get_settings(), allow_missing_key=True))
    console.print(graph.get_graph().draw_mermaid(), highlight=False, markup=False)


def _read_multiline() -> str:
    console.print(Text("Paste your text; finish with /end on its own line.", style=MUTED_STYLE))
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "/end":
            break
        lines.append(line)
    return "\n".join(lines)


def _state_to_json(state: dict[str, Any]) -> str:
    def convert(value: Any) -> Any:
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    return json.dumps(convert(state), ensure_ascii=False, indent=2)


# --- Commands ------------------------------------------------------------------------------


@app.callback(invoke_without_command=True)
def main_callback(ctx: typer.Context) -> None:
    """Start the interactive chat when no command is given."""
    if ctx.invoked_subcommand is None:
        chat()


@app.command()
def chat(trace: TraceFlag = True, verbose: VerboseFlag = False, rtl_fix: RtlFlag = False) -> None:
    """Interactive session. Every message is routed and answered independently."""
    session = _start_session(trace=trace, verbose=verbose, rtl_fix=rtl_fix)
    _print_banner()
    while True:
        try:
            text = console.input("\n[bold cyan]you ›[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye! 👋")
            return
        if not text:
            continue
        command = text.lower()
        if command in ("/exit", "/quit"):
            console.print("Bye! 👋")
            return
        if command == "/help":
            console.print(Panel(CHAT_HELP, title="Commands", title_align="left"))
        elif command == "/examples":
            _print_examples()
        elif command == "/graph":
            _print_graph()
        elif command == "/trace":
            session.renderer.show_trace = not session.renderer.show_trace
            state = "on" if session.renderer.show_trace else "off"
            console.print(Text(f"Trace is {state}.", style=MUTED_STYLE))
        elif command == "/paste":
            pasted = _read_multiline().strip()
            if pasted:
                _run_safely(session, pasted)
        elif command.startswith("/"):
            console.print(Text(f"Unknown command {text}. Type /help.", style=WARNING_STYLE))
        else:
            _run_safely(session, text)


@app.command()
def ask(
    prompt: Annotated[
        list[str] | None, typer.Argument(help="The request (quotes are optional).")
    ] = None,
    file: Annotated[
        Path | None,
        typer.Option(
            "--file", "-f", exists=True, dir_okay=False, help="Append the text of this file."
        ),
    ] = None,
    stdin: Annotated[
        bool, typer.Option("--stdin", help="Append text piped into the command.")
    ] = False,
    trace: TraceFlag = True,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the final graph state as JSON (for scripts).")
    ] = False,
    verbose: VerboseFlag = False,
    rtl_fix: RtlFlag = False,
) -> None:
    """Run one request and exit. Text can also come from --file or a pipe."""
    text = " ".join(prompt or [])
    if file is not None:
        text = f"{text}\n\n{file.read_text(encoding='utf-8')}"
    # Read a pipe when asked to, or when nothing else was given; reading stdin
    # unconditionally would hang in shells and IDEs that leave it open.
    if stdin or (not text.strip() and not sys.stdin.isatty()):
        text = f"{text}\n\n{sys.stdin.read()}"
    text = text.strip()
    if not text:
        console.print(
            Text("Nothing to do: give a prompt, --file, or pipe text in.", style=ERROR_STYLE)
        )
        raise typer.Exit(code=2)

    session = _start_session(trace=trace and not json_output, verbose=verbose, rtl_fix=rtl_fix)
    if json_output:
        state = session.graph.invoke({"user_input": text})
        print(_state_to_json(state))
        return
    if _run_safely(session, text) is None:
        raise typer.Exit(code=1)


@app.command()
def examples() -> None:
    """Show sample prompts in English and Persian."""
    _print_examples()


@app.command()
def graph() -> None:
    """Print the agent's LangGraph diagram as Mermaid (paste it into mermaid.live)."""
    _print_graph()


def main() -> None:
    """Console-script entry point."""
    app()
