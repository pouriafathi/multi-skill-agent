"""Command-line interface.

skill-agent                    interactive chat (same as `skill-agent chat`)
skill-agent ask "prompt"       one request, then exit (also --file and piped stdin)
skill-agent examples           sample prompts in English and Persian
skill-agent graph              print the LangGraph diagram as Mermaid
"""

from __future__ import annotations

import json
import logging
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from skill_agent import __version__
from skill_agent.cli.banner import BANNER_COLORS, banner_lines
from skill_agent.cli.examples import EXAMPLES, SCREENSHOT_EXAMPLES
from skill_agent.cli.render import (
    DisplayFn,
    RtlFixUnavailableError,
    TraceRenderer,
    make_rtl_display,
)
from skill_agent.cli.theme import ERROR_STYLE, MUTED_STYLE, WARNING_STYLE
from skill_agent.config import MissingApiKeyError, Settings, get_settings
from skill_agent.evaluation.dataset import describe_expected, describe_plan, load_dataset
from skill_agent.evaluation.report import render_report, update_readme
from skill_agent.evaluation.runner import CaseResult, EvalRun, run_evaluation
from skill_agent.graph import build_graph
from skill_agent.llm import ModelRoles
from skill_agent.logging_config import configure_logging
from skill_agent.prompts import ROUTER_VERSIONS
from skill_agent.readme_blocks import replace_block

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


DEFAULT_DATASET = Path("eval/dataset.json")
DEFAULT_REPORT = Path("eval/REPORT.md")
DEFAULT_SCREENSHOT_DIR = Path("docs/screenshots")
SCREENSHOT_WIDTH = 100  # terminal columns, so every screenshot has the same size


def build_agent(settings: Settings) -> CompiledStateGraph:
    """Create the agent graph with OpenRouter models (patched in tests)."""
    return build_graph(ModelRoles.from_settings(settings))


def build_models(settings: Settings) -> ModelRoles:
    """Models for the evaluation (patched in tests)."""
    return ModelRoles.from_settings(settings)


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


def _print_command(prompt: str) -> None:
    """Echo the command being run, so a recorded screenshot shows what was typed."""
    console.print(
        Text.assemble(("❯ ", "bold green"), ("skill-agent ask ", "bold"), shlex.quote(prompt))
    )


def _save_svg(path: Path, title: str) -> None:
    """Write everything recorded since recording started as an SVG 'screenshot'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    console.save_svg(str(path), title=title)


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
    save_svg: Annotated[
        Path | None,
        typer.Option("--save-svg", help="Also save the terminal output as an SVG screenshot."),
    ] = None,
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
    console.record = save_svg is not None
    try:
        if save_svg:
            _print_command(text)
        result = _run_safely(session, text)
        if save_svg:
            _save_svg(save_svg, title="skill-agent ask")
    finally:
        console.record = False
    if save_svg:
        console.print(Text(f"Screenshot saved to {save_svg}", style=MUTED_STYLE))
    if result is None:
        raise typer.Exit(code=1)


@app.command()
def examples() -> None:
    """Show sample prompts in English and Persian."""
    _print_examples()


@app.command()
def graph() -> None:
    """Print the agent's LangGraph diagram as Mermaid (paste it into mermaid.live)."""
    _print_graph()


def _print_case_result(result: CaseResult) -> None:
    line = Text.assemble(
        "✅ " if result.exact_match else "❌ ",
        (f"{result.case.id:<30}", "bold"),
        (" expected ", MUTED_STYLE),
        describe_expected(result.case),
        (" · got ", MUTED_STYLE),
        describe_plan(result.plan) if result.plan else (f"error: {result.error}", ERROR_STYLE),
        (f"  {result.latency_ms / 1000:.1f} s", MUTED_STYLE),
    )
    if result.escalated:
        line.append("  ⏫ escalated", style=WARNING_STYLE)
    console.print(line)


def _print_eval_summary(runs: list[EvalRun]) -> None:
    table = Table(title="Skill-detection accuracy", title_justify="left")
    for column in ("Configuration", "Exact plan match", "Skill-set match", "Escalated", "Calls"):
        table.add_column(column)
    for run in runs:
        table.add_row(
            run.label,
            str(run.exact),
            str(run.skills),
            str(sum(result.escalated for result in run.results)),
            str(sum(result.llm_calls for result in run.results)),
        )
    console.print(table)
    for run in runs:
        if run.stopped_early:
            console.print(
                Text(f"⚠ {run.label}: stopped early, {run.stopped_early}", style=WARNING_STYLE)
            )


@app.command("eval")
def evaluate(
    prompt_version: Annotated[
        str, typer.Option("--prompt-version", "-p", help="Router prompt: v1 (first) or v2 (final).")
    ] = "v2",
    compare: Annotated[
        bool, typer.Option("--compare", help="Run v1 and v2 back to back (twice the calls).")
    ] = False,
    escalation: Annotated[
        bool,
        typer.Option("--escalation/--no-escalation", help="Include the guard's escalation step."),
    ] = True,
    delay: Annotated[
        float,
        typer.Option("--delay", min=0, help="Seconds between prompts (free tier rate limit)."),
    ] = 4.0,
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Only run the first N prompts.")
    ] = None,
    dataset: Annotated[
        Path, typer.Option("--dataset", exists=True, dir_okay=False, help="Labelled prompts.")
    ] = DEFAULT_DATASET,
    report: Annotated[
        Path, typer.Option("--report", help="Where to write the Markdown report.")
    ] = DEFAULT_REPORT,
    update_readme_block: Annotated[
        bool, typer.Option("--update-readme", help="Copy the summary table into README.md.")
    ] = False,
    verbose: VerboseFlag = False,
) -> None:
    """Measure skill-detection accuracy on the labelled prompts (routing only, no skills)."""
    versions = list(ROUTER_VERSIONS) if compare else [prompt_version]
    if any(version not in ROUTER_VERSIONS for version in versions):
        raise typer.BadParameter(f"choose one of {', '.join(ROUTER_VERSIONS)}")
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_file, console=verbose)
    try:
        models = build_models(settings)
    except MissingApiKeyError as error:
        console.print(Panel(str(error), title="Missing API key", border_style=ERROR_STYLE))
        raise typer.Exit(code=1) from error

    cases = load_dataset(dataset)[:limit]
    console.print(
        Text(
            f"{len(cases)} prompts × {len(versions)} configuration(s); each prompt uses 1-3 "
            f"API calls. Pausing {delay:g} s between prompts for the free-tier rate limit.",
            style=MUTED_STYLE,
        )
    )
    runs = []
    for version in versions:
        console.print(Rule(f"router prompt {version}", style="grey35"))
        runs.append(
            run_evaluation(
                models,
                cases,
                prompt_version=version,
                escalation=escalation,
                delay_s=delay,
                on_result=_print_case_result,
            )
        )

    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_report(runs, dataset, len(cases)), encoding="utf-8")
    _print_eval_summary(runs)
    console.print(Text(f"Report written to {report}", style="green"))
    if update_readme_block:
        updated = update_readme(Path("README.md"), runs, report)
        message = "README.md updated." if updated else "No EVAL-RESULTS markers in README.md."
        console.print(Text(message, style="green" if updated else WARNING_STYLE))


@app.command()
def screenshots(
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Folder for the SVG files.")
    ] = DEFAULT_SCREENSHOT_DIR,
    delay: Annotated[
        float,
        typer.Option("--delay", min=0, help="Seconds between prompts (free tier rate limit)."),
    ] = 4.0,
    update_readme_block: Annotated[
        bool, typer.Option("--update-readme", help="Show the screenshots in README.md.")
    ] = False,
) -> None:
    """Run the sample prompts with the real models and save each trace as an SVG screenshot."""
    session = _start_session(trace=True, verbose=False, rtl_fix=False)
    console.width = SCREENSHOT_WIDTH
    console.print(
        Text(
            f"Recording {len(SCREENSHOT_EXAMPLES)} real runs (about 9 API calls).",
            style=MUTED_STYLE,
        )
    )
    saved: list[tuple[str, Path]] = []
    clean = True
    for position, (name, caption, prompt) in enumerate(SCREENSHOT_EXAMPLES):
        if position and delay > 0:
            time.sleep(delay)
        console.record = True
        _print_command(prompt)
        finished = _run_safely(session, prompt) is not None
        path = out_dir / f"{name}.svg"
        _save_svg(path, title=caption)
        console.record = False
        failed_calls = any(not call.ok for call in session.renderer.calls)
        clean = clean and finished and not failed_calls
        saved.append((caption, path))
        note = "  (some model calls failed; consider re-running)" if failed_calls else ""
        console.print(Text(f"saved {path}{note}", style=WARNING_STYLE if note else "green"))

    if not update_readme_block:
        return
    if not clean:
        console.print(Text("README not updated because some runs failed.", style=WARNING_STYLE))
        return
    body = "\n\n".join(
        f"**{caption}**\n\n![{caption}]({path.as_posix()})" for caption, path in saved
    )
    updated = replace_block(Path("README.md"), "SCREENSHOTS", body)
    message = "README.md updated." if updated else "No SCREENSHOTS markers in README.md."
    console.print(Text(message, style="green" if updated else WARNING_STYLE))


def main() -> None:
    """Console-script entry point."""
    app()
