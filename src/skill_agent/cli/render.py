"""Rich rendering of one graph run: a panel per node while it streams, then the answer.

The renderer only consumes LangGraph stream updates, so the terminal shows exactly what
the graph did: preprocessing, the plan and who made it, the guard's decision, each wave
of skills (with the calculator's inner steps) and a summary of calls, models and time.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from rich import box
from rich.console import Console, Group, RenderableType
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from skill_agent.cli.theme import (
    ERROR_STYLE,
    MUTED_STYLE,
    NODE_ICONS,
    NODE_STYLES,
    SKILL_ICONS,
    SKILL_STYLES,
    WARNING_STYLE,
)
from skill_agent.schemas import (
    GuardAction,
    GuardReport,
    LLMCall,
    PreprocessResult,
    RouteAttempt,
    RoutePlan,
    Skill,
    StepResult,
)
from skill_agent.text.persian import script_stats

SKILL_NODE_NAMES = {skill.value for skill in Skill}
MAX_TRACE_OUTPUT = 700  # characters of a skill's output shown inside the trace
LANGUAGE_NAMES = {
    "fa": "Persian",
    "en": "English",
    "mixed": "mixed Persian/English",
    "unknown": "no letters",
}
# What the spinner says while the graph works on the next node.
_STATUS_AFTER = {
    "preprocess": "Routing the request…",
    "router": "Checking the plan…",
    "escalate": "Checking the new plan…",
    "finalizer": "Done",
}

DisplayFn = Callable[[str], str]


class RtlFixUnavailableError(RuntimeError):
    """Raised when --rtl-fix is requested but the optional packages are missing."""


def make_rtl_display() -> DisplayFn:
    """Return a function that reorders Persian text for terminals without RTL support.

    Only for display: the reordered text is never fed back into the graph.
    """
    try:
        import arabic_reshaper
        from bidi import get_display
    except ImportError as error:
        raise RtlFixUnavailableError(
            "--rtl-fix needs the optional packages: pip install -e '.[rtl]'"
        ) from error

    def display(text: str) -> str:
        if not script_stats(text).persian_letters:
            return text
        return "\n".join(get_display(arabic_reshaper.reshape(line)) for line in text.split("\n"))

    return display


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit].rstrip()}… (full text in the answer)"


def _seconds(ms: int) -> str:
    return f"{ms / 1000:.1f} s"


def _tick(flag: bool) -> Text:
    return Text("✓", style="green") if flag else Text("✗", style=MUTED_STYLE)


def _skill_text(skill: Skill) -> Text:
    return Text.assemble(f"{SKILL_ICONS[skill]} ", (skill.value, SKILL_STYLES[skill]))


def _confidence_bar(value: float) -> Text:
    filled = round(value * 10)
    style = "green" if value >= 0.75 else "yellow" if value >= 0.5 else "red"
    return Text.assemble(("█" * filled, style), ("░" * (10 - filled), MUTED_STYLE), f" {value:.2f}")


class TraceRenderer:
    """Turns streamed graph updates into terminal output."""

    def __init__(
        self, console: Console, *, show_trace: bool = True, display: DisplayFn | None = None
    ) -> None:
        self.console = console
        self.show_trace = show_trace
        self.rtl_fix = display is not None
        self.display: DisplayFn = display or (lambda text: text)
        self._reset()

    def _reset(self) -> None:
        self.started = time.perf_counter()
        self.path: list[str] = []
        self.calls: list[LLMCall] = []
        self.plan: RoutePlan | None = None
        self.answer = ""
        self.waves = 0

    # --- Entry points used by the CLI -----------------------------------------------------

    def begin(self) -> None:
        self._reset()
        if self.show_trace:
            self.console.print(Rule("[bold]Trace[/]", style="grey35", align="left"))

    def handle(self, namespace: tuple[str, ...], node: str, update: dict[str, Any] | None) -> None:
        """Record and (in trace mode) print one streamed node update."""
        update = update or {}
        if namespace:  # an inner node of a subgraph (the calculator)
            if self.show_trace:
                self._render_inner(namespace[-1].split(":")[0], node, update)
            return
        self.path.append(node)
        self.calls.extend(update.get("llm_calls", []))
        if "plan" in update:
            self.plan = update["plan"]
        if node == "finalizer":
            self.answer = update.get("final_answer", "")
        if not self.show_trace:
            return
        if node in SKILL_NODE_NAMES:
            self._render_skill(update)
        elif node in ("router", "escalate"):
            self._render_routing(node, update)
        elif node == "preprocess":
            self._render_preprocess(update["preprocessed"])
        elif node == "plan_guard":
            self._render_guard(update["guard"])
        elif node == "dispatcher":
            self._render_dispatcher(update)

    def next_status(self, node: str, update: dict[str, Any] | None) -> str:
        """Spinner text describing what the graph does after `node`."""
        update = update or {}
        if node == "plan_guard":
            return {
                GuardAction.ESCALATE: "Asking the bigger model for a second opinion…",
                GuardAction.CLARIFY: "Preparing a clarification…",
                GuardAction.DISPATCH: "Starting the skills…",
                GuardAction.ABORT: "Stopping…",
            }[update["guard"].action]
        if node == "dispatcher":
            started = update.get("waves", [])
            if started and self.plan:
                names = [self.plan.steps[i - 1].skill.value for i in started[-1]]
                return f"Running {' and '.join(names)}…"
            return "Composing the answer…"
        if node in SKILL_NODE_NAMES:
            return "Collecting results…"
        return _STATUS_AFTER.get(node, "Working…")

    def finish(self) -> None:
        """Print the answer panel, then the run summary and any troubleshooting hints."""
        if self.rtl_fix and script_stats(self.answer).persian_letters:
            body: RenderableType = Text(self.display(self.answer))  # markdown breaks reordered text
        else:
            body = Markdown(self.answer or "_(no answer)_")
        self.console.print(
            Panel(
                body,
                title=f"{NODE_ICONS['finalizer']} [bold]Answer[/]",
                title_align="left",
                border_style="green",
                padding=(1, 2),
            )
        )
        if self.show_trace:
            self._render_summary()
        self._render_hints()

    # --- Node renderers ---------------------------------------------------------------------

    def _panel(self, node: str, title: str, body: RenderableType, details: str = "") -> None:
        heading = Text.assemble(f"{NODE_ICONS[node]} ", (title, "bold"))
        if details:
            heading.append(f" · {details}", style=MUTED_STYLE)
        self.console.print(
            Panel(
                body,
                title=heading,
                title_align="left",
                border_style=NODE_STYLES[node],
                padding=(0, 1),
            )
        )

    def _render_preprocess(self, pre: PreprocessResult) -> None:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold", no_wrap=True)
        grid.add_column()
        grid.add_row(
            "Language",
            f"{LANGUAGE_NAMES[pre.language]} · request words in "
            f"{LANGUAGE_NAMES[pre.request_language]}",
        )
        grid.add_row("Size", f"{pre.word_count} words · {pre.char_count} characters")
        grid.add_row(
            "Signals",
            Text.assemble(
                "digits ",
                _tick(pre.has_digits),
                "   number words ",
                _tick(pre.has_number_words),
                "   math symbols ",
                _tick(pre.has_math_symbols),
            ),
        )
        cleanup = "\n".join(pre.normalization_steps) or "nothing to fix"
        grid.add_row("Cleanup", Text(cleanup, style="" if pre.normalization_steps else MUTED_STYLE))
        self._panel("preprocess", "Preprocess", grid, "no LLM")

    def _render_routing(self, node: str, update: dict[str, Any]) -> None:
        attempt: RouteAttempt = update["route_attempts"][-1]
        title = "Router" if node == "router" else "Escalation (second opinion)"
        details = f"{attempt.model} · {attempt.latency_ms} ms"
        if attempt.repaired:
            details += " · JSON repaired"
        if attempt.plan is None:
            body: RenderableType = Group(
                Text(f"✗ no valid plan: {attempt.error}", style=ERROR_STYLE),
                Text(
                    f"raw reply: {_clip(attempt.raw_output, 200) or '(empty)'}", style=MUTED_STYLE
                ),
            )
        else:
            body = self._plan_view(attempt.plan)
        self._panel(node, title, body, details)

    def _plan_view(self, plan: RoutePlan) -> Group:
        table = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False)
        table.add_column("#", style="bold", justify="right")
        table.add_column("Skill", no_wrap=True)
        table.add_column("Instruction")
        table.add_column("Input", no_wrap=True)
        for index, step in enumerate(plan.steps, start=1):
            instruction = Text(step.instruction or "—")
            if step.target_language:
                instruction.append(f"  → {step.target_language}", style=MUTED_STYLE)
            source = f"← step {step.depends_on}" if step.depends_on else "user message"
            table.add_row(str(index), _skill_text(step.skill), instruction, source)

        parts: list[RenderableType] = [
            table,
            Text.assemble(
                ("reply in ", MUTED_STYLE),
                (plan.reply_language or "?", "bold"),
                ("   confidence ", MUTED_STYLE),
                _confidence_bar(plan.confidence),
            ),
        ]
        if plan.missing_input:
            parts.append(Text(f"missing input: {plan.missing_input}", style=WARNING_STYLE))
        if plan.dropped_steps:
            dropped = ", ".join(step.skill.value for step in plan.dropped_steps)
            parts.append(Text(f"dropped (max two skills): {dropped}", style=WARNING_STYLE))
        if plan.reasoning:
            parts.append(Text(f"reasoning: {plan.reasoning}", style=f"italic {MUTED_STYLE}"))
        return Group(*parts)

    def _render_guard(self, guard: GuardReport) -> None:
        if guard.action is GuardAction.ABORT:
            line = Text("✗ model provider unavailable → stopping, no more calls", style=ERROR_STYLE)
        elif guard.fallback_used:
            line = Text("✗ no valid plan → falling back to general chat", style=ERROR_STYLE)
        elif guard.action is GuardAction.ESCALATE:
            line = Text("⚠ plan not trusted → asking the bigger model", style=WARNING_STYLE)
        elif guard.action is GuardAction.CLARIFY:
            line = Text("? input is missing → asking the user for it", style="cyan")
        else:
            line = Text(f"✓ plan accepted (from the {guard.plan_source}) → dispatch", style="green")
        flags = [Text(f"• {flag}", style=MUTED_STYLE) for flag in guard.flags]
        self._panel("plan_guard", "Plan guard", Group(line, *flags), "no LLM")

    def _render_dispatcher(self, update: dict[str, Any]) -> None:
        skipped: dict[int, StepResult] = update.get("results", {})
        for index, result in sorted(skipped.items()):
            self.console.print(
                Text(
                    f"⏭  step {index} ({result.skill}) skipped: {result.error}", style=WARNING_STYLE
                )
            )
        if not update.get("waves") or self.plan is None:
            return
        self.waves += 1
        started = update["waves"][-1]
        steps = [self.plan.steps[index - 1] for index in started]
        line = Text.assemble(
            f"{NODE_ICONS['dispatcher']} ",
            (f"Wave {self.waves}", f"bold {NODE_STYLES['dispatcher']}"),
            " → ",
        )
        for position, step in enumerate(steps):
            if position:
                line.append(" ∥ ", style="bold")
            line.append_text(_skill_text(step.skill))
        if len(steps) > 1:
            mode = "parallel"
        elif steps[0].depends_on:
            mode = f"uses the output of step {steps[0].depends_on}"
        else:
            mode = "single step"
        line.append(f"   ({mode})", style=MUTED_STYLE)
        self.console.print(line)

    def _render_skill(self, update: dict[str, Any]) -> None:
        for index, result in sorted(update.get("results", {}).items()):
            grid = Table.grid(padding=(0, 2))
            grid.add_column(style="bold", no_wrap=True)
            grid.add_column()
            source = (
                "user message"
                if result.input_source == "user_message"
                else f"output of {result.input_source.replace('_', ' ')}"
            )
            grid.add_row("Input", source)
            details = result.details
            if result.skill is Skill.CALCULATOR and "expression" in details:
                grid.add_row("Expression", Text(details["expression"] or "(none)"))
                grid.add_row(
                    "Tool call",
                    Text(
                        f"calculate → {details.get('value') or '—'}   (via {details.get('method')})"
                    ),
                )
            if result.ok:
                grid.add_row("Output", Text(self.display(_clip(result.output, MAX_TRACE_OUTPUT))))
            else:
                grid.add_row(
                    "Status", Text(f"✗ {result.status}: {result.error}", style=ERROR_STYLE)
                )
            for note in result.notes:
                grid.add_row("Note", Text(note, style=WARNING_STYLE))
            if result.assumption:
                grid.add_row("Assumed", Text(self.display(result.assumption)))

            heading = Text.assemble(
                _skill_text(result.skill),
                (f" · step {index} · {result.model} · {_seconds(result.latency_ms)}", MUTED_STYLE),
            )
            self.console.print(
                Panel(
                    grid,
                    title=heading,
                    title_align="left",
                    border_style=SKILL_STYLES[result.skill] if result.ok else "red",
                    padding=(0, 1),
                )
            )

    def _render_inner(self, parent: str, node: str, update: dict[str, Any]) -> None:
        """One line per calculator subgraph step, printed before the calculator's panel."""
        if node == "extract_expression":
            if update.get("fatal"):
                text = f"model call failed: {update.get('error')}"
            else:
                text = f"model wrote {update.get('expression')!r} (via {update.get('method')})"
        elif node == "evaluate":
            if update.get("value") is not None:
                text = f"calculate tool returned {update['value']}"
            elif update.get("error"):
                text = f"calculate tool rejected it: {update['error']}"
            else:
                return
        else:
            text = "formatted the answer"
        style = SKILL_STYLES.get(Skill(parent), "white") if parent in SKILL_NODE_NAMES else "white"
        self.console.print(
            Text.assemble(
                ("   ↳ ", MUTED_STYLE), (f"{parent} › {node}", style), (f": {text}", MUTED_STYLE)
            )
        )

    # --- Summary and hints ------------------------------------------------------------------

    def _flow_text(self) -> Text:
        """The path through the graph, with skills of one wave grouped as [a ∥ b]."""
        flow = Text()
        group: list[str] = []

        def add(part: Text) -> None:
            if flow:
                flow.append(" → ", style=MUTED_STYLE)
            flow.append_text(part)

        def flush() -> None:
            if not group:
                return
            part = Text("[" if len(group) > 1 else "")
            for position, name in enumerate(group):
                if position:
                    part.append(" ∥ ")
                part.append_text(_skill_text(Skill(name)))
            part.append("]" if len(group) > 1 else "")
            add(part)
            group.clear()

        for node in self.path:
            if node in SKILL_NODE_NAMES:
                group.append(node)
                continue
            flush()
            add(Text(node, style=NODE_STYLES.get(node, "white")))
        flush()
        return flow

    def _render_summary(self) -> None:
        per_node = Counter(call.node for call in self.calls)
        failed = sum(not call.ok for call in self.calls)
        calls = f"{len(self.calls)}"
        if per_node:
            calls += "  (" + ", ".join(f"{node} ×{count}" for node, count in per_node.items()) + ")"
        if failed:
            calls += f", {failed} failed"
        models = sorted({call.model for call in self.calls if call.ok}) or ["none"]

        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold", no_wrap=True)
        grid.add_column()
        grid.add_row("Flow", self._flow_text())
        grid.add_row("LLM calls", calls)
        grid.add_row("Models", ", ".join(models))
        grid.add_row("Time", f"{time.perf_counter() - self.started:.1f} s")
        self.console.print(
            Panel(grid, title="📊 [bold]Run summary[/]", title_align="left", border_style="grey35")
        )

    def _render_hints(self) -> None:
        errors = " ".join((call.error or "").lower() for call in self.calls if not call.ok)
        if not errors:
            return
        if "429" in errors or "rate" in errors:
            hint = (
                "OpenRouter rate limit reached. Free models allow about 20 requests per minute and "
                "50 per day (1,000 per day after a one-time $10 credit purchase). Wait a minute or "
                "try again later."
            )
        elif "401" in errors or "auth" in errors:
            hint = "OpenRouter rejected the API key. Check OPENROUTER_API_KEY in your .env file."
        elif "connect" in errors or "timeout" in errors:
            hint = "Could not reach OpenRouter in time. Check your internet connection."
        else:
            hint = "Some model calls failed; details are in logs/agent.log."
        self.console.print(
            Panel(hint, title="💡 Tip", title_align="left", border_style=WARNING_STYLE)
        )
