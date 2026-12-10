"""Calculator skill: the LLM writes an expression, the `calculate` tool computes it.

The skill is its own small LangGraph subgraph:

    extract_expression ──▶ evaluate ──▶ format_answer
            ▲                  │
            └── tool error ────┘   (one retry with the error message)

Keeping it a subgraph gives it private state, so its intermediate values never mix with
another skill running in parallel, and the CLI can stream each inner step.
"""

from __future__ import annotations

import logging
import operator
import time
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from skill_agent.i18n import ui_language
from skill_agent.llm import CallRecorder, RoleModel, ms_since, short_error
from skill_agent.prompts import load_prompt, render
from skill_agent.schemas import LLMCall, Skill, StepResult, StepStatus
from skill_agent.skills.base import skill_user_message
from skill_agent.state import SkillTask
from skill_agent.text.parsing import extract_json_object, message_text
from skill_agent.text.persian import localize_number, to_persian_digits
from skill_agent.tools.safe_math import (
    CalculationError,
    calculate,
    format_number,
    parse_number,
    pretty_expression,
)

logger = logging.getLogger(__name__)

# HTTP statuses providers use when a model does not support tool calling.
_TOOLS_UNSUPPORTED_STATUSES = {400, 404, 405, 422}


class CalculatorState(TypedDict, total=False):
    """Private state of the calculator subgraph."""

    task: SkillTask
    expression: str
    method: str  # how the expression was obtained: tool_call | text | json
    attempts: int
    error: str | None
    fatal: bool  # the model call itself failed; retrying would not help
    value: str | None  # the tool's exact result, as plain text
    output: str
    llm_calls: Annotated[list[LLMCall], operator.add]


def format_calculation(expression: str, value: str, lang: str) -> str:
    """'0.25 × 380000 = **95,000**', with Persian digits for Persian replies."""
    shown_expression = pretty_expression(expression)
    shown_value = format_number(parse_number(value))
    if lang == "fa":
        shown_expression = to_persian_digits(shown_expression.replace(".", "٫"))
        shown_value = localize_number(shown_value)
    return f"{shown_expression} = **{shown_value}**"


def _expression_from_text(text: str) -> str:
    """Read an expression from a JSON reply, or from the first line of a plain reply."""
    try:
        return str(extract_json_object(text).get("expression", "")).strip()
    except ValueError:
        stripped = text.strip().strip("`").strip()
        return stripped.splitlines()[0].strip() if stripped else ""


def _tools_unsupported(error: Exception) -> bool:
    status = getattr(error, "status_code", None)
    text = str(error).lower()
    return status in _TOOLS_UNSUPPORTED_STATUSES and ("tool" in text or "function" in text)


class CalculatorSkill:
    """LangGraph node for the calculator skill (wraps the subgraph)."""

    skill = Skill.CALCULATOR

    def __init__(self, model: RoleModel, *, max_attempts: int = 2) -> None:
        self.model = model
        self.max_attempts = max_attempts
        self._use_tool_calling = True  # switched off if the provider rejects tools
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(CalculatorState)
        graph.add_node("extract_expression", self._extract_expression)
        graph.add_node("evaluate", self._evaluate)
        graph.add_node("format_answer", self._format_answer)
        graph.add_edge(START, "extract_expression")
        graph.add_edge("extract_expression", "evaluate")
        graph.add_conditional_edges(
            "evaluate", self._after_evaluate, ["extract_expression", "format_answer"]
        )
        graph.add_edge("format_answer", END)
        return graph.compile(name="calculator")

    def __call__(self, task: SkillTask) -> dict:
        """Run the subgraph for one plan step and return the step's result."""
        started = time.perf_counter()
        calls: list[LLMCall] = []
        try:
            final = self.graph.invoke({"task": task, "attempts": 0})
            calls = final.get("llm_calls", [])
            succeeded = final.get("value") is not None
            attempts = final.get("attempts", 0)
            notes = (
                [f"the tool rejected an expression; attempts: {attempts}"] if attempts > 1 else []
            )
            result = StepResult(
                index=task["step_index"],
                skill=self.skill,
                status=StepStatus.OK if succeeded else StepStatus.FAILED,
                output=final.get("output", ""),
                error=None if succeeded else final.get("error"),
                input_source=task["input_source"],
                notes=notes,
                details={
                    "expression": final.get("expression", ""),
                    "method": final.get("method", ""),
                    "tool": "calculate",
                    "value": final.get("value"),
                    "attempts": attempts,
                },
            )
        except Exception as error:
            logger.exception("calculator failed on step %d", task["step_index"])
            result = StepResult(
                index=task["step_index"],
                skill=self.skill,
                status=StepStatus.FAILED,
                error=short_error(error),
                input_source=task["input_source"],
            )
        result.latency_ms = ms_since(started)
        result.model = calls[-1].model if calls else self.model.name
        return {"results": {task["step_index"]: result}, "llm_calls": calls}

    # --- Subgraph nodes ---------------------------------------------------------------

    def _extract_expression(self, state: CalculatorState) -> dict:
        """Ask the model for the expression (forced tool call, or JSON as a fallback)."""
        attempts = state.get("attempts", 0) + 1
        recorder = CallRecorder(node="calculator", default_model=self.model.name)
        try:
            expression, method = self._ask_for_expression(self._messages(state), recorder)
        except Exception as error:
            logger.warning("calculator: model call failed: %s", short_error(error))
            return {
                "error": f"model call failed: {short_error(error)}",
                "fatal": True,
                "attempts": attempts,
                "llm_calls": recorder.calls,
            }
        logger.info("calculator: expression=%r method=%s attempt=%d", expression, method, attempts)
        return {
            "expression": expression,
            "method": method,
            "attempts": attempts,
            "error": None,
            "llm_calls": recorder.calls,
        }

    def _evaluate(self, state: CalculatorState) -> dict:
        """Compute the expression with the `calculate` tool; never trust the model's math."""
        if state.get("fatal"):
            return {}
        expression = state.get("expression", "")
        if not expression:
            return {"error": "no expression to calculate was found in the request", "value": None}
        try:
            value = calculate.invoke({"expression": expression})
        except CalculationError as error:
            logger.info("calculator: tool rejected %r: %s", expression, error)
            return {"error": str(error), "value": None}
        return {"value": value, "error": None}

    def _after_evaluate(self, state: CalculatorState) -> str:
        """Retry extraction once on a tool error; otherwise format whatever we have."""
        retry = (
            bool(state.get("error"))
            and not state.get("fatal")
            and state.get("attempts", 0) < self.max_attempts
        )
        return "extract_expression" if retry else "format_answer"

    def _format_answer(self, state: CalculatorState) -> dict:
        if state.get("value") is None:
            return {"output": ""}
        lang = ui_language(state["task"]["reply_language"])
        return {"output": format_calculation(state["expression"], state["value"], lang)}

    # --- Helpers ----------------------------------------------------------------------

    def _messages(self, state: CalculatorState) -> list[BaseMessage]:
        messages: list[BaseMessage] = [
            SystemMessage(load_prompt("calculator")),
            HumanMessage(skill_user_message(state["task"])),
        ]
        if state.get("error"):
            feedback = render(
                load_prompt("calculator_retry"),
                expression=state.get("expression") or "(empty)",
                error=state["error"],
            )
            messages.append(HumanMessage(feedback))
        return messages

    def _ask_for_expression(
        self, messages: list[BaseMessage], recorder: CallRecorder
    ) -> tuple[str, str]:
        if self._use_tool_calling:
            try:
                reply = recorder.invoke(
                    self.model.with_tools([calculate], tool_choice="calculate"), messages
                )
            except Exception as error:
                if not _tools_unsupported(error):
                    raise
                logger.warning("calculator: tool calling unsupported, using JSON mode")
                self._use_tool_calling = False
            else:
                call = next((c for c in reply.tool_calls if c["name"] == "calculate"), None)
                if call is not None:
                    return str(call["args"].get("expression", "")).strip(), "tool_call"
                # The model answered in text despite tool_choice; read the expression anyway.
                return _expression_from_text(message_text(reply)), "text"

        json_system = f"{load_prompt('calculator')}\n\n{load_prompt('calculator_json')}"
        reply = recorder.invoke(self.model.runnable(), [SystemMessage(json_system), *messages[1:]])
        return _expression_from_text(message_text(reply)), "json"
