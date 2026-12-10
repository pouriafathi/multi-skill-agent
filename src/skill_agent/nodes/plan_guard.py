"""Plan guard: cheap, deterministic checks on the router's plan.

Instead of asking a second LLM to verify every plan, the guard looks for signs that
the plan is wrong (invalid JSON, low confidence, a calculator with no numbers, ...).
Only then does it escalate once to the bigger model. Most requests take the fast path.
"""

from __future__ import annotations

import logging

from skill_agent.schemas import (
    GuardAction,
    GuardReport,
    MissingInput,
    PlanStep,
    PreprocessResult,
    RoutePlan,
    Skill,
)
from skill_agent.state import AgentState

logger = logging.getLogger(__name__)

LOW_CONFIDENCE = 0.5
SHORT_PROMPT_WORDS = 4
MIN_WORDS_TO_SUMMARIZE = 8
LONG_PROMPT_WORDS = 40

# Where the graph goes for each decision (node names are defined in graph.py).
NEXT_NODE = {
    GuardAction.ESCALATE: "escalate",
    GuardAction.DISPATCH: "dispatcher",
    GuardAction.CLARIFY: "finalizer",
    GuardAction.ABORT: "finalizer",
}


def find_suspicious_signals(plan: RoutePlan, pre: PreprocessResult) -> list[str]:
    """Return human-readable reasons to distrust a (valid) plan; empty means it looks fine."""
    flags: list[str] = []
    if plan.confidence < LOW_CONFIDENCE:
        flags.append(f"low router confidence ({plan.confidence:.2f})")
    if (
        Skill.CALCULATOR in plan.skills
        and plan.missing_input is not MissingInput.EXPRESSION
        and not pre.looks_numeric
    ):
        flags.append("calculator chosen but the prompt contains no numbers")
    if len(plan.steps) == 2 and pre.word_count <= SHORT_PROMPT_WORDS:
        flags.append("two skills planned for a very short prompt")
    if plan.missing_input is MissingInput.TEXT and pre.word_count > LONG_PROMPT_WORDS:
        flags.append("text reported missing, but the prompt is long")
    summarizes_user_text = any(
        step.skill is Skill.SUMMARIZER and step.depends_on is None for step in plan.steps
    )
    if (
        summarizes_user_text
        and plan.missing_input is None
        and pre.word_count < MIN_WORDS_TO_SUMMARIZE
    ):
        flags.append("summarizer chosen for a prompt too short to summarize")
    return flags


def default_reply_language(pre: PreprocessResult) -> str:
    """Reply language when the router gave none: the script of the request words."""
    code = pre.request_language if pre.request_language in ("fa", "en") else pre.language
    return "Persian" if code == "fa" else "English"


def fallback_plan(pre: PreprocessResult) -> RoutePlan:
    """Plan used when routing failed twice: general chat always has something to say."""
    return RoutePlan(
        reasoning="Routing failed twice; falling back to general chat.",
        steps=[PlanStep(skill=Skill.GENERAL_CHAT, instruction="Reply helpfully to the user")],
        reply_language=default_reply_language(pre),
        confidence=0.0,
    )


def plan_guard_node(state: AgentState) -> dict:
    """Decide whether to dispatch the plan, escalate to the bigger model, or ask for input."""
    pre = state["preprocessed"]
    attempts = state["route_attempts"]
    latest = attempts[-1]
    escalated = state.get("escalated", False)

    if latest.provider_error:
        # Rate limit, bad key or no connection: another model would fail the same way,
        # and every failed call still counts against the free quota.
        logger.warning("plan_guard: provider unavailable, stopping (%s)", latest.error)
        report = GuardReport(
            action=GuardAction.ABORT, flags=[latest.error or "provider error"], plan_source="none"
        )
        return {"plan": fallback_plan(pre), "guard": report}

    if not escalated:
        flags = (
            [f"invalid plan from {latest.stage}: {latest.error}"]
            if latest.plan is None
            else find_suspicious_signals(latest.plan, pre)
        )
        if flags:
            logger.info("plan_guard: escalating (%s)", "; ".join(flags))
            return {"guard": GuardReport(action=GuardAction.ESCALATE, flags=flags)}

    # Prefer the newest valid plan; after escalation it is accepted even if still flagged.
    chosen = next((attempt for attempt in reversed(attempts) if attempt.plan), None)
    if chosen is None or chosen.plan is None:
        logger.warning("plan_guard: no valid plan after escalation; using general chat")
        report = GuardReport(
            action=GuardAction.DISPATCH,
            flags=[f"invalid plan from {latest.stage}: {latest.error}"],
            plan_source="fallback",
            fallback_used=True,
        )
        return {"plan": fallback_plan(pre), "guard": report}

    plan = chosen.plan
    if plan.reply_language is None:
        plan = plan.model_copy(update={"reply_language": default_reply_language(pre)})
    action = GuardAction.CLARIFY if plan.missing_input else GuardAction.DISPATCH
    report = GuardReport(
        action=action, flags=find_suspicious_signals(plan, pre), plan_source=chosen.stage
    )
    logger.info("plan_guard: %s plan from %s (flags=%s)", action, chosen.stage, report.flags)
    return {"plan": plan, "guard": report}


def route_after_guard(state: AgentState) -> str:
    """Conditional edge: the node that follows the guard's decision."""
    return NEXT_NODE[state["guard"].action]
