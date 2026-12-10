"""Finalizer: turns the step results into the answer the user sees. No LLM involved.

Merging with code instead of another model call means a computed number or a
translation can never be altered on its way to the user.
"""

from __future__ import annotations

import logging

from skill_agent.i18n import skill_label, t, ui_language
from skill_agent.schemas import GuardAction, MissingInput, RoutePlan, Skill, StepResult, StepStatus
from skill_agent.state import AgentState

logger = logging.getLogger(__name__)


def clarification_message(plan: RoutePlan, lang: str) -> str:
    """Self-contained request for the missing input.

    There is no memory between requests, so the message asks the user to resend the
    whole request rather than to "reply with the text".
    """
    if plan.missing_input is MissingInput.EXPRESSION:
        return t("clarify.expression", lang)
    intended = plan.skills[0] if plan.skills else None
    if intended in (Skill.SUMMARIZER, Skill.TRANSLATOR):
        return t(f"clarify.text.{intended.value}", lang)
    return t("clarify.text", lang)


def failure_message(result: StepResult, lang: str) -> str:
    skill = skill_label(result.skill, lang)
    if result.status is StepStatus.SKIPPED:
        return t("step_skipped", lang, skill=skill)
    return t("step_failed", lang, skill=skill, error=result.error or "unknown error")


def compose_answer(plan: RoutePlan, results: dict[int, StepResult], lang: str) -> str:
    """Combine step outputs in step order.

    - Chain (step 2 used step 1's output): only the final product is shown, because
      that is what the user asked for (e.g. the translated summary).
    - Independent steps: each output under a short heading.
    - Failed or skipped steps: a short note, so partial results are still delivered.
    """
    ordered = [results[index] for index in sorted(results)]
    if not ordered:
        return t("nothing", lang)

    blocks: list[str] = []
    if plan.is_chain and ordered[-1].ok:
        blocks.append(ordered[-1].output)
    else:
        show_headings = sum(result.ok for result in ordered) > 1
        for result in ordered:
            if not result.ok:
                blocks.append(f"⚠️ {failure_message(result, lang)}")
            elif show_headings:
                heading = t(f"heading.{result.skill.value}", lang)
                blocks.append(f"### {heading}\n\n{result.output}")
            else:
                blocks.append(result.output)

    notes = [f"_{result.assumption}_" for result in ordered if result.ok and result.assumption]
    if plan.dropped_steps:
        dropped = ", ".join(skill_label(step.skill, lang) for step in plan.dropped_steps)
        notes.append(f"_{t('dropped', lang, skills=dropped)}_")
    return "\n\n".join(blocks + notes)


def finalizer_node(state: AgentState) -> dict:
    """Write `final_answer`: a clarification, a service error, or the skill outputs."""
    plan = state["plan"]
    guard = state["guard"]
    lang = ui_language(plan.reply_language)
    if guard.action is GuardAction.CLARIFY:
        answer = clarification_message(plan, lang)
    elif guard.action is GuardAction.ABORT:
        error = guard.flags[0] if guard.flags else "unknown error"
        answer = f"⚠️ {t('service_unavailable', lang, error=error)}"
    else:
        answer = compose_answer(plan, state.get("results", {}), lang)
    logger.info("finalizer: answer of %d characters (ui language %s)", len(answer), lang)
    return {"final_answer": answer}
