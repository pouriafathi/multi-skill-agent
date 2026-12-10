"""Unit tests for how the finalizer composes the user-facing answer."""

from skill_agent.nodes.finalizer import clarification_message, compose_answer, finalizer_node
from skill_agent.schemas import GuardAction, GuardReport, RoutePlan, Skill, StepResult, StepStatus


def make_plan(*steps: tuple[str, int | None], **fields) -> RoutePlan:
    return RoutePlan.model_validate(
        {"steps": [{"skill": skill, "depends_on": dep} for skill, dep in steps], **fields}
    )


def result(index: int, skill: Skill, output: str = "", status=StepStatus.OK, **fields):
    return StepResult(index=index, skill=skill, status=status, output=output, **fields)


def test_single_step_returns_its_output_only():
    plan = make_plan(("general_chat", None))

    assert compose_answer(plan, {1: result(1, Skill.GENERAL_CHAT, "Hi!")}, "en") == "Hi!"


def test_chain_returns_only_the_final_product():
    plan = make_plan(("summarizer", None), ("translator", 1))
    results = {
        1: result(1, Skill.SUMMARIZER, "خلاصه"),
        2: result(2, Skill.TRANSLATOR, "The summary"),
    }

    assert compose_answer(plan, results, "en") == "The summary"


def test_independent_steps_get_headings_in_step_order():
    plan = make_plan(("calculator", None), ("general_chat", None))
    results = {
        2: result(2, Skill.GENERAL_CHAT, "Canberra."),
        1: result(1, Skill.CALCULATOR, "15% × 2400 = **360**"),
    }

    answer = compose_answer(plan, results, "en")

    assert answer == "### Calculation\n\n15% × 2400 = **360**\n\n### Answer\n\nCanberra."


def test_persian_headings():
    plan = make_plan(("calculator", None), ("general_chat", None))
    results = {1: result(1, Skill.CALCULATOR, "۴"), 2: result(2, Skill.GENERAL_CHAT, "کانبرا")}

    assert "### محاسبه" in compose_answer(plan, results, "fa")


def test_partial_failure_keeps_the_successful_output():
    plan = make_plan(("summarizer", None), ("translator", 1))
    results = {
        1: result(1, Skill.SUMMARIZER, "The summary."),
        2: result(2, Skill.TRANSLATOR, status=StepStatus.FAILED, error="timeout"),
    }

    answer = compose_answer(plan, results, "en")

    assert "The summary." in answer
    assert "⚠️ The translator step failed: timeout" in answer


def test_skipped_step_is_explained():
    plan = make_plan(("summarizer", None), ("translator", 1))
    results = {
        1: result(1, Skill.SUMMARIZER, status=StepStatus.FAILED, error="timeout"),
        2: result(2, Skill.TRANSLATOR, status=StepStatus.SKIPPED),
    }

    answer = compose_answer(plan, results, "en")

    assert "summarizer step failed" in answer
    assert "translator step was skipped" in answer


def test_assumptions_and_dropped_steps_are_noted():
    plan = make_plan(("translator", None), ("calculator", None), ("summarizer", None))
    results = {
        1: result(1, Skill.TRANSLATOR, "Hello", assumption="Translated into English."),
        2: result(2, Skill.CALCULATOR, "4"),
    }

    answer = compose_answer(plan, results, "en")

    assert "_Translated into English._" in answer
    assert "at most two skills" in answer and "summarizer" in answer


def test_clarification_messages():
    summarize = make_plan(("summarizer", None), missing_input="text")
    calculate = make_plan(("calculator", None), missing_input="expression")

    assert "don't see the text" in clarification_message(summarize, "en")
    assert "خلاصه کنم" in clarification_message(summarize, "fa")
    assert "numbers" in clarification_message(calculate, "en")


def test_finalizer_node_uses_the_reply_language_for_clarifications():
    plan = make_plan(("translator", None), missing_input="text", reply_language="Persian")
    state = {"plan": plan, "guard": GuardReport(action=GuardAction.CLARIFY), "results": {}}

    assert "ترجمه کنم" in finalizer_node(state)["final_answer"]


def test_abort_explains_that_the_provider_is_unavailable():
    plan = make_plan(("general_chat", None), reply_language="English")
    guard = GuardReport(action=GuardAction.ABORT, flags=["429 rate limit"])

    answer = finalizer_node({"plan": plan, "guard": guard})["final_answer"]

    assert "couldn't reach the language model service" in answer
    assert "429 rate limit" in answer
