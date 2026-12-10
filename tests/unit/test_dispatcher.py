"""Unit tests for the wave dispatcher."""

from langgraph.types import Send

from skill_agent.nodes.dispatcher import (
    blocked_steps,
    build_task,
    dispatcher_node,
    ready_steps,
    schedule_steps,
)
from skill_agent.nodes.preprocess import preprocess
from skill_agent.schemas import RoutePlan, Skill, StepResult, StepStatus


def make_plan(*steps: tuple[str, int | None], reply_language: str = "English") -> RoutePlan:
    return RoutePlan.model_validate(
        {
            "steps": [{"skill": skill, "depends_on": dep} for skill, dep in steps],
            "reply_language": reply_language,
        }
    )


def ok(index: int, skill: Skill, output: str = "out") -> StepResult:
    return StepResult(index=index, skill=skill, status=StepStatus.OK, output=output)


def failed(index: int, skill: Skill) -> StepResult:
    return StepResult(index=index, skill=skill, status=StepStatus.FAILED, error="boom")


INDEPENDENT = make_plan(("calculator", None), ("general_chat", None))
CHAIN = make_plan(("summarizer", None), ("translator", 1))


class TestReadySteps:
    def test_independent_steps_start_together(self):
        assert ready_steps(INDEPENDENT, {}) == [1, 2]

    def test_chain_runs_in_two_waves(self):
        assert ready_steps(CHAIN, {}) == [1]
        assert ready_steps(CHAIN, {1: ok(1, Skill.SUMMARIZER)}) == [2]
        both_done = {1: ok(1, Skill.SUMMARIZER), 2: ok(2, Skill.TRANSLATOR)}
        assert ready_steps(CHAIN, both_done) == []

    def test_failed_dependency_blocks_the_next_step(self):
        results = {1: failed(1, Skill.SUMMARIZER)}

        assert ready_steps(CHAIN, results) == []
        skipped = blocked_steps(CHAIN, results)
        assert skipped[2].status is StepStatus.SKIPPED
        assert skipped[2].input_source == "step_1"


def test_build_task_uses_previous_output_for_chained_steps():
    state = {
        "plan": CHAIN,
        "preprocessed": preprocess("Summarize this and translate it: some long text"),
        "results": {1: ok(1, Skill.SUMMARIZER, output="the summary")},
    }

    first, second = build_task(state, 1), build_task(state, 2)

    assert first["input_source"] == "user_message"
    assert first["input_text"] == state["preprocessed"].normalized
    assert second["input_source"] == "step_1"
    assert second["input_text"] == "the summary"
    assert second["original_prompt"] == state["preprocessed"].normalized
    assert second["reply_language"] == "English"


def test_dispatcher_node_records_waves_and_skips():
    state = {"plan": CHAIN, "results": {1: failed(1, Skill.SUMMARIZER)}, "waves": [[1]]}

    update = dispatcher_node(state)

    assert update["results"][2].status is StepStatus.SKIPPED
    assert "waves" not in update


def test_schedule_steps_sends_one_task_per_ready_step():
    state = {"plan": INDEPENDENT, "preprocessed": preprocess("What is 2+2 and who is Rumi?")}

    sends = schedule_steps(state)

    assert all(isinstance(send, Send) for send in sends)
    assert [send.node for send in sends] == ["calculator", "general_chat"]
    assert [send.arg["step_index"] for send in sends] == [1, 2]


def test_schedule_steps_goes_to_the_finalizer_when_done():
    state = {"plan": make_plan(("calculator", None)), "results": {1: ok(1, Skill.CALCULATOR)}}

    assert schedule_steps(state) == "finalizer"
