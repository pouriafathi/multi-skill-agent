"""Unit tests for the calculator subgraph and its tool-call flow."""

from langchain_core.messages import AIMessage

from fakes import fake, tool_call
from skill_agent.llm import RoleModel
from skill_agent.schemas import PlanStep, Skill, StepStatus
from skill_agent.skills import CalculatorSkill
from skill_agent.skills.calculator import format_calculation


class FakeAPIError(Exception):
    """Mimics an OpenAI-client error with an HTTP status code."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def make_task(text: str = "What is 25% of 380000?", reply_language: str = "English") -> dict:
    return {
        "step_index": 1,
        "step": PlanStep(skill=Skill.CALCULATOR, instruction="Compute it"),
        "input_text": text,
        "input_source": "user_message",
        "original_prompt": text,
        "reply_language": reply_language,
    }


def run(model, task=None, skill=None):
    skill = skill or CalculatorSkill(RoleModel(model))
    update = skill(task or make_task())
    return update["results"][1], update["llm_calls"]


def test_forced_tool_call_is_evaluated_by_the_tool():
    model = fake(tool_call("0.25*380000"))

    result, calls = run(model)

    assert result.status is StepStatus.OK
    assert result.output == "0.25×380000 = **95,000**"
    assert result.details == {
        "expression": "0.25*380000",
        "method": "tool_call",
        "tool": "calculate",
        "value": "95000",
        "attempts": 1,
    }
    assert model.call_kwargs[0]["tool_choice"] == "calculate"
    assert len(calls) == 1


def test_persian_reply_uses_persian_digits():
    result, _ = run(fake(tool_call("0.25*380000")), make_task(reply_language="Persian"))

    assert result.output == "۰٫۲۵×۳۸۰۰۰۰ = **۹۵٬۰۰۰**"


def test_tool_error_is_fed_back_for_one_retry():
    def corrected(messages):
        assert "rejected the expression `2,400*3`" in messages[-1].content
        return tool_call("2400*3")

    model = fake(tool_call("2,400*3"), corrected)

    result, calls = run(model)

    assert result.details["value"] == "7200"
    assert result.details["attempts"] == 2
    assert len(calls) == 2
    assert result.notes


def test_gives_up_after_two_rejected_expressions():
    result, _ = run(fake(tool_call("1/0"), tool_call("1/0")))

    assert result.status is StepStatus.FAILED
    assert result.error == "division by zero"
    assert result.output == ""


def test_switches_to_json_mode_when_tools_are_unsupported():
    model = fake(
        FakeAPIError("No endpoints found that support tool use", 404),
        '{"expression": "6*7"}',
    )
    skill = CalculatorSkill(RoleModel(model))

    result, _ = run(model, skill=skill)

    assert result.details["value"] == "42"
    assert result.details["method"] == "json"
    assert skill._use_tool_calling is False


def test_plain_text_reply_without_tool_call_is_still_parsed():
    result, _ = run(fake(AIMessage(content="`6*7`")))

    assert result.details["method"] == "text"
    assert result.details["value"] == "42"


def test_model_failure_is_reported_without_retry():
    result, calls = run(fake(ConnectionError("offline")))

    assert result.status is StepStatus.FAILED
    assert result.error.startswith("model call failed")
    assert len(calls) == 1


def test_nothing_to_calculate():
    result, _ = run(fake(tool_call(""), tool_call("")))

    assert result.status is StepStatus.FAILED
    assert "no expression" in result.error


def test_format_calculation():
    assert format_calculation("2**10 / 4", "256", "en") == "2^10 ÷ 4 = **256**"
    assert format_calculation("1.5*2", "3", "fa") == "۱٫۵×۲ = **۳**"
