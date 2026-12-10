"""Unit tests for router prompts and the RouterNode."""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from fakes import fake, plan_json, step
from skill_agent.llm import RoleModel
from skill_agent.nodes.preprocess import preprocess
from skill_agent.nodes.router import RouterNode, build_router_messages, parse_plan
from skill_agent.prompts import load_router_examples
from skill_agent.schemas import RoutePlan, Skill


def state_for(text: str) -> dict:
    return {"user_input": text, "preprocessed": preprocess(text)}


class TestPrompts:
    def test_every_few_shot_example_is_a_valid_plan(self):
        for example in load_router_examples():
            RoutePlan.model_validate(example["output"])

    def test_v2_messages_have_examples_and_the_user_message_last(self):
        pre = preprocess("این متن را خلاصه کن: ...")

        messages = build_router_messages(pre, "v2")

        assert isinstance(messages[0], SystemMessage)
        assert "routing step" in messages[0].content
        examples = load_router_examples()
        assert len(messages) == 1 + 2 * len(examples) + 1
        assert isinstance(messages[1], HumanMessage) and isinstance(messages[2], AIMessage)
        assert json.loads(messages[2].content) == examples[0]["output"]
        last = messages[-1].content
        assert "<user_message>\nاین متن را خلاصه کن: ...\n</user_message>" in last
        assert "Script detected by preprocessing: Persian" in last

    def test_v1_is_the_bare_baseline(self):
        messages = build_router_messages(preprocess("hi"), "v1")

        assert [type(m) for m in messages] == [SystemMessage, HumanMessage]
        assert messages[1].content == "hi"

    def test_unknown_version_is_rejected(self):
        with pytest.raises(ValueError, match="unknown router prompt version"):
            build_router_messages(preprocess("hi"), "v9")


class TestParsePlan:
    def test_parses_fenced_json(self):
        plan = parse_plan(f"```json\n{plan_json(step('calculator'))}\n```")

        assert plan.skills == [Skill.CALCULATOR]

    def test_validation_errors_are_summarized(self):
        bad = json.dumps({"steps": [{"skill": "weather"}]})

        with pytest.raises(ValueError, match=r"steps\.0\.skill"):
            parse_plan(bad)


class TestRouterNode:
    def test_valid_reply_becomes_a_route_attempt(self):
        model = fake(plan_json(step("calculator")), name="small-router")
        node = RouterNode(RoleModel(model), stage="router")

        update = node(state_for("2+2?"))

        attempt = update["route_attempts"][0]
        assert attempt.plan.skills == [Skill.CALCULATOR]
        assert attempt.model == "small-router"
        assert not attempt.repaired
        assert "escalated" not in update
        assert [call.node for call in update["llm_calls"]] == ["router"]

    def test_invalid_reply_without_repair_returns_the_error(self):
        node = RouterNode(RoleModel(fake("I think calculator.")), stage="router")

        attempt = node(state_for("2+2?"))["route_attempts"][0]

        assert attempt.plan is None
        assert "no JSON object" in attempt.error
        assert attempt.raw_output == "I think calculator."

    def test_escalation_repairs_invalid_json_once(self):
        def check_repair_prompt(messages):
            assert "could not be used" in messages[-1].content
            return plan_json(step("translator", target_language="English"))

        model = fake('{"steps": [{"skill": "weather"}]}', check_repair_prompt)
        node = RouterNode(RoleModel(model), stage="escalation", repair_attempts=1)

        update = node(state_for("Translate: سلام"))

        attempt = update["route_attempts"][0]
        assert attempt.plan.skills == [Skill.TRANSLATOR]
        assert attempt.repaired
        assert update["escalated"] is True
        assert len(update["llm_calls"]) == 2

    def test_api_failure_is_reported_not_raised(self):
        node = RouterNode(RoleModel(fake(ConnectionError("offline"))), stage="router")

        attempt = node(state_for("hello"))["route_attempts"][0]

        assert attempt.plan is None
        assert attempt.error.startswith("model call failed: ConnectionError")


def test_rate_limit_is_flagged_as_a_provider_error():
    error = RuntimeError("Error code: 429 - Rate limit exceeded")
    node = RouterNode(RoleModel(fake(error)), stage="router")

    attempt = node(state_for("hello"))["route_attempts"][0]

    assert attempt.provider_error
