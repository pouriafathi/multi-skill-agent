"""Unit tests for the plan guard's checks and decisions."""

import pytest

from skill_agent.nodes.plan_guard import (
    find_suspicious_signals,
    plan_guard_node,
    route_after_guard,
)
from skill_agent.nodes.preprocess import preprocess
from skill_agent.schemas import GuardAction, RouteAttempt, RoutePlan, Skill


def make_plan(*skills: str, confidence: float = 0.9, **fields) -> RoutePlan:
    steps = [{"skill": skill, "instruction": f"do {skill}"} for skill in skills]
    return RoutePlan.model_validate({"steps": steps, "confidence": confidence, **fields})


def attempt(
    plan: RoutePlan | None,
    stage: str = "router",
    error: str | None = None,
    provider_error: bool = False,
):
    return RouteAttempt(
        stage=stage, model="m", plan=plan, error=error, provider_error=provider_error
    )


def run_guard(text: str, *attempts: RouteAttempt, escalated: bool = False) -> dict:
    state = {
        "preprocessed": preprocess(text),
        "route_attempts": list(attempts),
        "escalated": escalated,
    }
    update = plan_guard_node(state)
    return {**state, **update}


class TestSuspiciousSignals:
    def test_confident_sensible_plan_has_no_flags(self):
        flags = find_suspicious_signals(make_plan("calculator"), preprocess("What is 12 * 8?"))

        assert flags == []

    @pytest.mark.parametrize(
        ("text", "plan", "expected"),
        [
            ("What is 12 * 8?", make_plan("calculator", confidence=0.3), "low router confidence"),
            ("Tell me a nice story", make_plan("calculator"), "no numbers"),
            ("hi there", make_plan("calculator", "general_chat"), "very short prompt"),
            ("Summarize: ok", make_plan("summarizer"), "too short to summarize"),
            (
                " ".join(["word"] * 50),
                make_plan("summarizer", missing_input="text"),
                "text reported missing",
            ),
        ],
    )
    def test_flags(self, text, plan, expected):
        flags = find_suspicious_signals(plan, preprocess(text))

        assert any(expected in flag for flag in flags)


class TestDecisions:
    def test_good_plan_is_dispatched(self):
        state = run_guard("What is 12 * 8?", attempt(make_plan("calculator")))

        assert state["guard"].action is GuardAction.DISPATCH
        assert state["plan"].skills == [Skill.CALCULATOR]
        assert route_after_guard(state) == "dispatcher"

    def test_reply_language_defaults_to_the_request_language(self):
        state = run_guard("سلام، حالت چطوره؟", attempt(make_plan("general_chat")))

        assert state["plan"].reply_language == "Persian"

    def test_suspicious_plan_is_escalated_once(self):
        state = run_guard("Tell me a nice story", attempt(make_plan("calculator")))

        assert state["guard"].action is GuardAction.ESCALATE
        assert "plan" not in state
        assert route_after_guard(state) == "escalate"

    def test_invalid_plan_is_escalated(self):
        state = run_guard("hello", attempt(None, error="no JSON object found"))

        assert state["guard"].action is GuardAction.ESCALATE
        assert "invalid plan from router" in state["guard"].flags[0]

    def test_after_escalation_a_flagged_plan_is_accepted(self):
        state = run_guard(
            "Tell me a nice story",
            attempt(make_plan("calculator")),
            attempt(make_plan("calculator"), stage="escalation"),
            escalated=True,
        )

        assert state["guard"].action is GuardAction.DISPATCH
        assert state["guard"].plan_source == "escalation"
        assert state["guard"].flags  # still visible in the trace

    def test_failed_escalation_keeps_the_valid_router_plan(self):
        state = run_guard(
            "What is 12 * 8?",
            attempt(make_plan("calculator", confidence=0.3)),
            attempt(None, stage="escalation", error="model call failed"),
            escalated=True,
        )

        assert state["plan"].skills == [Skill.CALCULATOR]
        assert state["guard"].plan_source == "router"

    def test_no_valid_plan_at_all_falls_back_to_general_chat(self):
        state = run_guard(
            "سلام",
            attempt(None, error="bad json"),
            attempt(None, stage="escalation", error="bad json again"),
            escalated=True,
        )

        assert state["plan"].skills == [Skill.GENERAL_CHAT]
        assert state["plan"].reply_language == "Persian"
        assert state["guard"].fallback_used
        assert state["guard"].plan_source == "fallback"

    def test_missing_input_leads_to_clarification(self):
        state = run_guard(
            "Please summarize this for me.",
            attempt(make_plan("summarizer", missing_input="text")),
        )

        assert state["guard"].action is GuardAction.CLARIFY
        assert route_after_guard(state) == "finalizer"


def test_provider_error_stops_without_escalating():
    state = run_guard(
        "hello",
        attempt(None, error="model call failed: 429 rate limit", provider_error=True),
    )

    assert state["guard"].action is GuardAction.ABORT
    assert "429" in state["guard"].flags[0]
    assert state["plan"].reply_language == "English"  # the finalizer needs a language
    assert route_after_guard(state) == "finalizer"
