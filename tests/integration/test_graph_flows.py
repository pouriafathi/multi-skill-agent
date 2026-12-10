"""Integration tests: the compiled LangGraph graphs with scripted models (no network)."""

import threading

from fakes import fake, make_roles, plan_json, step, tool_call
from skill_agent.graph import build_graph, build_routing_graph
from skill_agent.llm import RoleModel
from skill_agent.schemas import GuardAction, Skill, StepStatus

PERSIAN_TEXT = (
    "شهرداری تهران اعلام کرد که از ماه آینده ده خط اتوبوس برقی جدید راه‌اندازی می‌شود "
    "و هدف آن کاهش آلودگی هوا و ترافیک در مرکز شهر است."
)


def run_agent(roles, text: str) -> dict:
    return build_graph(roles).invoke({"user_input": text})


def call_nodes(state: dict) -> list[str]:
    return [call.node for call in state["llm_calls"]]


def test_single_skill_flow():
    roles = make_roles(
        router=fake(plan_json(step("calculator", "Compute 15% of 2400"))),
        calculator=fake(tool_call("15/100*2400")),
    )

    state = run_agent(roles, "What is 15% of 2,400?")

    assert state["final_answer"] == "15÷100×2400 = **360**"
    assert state["guard"].action is GuardAction.DISPATCH
    assert state["waves"] == [[1]]
    assert call_nodes(state) == ["router", "calculator"]


def test_chain_feeds_step_one_output_into_step_two():
    def translator_reply(messages):
        assert '<source_text origin="previous_step">\nخلاصهٔ کوتاه متن.\n' in messages[-1].content
        assert PERSIAN_TEXT in messages[-1].content  # original request is passed along
        return "A short summary of the text."

    roles = make_roles(
        router=fake(
            plan_json(
                step("summarizer", "Summarize the text"),
                step("translator", "Translate into English", 1, "English"),
                reply_language="Persian",
            )
        ),
        summarizer=fake("خلاصهٔ کوتاه متن."),
        translator=fake(translator_reply),
    )

    state = run_agent(roles, f"این متن را خلاصه کن و بعد به انگلیسی ترجمه کن: {PERSIAN_TEXT}")

    assert state["final_answer"] == "A short summary of the text."
    assert state["waves"] == [[1], [2]]
    assert state["results"][2].input_source == "step_1"


def test_independent_steps_run_in_parallel():
    # Each fake waits for the other: if the steps ran one after the other, the barrier
    # would time out and the steps would fail.
    barrier = threading.Barrier(2, timeout=5)

    def calculator_reply(_messages):
        barrier.wait()
        return tool_call("15/100*2400")

    def chat_reply(_messages):
        barrier.wait()
        return "Canberra is the capital of Australia."

    roles = make_roles(
        router=fake(
            plan_json(step("calculator"), step("general_chat", "Answer: capital of Australia?"))
        ),
        calculator=fake(calculator_reply),
        general_chat=fake(chat_reply),
    )

    state = run_agent(roles, "What's 15% of 2,400? Also, what's the capital of Australia?")

    assert state["waves"] == [[1, 2]]
    assert all(result.ok for result in state["results"].values())
    assert state["final_answer"] == (
        "### Calculation\n\n15÷100×2400 = **360**\n\n"
        "### Answer\n\nCanberra is the capital of Australia."
    )


def test_suspicious_plan_is_escalated_to_the_bigger_model():
    roles = make_roles(
        router=fake(plan_json(step("calculator"), confidence=0.2), name="small"),
        escalation=fake(plan_json(step("general_chat", "Tell a short story")), name="big"),
        general_chat=fake("Once upon a time, a dragon learned to read."),
    )

    state = run_agent(roles, "Tell me a short story about a dragon")

    assert [attempt.stage for attempt in state["route_attempts"]] == ["router", "escalation"]
    assert state["guard"].plan_source == "escalation"
    assert state["plan"].skills == [Skill.GENERAL_CHAT]
    assert call_nodes(state) == ["router", "escalation", "general_chat"]
    assert state["final_answer"].startswith("Once upon a time")


def test_unparseable_routing_falls_back_to_general_chat():
    roles = make_roles(
        router=fake("I would use the chat skill."),
        escalation=fake("still not json", "nope"),
        general_chat=fake("Hello! How can I help?"),
    )

    state = run_agent(roles, "hey")

    assert state["guard"].fallback_used
    assert call_nodes(state) == ["router", "escalation", "escalation", "general_chat"]
    assert state["final_answer"] == "Hello! How can I help?"


def test_missing_input_asks_for_clarification_without_running_skills():
    roles = make_roles(
        router=fake(plan_json(step("summarizer"), missing_input="text", reply_language="Persian"))
    )

    state = run_agent(roles, "لطفاً این را برایم خلاصه کن")

    assert state["guard"].action is GuardAction.CLARIFY
    assert "خلاصه کنم" in state["final_answer"]
    assert call_nodes(state) == ["router"]
    assert not state.get("results")


def test_failed_step_skips_the_step_that_depends_on_it():
    roles = make_roles(
        router=fake(plan_json(step("summarizer"), step("translator", depends_on=1))),
        summarizer=fake(TimeoutError("provider timeout")),
    )

    state = run_agent(roles, f"Summarize and translate to English: {PERSIAN_TEXT}")

    assert state["results"][1].status is StepStatus.FAILED
    assert state["results"][2].status is StepStatus.SKIPPED
    assert "summarizer step failed" in state["final_answer"]
    assert "translator step was skipped" in state["final_answer"]


def test_rate_limit_stops_the_run_after_one_call():
    roles = make_roles(router=fake(RuntimeError("Error code: 429 - Rate limit exceeded")))

    state = run_agent(roles, "سلام")

    assert state["guard"].action is GuardAction.ABORT
    assert len(state["llm_calls"]) == 1  # no escalation, no skill call
    assert "سرویس مدل زبانی" in state["final_answer"]


def test_backup_model_answers_when_the_primary_fails():
    roles = make_roles(general_chat=fake("Hi there!"))
    roles = roles.__class__(
        **{
            **roles.__dict__,
            "router": RoleModel(
                primary=fake(RuntimeError("429 Too Many Requests"), name="primary"),
                backup=fake(plan_json(step("general_chat")), name="backup"),
            ),
        }
    )

    state = run_agent(roles, "hello")

    assert state["route_attempts"][0].model == "backup"
    assert state["final_answer"] == "Hi there!"


def test_streaming_shows_every_node_and_the_calculator_subgraph():
    roles = make_roles(
        router=fake(plan_json(step("calculator"))),
        calculator=fake(tool_call("6*7")),
    )
    root_nodes, inner_nodes = [], []

    stream = build_graph(roles).stream(
        {"user_input": "What is 6 times 7?"}, stream_mode="updates", subgraphs=True
    )
    for namespace, chunk in stream:
        (inner_nodes if namespace else root_nodes).extend(chunk)

    assert root_nodes == [
        "preprocess",
        "router",
        "plan_guard",
        "dispatcher",
        "calculator",
        "dispatcher",
        "finalizer",
    ]
    assert inner_nodes == ["extract_expression", "evaluate", "format_answer"]


def test_routing_graph_stops_after_skill_detection():
    roles = make_roles(router=fake(plan_json(step("translator", target_language="English"))))

    state = build_routing_graph(roles).invoke({"user_input": "Translate: سلام دوست من"})

    assert state["plan"].skills == [Skill.TRANSLATOR]
    assert "final_answer" not in state
    assert not state.get("results")  # reducer channels default to empty


def test_routing_graph_without_escalation_measures_the_router_alone():
    roles = make_roles(router=fake(plan_json(step("calculator"), confidence=0.1)))

    state = build_routing_graph(roles, escalation=False).invoke({"user_input": "a story"})

    assert state["guard"].action is GuardAction.ESCALATE
    assert len(state["route_attempts"]) == 1


def test_graph_can_be_drawn_as_mermaid():
    mermaid = build_graph(make_roles()).get_graph().draw_mermaid()

    for node in ("preprocess", "router", "plan_guard", "escalate", "dispatcher", "finalizer"):
        assert node in mermaid
