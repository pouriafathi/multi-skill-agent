"""Builds the LangGraph graphs: the full agent and a routing-only graph for evaluation.

Flow of the full graph:
    preprocess → router → plan_guard
    plan_guard → escalate → plan_guard            once, when the plan looks wrong
    plan_guard → finalizer                        input missing: ask the user for it
    plan_guard → dispatcher                       plan accepted
    dispatcher → skill node(s) → dispatcher       one wave per dependency level (Send)
    dispatcher → finalizer → END                  when every step has a result
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from skill_agent.llm import ModelRoles
from skill_agent.nodes.dispatcher import SKILL_NODES, dispatcher_node, schedule_steps
from skill_agent.nodes.finalizer import finalizer_node
from skill_agent.nodes.plan_guard import NEXT_NODE, plan_guard_node, route_after_guard
from skill_agent.nodes.preprocess import preprocess_node
from skill_agent.nodes.router import RouterNode
from skill_agent.schemas import GuardAction, Skill
from skill_agent.skills import CalculatorSkill, GeneralChatSkill, SummarizerSkill, TranslatorSkill
from skill_agent.state import AgentState


def _add_routing(graph: StateGraph, models: ModelRoles, prompt_version: str) -> None:
    """Nodes and edges shared by both graphs: preprocess → router → guard (⇄ escalate)."""
    graph.add_node("preprocess", preprocess_node)
    graph.add_node(
        "router", RouterNode(models.router, stage="router", prompt_version=prompt_version)
    )
    graph.add_node("plan_guard", plan_guard_node)
    graph.add_node(
        "escalate",
        RouterNode(
            models.escalation,
            stage="escalation",
            prompt_version=prompt_version,
            repair_attempts=1,
        ),
    )
    graph.add_edge(START, "preprocess")
    graph.add_edge("preprocess", "router")
    graph.add_edge("router", "plan_guard")
    graph.add_edge("escalate", "plan_guard")


def build_graph(models: ModelRoles, *, prompt_version: str = "v2") -> CompiledStateGraph:
    """The complete agent graph."""
    graph = StateGraph(AgentState)
    _add_routing(graph, models, prompt_version)

    skills = {
        Skill.SUMMARIZER: SummarizerSkill(models.summarizer),
        Skill.TRANSLATOR: TranslatorSkill(models.translator),
        Skill.CALCULATOR: CalculatorSkill(models.calculator),
        Skill.GENERAL_CHAT: GeneralChatSkill(models.general_chat),
    }
    graph.add_node("dispatcher", dispatcher_node)
    for skill, node in skills.items():
        graph.add_node(SKILL_NODES[skill], node)
        graph.add_edge(SKILL_NODES[skill], "dispatcher")  # every skill reports back
    graph.add_node("finalizer", finalizer_node)

    graph.add_conditional_edges("plan_guard", route_after_guard, list(NEXT_NODE.values()))
    graph.add_conditional_edges("dispatcher", schedule_steps, [*SKILL_NODES.values(), "finalizer"])
    graph.add_edge("finalizer", END)
    return graph.compile(name="multi_skill_agent")


def build_routing_graph(
    models: ModelRoles, *, prompt_version: str = "v2", escalation: bool = True
) -> CompiledStateGraph:
    """Only the skill-detection part (preprocess → router → guard → escalate), for evaluation.

    With `escalation=False` the router's own plan is measured, without the second opinion.
    """
    graph = StateGraph(AgentState)
    _add_routing(graph, models, prompt_version)

    def after_guard(state: AgentState) -> str:
        wants_escalation = state["guard"].action is GuardAction.ESCALATE
        return "escalate" if wants_escalation and escalation else END

    graph.add_conditional_edges("plan_guard", after_guard, ["escalate", END])
    return graph.compile(name="routing_only")
