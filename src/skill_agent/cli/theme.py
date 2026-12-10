"""Colours and icons used by the terminal UI, kept in one place for a consistent look."""

from __future__ import annotations

from skill_agent.schemas import Skill

SKILL_STYLES: dict[Skill, str] = {
    Skill.SUMMARIZER: "cyan",
    Skill.TRANSLATOR: "magenta",
    Skill.CALCULATOR: "yellow",
    Skill.GENERAL_CHAT: "green",
}
SKILL_ICONS: dict[Skill, str] = {
    Skill.SUMMARIZER: "📝",
    Skill.TRANSLATOR: "🌐",
    Skill.CALCULATOR: "🧮",
    Skill.GENERAL_CHAT: "💬",
}

# Non-skill nodes. Single-code-point emoji keep panel borders aligned in most terminals.
NODE_ICONS: dict[str, str] = {
    "preprocess": "🧹",
    "router": "🧭",
    "plan_guard": "🔎",
    "escalate": "⏫",
    "dispatcher": "🚦",
    "finalizer": "✅",
}
NODE_STYLES: dict[str, str] = {
    "preprocess": "grey62",
    "router": "dodger_blue1",
    "plan_guard": "grey70",
    "escalate": "orange1",
    "dispatcher": "steel_blue1",
    "finalizer": "green",
}

ANSWER_STYLE = "bold green"
ERROR_STYLE = "bold red"
WARNING_STYLE = "yellow"
MUTED_STYLE = "grey50"


def skill_tag(skill: Skill) -> str:
    """Rich markup for a skill name with its icon and colour."""
    return f"{SKILL_ICONS[skill]} [{SKILL_STYLES[skill]}]{skill.value}[/]"
