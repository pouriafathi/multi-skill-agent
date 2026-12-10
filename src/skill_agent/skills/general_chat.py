"""General-chat skill: small talk, general questions, and the fallback for everything else."""

from __future__ import annotations

from skill_agent.schemas import Skill, language_code
from skill_agent.skills.base import LLMSkill, SkillContext, language_rules
from skill_agent.state import SkillTask


class GeneralChatSkill(LLMSkill):
    skill = Skill.GENERAL_CHAT
    prompt_name = "general_chat"
    clean_output = False  # a chat reply may legitimately start with "Here are…:" or quotes

    def prepare(self, task: SkillTask) -> SkillContext:
        reply_language = task["reply_language"]
        return SkillContext(
            prompt_values={
                "reply_language": reply_language,
                "language_rules": language_rules(reply_language, "conversational"),
            },
            expected_language=language_code(reply_language),
        )
