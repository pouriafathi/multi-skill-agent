"""Translator skill: meaning-preserving translation into the target language."""

from __future__ import annotations

from skill_agent.i18n import language_label, t, ui_language
from skill_agent.schemas import Skill, language_code
from skill_agent.skills.base import LLMSkill, SkillContext, language_rules
from skill_agent.state import SkillTask
from skill_agent.text.persian import script_stats


def default_target_language(text: str) -> str:
    """English for mostly-Persian text, Persian for everything else (documented assumption)."""
    return "English" if script_stats(text).persian_ratio > 0.5 else "Persian"


class TranslatorSkill(LLMSkill):
    skill = Skill.TRANSLATOR
    prompt_name = "translator"

    def prepare(self, task: SkillTask) -> SkillContext:
        target = task["step"].target_language
        assumption = None
        if not target:
            # The router is asked to always set a target; this is the safety net.
            target = default_target_language(task["input_text"])
            lang = ui_language(task["reply_language"])
            assumption = t("assumed_target", lang, language=language_label(target, lang))
        return SkillContext(
            prompt_values={
                "target_language": target,
                "language_rules": language_rules(target, "match_source"),
            },
            expected_language=language_code(target),
            assumption=assumption,
            details={"target_language": target},
        )
