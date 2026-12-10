"""Summarizer skill: a faithful, length-aware summary in the requested language."""

from __future__ import annotations

import re

from skill_agent.schemas import Skill, canonical_language, language_code
from skill_agent.skills.base import LLMSkill, SkillContext, language_rules
from skill_agent.state import SkillTask
from skill_agent.text.persian import word_count

# "Summarize in English" overrides the reply language for this step only.
_EXPLICIT_LANGUAGE_RE = re.compile(r"\bin(?:to)?\s+(english|persian|farsi)\b", re.IGNORECASE)
# Only check length when the source is long enough for "shorter" to be meaningful.
MIN_WORDS_FOR_LENGTH_CHECK = 40


def summary_length_hint(source_words: int) -> str:
    """Target length that grows with the source, used when the user gave none."""
    if source_words < 60:
        return "one or two sentences"
    if source_words < 250:
        return "two to four sentences"
    if source_words < 800:
        return "one short paragraph, or up to five bullet points"
    return "one short paragraph followed by up to seven bullet points"


class SummarizerSkill(LLMSkill):
    skill = Skill.SUMMARIZER
    prompt_name = "summarizer"

    def prepare(self, task: SkillTask) -> SkillContext:
        explicit = _EXPLICIT_LANGUAGE_RE.search(task["step"].instruction)
        output_language = (
            canonical_language(explicit.group(1)) if explicit else task["reply_language"]
        )
        source_words = word_count(task["input_text"])
        return SkillContext(
            prompt_values={
                "output_language": output_language,
                "length_hint": summary_length_hint(source_words),
                "language_rules": language_rules(output_language, "formal"),
            },
            expected_language=language_code(output_language),
            details={"source_words": source_words, "output_language": output_language},
        )

    def extra_check(self, task: SkillTask, context: SkillContext, output: str) -> str | None:
        source_words = context.details["source_words"]
        if source_words >= MIN_WORDS_FOR_LENGTH_CHECK and word_count(output) >= source_words:
            return "the summary is not shorter than the source text"
        return None
