"""The four skills. Each is a callable LangGraph node that receives a `SkillTask`."""

from skill_agent.skills.calculator import CalculatorSkill
from skill_agent.skills.general_chat import GeneralChatSkill
from skill_agent.skills.summarizer import SummarizerSkill
from skill_agent.skills.translator import TranslatorSkill

__all__ = ["CalculatorSkill", "GeneralChatSkill", "SummarizerSkill", "TranslatorSkill"]
