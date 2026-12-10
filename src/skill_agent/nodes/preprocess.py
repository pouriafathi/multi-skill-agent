"""Preprocessing node: normalize the prompt and compute cheap signals, without any LLM."""

from __future__ import annotations

import logging

from skill_agent.schemas import PreprocessResult
from skill_agent.state import AgentState
from skill_agent.text.persian import (
    detect_language,
    guess_request_language,
    input_signals,
    normalize_text,
    script_stats,
    word_count,
)

logger = logging.getLogger(__name__)


def preprocess(text: str) -> PreprocessResult:
    """Normalize `text` and describe it (language, size, numeric signals)."""
    normalized = normalize_text(text)
    signals = input_signals(normalized.text)
    return PreprocessResult(
        original=text,
        normalized=normalized.text,
        language=detect_language(normalized.text).value,
        request_language=guess_request_language(normalized.text).value,
        normalization_steps=[f"{step.description} ×{step.count}" for step in normalized.steps],
        word_count=word_count(normalized.text),
        char_count=len(normalized.text),
        persian_ratio=round(script_stats(normalized.text).persian_ratio, 3),
        has_digits=signals.has_digits,
        has_math_symbols=signals.has_math_symbols,
        has_number_words=signals.has_number_words,
    )


def preprocess_node(state: AgentState) -> dict:
    """LangGraph node wrapper around `preprocess`."""
    result = preprocess(state["user_input"])
    logger.info(
        "preprocess: language=%s request_language=%s words=%d normalization=%s",
        result.language,
        result.request_language,
        result.word_count,
        result.normalization_steps or "none",
    )
    return {"preprocessed": result}
