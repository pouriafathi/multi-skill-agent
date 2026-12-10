"""Helpers that turn raw LLM replies into clean text or data.

Free small models are not always disciplined about output format: they wrap JSON in
markdown fences, add "Here is the translation:" lines or leak reasoning tags. These
functions remove that noise deterministically instead of spending another LLM call.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import BaseMessage

_THINK_BLOCK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.IGNORECASE | re.DOTALL)
_WHOLE_FENCE_RE = re.compile(r"^```[\w-]*[ \t]*\n?(.*?)\n?```$", re.DOTALL)
# A first line such as "Here is the summary:" or "Sure! Here's your translation:".
_ENGLISH_PREAMBLE_RE = re.compile(
    r"^(?:sure|certainly|of course|okay)?[,!.\s]*"
    r"(?:here(?:'s| is| are)|below is)[^\n:]{0,80}:[ \t]*\n+",
    re.IGNORECASE,
)
_PERSIAN_PREAMBLE_RE = re.compile(r"^(?:در (?:ادامه|اینجا)|این هم|بفرمایید)[^\n:]{0,80}:[ \t]*\n+")
# A bare label in front of the answer: "Translation: ...", "خلاصه: ...".
_LABEL_RE = re.compile(r"^(?:translation|summary|ترجمه|خلاصه)\s*:\s*", re.IGNORECASE)
_QUOTE_PAIRS = {'"': '"', "'": "'", "«": "»", "“": "”"}


def message_text(message: BaseMessage) -> str:
    """Return a message's text whether content is a string or a list of content blocks."""
    content = message.content
    if isinstance(content, str):
        text = content
    else:
        text = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        )
    return strip_reasoning(text)


def strip_reasoning(text: str) -> str:
    """Remove <think>…</think> blocks that some reasoning models put in their content."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def extract_json_object(text: str) -> dict[str, Any]:
    """Return the first JSON object found in an LLM reply.

    Handles markdown fences and prose before or after the object by scanning for the
    first '{' that starts a decodable object.

    Raises:
        ValueError: if the reply is empty or contains no JSON object.
    """
    candidate = strip_reasoning(text or "")
    if not candidate:
        raise ValueError("the reply was empty")
    fenced = _WHOLE_FENCE_RE.match(candidate)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError:
        value = None
    if isinstance(value, dict):
        return value

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", candidate):
        try:
            value, _ = decoder.raw_decode(candidate, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no JSON object found in the reply")


def clean_model_output(text: str) -> str:
    """Remove wrappers around a summary or translation: fences, preamble line, label, quotes.

    The rules are conservative: they only strip what clearly is not part of the answer.
    """
    output = strip_reasoning(text)
    fenced = _WHOLE_FENCE_RE.match(output)
    if fenced:
        output = fenced.group(1).strip()
    output = _ENGLISH_PREAMBLE_RE.sub("", output, count=1)
    output = _PERSIAN_PREAMBLE_RE.sub("", output, count=1)
    output = _LABEL_RE.sub("", output, count=1).strip()
    return _strip_wrapping_quotes(output)


def _strip_wrapping_quotes(text: str) -> str:
    """Drop one pair of quotes that wraps the whole text (and is not used inside it)."""
    if len(text) < 2:
        return text
    closing = _QUOTE_PAIRS.get(text[0])
    inner = text[1:-1]
    if closing and text[-1] == closing and text[0] not in inner and closing not in inner:
        return inner.strip()
    return text
