"""Prompt templates.

Prompts live next to this file as Markdown (and JSON for few-shot examples) so they are
easy to read, review and diff. Placeholders use {{name}}, which never clashes with the
JSON braces inside the prompts.
"""

from __future__ import annotations

import json
import re
from functools import cache
from importlib import resources
from typing import Any

ROUTER_VERSIONS = ("v1", "v2")
_PLACEHOLDER_RE = re.compile(r"\{\{(\w+)\}\}")


@cache
def load_prompt(name: str) -> str:
    """Read `<name>.md` from this package."""
    path = resources.files(__package__).joinpath(f"{name}.md")
    return path.read_text(encoding="utf-8").strip()


@cache
def load_router_examples() -> list[dict[str, Any]]:
    """Few-shot examples for the v2 router: [{"input": ..., "language": ..., "output": {...}}]."""
    path = resources.files(__package__).joinpath("router_examples.json")
    return json.loads(path.read_text(encoding="utf-8"))


def render(template: str, **values: str) -> str:
    """Fill {{placeholders}}; fails loudly if a placeholder has no value."""

    def substitute(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            raise KeyError(f"missing value for prompt placeholder '{key}'")
        return str(values[key])

    return _PLACEHOLDER_RE.sub(substitute, template)
