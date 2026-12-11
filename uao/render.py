"""Turns state into the text the supervisor sees. Untrusted output is fenced here."""
from __future__ import annotations

import re
from typing import Any

from .types import AgentSpec

FENCE = "untrusted_agent_output"
_FENCE_TAG = re.compile(rf"<\s*/?\s*{FENCE}\b[^>]*>", re.IGNORECASE)


def fence_untrusted(text: str) -> str:
    """Wrap text in fence tags. Copies of the tags inside it are rewritten first,
    so the text cannot close the fence early."""
    neutral = _FENCE_TAG.sub("[fence-tag-removed]", text)
    return f"<{FENCE}>\n{neutral}\n</{FENCE}>"


def render_roster(agents: list[AgentSpec]) -> str:
    lines = []
    for a in agents:
        flags = [f"side_effect={a.side_effect.value}"]
        if a.reads_untrusted:
            flags.append("reads_untrusted")
        lines.append(f"- {a.name} ({', '.join(flags)}): {a.description}")
    return "\n".join(lines)


def render_history(history: list[dict[str, Any]]) -> str:
    if not history:
        return "(no steps yet)"
    out = []
    for rec in history:
        head = f"[step {rec.get('step')}] {rec.get('kind')}"
        if rec.get("agent"):
            head += f" agent={rec['agent']}"
        if rec.get("instructions"):
            head += f"\ninstructions: {rec['instructions']}"
        content = str(rec.get("content", ""))
        if rec.get("untrusted"):
            content = fence_untrusted(content)
        out.append(f"{head}\n{content}")
    return "\n\n".join(out)
