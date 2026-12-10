"""Maps agent names to adapters. The supervisor can route only to registered names."""
from __future__ import annotations

import re

from .types import AgentAdapter, AgentSpec

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class AgentRegistry:
    def __init__(self) -> None:
        self._adapters: dict[str, AgentAdapter] = {}

    def register(self, adapter: AgentAdapter) -> AgentAdapter:
        spec = getattr(adapter, "spec", None)
        if not isinstance(spec, AgentSpec):
            raise ValueError("adapter must expose an AgentSpec as .spec")
        if not callable(getattr(adapter, "invoke", None)):
            raise ValueError("adapter must expose an async invoke(request)")
        if not _NAME.match(spec.name):
            raise ValueError(
                f"invalid agent name {spec.name!r}: use letters, digits, '-' or '_'"
            )
        if spec.name in self._adapters:
            raise ValueError(f"agent {spec.name!r} is already registered")
        self._adapters[spec.name] = adapter
        return adapter

    def get(self, name: str) -> AgentAdapter | None:
        return self._adapters.get(name)

    def names(self) -> list[str]:
        return list(self._adapters)

    def specs(self) -> list[AgentSpec]:
        return [a.spec for a in self._adapters.values()]

    def __contains__(self, name: object) -> bool:
        return name in self._adapters

    def __len__(self) -> int:
        return len(self._adapters)
