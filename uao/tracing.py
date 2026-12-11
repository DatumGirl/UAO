"""Structured events with redaction. A tracer is anything with emit(event, **fields)."""
from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Callable, Protocol

Redactor = Callable[[Any], Any]

_SECRET_KEY = re.compile(
    r"(api[_-]?key|secret|password|passwd|authorization|credential|(^|[_-])token$)",
    re.IGNORECASE,
)
_SECRET_VALUE = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),  # Anthropic
    re.compile(r"dapi[0-9a-f]{32}(-\d+)?"),  # Databricks PAT
    re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"),  # AWS access key id
]
MASK = "***REDACTED***"
MAX_STR = 2000


def default_redact(value: Any, _key: str | None = None) -> Any:
    """Masks secret-looking keys and key patterns, truncates long strings.
    Knows nothing about PHI or PII; pass a domain-specific function for that."""
    if _key is not None and _SECRET_KEY.search(_key):
        return MASK
    if isinstance(value, dict):
        return {str(k): default_redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [default_redact(v) for v in value]
    if isinstance(value, str):
        for pat in _SECRET_VALUE:
            value = pat.sub(MASK, value)
        if len(value) > MAX_STR:
            value = value[:MAX_STR] + f"...[truncated {len(value) - MAX_STR} chars]"
        return value
    return value


class Tracer(Protocol):
    def emit(self, event: str, **fields: Any) -> None: ...


class NullTracer:
    def emit(self, event: str, **fields: Any) -> None:
        return None


class MemoryTracer:
    """In-process list, for tests."""

    def __init__(self, redact: Redactor = default_redact) -> None:
        self.events: list[dict[str, Any]] = []
        self._redact = redact

    def emit(self, event: str, **fields: Any) -> None:
        self.events.append({"event": event, **self._redact(fields)})

    def of(self, event: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["event"] == event]


class JsonlTracer:
    """One JSON object per line."""

    def __init__(self, path: str, redact: Redactor = default_redact) -> None:
        self._path = path
        self._redact = redact
        self._lock = threading.Lock()

    def emit(self, event: str, **fields: Any) -> None:
        line = json.dumps(
            {"ts": time.time(), "event": event, **self._redact(fields)}, default=str
        )
        with self._lock, open(self._path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


class MlflowTracer:
    """One MLflow span per event, named uao.<event>, attributes prefixed uao."""

    def __init__(self, redact: Redactor = default_redact) -> None:
        import mlflow  # imported here so the core does not need mlflow

        self._mlflow = mlflow
        self._redact = redact

    def emit(self, event: str, **fields: Any) -> None:
        attrs = {}
        for k, v in self._redact(fields).items():
            attrs[f"uao.{k}"] = v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str)
        with self._mlflow.start_span(name=f"uao.{event}", attributes=attrs):
            pass


class MultiTracer:
    """Fans out to several tracers and swallows their errors: tracing never stops a run."""

    def __init__(self, *tracers: Tracer) -> None:
        self._tracers = tracers

    def emit(self, event: str, **fields: Any) -> None:
        for t in self._tracers:
            try:
                t.emit(event, **fields)
            except Exception:
                pass
