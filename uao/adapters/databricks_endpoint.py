"""Wraps an agent or model behind a Databricks Model Serving endpoint.

NOT YET RUN against a workspace: tested against a fake client only.
"""
from __future__ import annotations

import asyncio
from typing import Any

from ..types import AgentRequest, AgentResult, AgentSpec


def _extract_text(resp: Any) -> str | None:
    if not isinstance(resp, dict):
        return None
    choices = resp.get("choices")  # chat-completions shape
    if choices:
        content = (choices[0].get("message") or {}).get("content")
        if isinstance(content, str):
            return content
    texts = []  # Responses shape
    for item in resp.get("output") or []:
        content = item.get("content") if isinstance(item, dict) else None
        if isinstance(content, str):
            texts.append(content)
        for part in content if isinstance(content, list) else []:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
    return "\n".join(texts) if texts else None


class DatabricksEndpointAdapter:
    """`api="chat"` sends {"messages": [...]}; `api="responses"` sends {"input": [...]}.
    The idempotency key travels in custom_inputs for endpoints that honour it."""

    def __init__(
        self, spec: AgentSpec, *, endpoint: str, api: str = "chat", client: Any | None = None
    ) -> None:
        if api not in ("chat", "responses"):
            raise ValueError("api must be 'chat' or 'responses'")
        self.spec = spec
        self.endpoint = endpoint
        self.api = api
        if client is None:
            from mlflow.deployments import get_deploy_client

            client = get_deploy_client("databricks")
        self._client = client

    def _call(self, request: AgentRequest) -> AgentResult:
        message = {"role": "user", "content": request.instructions}
        inputs: dict[str, Any] = {
            ("messages" if self.api == "chat" else "input"): [message],
            "custom_inputs": {
                "idempotency_key": request.idempotency_key, "context": request.context,
            },
        }
        resp = self._client.predict(endpoint=self.endpoint, inputs=inputs)
        text = _extract_text(resp)
        if text is None:
            return AgentResult(ok=False, error="endpoint response had no text output")
        usage = resp.get("usage") or {}
        return AgentResult(
            ok=True,
            output=text,
            input_tokens=int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
            metadata={"endpoint": self.endpoint},
        )

    async def invoke(self, request: AgentRequest) -> AgentResult:
        return await asyncio.to_thread(self._call, request)
