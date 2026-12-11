"""Wraps an Amazon Bedrock Agent (bedrock-agent-runtime InvokeAgent).

NOT YET RUN against AWS: tested against a fake client only.
"""
from __future__ import annotations

import asyncio
import re
from typing import Any

from ..types import AgentRequest, AgentResult, AgentSpec


class BedrockAgentAdapter:
    """The idempotency key is used as the Bedrock session id, so a retried call
    continues the same session instead of starting a second one."""

    def __init__(
        self,
        spec: AgentSpec,
        *,
        agent_id: str,
        agent_alias_id: str,
        client: Any | None = None,
        region_name: str | None = None,
    ) -> None:
        self.spec = spec
        self.agent_id = agent_id
        self.agent_alias_id = agent_alias_id
        if client is None:
            import boto3  # imported here so the core does not need boto3

            client = boto3.client("bedrock-agent-runtime", region_name=region_name)
        self._client = client

    def _call(self, request: AgentRequest) -> AgentResult:
        session_id = re.sub(r"[^0-9a-zA-Z._:-]", "-", request.idempotency_key)
        text = request.instructions
        if request.context:
            text += f"\n\nRun context:\n{request.context}"
        resp = self._client.invoke_agent(
            agentId=self.agent_id,
            agentAliasId=self.agent_alias_id,
            sessionId=session_id,
            inputText=text,
        )
        parts: list[str] = []
        for event in resp.get("completion") or []:
            chunk = event.get("chunk")
            if chunk and chunk.get("bytes"):
                parts.append(chunk["bytes"].decode("utf-8", errors="replace"))
            for key, value in event.items():
                if key.endswith("Exception"):
                    return AgentResult(ok=False, error=f"{key}: {value.get('message', value)}")
        return AgentResult(ok=True, output="".join(parts), metadata={"session_id": session_id})

    async def invoke(self, request: AgentRequest) -> AgentResult:
        return await asyncio.to_thread(self._call, request)
