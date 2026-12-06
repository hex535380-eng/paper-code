"""Language model client for the autonomous agent.

A thin wrapper over an OpenAI-compatible chat completion endpoint. It supports
tool calling, JSON responses and both standard and reasoning models. The
connection settings are read from environment variables so that no credentials
are stored in the source tree.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from openai import OpenAI


class LLMClient:
    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.3,
        max_retries: int = 3,
    ) -> None:
        self.model = model or os.environ.get("CAPR_MODEL", "deepseek-chat")
        base_url = base_url or os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
        api_key = api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        self.temperature = float(temperature)
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=max_retries,
        )

    @property
    def available(self) -> bool:
        return bool(self.client.api_key)

    def complete(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        json_mode: bool = False,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run one chat completion and return a normalised response.

        Returns a dict with:
            content: final textual content, possibly None
            tool_calls: list of {id, name, arguments}
            reasoning: reasoning content when a reasoning model is used
        """
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else float(temperature),
        }
        if tools:
            kwargs["tools"] = tools
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        completion = self.client.chat.completions.create(**kwargs)
        message = completion.choices[0].message

        tool_calls = []
        for call in getattr(message, "tool_calls", None) or []:
            tool_calls.append(
                {
                    "id": call.id,
                    "name": call.function.name,
                    "arguments": self._parse_arguments(call.function.arguments),
                }
            )
        return {
            "content": message.content,
            "tool_calls": tool_calls,
            "reasoning": getattr(message, "reasoning_content", None),
            "raw_message": message,
        }

    def complete_json(
        self,
        messages: List[Dict[str, Any]],
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        response = self.complete(messages, json_mode=True, temperature=temperature)
        return self._parse_json_object(response.get("content"))

    @staticmethod
    def _parse_arguments(raw: Optional[str]) -> Dict[str, Any]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {"_invalid_arguments": raw}

    @staticmethod
    def _parse_json_object(raw: Optional[str]) -> Dict[str, Any]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
