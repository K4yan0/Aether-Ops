from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

import httpx

from agents.models import LLMResponse

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def strip_markdown_fences(text: str) -> str:
    """Strip optional outer Markdown code fences from an LLM JSON response."""
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    return match.group(1).strip() if match else stripped


class LLMClient(Protocol):
    """Async LLM client protocol shared by agents and evaluator."""

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = True,
    ) -> LLMResponse: ...


class OpenAICompatibleLLMClient:
    """Async OpenAI-compatible chat completions client configured via env vars."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = 60.0,
        max_attempts: int = 3,
        base_delay: float = 0.5,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        base_url = os.environ.get("LLM_BASE_URL", "").strip()
        api_key = os.environ.get("LLM_API_KEY", "").strip()
        model = os.environ.get("LLM_MODEL", "").strip()

        missing = [
            name
            for name, val in (
                ("LLM_BASE_URL", base_url),
                ("LLM_API_KEY", api_key),
                ("LLM_MODEL", model),
            )
            if not val
        ]
        if missing:
            raise ValueError(f"Missing required LLM environment variable(s): {', '.join(missing)}")

        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._http_client = http_client or httpx.AsyncClient(timeout=timeout)
        self._owns_client = http_client is None
        self._max_attempts = max_attempts
        self._base_delay = base_delay
        self._sleep_fn = sleep_fn

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http_client.aclose()

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = True,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Authorization": f"Bearer {self._api_key}"}
        url = f"{self._base_url}/chat/completions"

        data: dict[str, Any] | None = None
        for attempt in range(self._max_attempts):
            try:
                response = await self._http_client.post(url, json=payload, headers=headers)
            except httpx.TransportError:
                if attempt >= self._max_attempts - 1:
                    raise
                await self._sleep_fn(self._base_delay * (2**attempt))
                continue

            is_retryable_status = (
                response.status_code == 429 or 500 <= response.status_code < 600
            )
            if is_retryable_status and attempt < self._max_attempts - 1:
                await self._sleep_fn(self._base_delay * (2**attempt))
                continue

            response.raise_for_status()
            data = response.json()
            break

        if data is None:
            raise AssertionError("Unreachable LLM retry state")

        raw_text = str(data["choices"][0]["message"]["content"])
        text = strip_markdown_fences(raw_text) if json_mode else raw_text.strip()
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)

        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
