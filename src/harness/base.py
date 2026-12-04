from __future__ import annotations

from abc import ABC, abstractmethod

from agents.llm import LLMClient
from agents.models import LLMResponse, MissionInput, MissionResult, TokenUsage


class BudgetExhaustedError(RuntimeError):
    """Raised when the per-mission LLM call budget is exceeded."""


class BudgetedLLMClient:
    """Shared LLMClient proxy counting calls and tokens while enforcing a call budget."""

    def __init__(self, inner: LLMClient, max_calls: int) -> None:
        self._inner = inner
        self._max_calls = max_calls
        self.calls = 0
        self.usage = TokenUsage()

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = True,
    ) -> LLMResponse:
        if self.calls >= self._max_calls:
            raise BudgetExhaustedError(f"LLM call budget exhausted ({self._max_calls} max calls)")
        self.calls += 1
        response = await self._inner.complete(system_prompt, user_prompt, json_mode=json_mode)
        self.usage.add(response.input_tokens, response.output_tokens)
        return response


class BaseOrchestrator(ABC):
    """Abstract interface shared by CustomOrchestrator and LangGraphOrchestrator."""

    @abstractmethod
    async def run_mission(self, mission_input: MissionInput) -> MissionResult:
        """Execute the mission assessment pipeline and return a verified MissionResult."""
