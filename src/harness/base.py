from __future__ import annotations

from abc import ABC, abstractmethod

from agents.llm import LLMClient
from agents.models import (
    AgentReport,
    EvaluationResult,
    LLMResponse,
    MissionAssessment,
    MissionInput,
    MissionResult,
    TokenUsage,
)
from telemetry import TelemetryRecorder, estimate_cost_usd, telemetry_logger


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


def build_degraded_assessment(mission_input: MissionInput, reason: str) -> MissionAssessment:
    """Construct the fallback INSUFFICIENT_DATA assessment."""
    return MissionAssessment(
        risk_level=mission_input.risk_evidence.overall_risk_level,
        evidence=list(mission_input.risk_evidence.active_event_ids),
        confidence=0.0,
        recommendation="INSUFFICIENT_DATA",
        rationale=f"Degraded fallback to INSUFFICIENT_DATA: {reason}",
    )


def build_degraded_evaluation(reason: str) -> EvaluationResult:
    """Construct a failed EvaluationResult when no prior evaluation exists."""
    return EvaluationResult(
        layer1_schema_valid=False,
        layer2_evidence_valid=False,
        judge_skipped=True,
        errors=[reason],
        passed=False,
    )


def build_degraded_result(
    mission_input: MissionInput,
    reason: str,
    budgeted: BudgetedLLMClient,
    *,
    solar_report: AgentReport | None = None,
    orbital_report: AgentReport | None = None,
    last_evaluation: EvaluationResult | None = None,
    retry_count: int = 0,
) -> MissionResult:
    """Build a standardized degraded MissionResult shared across orchestrators."""
    return MissionResult(
        mission_id=mission_input.mission_id,
        execution_mode=mission_input.execution_mode,
        assessment=build_degraded_assessment(mission_input, reason),
        evaluation=last_evaluation or build_degraded_evaluation(reason),
        solar_report=solar_report,
        orbital_report=orbital_report,
        retry_count=retry_count,
        llm_call_count=budgeted.calls,
        token_usage=budgeted.usage,
        degraded=True,
    )


def finalize_mission_telemetry(
    telemetry: TelemetryRecorder,
    *,
    orchestrator: str,
    mission_input: MissionInput,
    result: MissionResult,
) -> MissionResult:
    """Record low-cardinality mission metrics and correlated structured completion log."""
    status = "degraded" if result.degraded else "ok"
    telemetry.record_tokens(
        result.token_usage.input_tokens,
        result.token_usage.output_tokens,
        orchestrator=orchestrator,
        execution_mode=mission_input.execution_mode,
    )
    telemetry.record_mission_outcome(
        orchestrator=orchestrator,
        execution_mode=mission_input.execution_mode,
        status=status,
        recommendation=result.assessment.recommendation,
        evaluation_score=result.evaluation.semantic_score,
        cost_usd=estimate_cost_usd(
            result.token_usage.input_tokens,
            result.token_usage.output_tokens,
        ),
    )
    telemetry_logger.info(
        "Mission completed",
        extra={
            "mission_id": mission_input.mission_id,
            "orchestrator": orchestrator,
            "execution_mode": mission_input.execution_mode,
            "status": status,
            "recommendation": result.assessment.recommendation,
        },
    )
    return result


class BaseOrchestrator(ABC):
    """Abstract interface shared by CustomOrchestrator and LangGraphOrchestrator."""

    @abstractmethod
    async def run_mission(self, mission_input: MissionInput) -> MissionResult:
        """Execute the mission assessment pipeline and return a verified MissionResult."""
