from __future__ import annotations

import asyncio

from pydantic import ValidationError

from agents.llm import LLMClient
from agents.models import (
    AgentReport,
    EvaluationResult,
    MissionAssessment,
    MissionInput,
    MissionResult,
)
from agents.nodes import run_flight_director, run_orbital_analyst, run_solar_analyst
from harness.base import BaseOrchestrator, BudgetedLLMClient, BudgetExhaustedError
from harness.evaluator import evaluate_assessment


class CustomOrchestrator(BaseOrchestrator):
    """Pure async Python state machine with timeouts, LLM budget, and bounded retries."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        agent_timeout_seconds: float = 15.0,
        max_llm_calls: int = 10,
        max_retries: int = 3,
        semantic_threshold: float = 0.7,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        if max_llm_calls < 1:
            raise ValueError("max_llm_calls must be at least 1")
        self._llm = llm
        self._agent_timeout_seconds = agent_timeout_seconds
        self._max_llm_calls = max_llm_calls
        self._max_retries = max_retries
        self._semantic_threshold = semantic_threshold

    def _degraded_result(
        self,
        mission_input: MissionInput,
        reason: str,
        budgeted: BudgetedLLMClient,
        *,
        solar_report: AgentReport | None = None,
        orbital_report: AgentReport | None = None,
        last_evaluation: EvaluationResult | None = None,
        retry_count: int = 0,
    ) -> MissionResult:
        evaluation = last_evaluation or EvaluationResult(
            layer1_schema_valid=False,
            layer2_evidence_valid=False,
            judge_skipped=True,
            errors=[reason],
            passed=False,
        )
        assessment = MissionAssessment(
            risk_level=mission_input.risk_evidence.overall_risk_level,
            evidence=list(mission_input.risk_evidence.active_event_ids),
            confidence=0.0,
            recommendation="INSUFFICIENT_DATA",
            rationale=f"Degraded fallback to INSUFFICIENT_DATA: {reason}",
        )
        return MissionResult(
            mission_id=mission_input.mission_id,
            execution_mode=mission_input.execution_mode,
            assessment=assessment,
            evaluation=evaluation,
            solar_report=solar_report,
            orbital_report=orbital_report,
            retry_count=retry_count,
            llm_call_count=budgeted.calls,
            token_usage=budgeted.usage,
            degraded=True,
        )

    async def run_mission(self, mission_input: MissionInput) -> MissionResult:
        budgeted = BudgetedLLMClient(self._llm, self._max_llm_calls)

        try:
            solar_report, orbital_report = await asyncio.gather(
                asyncio.wait_for(
                    run_solar_analyst(
                        budgeted,
                        mission_input.donki_events,
                        mission_input.risk_evidence,
                    ),
                    timeout=self._agent_timeout_seconds,
                ),
                asyncio.wait_for(
                    run_orbital_analyst(
                        budgeted,
                        mission_input.orbital_state,
                        mission_input.risk_evidence,
                    ),
                    timeout=self._agent_timeout_seconds,
                ),
            )
        except (TimeoutError, BudgetExhaustedError, ValidationError) as exc:
            return self._degraded_result(
                mission_input,
                f"Specialist stage failed: {exc}",
                budgeted,
            )

        feedback: str | None = None
        last_eval: EvaluationResult | None = None

        for attempt in range(1, self._max_retries + 1):
            retry_count = attempt - 1
            try:
                assessment = await asyncio.wait_for(
                    run_flight_director(
                        budgeted,
                        mission_input,
                        solar_report,
                        orbital_report,
                        validation_feedback=feedback,
                    ),
                    timeout=self._agent_timeout_seconds,
                )
            except ValidationError as exc:
                last_eval = EvaluationResult(
                    layer1_schema_valid=False,
                    layer2_evidence_valid=False,
                    judge_skipped=True,
                    errors=[f"Layer 1 schema validation failed: {exc}"],
                    passed=False,
                )
                feedback = "; ".join(last_eval.errors)
                continue
            except (TimeoutError, BudgetExhaustedError) as exc:
                return self._degraded_result(
                    mission_input,
                    f"Flight Director aborted: {exc}",
                    budgeted,
                    solar_report=solar_report,
                    orbital_report=orbital_report,
                    last_evaluation=last_eval,
                    retry_count=retry_count,
                )

            try:
                evaluation = await asyncio.wait_for(
                    evaluate_assessment(
                        assessment,
                        mission_input.risk_evidence,
                        budgeted,
                        semantic_threshold=self._semantic_threshold,
                    ),
                    timeout=self._agent_timeout_seconds,
                )
            except (TimeoutError, BudgetExhaustedError) as exc:
                return self._degraded_result(
                    mission_input,
                    f"Evaluator aborted: {exc}",
                    budgeted,
                    solar_report=solar_report,
                    orbital_report=orbital_report,
                    last_evaluation=last_eval,
                    retry_count=retry_count,
                )

            if evaluation.passed:
                return MissionResult(
                    mission_id=mission_input.mission_id,
                    execution_mode=mission_input.execution_mode,
                    assessment=assessment,
                    evaluation=evaluation,
                    solar_report=solar_report,
                    orbital_report=orbital_report,
                    retry_count=retry_count,
                    llm_call_count=budgeted.calls,
                    token_usage=budgeted.usage,
                    degraded=False,
                )

            last_eval = evaluation
            feedback = "; ".join(evaluation.errors)

        return self._degraded_result(
            mission_input,
            feedback or "Maximum retries exhausted",
            budgeted,
            solar_report=solar_report,
            orbital_report=orbital_report,
            last_evaluation=last_eval,
            retry_count=self._max_retries - 1,
        )
