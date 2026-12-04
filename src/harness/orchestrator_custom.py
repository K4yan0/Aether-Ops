from __future__ import annotations

import asyncio

import httpx
from pydantic import ValidationError

from agents.llm import LLMClient
from agents.models import (
    AgentReport,
    EvaluationResult,
    MissionInput,
    MissionResult,
)
from agents.nodes import run_flight_director, run_orbital_analyst, run_solar_analyst
from harness.base import (
    BaseOrchestrator,
    BudgetedLLMClient,
    BudgetExhaustedError,
    build_degraded_result,
    finalize_mission_telemetry,
)
from harness.evaluator import evaluate_assessment
from telemetry import TelemetryRecorder, mission_log_context, telemetry_logger


class CustomOrchestrator(BaseOrchestrator):
    """Pure async Python state machine with timeouts, LLM budget, and bounded retries."""

    orchestrator_name = "custom"

    def __init__(
        self,
        llm: LLMClient,
        *,
        agent_timeout_seconds: float = 45.0,
        max_llm_calls: int = 10,
        max_retries: int = 3,
        semantic_threshold: float = 0.7,
        telemetry: TelemetryRecorder | None = None,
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
        self._telemetry = telemetry or TelemetryRecorder()

    def _finish_degraded(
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
        telemetry_logger.warning(
            "Mission degraded: %s",
            reason,
            extra={
                "mission_id": mission_input.mission_id,
                "orchestrator": self.orchestrator_name,
                "execution_mode": mission_input.execution_mode,
                "status": "degraded",
            },
        )
        result = build_degraded_result(
            mission_input,
            reason,
            budgeted,
            solar_report=solar_report,
            orbital_report=orbital_report,
            last_evaluation=last_evaluation,
            retry_count=retry_count,
        )
        return finalize_mission_telemetry(
            self._telemetry,
            orchestrator=self.orchestrator_name,
            mission_input=mission_input,
            result=result,
        )

    async def run_mission(self, mission_input: MissionInput) -> MissionResult:
        budgeted = BudgetedLLMClient(self._llm, self._max_llm_calls)
        orch = self.orchestrator_name

        with (
            mission_log_context(mission_input.mission_id),
            self._telemetry.tracer.start_as_current_span(
                "mission.run",
                attributes={
                    "orchestrator": orch,
                    "execution_mode": mission_input.execution_mode,
                    "mission_id": mission_input.mission_id,
                    "norad_cat_id": mission_input.orbital_state.norad_cat_id,
                },
            ),
        ):
            telemetry_logger.info(
                "Mission started",
                extra={
                    "mission_id": mission_input.mission_id,
                    "orchestrator": orch,
                    "execution_mode": mission_input.execution_mode,
                },
            )
            try:
                solar_report, orbital_report = await asyncio.gather(
                    self._telemetry.trace_agent_call(
                        orchestrator=orch,
                        agent="solar_analyst",
                        mission_id=mission_input.mission_id,
                        awaitable=asyncio.wait_for(
                            run_solar_analyst(
                                budgeted,
                                mission_input.donki_events,
                                mission_input.risk_evidence,
                            ),
                            timeout=self._agent_timeout_seconds,
                        ),
                    ),
                    self._telemetry.trace_agent_call(
                        orchestrator=orch,
                        agent="orbital_analyst",
                        mission_id=mission_input.mission_id,
                        awaitable=asyncio.wait_for(
                            run_orbital_analyst(
                                budgeted,
                                mission_input.orbital_state,
                                mission_input.risk_evidence,
                            ),
                            timeout=self._agent_timeout_seconds,
                        ),
                    ),
                )
            except (TimeoutError, BudgetExhaustedError, ValidationError, httpx.HTTPError) as exc:
                return self._finish_degraded(
                    mission_input,
                    f"Specialist stage failed ({type(exc).__name__}): {exc}",
                    budgeted,
                )

            feedback: str | None = None
            last_eval: EvaluationResult | None = None

            for attempt in range(1, self._max_retries + 1):
                retry_count = attempt - 1
                try:
                    assessment = await self._telemetry.trace_agent_call(
                        orchestrator=orch,
                        agent="flight_director",
                        mission_id=mission_input.mission_id,
                        awaitable=asyncio.wait_for(
                            run_flight_director(
                                budgeted,
                                mission_input,
                                solar_report,
                                orbital_report,
                                validation_feedback=feedback,
                            ),
                            timeout=self._agent_timeout_seconds,
                        ),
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
                    if attempt < self._max_retries:
                        self._telemetry.record_retry(orchestrator=orch)
                    continue
                except (TimeoutError, BudgetExhaustedError, httpx.HTTPError) as exc:
                    return self._finish_degraded(
                        mission_input,
                        f"Flight Director aborted ({type(exc).__name__}): {exc}",
                        budgeted,
                        solar_report=solar_report,
                        orbital_report=orbital_report,
                        last_evaluation=last_eval,
                        retry_count=retry_count,
                    )

                try:
                    evaluation = await self._telemetry.trace_agent_call(
                        orchestrator=orch,
                        agent="evaluator",
                        mission_id=mission_input.mission_id,
                        awaitable=asyncio.wait_for(
                            evaluate_assessment(
                                assessment,
                                mission_input.risk_evidence,
                                budgeted,
                                semantic_threshold=self._semantic_threshold,
                            ),
                            timeout=self._agent_timeout_seconds,
                        ),
                    )
                except (TimeoutError, BudgetExhaustedError, httpx.HTTPError) as exc:
                    return self._finish_degraded(
                        mission_input,
                        f"Evaluator aborted ({type(exc).__name__}): {exc}",
                        budgeted,
                        solar_report=solar_report,
                        orbital_report=orbital_report,
                        last_evaluation=last_eval,
                        retry_count=retry_count,
                    )

                if evaluation.passed:
                    result = MissionResult(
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
                    return finalize_mission_telemetry(
                        self._telemetry,
                        orchestrator=orch,
                        mission_input=mission_input,
                        result=result,
                    )

                last_eval = evaluation
                feedback = "; ".join(evaluation.errors)
                if attempt < self._max_retries:
                    self._telemetry.record_retry(orchestrator=orch)

            return self._finish_degraded(
                mission_input,
                feedback or "Maximum retries exhausted",
                budgeted,
                solar_report=solar_report,
                orbital_report=orbital_report,
                last_evaluation=last_eval,
                retry_count=self._max_retries - 1,
            )
