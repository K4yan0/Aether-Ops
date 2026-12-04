from __future__ import annotations

import asyncio
from typing import Any, Literal, TypedDict, cast

import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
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
from harness.base import (
    BaseOrchestrator,
    BudgetedLLMClient,
    BudgetExhaustedError,
    build_degraded_assessment,
    build_degraded_evaluation,
    finalize_mission_telemetry,
)
from harness.evaluator import evaluate_assessment
from telemetry import TelemetryRecorder, mission_log_context, telemetry_logger


class MissionGraphState(TypedDict):
    """Typed LangGraph state matching CustomOrchestrator execution semantics."""

    mission_input: MissionInput
    solar_report: AgentReport | None
    orbital_report: AgentReport | None
    assessment: MissionAssessment | None
    evaluation: EvaluationResult | None
    feedback: str | None
    attempt: int
    degraded: bool
    degraded_reason: str | None


def _get_budgeted_llm(config: RunnableConfig) -> BudgetedLLMClient:
    configurable = config.get("configurable") or {}
    budgeted = configurable.get("budgeted_llm")
    if not isinstance(budgeted, BudgetedLLMClient):
        raise RuntimeError("Missing BudgetedLLMClient in RunnableConfig['configurable']")
    return budgeted


class LangGraphOrchestrator(BaseOrchestrator):
    """LangGraph StateGraph orchestrator wrapping the shared pure async agent functions."""

    orchestrator_name = "langgraph"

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
        self._graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        timeout = self._agent_timeout_seconds
        max_retries = self._max_retries
        threshold = self._semantic_threshold
        telemetry = self._telemetry
        orch = self.orchestrator_name

        async def specialists_node(
            state: MissionGraphState, config: RunnableConfig
        ) -> dict[str, Any]:
            budgeted = _get_budgeted_llm(config)
            mission_input = state["mission_input"]
            try:
                solar_report, orbital_report = await asyncio.gather(
                    telemetry.trace_agent_call(
                        orchestrator=orch,
                        agent="solar_analyst",
                        mission_id=mission_input.mission_id,
                        awaitable=asyncio.wait_for(
                            run_solar_analyst(
                                budgeted,
                                mission_input.donki_events,
                                mission_input.risk_evidence,
                            ),
                            timeout=timeout,
                        ),
                    ),
                    telemetry.trace_agent_call(
                        orchestrator=orch,
                        agent="orbital_analyst",
                        mission_id=mission_input.mission_id,
                        awaitable=asyncio.wait_for(
                            run_orbital_analyst(
                                budgeted,
                                mission_input.orbital_state,
                                mission_input.risk_evidence,
                            ),
                            timeout=timeout,
                        ),
                    ),
                )
            except (TimeoutError, BudgetExhaustedError, ValidationError, httpx.HTTPError) as exc:
                return {
                    "degraded": True,
                    "degraded_reason": f"Specialist stage failed ({type(exc).__name__}): {exc}",
                }
            return {
                "solar_report": solar_report,
                "orbital_report": orbital_report,
            }

        async def flight_director_node(
            state: MissionGraphState, config: RunnableConfig
        ) -> dict[str, Any]:
            budgeted = _get_budgeted_llm(config)
            mission_input = state["mission_input"]
            attempt = state["attempt"] + 1
            solar_report = state["solar_report"]
            orbital_report = state["orbital_report"]
            if solar_report is None or orbital_report is None:
                return {
                    "attempt": attempt,
                    "degraded": True,
                    "degraded_reason": "Missing specialist reports",
                }
            try:
                assessment = await telemetry.trace_agent_call(
                    orchestrator=orch,
                    agent="flight_director",
                    mission_id=mission_input.mission_id,
                    awaitable=asyncio.wait_for(
                        run_flight_director(
                            budgeted,
                            mission_input,
                            solar_report,
                            orbital_report,
                            validation_feedback=state["feedback"],
                        ),
                        timeout=timeout,
                    ),
                )
            except ValidationError as exc:
                layer1_eval = EvaluationResult(
                    layer1_schema_valid=False,
                    layer2_evidence_valid=False,
                    judge_skipped=True,
                    errors=[f"Layer 1 schema validation failed: {exc}"],
                    passed=False,
                )
                return {
                    "attempt": attempt,
                    "assessment": None,
                    "evaluation": layer1_eval,
                    "feedback": "; ".join(layer1_eval.errors),
                }
            except (TimeoutError, BudgetExhaustedError, httpx.HTTPError) as exc:
                return {
                    "attempt": attempt,
                    "degraded": True,
                    "degraded_reason": f"Flight Director aborted ({type(exc).__name__}): {exc}",
                }
            return {
                "attempt": attempt,
                "assessment": assessment,
            }

        async def evaluator_node(
            state: MissionGraphState, config: RunnableConfig
        ) -> dict[str, Any]:
            budgeted = _get_budgeted_llm(config)
            mission_input = state["mission_input"]
            assessment = state["assessment"]
            if assessment is None:
                return {
                    "degraded": True,
                    "degraded_reason": "Missing assessment for evaluation",
                }
            try:
                evaluation = await telemetry.trace_agent_call(
                    orchestrator=orch,
                    agent="evaluator",
                    mission_id=mission_input.mission_id,
                    awaitable=asyncio.wait_for(
                        evaluate_assessment(
                            assessment,
                            mission_input.risk_evidence,
                            budgeted,
                            semantic_threshold=threshold,
                        ),
                        timeout=timeout,
                    ),
                )
            except (TimeoutError, BudgetExhaustedError, httpx.HTTPError) as exc:
                return {
                    "degraded": True,
                    "degraded_reason": f"Evaluator aborted ({type(exc).__name__}): {exc}",
                }
            feedback = None if evaluation.passed else "; ".join(evaluation.errors)
            return {
                "evaluation": evaluation,
                "feedback": feedback,
            }

        def degrade_node(state: MissionGraphState) -> dict[str, Any]:
            reason = state["degraded_reason"] or state["feedback"] or "Maximum retries exhausted"
            telemetry_logger.warning(
                "Mission degraded: %s",
                reason,
                extra={
                    "mission_id": state["mission_input"].mission_id,
                    "orchestrator": orch,
                    "execution_mode": state["mission_input"].execution_mode,
                    "status": "degraded",
                },
            )
            return {
                "degraded": True,
                "degraded_reason": reason,
                "assessment": build_degraded_assessment(state["mission_input"], reason),
                "evaluation": state["evaluation"] or build_degraded_evaluation(reason),
            }

        def route_after_specialists(
            state: MissionGraphState,
        ) -> Literal["degrade", "flight_director"]:
            return "degrade" if state["degraded"] else "flight_director"

        def route_after_flight_director(
            state: MissionGraphState,
        ) -> Literal["degrade", "flight_director", "evaluator"]:
            if state["degraded"]:
                return "degrade"
            if state["assessment"] is None:
                if state["attempt"] < max_retries:
                    telemetry.record_retry(orchestrator=orch)
                    return "flight_director"
                return "degrade"
            return "evaluator"

        def route_after_evaluator(
            state: MissionGraphState,
        ) -> Literal["degrade", "flight_director", "__end__"]:
            if state["degraded"]:
                return "degrade"
            evaluation = state["evaluation"]
            if evaluation is not None and evaluation.passed:
                return "__end__"
            if state["attempt"] < max_retries:
                telemetry.record_retry(orchestrator=orch)
                return "flight_director"
            return "degrade"

        builder = StateGraph(MissionGraphState)
        builder.add_node("specialists", specialists_node)
        builder.add_node("flight_director", flight_director_node)
        builder.add_node("evaluator", evaluator_node)
        builder.add_node("degrade", degrade_node)

        builder.add_edge(START, "specialists")
        builder.add_conditional_edges("specialists", route_after_specialists)
        builder.add_conditional_edges("flight_director", route_after_flight_director)
        builder.add_conditional_edges("evaluator", route_after_evaluator)
        builder.add_edge("degrade", END)

        return builder.compile()

    async def run_mission(self, mission_input: MissionInput) -> MissionResult:
        budgeted = BudgetedLLMClient(self._llm, self._max_llm_calls)
        orch = self.orchestrator_name

        initial_state: MissionGraphState = {
            "mission_input": mission_input,
            "solar_report": None,
            "orbital_report": None,
            "assessment": None,
            "evaluation": None,
            "feedback": None,
            "attempt": 0,
            "degraded": False,
            "degraded_reason": None,
        }
        config = cast(RunnableConfig, {"configurable": {"budgeted_llm": budgeted}})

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
            final_state: MissionGraphState = await self._graph.ainvoke(initial_state, config=config)

            assessment = final_state["assessment"]
            evaluation = final_state["evaluation"]
            if assessment is None or evaluation is None:
                raise RuntimeError("LangGraph execution finished without assessment or evaluation")

            result = MissionResult(
                mission_id=mission_input.mission_id,
                execution_mode=mission_input.execution_mode,
                assessment=assessment,
                evaluation=evaluation,
                solar_report=final_state["solar_report"],
                orbital_report=final_state["orbital_report"],
                retry_count=max(0, final_state["attempt"] - 1),
                llm_call_count=budgeted.calls,
                token_usage=budgeted.usage,
                degraded=final_state["degraded"],
            )
            return finalize_mission_telemetry(
                self._telemetry,
                orchestrator=orch,
                mission_input=mission_input,
                result=result,
            )
