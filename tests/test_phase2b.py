from __future__ import annotations

import ast
import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agents.models import LLMResponse, MissionInput
from cli import create_orchestrator, parse_args, run_cli_mission
from engines.orbital import OrbitalState
from engines.risk_engine import assess_space_weather_risk
from harness.base import BaseOrchestrator
from harness.orchestrator_custom import CustomOrchestrator
from harness.orchestrator_langgraph import LangGraphOrchestrator
from ingestion.donki import DonkiEvents


class _ParityFakeLLMClient:
    """Deterministic fake LLMClient shared across orchestrator parity tests."""

    def __init__(
        self,
        *,
        flight_responses: list[str] | None = None,
        judge_score: float = 0.91,
        delay_by_role: dict[str, float] | None = None,
    ) -> None:
        self.flight_responses = list(flight_responses or [])
        self.judge_score = judge_score
        self.delay_by_role = delay_by_role or {}
        self.prompts_by_role: dict[str, list[str]] = {}

    def _role_for(self, system_prompt: str) -> str:
        if "Mission Safety Judge" in system_prompt:
            return "Mission Safety Judge"
        for role in ("Flight Director", "Solar Analyst", "Orbital Analyst"):
            if f"You are the {role}" in system_prompt:
                return role
        return "Unknown"

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = True,
    ) -> LLMResponse:
        role = self._role_for(system_prompt)
        self.prompts_by_role.setdefault(role, []).append(user_prompt)

        delay = self.delay_by_role.get(role, 0.0)
        if delay > 0:
            await asyncio.sleep(delay)

        if role == "Solar Analyst":
            return LLMResponse(
                text=json.dumps(
                    {
                        "agent_name": "Solar Analyst",
                        "summary": "Detected M5.0 flare and Kp 7.0 storm.",
                        "key_findings": ["M5.0 solar flare", "Kp 7.0 storm"],
                        "cited_event_ids": ["FLR-1", "GST-1"],
                        "data_status": "NOMINAL",
                        "confidence": 0.9,
                    }
                ),
                input_tokens=100,
                output_tokens=50,
            )

        if role == "Orbital Analyst":
            is_stale = '"is_stale":true' in user_prompt or '"is_stale": true' in user_prompt
            return LLMResponse(
                text=json.dumps(
                    {
                        "agent_name": "Orbital Analyst",
                        "summary": "ISS in LEO at 410 km.",
                        "key_findings": ["LEO drag elevated"],
                        "cited_event_ids": ["GST-1"],
                        "data_status": "INSUFFICIENT_DATA" if is_stale else "NOMINAL",
                        "confidence": 0.4 if is_stale else 0.88,
                    }
                ),
                input_tokens=110,
                output_tokens=45,
            )

        if role == "Flight Director":
            if self.flight_responses:
                text = self.flight_responses.pop(0)
            else:
                text = json.dumps(
                    {
                        "risk_level": "HIGH",
                        "evidence": ["FLR-1", "GST-1"],
                        "confidence": 0.85,
                        "recommendation": "CAUTION",
                        "rationale": "Elevated LEO drag and HF degradation.",
                    }
                )
            return LLMResponse(text=text, input_tokens=150, output_tokens=60)

        if role == "Mission Safety Judge":
            return LLMResponse(
                text=json.dumps({"score": self.judge_score, "reason": "Aligned."}),
                input_tokens=80,
                output_tokens=20,
            )

        raise AssertionError(f"Unexpected role: {role}")


def _make_mission_input(*, is_stale: bool = False) -> MissionInput:
    now = datetime(2026, 12, 4, 14, 0, tzinfo=UTC)
    epoch = now - timedelta(hours=80 if is_stale else 4)
    orbital_state = OrbitalState(
        norad_cat_id=25544,
        object_name="ISS (ZARYA)",
        timestamp=now,
        epoch=epoch,
        epoch_age_hours=80.0 if is_stale else 4.0,
        is_stale=is_stale,
        latitude_deg=25.0,
        longitude_deg=-80.0,
        altitude_km=410.0,
        inclination_deg=51.64,
    )
    events = DonkiEvents.model_validate(
        {
            "flares": [{"flrID": "FLR-1", "beginTime": "2026-12-04T12:00Z", "classType": "M5.0"}],
            "gsts": [
                {
                    "gstID": "GST-1",
                    "startTime": "2026-12-04T13:00Z",
                    "allKpIndex": [{"kpIndex": 7.0}],
                }
            ],
        }
    )
    return MissionInput(
        mission_id="mission-iss-parity",
        orbital_state=orbital_state,
        donki_events=events,
        risk_evidence=assess_space_weather_risk(orbital_state, events),
        execution_mode="REPLAY",
    )


@pytest.mark.parametrize("orchestrator_cls", [CustomOrchestrator, LangGraphOrchestrator])
async def test_parity_nominal_mission_pass(
    orchestrator_cls: type[BaseOrchestrator],
) -> None:
    llm = _ParityFakeLLMClient()
    orchestrator = orchestrator_cls(llm)  # type: ignore[call-arg]

    result = await orchestrator.run_mission(_make_mission_input())

    assert result.degraded is False
    assert result.evaluation.passed is True
    assert result.assessment.recommendation == "CAUTION"
    assert result.retry_count == 0
    assert result.llm_call_count == 4
    assert result.token_usage.input_tokens == 440
    assert result.token_usage.output_tokens == 175


@pytest.mark.parametrize("orchestrator_cls", [CustomOrchestrator, LangGraphOrchestrator])
async def test_parity_stale_ephemeris_insufficient_data(
    orchestrator_cls: type[BaseOrchestrator],
) -> None:
    stale_response = json.dumps(
        {
            "risk_level": "SEVERE",
            "evidence": ["FLR-1", "GST-1"],
            "confidence": 0.9,
            "recommendation": "INSUFFICIENT_DATA",
            "rationale": "Ephemeris is >72h stale.",
        }
    )
    llm = _ParityFakeLLMClient(flight_responses=[stale_response])
    orchestrator = orchestrator_cls(llm)  # type: ignore[call-arg]

    result = await orchestrator.run_mission(_make_mission_input(is_stale=True))

    assert result.degraded is False
    assert result.evaluation.passed is True
    assert result.assessment.recommendation == "INSUFFICIENT_DATA"
    assert result.llm_call_count == 4
    assert result.token_usage.input_tokens == 440
    assert result.token_usage.output_tokens == 175


@pytest.mark.parametrize("orchestrator_cls", [CustomOrchestrator, LangGraphOrchestrator])
async def test_parity_layer2_hallucination_retry_and_recovery(
    orchestrator_cls: type[BaseOrchestrator],
) -> None:
    hallucinated = json.dumps(
        {
            "risk_level": "HIGH",
            "evidence": ["FAKE-NASA-999"],
            "confidence": 0.9,
            "recommendation": "CAUTION",
            "rationale": "Hallucinated ID on attempt 1.",
        }
    )
    recovered = json.dumps(
        {
            "risk_level": "SEVERE",
            "evidence": ["FLR-1", "GST-1"],
            "confidence": 0.87,
            "recommendation": "NO_GO",
            "rationale": "Corrected evidence IDs on attempt 2.",
        }
    )
    llm = _ParityFakeLLMClient(flight_responses=[hallucinated, recovered])
    orchestrator = orchestrator_cls(llm, max_retries=3)  # type: ignore[call-arg]

    result = await orchestrator.run_mission(_make_mission_input())

    assert result.degraded is False
    assert result.evaluation.passed is True
    assert result.assessment.recommendation == "NO_GO"
    assert result.retry_count == 1
    assert result.llm_call_count == 5
    assert result.token_usage.input_tokens == 590
    assert result.token_usage.output_tokens == 235
    assert "FAKE-NASA-999" in llm.prompts_by_role["Flight Director"][1]


@pytest.mark.parametrize("orchestrator_cls", [CustomOrchestrator, LangGraphOrchestrator])
async def test_parity_timeout_and_budget_exhaustion_degrade(
    orchestrator_cls: type[BaseOrchestrator],
) -> None:
    slow_llm = _ParityFakeLLMClient(delay_by_role={"Flight Director": 0.2})
    timeout_orch = orchestrator_cls(slow_llm, agent_timeout_seconds=0.02)  # type: ignore[call-arg]
    timeout_result = await timeout_orch.run_mission(_make_mission_input())

    assert timeout_result.degraded is True
    assert timeout_result.assessment.recommendation == "INSUFFICIENT_DATA"
    assert "TimeoutError" in timeout_result.assessment.rationale
    assert timeout_result.llm_call_count == 3

    budget_llm = _ParityFakeLLMClient()
    budget_orch = orchestrator_cls(budget_llm, max_llm_calls=3)  # type: ignore[call-arg]
    budget_result = await budget_orch.run_mission(_make_mission_input())

    assert budget_result.degraded is True
    assert budget_result.assessment.recommendation == "INSUFFICIENT_DATA"
    assert budget_result.llm_call_count == 3
    assert budget_result.token_usage.input_tokens == 360
    assert budget_result.token_usage.output_tokens == 155


def test_strict_langgraph_isolation_in_agents_and_evaluator() -> None:
    root = Path(__file__).resolve().parents[1]
    protected_files = [
        *sorted((root / "src" / "agents").glob("*.py")),
        root / "src" / "harness" / "evaluator.py",
    ]
    assert protected_files

    for path in protected_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("langgraph"), (
                        f"Forbidden langgraph import in {path}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("langgraph"), (
                    f"Forbidden langgraph import in {path}: {node.module}"
                )


async def test_cli_parse_args_and_simulation_dispatch() -> None:
    default_args = parse_args([])
    assert default_args.orchestrator == "custom"
    assert default_args.catnr == 25544
    assert default_args.mode == "REAL_DATA"

    assert isinstance(create_orchestrator("custom", _ParityFakeLLMClient()), CustomOrchestrator)
    assert isinstance(
        create_orchestrator("langgraph", _ParityFakeLLMClient()),
        LangGraphOrchestrator,
    )

    sim_args = parse_args(
        ["--orchestrator", "langgraph", "--catnr", "123456", "--mode", "SIMULATION"]
    )
    sim_assessment = json.dumps(
        {
            "risk_level": "HIGH",
            "evidence": ["SIM-FLR-001", "SIM-GST-001"],
            "confidence": 0.85,
            "recommendation": "CAUTION",
            "rationale": "Simulated LEO storm and flare.",
        }
    )
    result = await run_cli_mission(
        sim_args,
        llm=_ParityFakeLLMClient(flight_responses=[sim_assessment]),
    )

    assert result.mission_id.startswith("mission-123456-")
    assert result.execution_mode == "SIMULATION"
    assert result.evaluation.passed is True


async def test_langgraph_reuses_compiled_graph_and_isolates_per_run_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _ParityFakeLLMClient()
    orchestrator = LangGraphOrchestrator(llm)

    def fail_if_recompiled() -> None:
        raise AssertionError("_compile_graph must not be called during run_mission()")

    monkeypatch.setattr(orchestrator, "_compile_graph", fail_if_recompiled)

    first = await orchestrator.run_mission(_make_mission_input())
    second = await orchestrator.run_mission(_make_mission_input())

    assert first.evaluation.passed is True
    assert second.evaluation.passed is True
    assert first.llm_call_count == 4
    assert second.llm_call_count == 4
    assert first.token_usage.input_tokens == 440
    assert second.token_usage.input_tokens == 440
    assert first.token_usage.output_tokens == 175
    assert second.token_usage.output_tokens == 175
