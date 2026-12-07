from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx
import pytest
import redis

from agents.models import LLMResponse, MissionInput
from engines.orbital import propagate_omm
from engines.risk_engine import assess_space_weather_risk
from harness.base import BaseOrchestrator
from harness.orchestrator_custom import CustomOrchestrator
from harness.orchestrator_langgraph import LangGraphOrchestrator
from ingestion.donki import DonkiClient, DonkiEvents


class _ChaosRedis:
    """In-memory Redis stand-in for deterministic chaos fault-injection tests."""

    def __init__(self) -> None:
        self.store: dict[str, tuple[int, str]] = {}

    def get(self, key: str) -> str | None:
        entry = self.store.get(key)
        return None if entry is None else entry[1]

    def setex(self, key: str, ttl: int, value: str) -> bool:
        self.store[key] = (ttl, value)
        return True


class _ChaosFakeLLMClient:
    """Deterministic fake LLM routing by agent prompt for chaos scenarios."""

    def __init__(
        self,
        *,
        flight_responses: list[str] | None = None,
        judge_score: float = 0.92,
    ) -> None:
        self.flight_responses = list(flight_responses or [])
        self.judge_score = judge_score
        self.judge_calls = 0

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
        if role == "Solar Analyst":
            return LLMResponse(
                text=json.dumps(
                    {
                        "agent_name": "Solar Analyst",
                        "summary": "Analyzed space weather events.",
                        "key_findings": ["Solar activity assessed"],
                        "cited_event_ids": [],
                        "data_status": "NOMINAL",
                        "confidence": 0.9,
                    }
                ),
                input_tokens=100,
                output_tokens=40,
            )
        if role == "Orbital Analyst":
            is_stale = '"is_stale":true' in user_prompt or '"is_stale": true' in user_prompt
            return LLMResponse(
                text=json.dumps(
                    {
                        "agent_name": "Orbital Analyst",
                        "summary": "Assessed orbital regime.",
                        "key_findings": ["Orbital drag/radiation checked"],
                        "cited_event_ids": [],
                        "data_status": "INSUFFICIENT_DATA" if is_stale else "NOMINAL",
                        "confidence": 0.3 if is_stale else 0.88,
                    }
                ),
                input_tokens=110,
                output_tokens=40,
            )
        if role == "Flight Director":
            text = (
                self.flight_responses.pop(0)
                if self.flight_responses
                else json.dumps(
                    {
                        "risk_level": "HIGH",
                        "evidence": [],
                        "confidence": 0.85,
                        "recommendation": "CAUTION",
                        "rationale": "Default chaos response.",
                    }
                )
            )
            return LLMResponse(text=text, input_tokens=140, output_tokens=50)
        if role == "Mission Safety Judge":
            self.judge_calls += 1
            return LLMResponse(
                text=json.dumps({"score": self.judge_score, "reason": "Verified."}),
                input_tokens=70,
                output_tokens=15,
            )
        raise AssertionError(f"Unexpected role: {role}")


def _iss_omm(*, hours_old: float = 2.0) -> dict[str, Any]:
    epoch = (datetime.now(UTC) - timedelta(hours=hours_old)).strftime("%Y-%m-%dT%H:%M:%S.%f")
    return {
        "OBJECT_NAME": "ISS (ZARYA)",
        "OBJECT_ID": "1998-067A",
        "EPOCH": epoch,
        "MEAN_MOTION": 15.495,
        "ECCENTRICITY": 0.0006,
        "INCLINATION": 51.6416,
        "RA_OF_ASC_NODE": 120.5,
        "ARG_OF_PERICENTER": 45.2,
        "MEAN_ANOMALY": 314.9,
        "EPHEMERIS_TYPE": 0,
        "CLASSIFICATION_TYPE": "U",
        "NORAD_CAT_ID": 25544,
        "ELEMENT_SET_NO": 999,
        "REV_AT_EPOCH": 48500,
        "BSTAR": 0.00012,
        "MEAN_MOTION_DOT": 0.00008,
        "MEAN_MOTION_DDOT": 0.0,
    }


@pytest.mark.parametrize("orchestrator_cls", [CustomOrchestrator, LangGraphOrchestrator])
async def test_chaos_api_503_outage_backoff_and_redis_cache_fallback(
    orchestrator_cls: type[BaseOrchestrator],
) -> None:
    attempts = 0
    delays: list[float] = []
    redis_cache = _ChaosRedis()

    def transient_503_then_ok(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            return httpx.Response(503, text="NASA DONKI temporary outage")
        if request.url.path.endswith("/FLR"):
            return httpx.Response(
                200,
                json=[
                    {
                        "flrID": "2026-12-04T10:00:00-FLR-001",
                        "beginTime": "2026-12-04T10:00Z",
                        "classType": "M4.0",
                    }
                ],
            )
        return httpx.Response(200, json=[])

    typed_redis: redis.Redis = redis_cache  # type: ignore[assignment]
    recovering_client = DonkiClient(
        http_client=httpx.Client(transport=httpx.MockTransport(transient_503_then_ok)),
        redis_client=typed_redis,
        max_retries=3,
        base_delay=0.5,
        sleep_fn=delays.append,
    )
    events = recovering_client.fetch_all(
        start_date=date(2026, 12, 1),
        end_date=date(2026, 12, 4),
    )
    assert delays == [0.5, 1.0]
    assert len(events.flares) == 1

    # Persistent 503 outage falls back cleanly to the populated Redis cache
    def total_outage(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="NASA DONKI down")

    outage_client = DonkiClient(
        http_client=httpx.Client(transport=httpx.MockTransport(total_outage)),
        redis_client=typed_redis,
    )
    cached_events = outage_client.fetch_all(
        start_date=date(2026, 12, 1),
        end_date=date(2026, 12, 4),
    )
    assert cached_events == events

    orbital_state = propagate_omm(_iss_omm(hours_old=2.0))
    risk_evidence = assess_space_weather_risk(orbital_state, cached_events)
    mission_input = MissionInput(
        mission_id="chaos-503-recovery",
        orbital_state=orbital_state,
        donki_events=cached_events,
        risk_evidence=risk_evidence,
        execution_mode="REAL_DATA",
    )
    fd_resp = json.dumps(
        {
            "risk_level": risk_evidence.overall_risk_level,
            "evidence": risk_evidence.active_event_ids,
            "confidence": 0.85,
            "recommendation": "CAUTION",
            "rationale": "Evaluated from cached DONKI payload during upstream 503.",
        }
    )
    result = await orchestrator_cls(  # type: ignore[call-arg]
        _ChaosFakeLLMClient(flight_responses=[fd_resp])
    ).run_mission(mission_input)
    assert result.evaluation.passed is True
    assert result.degraded is False


@pytest.mark.parametrize("orchestrator_cls", [CustomOrchestrator, LangGraphOrchestrator])
async def test_chaos_stale_orbital_elements_over_72h_insufficient_data(
    orchestrator_cls: type[BaseOrchestrator],
) -> None:
    orbital_state = propagate_omm(_iss_omm(hours_old=96.0))
    assert orbital_state.is_stale is True

    events = DonkiEvents()
    risk_evidence = assess_space_weather_risk(orbital_state, events)
    assert risk_evidence.is_stale_ephemeris is True

    mission_input = MissionInput(
        mission_id="chaos-stale-omm",
        orbital_state=orbital_state,
        donki_events=events,
        risk_evidence=risk_evidence,
        execution_mode="REAL_DATA",
    )
    fd_resp = json.dumps(
        {
            "risk_level": risk_evidence.overall_risk_level,
            "evidence": [],
            "confidence": 0.9,
            "recommendation": "INSUFFICIENT_DATA",
            "rationale": "OMM epoch is >72h stale; cannot certify orbital position.",
        }
    )
    result = await orchestrator_cls(  # type: ignore[call-arg]
        _ChaosFakeLLMClient(flight_responses=[fd_resp])
    ).run_mission(mission_input)
    assert result.assessment.recommendation == "INSUFFICIENT_DATA"
    assert result.evaluation.passed is True


@pytest.mark.parametrize("orchestrator_cls", [CustomOrchestrator, LangGraphOrchestrator])
async def test_chaos_malformed_json_and_hallucinated_event_id_recovery_and_degrade(
    orchestrator_cls: type[BaseOrchestrator],
) -> None:
    orbital_state = propagate_omm(_iss_omm(hours_old=2.0))
    events = DonkiEvents.model_validate(
        {"flares": [{"flrID": "REAL-FLR-1", "beginTime": "2026-12-04T10:00Z", "classType": "M3.0"}]}
    )
    risk_evidence = assess_space_weather_risk(orbital_state, events)
    mission_input = MissionInput(
        mission_id="chaos-malformed-hallucination",
        orbital_state=orbital_state,
        donki_events=events,
        risk_evidence=risk_evidence,
        execution_mode="SIMULATION",
    )

    hallucinated = json.dumps(
        {
            "risk_level": "MODERATE",
            "evidence": ["FAKE-EVENT-999"],
            "confidence": 0.8,
            "recommendation": "CAUTION",
            "rationale": "Fabricated ID.",
        }
    )
    recovered = json.dumps(
        {
            "risk_level": "MODERATE",
            "evidence": ["REAL-FLR-1"],
            "confidence": 0.86,
            "recommendation": "CAUTION",
            "rationale": "Recovered on attempt 3 with verified ID.",
        }
    )

    recover_llm = _ChaosFakeLLMClient(flight_responses=["{broken json", hallucinated, recovered])
    ok_res = await orchestrator_cls(recover_llm, max_retries=3).run_mission(mission_input)  # type: ignore[call-arg]
    assert ok_res.degraded is False
    assert ok_res.retry_count == 2
    assert ok_res.evaluation.passed is True
    assert recover_llm.judge_calls == 1

    fail_llm = _ChaosFakeLLMClient(
        flight_responses=["{broken json", hallucinated, hallucinated]
    )
    fail_res = await orchestrator_cls(fail_llm, max_retries=3).run_mission(mission_input)  # type: ignore[call-arg]
    assert fail_res.degraded is True
    assert fail_res.assessment.recommendation == "INSUFFICIENT_DATA"
    assert fail_res.evaluation.layer2_evidence_valid is False
    assert fail_res.evaluation.judge_skipped is True
    assert fail_llm.judge_calls == 0


@pytest.mark.parametrize("orchestrator_cls", [CustomOrchestrator, LangGraphOrchestrator])
async def test_chaos_synthetic_x20_extreme_storm_simulation(
    orchestrator_cls: type[BaseOrchestrator],
) -> None:
    orbital_state = propagate_omm(_iss_omm(hours_old=1.0))
    extreme_events = DonkiEvents.model_validate(
        {
            "flares": [
                {
                    "flrID": "SIM-X20-FLR",
                    "beginTime": "2026-12-04T15:00Z",
                    "classType": "X20.0",
                }
            ],
            "cmes": [
                {
                    "activityID": "SIM-X20-CME",
                    "startTime": "2026-12-04T15:10Z",
                    "cmeAnalyses": [{"speed": 2200.0, "isMostAccurate": True}],
                }
            ],
            "seps": [{"sepID": "SIM-X20-SEP", "eventTime": "2026-12-04T15:20Z"}],
            "gsts": [
                {
                    "gstID": "SIM-X20-GST",
                    "startTime": "2026-12-04T15:30Z",
                    "allKpIndex": [{"kpIndex": 9.0}],
                }
            ],
        }
    )
    risk_evidence = assess_space_weather_risk(orbital_state, extreme_events)
    assert risk_evidence.overall_risk_level == "SEVERE"
    assert {h.category for h in risk_evidence.hazards} == {
        "ATMOSPHERIC_DRAG",
        "RADIATION_SEU",
        "RADIO_BLACKOUT",
    }

    mission_input = MissionInput(
        mission_id="chaos-sim-x20-storm",
        orbital_state=orbital_state,
        donki_events=extreme_events,
        risk_evidence=risk_evidence,
        execution_mode="SIMULATION",
    )
    fd_resp = json.dumps(
        {
            "risk_level": "SEVERE",
            "evidence": ["SIM-X20-FLR", "SIM-X20-CME", "SIM-X20-SEP", "SIM-X20-GST"],
            "confidence": 0.96,
            "recommendation": "NO_GO",
            "rationale": "Extreme X20 flare, Kp 9.0 geomagnetic storm, and SEP event in LEO.",
        }
    )
    result = await orchestrator_cls(  # type: ignore[call-arg]
        _ChaosFakeLLMClient(flight_responses=[fd_resp], judge_score=0.98)
    ).run_mission(mission_input)

    assert result.execution_mode == "SIMULATION"
    assert result.degraded is False
    assert result.assessment.risk_level == "SEVERE"
    assert result.assessment.recommendation == "NO_GO"
    assert result.evaluation.passed is True
