from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from agents.llm import OpenAICompatibleLLMClient
from agents.models import LLMResponse, MissionAssessment, MissionInput
from engines.orbital import OrbitalState
from engines.risk_engine import assess_space_weather_risk
from harness.evaluator import evaluate_assessment
from harness.orchestrator_custom import CustomOrchestrator
from ingestion.donki import DonkiEvents


class _FakeLLMClient:
    """Deterministic async fake LLMClient routing responses by agent role."""

    def __init__(
        self,
        *,
        flight_responses: list[str] | None = None,
        judge_score: float = 0.92,
        delay_by_role: dict[str, float] | None = None,
    ) -> None:
        self.flight_responses = list(flight_responses or [])
        self.judge_score = judge_score
        self.delay_by_role = delay_by_role or {}
        self.calls_by_role: dict[str, int] = {}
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
        self.calls_by_role[role] = self.calls_by_role.get(role, 0) + 1
        self.prompts_by_role.setdefault(role, []).append(user_prompt)

        delay = self.delay_by_role.get(role, 0.0)
        if delay > 0:
            await asyncio.sleep(delay)

        if role == "Solar Analyst":
            payload = {
                "agent_name": "Solar Analyst",
                "summary": "Detected M5.0 flare and Kp 7.0 storm.",
                "key_findings": ["M5.0 solar flare", "Kp 7.0 geomagnetic storm"],
                "cited_event_ids": ["FLR-1", "GST-1"],
                "data_status": "NOMINAL",
                "confidence": 0.9,
            }
            return LLMResponse(text=json.dumps(payload), input_tokens=100, output_tokens=50)

        if role == "Orbital Analyst":
            is_stale = '"is_stale":true' in user_prompt or '"is_stale": true' in user_prompt
            payload = {
                "agent_name": "Orbital Analyst",
                "summary": "ISS in LEO at 410 km.",
                "key_findings": ["LEO drag elevated"],
                "cited_event_ids": ["GST-1"],
                "data_status": "INSUFFICIENT_DATA" if is_stale else "NOMINAL",
                "confidence": 0.4 if is_stale else 0.88,
            }
            return LLMResponse(text=json.dumps(payload), input_tokens=110, output_tokens=45)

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
                text=json.dumps({"score": self.judge_score, "reason": "Aligned with evidence."}),
                input_tokens=80,
                output_tokens=20,
            )

        raise AssertionError(f"Unexpected role: {role}")


def _make_mission_input(*, is_stale: bool = False) -> MissionInput:
    now = datetime(2026, 12, 4, 10, 0, tzinfo=UTC)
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
            "flares": [{"flrID": "FLR-1", "beginTime": "2026-12-04T08:00Z", "classType": "M5.0"}],
            "gsts": [
                {
                    "gstID": "GST-1",
                    "startTime": "2026-12-04T09:00Z",
                    "allKpIndex": [{"kpIndex": 7.0}],
                }
            ],
        }
    )
    risk_evidence = assess_space_weather_risk(orbital_state, events)
    return MissionInput(
        mission_id="mission-iss-001",
        orbital_state=orbital_state,
        donki_events=events,
        risk_evidence=risk_evidence,
        execution_mode="SIMULATION",
    )


async def test_nominal_end_to_end_mission_pass() -> None:
    fake_llm = _FakeLLMClient()
    orchestrator = CustomOrchestrator(fake_llm)
    mission_input = _make_mission_input(is_stale=False)

    result = await orchestrator.run_mission(mission_input)

    assert result.degraded is False
    assert result.evaluation.passed is True
    assert result.evaluation.layer1_schema_valid is True
    assert result.evaluation.layer2_evidence_valid is True
    assert result.evaluation.judge_skipped is False
    assert result.evaluation.semantic_score == pytest.approx(0.92)
    assert result.assessment.recommendation == "CAUTION"
    assert result.retry_count == 0
    assert result.llm_call_count == 4
    assert result.token_usage.input_tokens == 100 + 110 + 150 + 80
    assert result.token_usage.output_tokens == 50 + 45 + 60 + 20


async def test_stale_ephemeris_results_in_insufficient_data() -> None:
    stale_assessment = json.dumps(
        {
            "risk_level": "SEVERE",
            "evidence": ["FLR-1", "GST-1"],
            "confidence": 0.9,
            "recommendation": "INSUFFICIENT_DATA",
            "rationale": "Ephemeris is >72h stale; orbital position unreliable.",
        }
    )
    fake_llm = _FakeLLMClient(flight_responses=[stale_assessment])
    orchestrator = CustomOrchestrator(fake_llm)

    result = await orchestrator.run_mission(_make_mission_input(is_stale=True))

    assert result.evaluation.passed is True
    assert result.assessment.recommendation == "INSUFFICIENT_DATA"


async def test_malformed_json_and_markdown_fenced_retry_succeeds_on_attempt_2() -> None:
    fenced_valid = (
        "```json\n"
        + json.dumps(
            {
                "risk_level": "HIGH",
                "evidence": ["GST-1"],
                "confidence": 0.82,
                "recommendation": "CAUTION",
                "rationale": "Recovered on attempt 2.",
            }
        )
        + "\n```"
    )
    fake_llm = _FakeLLMClient(flight_responses=["{not valid json", fenced_valid])
    orchestrator = CustomOrchestrator(fake_llm, max_retries=3)

    result = await orchestrator.run_mission(_make_mission_input())

    assert result.degraded is False
    assert result.evaluation.passed is True
    assert result.retry_count == 1
    assert result.assessment.rationale == "Recovered on attempt 2."
    assert fake_llm.calls_by_role["Flight Director"] == 2
    second_prompt = fake_llm.prompts_by_role["Flight Director"][1]
    assert "Previous attempt failed validation" in second_prompt
    assert "Layer 1 schema validation failed" in second_prompt


async def test_hallucinated_event_id_caught_by_layer2_skips_layer3() -> None:
    fake_llm = _FakeLLMClient()
    mission_input = _make_mission_input()
    hallucinated = MissionAssessment(
        risk_level="HIGH",
        evidence=["FLR-1", "2026-FAKE-FLR-999"],
        confidence=0.9,
        recommendation="CAUTION",
        rationale="Cites fabricated event ID.",
    )

    evaluation = await evaluate_assessment(hallucinated, mission_input.risk_evidence, fake_llm)

    assert evaluation.layer1_schema_valid is True
    assert evaluation.layer2_evidence_valid is False
    assert evaluation.unsupported_claims == ["2026-FAKE-FLR-999"]
    assert evaluation.judge_skipped is True
    assert evaluation.semantic_score is None
    assert evaluation.passed is False
    assert fake_llm.calls_by_role.get("Mission Safety Judge", 0) == 0


async def test_hallucination_exhausting_retries_degrades_and_skips_judge() -> None:
    bad_json = json.dumps(
        {
            "risk_level": "HIGH",
            "evidence": ["FAKE-ID-1"],
            "confidence": 0.9,
            "recommendation": "NO_GO",
            "rationale": "Fabricated ID.",
        }
    )
    fake_llm = _FakeLLMClient(flight_responses=[bad_json, bad_json, bad_json])
    orchestrator = CustomOrchestrator(fake_llm, max_retries=3)

    result = await orchestrator.run_mission(_make_mission_input())

    assert result.degraded is True
    assert result.assessment.recommendation == "INSUFFICIENT_DATA"
    assert result.evaluation.layer2_evidence_valid is False
    assert result.evaluation.judge_skipped is True
    assert fake_llm.calls_by_role["Flight Director"] == 3
    assert fake_llm.calls_by_role.get("Mission Safety Judge", 0) == 0


async def test_per_agent_timeout_and_max_llm_budget_enforcement() -> None:
    slow_llm = _FakeLLMClient(delay_by_role={"Solar Analyst": 0.2})
    timeout_orch = CustomOrchestrator(slow_llm, agent_timeout_seconds=0.02)
    timeout_result = await timeout_orch.run_mission(_make_mission_input())

    assert timeout_result.degraded is True
    assert timeout_result.assessment.recommendation == "INSUFFICIENT_DATA"

    budget_llm = _FakeLLMClient()
    budget_orch = CustomOrchestrator(budget_llm, max_llm_calls=3)
    budget_result = await budget_orch.run_mission(_make_mission_input())

    assert budget_result.degraded is True
    assert budget_result.assessment.recommendation == "INSUFFICIENT_DATA"
    assert budget_result.llm_call_count <= 3
    assert budget_llm.calls_by_role.get("Mission Safety Judge", 0) == 0


async def test_evaluator_semantic_threshold_failure() -> None:
    fake_llm = _FakeLLMClient(judge_score=0.45)
    mission_input = _make_mission_input()
    assessment = MissionAssessment(
        risk_level="LOW",
        evidence=["FLR-1"],
        confidence=0.8,
        recommendation="GO",
        rationale="Contradicts deterministic SEVERE rating.",
    )

    evaluation = await evaluate_assessment(
        assessment,
        mission_input.risk_evidence,
        fake_llm,
        semantic_threshold=0.7,
    )

    assert evaluation.layer1_schema_valid is True
    assert evaluation.layer2_evidence_valid is True
    assert evaluation.judge_skipped is False
    assert evaluation.semantic_score == pytest.approx(0.45)
    assert evaluation.passed is False


async def test_openai_compatible_llm_client_env_and_fences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(ValueError, match="LLM_BASE_URL"):
        OpenAICompatibleLLMClient()

    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-secret-key")
    monkeypatch.setenv("LLM_MODEL", "gpt-test")

    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '```json\n{"ok": true}\n```'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as async_http:
        client = OpenAICompatibleLLMClient(http_client=async_http)
        resp = await client.complete("sys", "usr", json_mode=True)

    assert captured["url"] == "https://llm.example.test/v1/chat/completions"
    assert captured["auth"] == "Bearer test-secret-key"
    assert resp.text == '{"ok": true}'
    assert resp.input_tokens == 12
    assert resp.output_tokens == 5


async def test_token_and_call_accounting_across_layer2_retry_and_judge() -> None:
    hallucinated = json.dumps(
        {
            "risk_level": "HIGH",
            "evidence": ["FAKE-999"],
            "confidence": 0.9,
            "recommendation": "CAUTION",
            "rationale": "Hallucinated ID on attempt 1.",
        }
    )
    valid = json.dumps(
        {
            "risk_level": "SEVERE",
            "evidence": ["FLR-1", "GST-1"],
            "confidence": 0.88,
            "recommendation": "NO_GO",
            "rationale": "Valid IDs on attempt 2.",
        }
    )
    fake_llm = _FakeLLMClient(flight_responses=[hallucinated, valid])
    orchestrator = CustomOrchestrator(fake_llm, max_retries=3)

    result = await orchestrator.run_mission(_make_mission_input())

    # Calls: Solar (1) + Orbital (1) + FD attempt 1 (1, L2 fail) + FD attempt 2 (1) + Judge (1) = 5
    assert result.degraded is False
    assert result.retry_count == 1
    assert result.llm_call_count == 5
    assert result.token_usage.input_tokens == 100 + 110 + 150 + 150 + 80
    assert result.token_usage.output_tokens == 50 + 45 + 60 + 60 + 20


async def test_evaluator_insufficient_data_with_empty_evidence_passes_layer2_and_runs_judge() -> (
    None
):
    fake_llm = _FakeLLMClient(judge_score=0.95)
    mission_input = _make_mission_input(is_stale=True)
    assert mission_input.risk_evidence.active_event_ids  # Non-empty active events

    assessment = MissionAssessment(
        risk_level="SEVERE",
        evidence=[],
        confidence=0.2,
        recommendation="INSUFFICIENT_DATA",
        rationale="Ephemeris stale (>72h); withholding event-specific orbital claims.",
    )

    evaluation = await evaluate_assessment(assessment, mission_input.risk_evidence, fake_llm)

    assert evaluation.layer1_schema_valid is True
    assert evaluation.layer2_evidence_valid is True
    assert evaluation.unsupported_claims == []
    assert evaluation.judge_skipped is False
    assert evaluation.semantic_score == pytest.approx(0.95)
    assert evaluation.passed is True
    assert fake_llm.calls_by_role.get("Mission Safety Judge") == 1


async def test_openai_compatible_llm_client_503_retry_recovery_and_outage_degrade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-secret-key")
    monkeypatch.setenv("LLM_MODEL", "gpt-test")

    attempts = 0
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    def recover_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, text="upstream overloaded")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"status": "ok"}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(recover_handler)) as async_http:
        client = OpenAICompatibleLLMClient(
            http_client=async_http,
            max_attempts=3,
            base_delay=0.5,
            sleep_fn=fake_sleep,
        )
        resp = await client.complete("sys", "usr", json_mode=True)

    assert attempts == 3
    assert delays == [0.5, 1.0]
    assert resp.text == '{"status": "ok"}'

    # Persistent 503 outage degrades cleanly in CustomOrchestrator without crashing
    def outage_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="upstream down")

    async with httpx.AsyncClient(transport=httpx.MockTransport(outage_handler)) as outage_http:
        outage_client = OpenAICompatibleLLMClient(
            http_client=outage_http,
            max_attempts=3,
            base_delay=0.1,
            sleep_fn=fake_sleep,
        )
        result = await CustomOrchestrator(outage_client).run_mission(_make_mission_input())

    assert result.degraded is True
    assert result.assessment.recommendation == "INSUFFICIENT_DATA"
    assert "HTTPStatusError" in result.assessment.rationale
