from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agents.models import (
    AgentReport,
    EvaluationResult,
    LLMResponse,
    MissionAssessment,
    MissionResult,
    TokenUsage,
)
from cli import (
    format_benchmark_table,
    generate_mission_id,
    parse_args,
    run_cli_benchmark,
    run_cli_mission,
    run_cli_replay,
)
from engines.orbital import propagate_omm
from engines.risk_engine import assess_space_weather_risk
from harness.orchestrator_custom import CustomOrchestrator
from harness.orchestrator_langgraph import LangGraphOrchestrator
from harness.replay import (
    ReplaySnapshot,
    list_snapshots,
    load_snapshot,
    replay_snapshot,
    save_snapshot,
)
from ingestion.celestrak import OMMRecord
from ingestion.donki import DonkiEvents
from telemetry import FORBIDDEN_METRIC_LABELS, setup_telemetry


class _ReplayFakeLLMClient:
    """Deterministic fake LLM for replay and benchmark tests."""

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
                        "summary": "M5.0 flare and Kp 6.3 storm.",
                        "key_findings": ["M5.0 flare"],
                        "cited_event_ids": ["SIM-FLR-001", "SIM-GST-001"],
                        "data_status": "NOMINAL",
                        "confidence": 0.9,
                    }
                ),
                input_tokens=100,
                output_tokens=45,
            )
        if role == "Orbital Analyst":
            return LLMResponse(
                text=json.dumps(
                    {
                        "agent_name": "Orbital Analyst",
                        "summary": "LEO orbit assessed.",
                        "key_findings": ["Atmospheric drag elevated"],
                        "cited_event_ids": ["SIM-GST-001"],
                        "data_status": "NOMINAL",
                        "confidence": 0.88,
                    }
                ),
                input_tokens=110,
                output_tokens=40,
            )
        if role == "Flight Director":
            return LLMResponse(
                text=json.dumps(
                    {
                        "risk_level": "HIGH",
                        "evidence": ["SIM-FLR-001", "SIM-GST-001"],
                        "confidence": 0.87,
                        "recommendation": "CAUTION",
                        "rationale": "Elevated LEO drag and HF blackout risk.",
                    }
                ),
                input_tokens=150,
                output_tokens=55,
            )
        if role == "Mission Safety Judge":
            return LLMResponse(
                text=json.dumps({"score": 0.94, "reason": "Consistent with evidence."}),
                input_tokens=80,
                output_tokens=20,
            )
        raise AssertionError(f"Unexpected role: {role}")


def _build_snapshot(mission_id: str = "mission-25544-20261204T160000Z-ab12") -> ReplaySnapshot:
    now = datetime(2026, 12, 4, 16, 0, tzinfo=UTC)
    omm = OMMRecord.model_validate(
        {
            "OBJECT_NAME": "ISS (ZARYA)",
            "OBJECT_ID": "1998-067A",
            "EPOCH": (now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S.%f"),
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
    )
    events = DonkiEvents.model_validate(
        {
            "flares": [
                {"flrID": "SIM-FLR-001", "beginTime": "2026-12-04T15:00Z", "classType": "M5.0"}
            ],
            "gsts": [
                {
                    "gstID": "SIM-GST-001",
                    "startTime": "2026-12-04T15:30Z",
                    "allKpIndex": [{"kpIndex": 6.3}],
                }
            ],
        }
    )
    orbital_state = propagate_omm(omm, at_time=now)
    risk_evidence = assess_space_weather_risk(orbital_state, events)
    result = MissionResult(
        mission_id=mission_id,
        execution_mode="REAL_DATA",
        assessment=MissionAssessment(
            risk_level="HIGH",
            evidence=["SIM-FLR-001", "SIM-GST-001"],
            confidence=0.87,
            recommendation="CAUTION",
            rationale="Frozen baseline result.",
        ),
        evaluation=EvaluationResult(
            layer1_schema_valid=True,
            layer2_evidence_valid=True,
            semantic_score=0.94,
            judge_skipped=False,
            passed=True,
        ),
        solar_report=AgentReport(
            agent_name="Solar Analyst",
            summary="M5.0 flare.",
            cited_event_ids=["SIM-FLR-001"],
            confidence=0.9,
        ),
        orbital_report=AgentReport(
            agent_name="Orbital Analyst",
            summary="LEO orbit.",
            cited_event_ids=["SIM-GST-001"],
            confidence=0.88,
        ),
        retry_count=0,
        llm_call_count=4,
        token_usage=TokenUsage(input_tokens=440, output_tokens=160),
        degraded=False,
    )
    return ReplaySnapshot(
        mission_id=mission_id,
        execution_mode="REAL_DATA",
        model_metadata={"llm_model": "gpt-test", "llm_base_url": "https://llm.example.test/v1"},
        omm_record=omm,
        donki_events=events,
        orbital_state=orbital_state,
        risk_evidence=risk_evidence,
        result=result,
    )


async def test_replay_snapshot_round_trip_and_replay_mode(tmp_path: Path) -> None:
    snapshot = _build_snapshot()
    saved_path = save_snapshot(snapshot, replay_dir=tmp_path)
    assert saved_path.exists()
    assert list_snapshots(replay_dir=tmp_path) == [snapshot.mission_id]

    loaded = load_snapshot(snapshot.mission_id, replay_dir=tmp_path)
    assert loaded == snapshot

    llm = _ReplayFakeLLMClient()
    custom_res = await replay_snapshot(
        snapshot.mission_id,
        CustomOrchestrator(llm),
        replay_dir=tmp_path,
    )
    lg_res = await replay_snapshot(
        snapshot.mission_id,
        LangGraphOrchestrator(llm),
        replay_dir=tmp_path,
    )

    assert custom_res.execution_mode == "REPLAY"
    assert lg_res.execution_mode == "REPLAY"
    assert custom_res.assessment.recommendation == lg_res.assessment.recommendation == "CAUTION"

    with pytest.raises(ValueError, match="Invalid mission_id"):
        load_snapshot("../evil", replay_dir=tmp_path)


async def test_cli_run_save_replay_and_replay_subcommand(tmp_path: Path) -> None:
    id_a = generate_mission_id(25544)
    id_b = generate_mission_id(25544)
    assert id_a != id_b
    assert id_a.startswith("mission-25544-")

    run_args = parse_args(
        [
            "run",
            "--orchestrator",
            "custom",
            "--catnr",
            "25544",
            "--mode",
            "SIMULATION",
            "--save-replay",
            "--replay-dir",
            str(tmp_path),
        ]
    )
    llm = _ReplayFakeLLMClient()
    run_res = await run_cli_mission(run_args, llm=llm)
    assert run_res.execution_mode == "SIMULATION"
    saved_ids = list_snapshots(replay_dir=tmp_path)
    assert saved_ids == [run_res.mission_id]

    replay_args = parse_args(
        [
            "replay",
            "--mission-id",
            run_res.mission_id,
            "--orchestrator",
            "langgraph",
            "--replay-dir",
            str(tmp_path),
        ]
    )
    replay_res = await run_cli_replay(replay_args, llm=llm)
    assert replay_res.mission_id == run_res.mission_id
    assert replay_res.execution_mode == "REPLAY"
    assert replay_res.evaluation.passed is True


async def test_cli_benchmark_runs_both_orchestrators_with_replay_otel_tags(
    tmp_path: Path,
) -> None:
    snapshot = _build_snapshot()
    save_snapshot(snapshot, replay_dir=tmp_path)

    span_exporter = InMemorySpanExporter()
    metric_reader = InMemoryMetricReader()
    telemetry = setup_telemetry(
        span_exporter=span_exporter,
        metric_reader=metric_reader,
        enable_otlp=False,
        set_global_providers=False,
    )
    try:
        bench_args = parse_args(
            [
                "benchmark",
                "--mission-id",
                snapshot.mission_id,
                "--replay-dir",
                str(tmp_path),
            ]
        )
        rows = await run_cli_benchmark(
            bench_args,
            llm=_ReplayFakeLLMClient(),
            telemetry=telemetry,
        )
        assert [name for name, _, _ in rows] == ["custom", "langgraph"]
        for _, elapsed_ms, res in rows:
            assert elapsed_ms >= 0.0
            assert res.execution_mode == "REPLAY"
            assert res.evaluation.passed is True
            assert res.llm_call_count == 4
            assert res.token_usage.input_tokens == 440
            assert res.token_usage.output_tokens == 160

        table = format_benchmark_table(rows)
        assert "Orchestrator" in table
        assert "custom" in table
        assert "langgraph" in table
        assert "CAUTION" in table

        metrics_data = metric_reader.get_metrics_data()
        assert metrics_data is not None
        seen_orchestrators: set[object] = set()
        seen_modes: set[object] = set()
        for rm in metrics_data.resource_metrics:
            for sm in rm.scope_metrics:
                for metric in sm.metrics:
                    for dp in metric.data.data_points:
                        attrs = dict(dp.attributes or {})
                        assert not FORBIDDEN_METRIC_LABELS.intersection(attrs)
                        if "orchestrator" in attrs:
                            seen_orchestrators.add(attrs["orchestrator"])
                        if "execution_mode" in attrs:
                            seen_modes.add(attrs["execution_mode"])
        assert seen_orchestrators == {"custom", "langgraph"}
        assert "REPLAY" in seen_modes
    finally:
        telemetry.shutdown()


async def test_cli_timeout_flag_default_and_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agents.llm import OpenAICompatibleLLMClient

    assert parse_args([]).timeout == 60.0
    assert parse_args(["benchmark", "--mission-id", "m1", "--timeout", "90"]).timeout == 90.0

    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-secret")
    monkeypatch.setenv("LLM_MODEL", "gpt-test")
    client = OpenAICompatibleLLMClient(timeout=90.0)
    try:
        assert client._http_client.timeout.read == 90.0
    finally:
        await client.aclose()
