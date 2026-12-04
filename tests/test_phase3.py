from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agents.models import LLMResponse, MissionInput
from engines.orbital import OrbitalState
from engines.risk_engine import assess_space_weather_risk
from harness.base import BaseOrchestrator
from harness.orchestrator_custom import CustomOrchestrator
from harness.orchestrator_langgraph import LangGraphOrchestrator
from ingestion.donki import DonkiEvents
from telemetry import (
    FORBIDDEN_METRIC_LABELS,
    sanitize_metric_labels,
    setup_telemetry,
)


class _ObsFakeLLMClient:
    """Deterministic fake LLMClient for observability instrumentation tests."""

    def __init__(self, *, retry_once: bool = False) -> None:
        self._retry_once = retry_once
        self._fd_calls = 0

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
                        "summary": "M5.0 flare and Kp 7.0 storm.",
                        "key_findings": ["M5.0 flare"],
                        "cited_event_ids": ["FLR-1", "GST-1"],
                        "data_status": "NOMINAL",
                        "confidence": 0.9,
                    }
                ),
                input_tokens=100,
                output_tokens=50,
            )
        if role == "Orbital Analyst":
            return LLMResponse(
                text=json.dumps(
                    {
                        "agent_name": "Orbital Analyst",
                        "summary": "ISS in LEO.",
                        "key_findings": ["LEO drag risk"],
                        "cited_event_ids": ["GST-1"],
                        "data_status": "NOMINAL",
                        "confidence": 0.88,
                    }
                ),
                input_tokens=110,
                output_tokens=45,
            )
        if role == "Flight Director":
            self._fd_calls += 1
            if self._retry_once and self._fd_calls == 1:
                evidence = ["HALLUCINATED-ID-999"]
            else:
                evidence = ["FLR-1", "GST-1"]
            return LLMResponse(
                text=json.dumps(
                    {
                        "risk_level": "HIGH",
                        "evidence": evidence,
                        "confidence": 0.85,
                        "recommendation": "CAUTION",
                        "rationale": "Elevated LEO drag.",
                    }
                ),
                input_tokens=150,
                output_tokens=60,
            )
        if role == "Mission Safety Judge":
            return LLMResponse(
                text=json.dumps({"score": 0.93, "reason": "Consistent."}),
                input_tokens=80,
                output_tokens=20,
            )
        raise AssertionError(f"Unexpected role: {role}")


def _make_mission_input() -> MissionInput:
    now = datetime(2026, 12, 4, 15, 0, tzinfo=UTC)
    orbital_state = OrbitalState(
        norad_cat_id=25544,
        object_name="ISS (ZARYA)",
        timestamp=now,
        epoch=now - timedelta(hours=3),
        epoch_age_hours=3.0,
        is_stale=False,
        latitude_deg=20.0,
        longitude_deg=-70.0,
        altitude_km=412.0,
        inclination_deg=51.64,
    )
    events = DonkiEvents.model_validate(
        {
            "flares": [{"flrID": "FLR-1", "beginTime": "2026-12-04T13:00Z", "classType": "M5.0"}],
            "gsts": [
                {
                    "gstID": "GST-1",
                    "startTime": "2026-12-04T14:00Z",
                    "allKpIndex": [{"kpIndex": 7.0}],
                }
            ],
        }
    )
    return MissionInput(
        mission_id="mission-obs-25544",
        orbital_state=orbital_state,
        donki_events=events,
        risk_evidence=assess_space_weather_risk(orbital_state, events),
        execution_mode="SIMULATION",
    )


@pytest.mark.parametrize(
    ("orchestrator_cls", "expected_label"),
    [
        (CustomOrchestrator, "custom"),
        (LangGraphOrchestrator, "langgraph"),
    ],
)
async def test_orchestrators_emit_spans_metrics_and_correlated_json_logs(
    orchestrator_cls: type[BaseOrchestrator],
    expected_label: str,
) -> None:
    span_exporter = InMemorySpanExporter()
    metric_reader = InMemoryMetricReader()
    log_buffer = io.StringIO()

    telemetry = setup_telemetry(
        span_exporter=span_exporter,
        metric_reader=metric_reader,
        log_stream=log_buffer,
        enable_otlp=False,
        set_global_providers=False,
    )
    try:
        orchestrator = orchestrator_cls(  # type: ignore[call-arg]
            _ObsFakeLLMClient(retry_once=True),
            telemetry=telemetry,
        )
        result = await orchestrator.run_mission(_make_mission_input())
        assert result.evaluation.passed is True
        assert result.retry_count == 1

        # 1. Verify spans (Tempo)
        spans = span_exporter.get_finished_spans()
        span_names = {s.name for s in spans}
        assert {
            "mission.run",
            "agent.solar_analyst",
            "agent.orbital_analyst",
            "agent.flight_director",
            "agent.evaluator",
        }.issubset(span_names)
        root_span = next(s for s in spans if s.name == "mission.run")
        assert root_span.attributes is not None
        assert root_span.attributes["orchestrator"] == expected_label
        assert root_span.attributes["mission_id"] == "mission-obs-25544"

        # 2. Verify metrics & low-cardinality guardrail (Prometheus)
        metrics_data = metric_reader.get_metrics_data()
        assert metrics_data is not None
        recorded_metrics: dict[str, list[dict[str, object]]] = {}
        for resource_metrics in metrics_data.resource_metrics:
            for scope_metrics in resource_metrics.scope_metrics:
                for metric in scope_metrics.metrics:
                    points = [dict(dp.attributes or {}) for dp in metric.data.data_points]
                    recorded_metrics.setdefault(metric.name, []).extend(points)

        expected_metric_names = {
            "agent_execution_duration_seconds",
            "agent_token_usage_total",
            "agent_retry_total",
            "mission_evaluation_score",
            "mission_cost_usd",
        }
        assert expected_metric_names.issubset(set(recorded_metrics))

        for metric_name, attr_dicts in recorded_metrics.items():
            assert attr_dicts, f"Expected data points for {metric_name}"
            for attrs in attr_dicts:
                assert attrs.get("orchestrator") == expected_label
                forbidden_found = FORBIDDEN_METRIC_LABELS.intersection(attrs.keys())
                assert not forbidden_found, (
                    f"Cardinality violation on {metric_name}: {forbidden_found}"
                )

        # 3. Verify structured JSON logs contain trace_id and mission_id (Loki)
        log_lines = [line for line in log_buffer.getvalue().splitlines() if line.strip()]
        assert log_lines
        parsed_logs = [json.loads(line) for line in log_lines]
        expected_trace_id = format(root_span.get_span_context().trace_id, "032x")
        assert all(
            entry["mission_id"] == "mission-obs-25544"
            and entry["trace_id"] == expected_trace_id
            and bool(entry["span_id"])
            for entry in parsed_logs
        )
    finally:
        telemetry.shutdown()


def test_sanitize_metric_labels_drops_high_cardinality_keys() -> None:
    cleaned = sanitize_metric_labels(
        {
            "orchestrator": "custom",
            "mission_id": "mission-123",
            "trace_id": "abc",
            "event_id": "FLR-1",
            "extra_random": "drop-me",
        }
    )
    assert cleaned == {"orchestrator": "custom"}


def test_grafana_dashboards_are_valid_json() -> None:
    dashboards_dir = (
        Path(__file__).resolve().parents[1] / "grafana" / "provisioning" / "dashboards"
    )
    json_files = sorted(dashboards_dir.glob("*.json"))
    assert {p.name for p in json_files} == {
        "agentic-operations.json",
        "mission-control.json",
        "reliability-llmops.json",
    }
    for path in json_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert data.get("panels"), f"Expected non-empty panels in {path.name}"


def test_offline_otel_collector_graceful_fallback() -> None:
    telemetry = setup_telemetry(
        otlp_endpoint="http://127.0.0.1:19999",
        enable_otlp=True,
        set_global_providers=False,
    )
    telemetry.record_retry(orchestrator="custom")
    telemetry.shutdown()
