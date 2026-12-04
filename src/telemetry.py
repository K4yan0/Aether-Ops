from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Awaitable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import TextIO, TypeVar

from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import Status, StatusCode

T = TypeVar("T")

SERVICE_NAME = "aether-ops"
FORBIDDEN_METRIC_LABELS = frozenset({"mission_id", "trace_id", "event_id"})
ALLOWED_METRIC_LABELS = frozenset(
    {
        "orchestrator",
        "agent",
        "execution_mode",
        "status",
        "recommendation",
        "token_type",
    }
)

# Default blended token pricing (USD per token) for cost telemetry estimation
_DEFAULT_INPUT_USD_PER_TOKEN = 0.0000015
_DEFAULT_OUTPUT_USD_PER_TOKEN = 0.0000060

_mission_id_var: ContextVar[str | None] = ContextVar("aether_mission_id", default=None)

telemetry_logger = logging.getLogger("aether_ops")


def sanitize_metric_labels(labels: Mapping[str, str]) -> dict[str, str]:
    """Enforce low-cardinality Prometheus metric labels and drop forbidden IDs."""
    return {
        key: value
        for key, value in labels.items()
        if key in ALLOWED_METRIC_LABELS and key not in FORBIDDEN_METRIC_LABELS
    }


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Estimate mission LLM cost in USD from token counts."""
    return (
        input_tokens * _DEFAULT_INPUT_USD_PER_TOKEN
        + output_tokens * _DEFAULT_OUTPUT_USD_PER_TOKEN
    )


@contextmanager
def mission_log_context(mission_id: str) -> Iterator[None]:
    """Bind mission_id into contextvars for correlated JSON logging."""
    token = _mission_id_var.set(mission_id)
    try:
        yield
    finally:
        _mission_id_var.reset(token)


class JsonLogFormatter(logging.Formatter):
    """Structured JSON formatter injecting active OTel trace_id and mission_id."""

    def format(self, record: logging.LogRecord) -> str:
        span_ctx = trace.get_current_span().get_span_context()
        trace_id = format(span_ctx.trace_id, "032x") if span_ctx.is_valid else ""
        span_id = format(span_ctx.span_id, "016x") if span_ctx.is_valid else ""
        mission_id = getattr(record, "mission_id", None) or _mission_id_var.get()

        payload: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": trace_id,
            "span_id": span_id,
            "mission_id": mission_id,
        }
        for key in ("orchestrator", "execution_mode", "status", "recommendation"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        return json.dumps(payload)


class TelemetryRecorder:
    """Tracer, metric instruments, and lifecycle shutdown handle."""

    def __init__(
        self,
        *,
        tracer_provider: trace.TracerProvider | None = None,
        meter_provider: metrics.MeterProvider | None = None,
        logger_provider: LoggerProvider | None = None,
    ) -> None:
        resolved_tracer_provider = tracer_provider or trace.get_tracer_provider()
        resolved_meter_provider = meter_provider or metrics.get_meter_provider()
        self._owns_providers = (
            tracer_provider is not None
            or meter_provider is not None
            or logger_provider is not None
        )
        self._tracer_provider = tracer_provider
        self._meter_provider = meter_provider
        self._logger_provider = logger_provider

        self.tracer = resolved_tracer_provider.get_tracer(SERVICE_NAME)
        meter = resolved_meter_provider.get_meter(SERVICE_NAME)

        self._agent_duration = meter.create_histogram(
            name="agent_execution_duration_seconds",
            description="Duration of individual agent/evaluator calls in seconds.",
            unit="s",
        )
        self._token_usage = meter.create_counter(
            name="agent_token_usage_total",
            description="Total LLM tokens consumed by orchestrator and token type.",
            unit="1",
        )
        self._retry_total = meter.create_counter(
            name="agent_retry_total",
            description="Total bounded agent retries triggered.",
            unit="1",
        )
        self._evaluation_score = meter.create_histogram(
            name="mission_evaluation_score",
            description="Layer 3 evaluation fidelity score per mission.",
            unit="1",
        )
        self._mission_cost = meter.create_histogram(
            name="mission_cost_usd",
            description="Estimated LLM cost per mission in USD.",
            unit="USD",
        )

    def record_agent_duration(
        self,
        duration_seconds: float,
        *,
        orchestrator: str,
        agent: str,
        status: str,
    ) -> None:
        attrs = sanitize_metric_labels(
            {"orchestrator": orchestrator, "agent": agent, "status": status}
        )
        self._agent_duration.record(duration_seconds, attributes=attrs)

    def record_tokens(
        self,
        input_tokens: int,
        output_tokens: int,
        *,
        orchestrator: str,
        execution_mode: str,
    ) -> None:
        if input_tokens > 0:
            self._token_usage.add(
                input_tokens,
                attributes=sanitize_metric_labels(
                    {
                        "orchestrator": orchestrator,
                        "execution_mode": execution_mode,
                        "token_type": "input",
                    }
                ),
            )
        if output_tokens > 0:
            self._token_usage.add(
                output_tokens,
                attributes=sanitize_metric_labels(
                    {
                        "orchestrator": orchestrator,
                        "execution_mode": execution_mode,
                        "token_type": "output",
                    }
                ),
            )

    def record_retry(self, *, orchestrator: str, agent: str = "flight_director") -> None:
        attrs = sanitize_metric_labels({"orchestrator": orchestrator, "agent": agent})
        self._retry_total.add(1, attributes=attrs)

    def record_mission_outcome(
        self,
        *,
        orchestrator: str,
        execution_mode: str,
        status: str,
        recommendation: str,
        evaluation_score: float | None,
        cost_usd: float,
    ) -> None:
        attrs = sanitize_metric_labels(
            {
                "orchestrator": orchestrator,
                "execution_mode": execution_mode,
                "status": status,
                "recommendation": recommendation,
            }
        )
        self._evaluation_score.record(
            evaluation_score if evaluation_score is not None else 0.0,
            attributes=attrs,
        )
        self._mission_cost.record(cost_usd, attributes=attrs)

    async def trace_agent_call(
        self,
        *,
        orchestrator: str,
        agent: str,
        mission_id: str,
        awaitable: Awaitable[T],
    ) -> T:
        """Execute an agent coroutine inside an OTel span and record its duration."""
        start = time.perf_counter()
        with self.tracer.start_as_current_span(
            f"agent.{agent}",
            attributes={
                "orchestrator": orchestrator,
                "agent": agent,
                "mission_id": mission_id,
            },
        ) as span:
            try:
                result = await awaitable
            except Exception as exc:
                span.set_status(Status(StatusCode.ERROR, str(exc)))
                span.record_exception(exc)
                self.record_agent_duration(
                    time.perf_counter() - start,
                    orchestrator=orchestrator,
                    agent=agent,
                    status="error",
                )
                raise
            span.set_status(Status(StatusCode.OK))
            self.record_agent_duration(
                time.perf_counter() - start,
                orchestrator=orchestrator,
                agent=agent,
                status="ok",
            )
            return result

    def shutdown(self) -> None:
        """Flush and close SDK providers gracefully even when collector is offline."""
        if not self._owns_providers:
            return
        for provider in (self._tracer_provider, self._meter_provider, self._logger_provider):
            if provider is not None and hasattr(provider, "shutdown"):
                try:
                    provider.shutdown()
                except Exception as exc:
                    telemetry_logger.debug("Ignoring telemetry shutdown error: %s", exc)


def configure_json_logging(
    *,
    stream: TextIO | None = None,
    logger_provider: LoggerProvider | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Attach structured JSON formatting (and optional OTLP log handler) to aether_ops."""
    logger = logging.getLogger("aether_ops")
    logger.setLevel(level)
    logger.propagate = False

    for existing in list(logger.handlers):
        logger.removeHandler(existing)

    stream_handler = logging.StreamHandler(stream)
    stream_handler.setFormatter(JsonLogFormatter())
    logger.addHandler(stream_handler)

    if logger_provider is not None:
        otel_handler = LoggingHandler(level=level, logger_provider=logger_provider)
        otel_handler.setFormatter(JsonLogFormatter())
        logger.addHandler(otel_handler)

    return logger


def setup_telemetry(
    *,
    otlp_endpoint: str | None = None,
    span_exporter: SpanExporter | None = None,
    metric_reader: MetricReader | None = None,
    log_stream: TextIO | None = None,
    enable_otlp: bool = True,
    set_global_providers: bool = True,
) -> TelemetryRecorder:
    """Initialize TracerProvider, MeterProvider, and structured JSON logging."""
    endpoint = (
        otlp_endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    ).rstrip("/")
    resource = Resource.create({"service.name": SERVICE_NAME})

    tracer_provider = TracerProvider(resource=resource)
    resolved_span_exporter = span_exporter
    if resolved_span_exporter is None and enable_otlp:
        try:
            resolved_span_exporter = OTLPSpanExporter(
                endpoint=f"{endpoint}/v1/traces",
                timeout=2.0,
            )
        except Exception as exc:
            telemetry_logger.debug("OTLP trace exporter unavailable: %s", exc)
    if resolved_span_exporter is not None:
        processor = (
            SimpleSpanProcessor(resolved_span_exporter)
            if span_exporter is not None
            else BatchSpanProcessor(resolved_span_exporter)
        )
        tracer_provider.add_span_processor(processor)

    readers: list[MetricReader] = []
    if metric_reader is not None:
        readers.append(metric_reader)
    elif enable_otlp:
        try:
            metric_exporter = OTLPMetricExporter(
                endpoint=f"{endpoint}/v1/metrics",
                timeout=2.0,
            )
            readers.append(
                PeriodicExportingMetricReader(metric_exporter, export_interval_millis=5000)
            )
        except Exception as exc:
            telemetry_logger.debug("OTLP metric exporter unavailable: %s", exc)
    meter_provider = MeterProvider(resource=resource, metric_readers=readers)

    logger_provider: LoggerProvider | None = None
    if enable_otlp and span_exporter is None and metric_reader is None:
        try:
            logger_provider = LoggerProvider(resource=resource)
            log_exporter = OTLPLogExporter(endpoint=f"{endpoint}/v1/logs", timeout=2.0)
            logger_provider.add_log_record_processor(BatchLogRecordProcessor(log_exporter))
        except Exception as exc:
            telemetry_logger.debug("OTLP log exporter unavailable: %s", exc)
            logger_provider = None

    if set_global_providers:
        trace.set_tracer_provider(tracer_provider)
        metrics.set_meter_provider(meter_provider)

    configure_json_logging(stream=log_stream, logger_provider=logger_provider)
    return TelemetryRecorder(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    )
