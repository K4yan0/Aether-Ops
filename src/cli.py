from __future__ import annotations

import argparse
import asyncio
import sys
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from agents.llm import LLMClient, OpenAICompatibleLLMClient
from agents.models import MissionInput, MissionResult
from engines.orbital import propagate_omm
from engines.risk_engine import assess_space_weather_risk
from harness.base import BaseOrchestrator
from harness.orchestrator_custom import CustomOrchestrator
from harness.orchestrator_langgraph import LangGraphOrchestrator
from harness.replay import (
    DEFAULT_REPLAY_DIR,
    ReplaySnapshot,
    current_model_metadata,
    load_snapshot,
    save_snapshot,
)
from ingestion.celestrak import DEFAULT_NORAD_ID, CelesTrakClient, OMMRecord
from ingestion.donki import DonkiClient, DonkiEvents
from telemetry import TelemetryRecorder, estimate_cost_usd, setup_telemetry


def generate_mission_id(catnr: int) -> str:
    """Build a collision-resistant mission ID with UTC timestamp and short UUID suffix."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:4]
    return f"mission-{catnr}-{stamp}-{suffix}"


def _add_common_exec_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--orchestrator",
        choices=["custom", "langgraph"],
        default="custom",
        help="Agentic harness orchestrator implementation.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-agent and LLM HTTP timeout in seconds (default: 60.0).",
    )
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=DEFAULT_REPLAY_DIR,
        help="Directory for saved replay snapshots (default: .aether_replays).",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] not in {"run", "replay", "benchmark", "-h", "--help"}:
        raw = ["run", *raw]

    parser = argparse.ArgumentParser(description="Aether-Ops Space Weather Risk Mission Control")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run a live or simulated mission assessment.")
    _add_common_exec_args(run_parser)
    run_parser.add_argument(
        "--catnr",
        type=int,
        default=DEFAULT_NORAD_ID,
        help="NORAD catalog ID (default: 25544 for ISS).",
    )
    run_parser.add_argument(
        "--mode",
        choices=["REAL_DATA", "SIMULATION"],
        default="REAL_DATA",
        help="Telemetry source mode.",
    )
    run_parser.add_argument(
        "--save-replay",
        action="store_true",
        help="Persist frozen telemetry and result as a replay snapshot.",
    )

    replay_parser = subparsers.add_parser("replay", help="Replay a frozen mission snapshot.")
    _add_common_exec_args(replay_parser)
    replay_parser.add_argument("--mission-id", required=True, help="Saved mission ID to replay.")

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Benchmark Custom vs LangGraph orchestrators on a frozen snapshot.",
    )
    bench_parser.add_argument("--mission-id", required=True, help="Saved mission ID to replay.")
    bench_parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-agent and LLM HTTP timeout in seconds (default: 60.0).",
    )
    bench_parser.add_argument(
        "--replay-dir",
        type=Path,
        default=DEFAULT_REPLAY_DIR,
        help="Directory for saved replay snapshots (default: .aether_replays).",
    )

    return parser.parse_args(raw)


def create_orchestrator(
    name: str,
    llm: LLMClient,
    *,
    telemetry: TelemetryRecorder | None = None,
    agent_timeout_seconds: float = 60.0,
) -> BaseOrchestrator:
    if name == "custom":
        return CustomOrchestrator(
            llm,
            agent_timeout_seconds=agent_timeout_seconds,
            telemetry=telemetry,
        )
    if name == "langgraph":
        return LangGraphOrchestrator(
            llm,
            agent_timeout_seconds=agent_timeout_seconds,
            telemetry=telemetry,
        )
    raise ValueError(f"Unsupported orchestrator: {name}")


def _load_simulation_inputs(catnr: int) -> tuple[OMMRecord, DonkiEvents]:
    now = datetime.now(UTC)
    epoch_str = (now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S.%f")
    omm = OMMRecord.model_validate(
        {
            "OBJECT_NAME": "SIM-SPACECRAFT",
            "OBJECT_ID": "1998-067A",
            "EPOCH": epoch_str,
            "MEAN_MOTION": 15.495,
            "ECCENTRICITY": 0.0006,
            "INCLINATION": 51.6416,
            "RA_OF_ASC_NODE": 120.5,
            "ARG_OF_PERICENTER": 45.2,
            "MEAN_ANOMALY": 314.9,
            "EPHEMERIS_TYPE": 0,
            "CLASSIFICATION_TYPE": "U",
            "NORAD_CAT_ID": catnr,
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
                {
                    "flrID": "SIM-FLR-001",
                    "beginTime": (now - timedelta(hours=1)).isoformat(),
                    "classType": "M5.0",
                }
            ],
            "gsts": [
                {
                    "gstID": "SIM-GST-001",
                    "startTime": (now - timedelta(minutes=30)).isoformat(),
                    "allKpIndex": [{"kpIndex": 6.3}],
                }
            ],
        }
    )
    return omm, events


def _load_real_inputs(catnr: int) -> tuple[OMMRecord, DonkiEvents]:
    celestrak = CelesTrakClient()
    donki = DonkiClient()
    try:
        omm = celestrak.fetch_omm(catnr)
        events = donki.fetch_all()
    finally:
        celestrak.close()
        donki.close()
    return omm, events


def _resolve_runtime(
    llm: LLMClient | None,
    telemetry: TelemetryRecorder | None,
    *,
    timeout: float = 60.0,
) -> tuple[
    LLMClient,
    OpenAICompatibleLLMClient | None,
    TelemetryRecorder,
    TelemetryRecorder | None,
]:
    owned_telemetry = setup_telemetry() if telemetry is None else None
    active_telemetry = telemetry or owned_telemetry
    assert active_telemetry is not None  # noqa: S101

    owned_client = OpenAICompatibleLLMClient(timeout=timeout) if llm is None else None
    active_llm: LLMClient = llm if llm is not None else owned_client  # type: ignore[assignment]
    return active_llm, owned_client, active_telemetry, owned_telemetry


async def run_cli_mission(
    args: argparse.Namespace,
    *,
    llm: LLMClient | None = None,
    telemetry: TelemetryRecorder | None = None,
) -> MissionResult:
    if args.mode == "SIMULATION":
        omm, events = _load_simulation_inputs(args.catnr)
    else:
        omm, events = _load_real_inputs(args.catnr)

    orbital_state = propagate_omm(omm)
    risk_evidence = assess_space_weather_risk(orbital_state, events)
    mission_input = MissionInput(
        mission_id=generate_mission_id(args.catnr),
        orbital_state=orbital_state,
        donki_events=events,
        risk_evidence=risk_evidence,
        execution_mode=args.mode,
    )

    timeout = getattr(args, "timeout", 60.0)
    llm_client, owned_client, active_telemetry, owned_telemetry = _resolve_runtime(
        llm, telemetry, timeout=timeout
    )
    try:
        orchestrator = create_orchestrator(
            args.orchestrator,
            llm_client,
            telemetry=active_telemetry,
            agent_timeout_seconds=timeout,
        )
        result = await orchestrator.run_mission(mission_input)
        if getattr(args, "save_replay", False):
            snapshot = ReplaySnapshot(
                mission_id=mission_input.mission_id,
                execution_mode=mission_input.execution_mode,
                model_metadata=current_model_metadata(),
                omm_record=omm,
                donki_events=events,
                orbital_state=orbital_state,
                risk_evidence=risk_evidence,
                result=result,
            )
            save_snapshot(
                snapshot,
                replay_dir=getattr(args, "replay_dir", DEFAULT_REPLAY_DIR),
            )
        return result
    finally:
        if owned_client is not None:
            await owned_client.aclose()
        if owned_telemetry is not None:
            owned_telemetry.shutdown()


async def run_cli_replay(
    args: argparse.Namespace,
    *,
    llm: LLMClient | None = None,
    telemetry: TelemetryRecorder | None = None,
) -> MissionResult:
    snapshot = load_snapshot(
        args.mission_id,
        replay_dir=getattr(args, "replay_dir", DEFAULT_REPLAY_DIR),
    )
    replay_input = snapshot.to_replay_input()
    timeout = getattr(args, "timeout", 60.0)
    llm_client, owned_client, active_telemetry, owned_telemetry = _resolve_runtime(
        llm, telemetry, timeout=timeout
    )
    try:
        orchestrator = create_orchestrator(
            args.orchestrator,
            llm_client,
            telemetry=active_telemetry,
            agent_timeout_seconds=timeout,
        )
        return await orchestrator.run_mission(replay_input)
    finally:
        if owned_client is not None:
            await owned_client.aclose()
        if owned_telemetry is not None:
            owned_telemetry.shutdown()


async def run_cli_benchmark(
    args: argparse.Namespace,
    *,
    llm: LLMClient | None = None,
    telemetry: TelemetryRecorder | None = None,
) -> list[tuple[str, float, MissionResult]]:
    snapshot = load_snapshot(
        args.mission_id,
        replay_dir=getattr(args, "replay_dir", DEFAULT_REPLAY_DIR),
    )
    replay_input = snapshot.to_replay_input()
    timeout = getattr(args, "timeout", 60.0)
    llm_client, owned_client, active_telemetry, owned_telemetry = _resolve_runtime(
        llm, telemetry, timeout=timeout
    )
    results: list[tuple[str, float, MissionResult]] = []
    try:
        for name in ("custom", "langgraph"):
            orchestrator = create_orchestrator(
                name,
                llm_client,
                telemetry=active_telemetry,
                agent_timeout_seconds=timeout,
            )
            start = time.perf_counter()
            res = await orchestrator.run_mission(replay_input)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            results.append((name, elapsed_ms, res))
        return results
    finally:
        if owned_client is not None:
            await owned_client.aclose()
        if owned_telemetry is not None:
            owned_telemetry.shutdown()


def format_benchmark_table(rows: Sequence[tuple[str, float, MissionResult]]) -> str:
    """Format a concise side-by-side comparison table across orchestrators."""
    headers = (
        "Orchestrator",
        "Latency(ms)",
        "Retries",
        "LLM Calls",
        "Tokens(In/Out)",
        "Cost(USD)",
        "Degraded",
        "Eval Score",
        "Recommendation",
    )
    body: list[tuple[str, ...]] = []
    for name, elapsed_ms, res in rows:
        cost = estimate_cost_usd(res.token_usage.input_tokens, res.token_usage.output_tokens)
        score = (
            f"{res.evaluation.semantic_score:.2f}"
            if res.evaluation.semantic_score is not None
            else "N/A"
        )
        body.append(
            (
                name,
                f"{elapsed_ms:.2f}",
                str(res.retry_count),
                str(res.llm_call_count),
                f"{res.token_usage.input_tokens}/{res.token_usage.output_tokens}",
                f"{cost:.6f}",
                str(res.degraded),
                score,
                res.assessment.recommendation,
            )
        )
    all_rows = [headers, *body]
    widths = [max(len(row[i]) for row in all_rows) for i in range(len(headers))]
    sep = " | "
    formatted = [
        sep.join(row[i].ljust(widths[i]) for i in range(len(headers))) for row in all_rows
    ]
    divider = "-+-".join("-" * w for w in widths)
    return "\n".join([formatted[0], divider, *formatted[1:]])


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "replay":
        print(asyncio.run(run_cli_replay(args)).model_dump_json(indent=2))
    elif args.command == "benchmark":
        rows = asyncio.run(run_cli_benchmark(args))
        print(format_benchmark_table(rows))
    else:
        print(asyncio.run(run_cli_mission(args)).model_dump_json(indent=2))
