from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from agents.llm import LLMClient, OpenAICompatibleLLMClient
from agents.models import MissionInput, MissionResult
from engines.orbital import propagate_omm
from engines.risk_engine import assess_space_weather_risk
from harness.base import BaseOrchestrator
from harness.orchestrator_custom import CustomOrchestrator
from harness.orchestrator_langgraph import LangGraphOrchestrator
from ingestion.celestrak import DEFAULT_NORAD_ID, CelesTrakClient, OMMRecord
from ingestion.donki import DonkiClient, DonkiEvents
from telemetry import TelemetryRecorder, setup_telemetry


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aether-Ops Space Weather Risk Mission Control")
    parser.add_argument(
        "--orchestrator",
        choices=["custom", "langgraph"],
        default="custom",
        help="Agentic harness orchestrator implementation.",
    )
    parser.add_argument(
        "--catnr",
        type=int,
        default=DEFAULT_NORAD_ID,
        help="NORAD catalog ID (default: 25544 for ISS).",
    )
    parser.add_argument(
        "--mode",
        choices=["REAL_DATA", "SIMULATION"],
        default="REAL_DATA",
        help="Telemetry source mode.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Per-agent timeout in seconds (default: 45.0).",
    )
    return parser.parse_args(argv)


def create_orchestrator(
    name: str,
    llm: LLMClient,
    *,
    telemetry: TelemetryRecorder | None = None,
    agent_timeout_seconds: float = 45.0,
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
        mission_id=f"mission-{args.catnr}",
        orbital_state=orbital_state,
        donki_events=events,
        risk_evidence=risk_evidence,
        execution_mode=args.mode,
    )

    owned_telemetry: TelemetryRecorder | None = None
    if telemetry is None:
        owned_telemetry = setup_telemetry()
        active_telemetry = owned_telemetry
    else:
        active_telemetry = telemetry

    owned_client: OpenAICompatibleLLMClient | None = None
    if llm is None:
        owned_client = OpenAICompatibleLLMClient()
        llm_client: LLMClient = owned_client
    else:
        llm_client = llm

    try:
        orchestrator = create_orchestrator(
            args.orchestrator,
            llm_client,
            telemetry=active_telemetry,
            agent_timeout_seconds=getattr(args, "timeout", 45.0),
        )
        return await orchestrator.run_mission(mission_input)
    finally:
        if owned_client is not None:
            await owned_client.aclose()
        if owned_telemetry is not None:
            owned_telemetry.shutdown()


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    result = asyncio.run(run_cli_mission(args))
    print(result.model_dump_json(indent=2))
