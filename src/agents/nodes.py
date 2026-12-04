from __future__ import annotations

from agents.llm import LLMClient, strip_markdown_fences
from agents.models import AgentReport, MissionAssessment, MissionInput
from engines.orbital import OrbitalState
from engines.risk_engine import DeterministicRiskEvidence
from ingestion.donki import DonkiEvents

_SOLAR_SYSTEM_PROMPT = (
    "You are the Solar Analyst for Aether-Ops. Summarize active NASA DONKI space weather "
    "events (FLR, CME, SEP, GST). Cite ONLY exact event IDs from the provided payload. "
    "Respond strictly as JSON matching AgentReport: "
    '{"agent_name": "Solar Analyst", "summary": str, "key_findings": list[str], '
    '"cited_event_ids": list[str], "data_status": "NOMINAL"|"INSUFFICIENT_DATA", '
    '"confidence": float(0..1)}.'
)

_ORBITAL_SYSTEM_PROMPT = (
    "You are the Orbital Analyst for Aether-Ops. Interpret the deterministic SGP4 orbital "
    "state and risk evidence without performing orbital math. If is_stale is true, set "
    'data_status to "INSUFFICIENT_DATA". Respond strictly as JSON matching AgentReport: '
    '{"agent_name": "Orbital Analyst", "summary": str, "key_findings": list[str], '
    '"cited_event_ids": list[str], "data_status": "NOMINAL"|"INSUFFICIENT_DATA", '
    '"confidence": float(0..1)}.'
)

_FLIGHT_DIRECTOR_SYSTEM_PROMPT = (
    "You are the Flight Director for Aether-Ops. Synthesize the Solar Analyst report, "
    "Orbital Analyst report, and DeterministicRiskEvidence into a final MissionAssessment. "
    "Every ID in evidence MUST exist in active_event_ids. If is_stale_ephemeris is true, "
    'recommendation MUST be "INSUFFICIENT_DATA". Respond strictly as JSON matching '
    'MissionAssessment: {"risk_level": "LOW"|"MODERATE"|"HIGH"|"SEVERE", '
    '"evidence": list[str], "confidence": float(0..1), '
    '"recommendation": "GO"|"CAUTION"|"NO_GO"|"INSUFFICIENT_DATA", "rationale": str}.'
)


def _with_feedback(prompt: str, validation_feedback: str | None) -> str:
    if not validation_feedback:
        return prompt
    return (
        f"{prompt}\n\nPrevious attempt failed validation. "
        f"Fix these errors:\n{validation_feedback}"
    )


async def run_solar_analyst(
    llm: LLMClient,
    donki_events: DonkiEvents,
    risk_evidence: DeterministicRiskEvidence,
    *,
    validation_feedback: str | None = None,
) -> AgentReport:
    """Analyze DONKI solar/geomagnetic events using the shared LLMClient."""
    user_prompt = _with_feedback(
        f"Active event IDs: {risk_evidence.active_event_ids}\n"
        f"DONKI events:\n{donki_events.model_dump_json()}",
        validation_feedback,
    )
    response = await llm.complete(_SOLAR_SYSTEM_PROMPT, user_prompt, json_mode=True)
    return AgentReport.model_validate_json(strip_markdown_fences(response.text))


async def run_orbital_analyst(
    llm: LLMClient,
    orbital_state: OrbitalState,
    risk_evidence: DeterministicRiskEvidence,
    *,
    validation_feedback: str | None = None,
) -> AgentReport:
    """Analyze deterministic SGP4 orbital state and regime hazards."""
    user_prompt = _with_feedback(
        f"Orbital state:\n{orbital_state.model_dump_json()}\n"
        f"Deterministic risk evidence:\n{risk_evidence.model_dump_json()}",
        validation_feedback,
    )
    response = await llm.complete(_ORBITAL_SYSTEM_PROMPT, user_prompt, json_mode=True)
    return AgentReport.model_validate_json(strip_markdown_fences(response.text))


async def run_flight_director(
    llm: LLMClient,
    mission_input: MissionInput,
    solar_report: AgentReport,
    orbital_report: AgentReport,
    *,
    validation_feedback: str | None = None,
) -> MissionAssessment:
    """Synthesize specialist reports and deterministic evidence into a MissionAssessment."""
    user_prompt = _with_feedback(
        f"Mission ID: {mission_input.mission_id} ({mission_input.execution_mode})\n"
        f"Deterministic risk evidence:\n{mission_input.risk_evidence.model_dump_json()}\n"
        f"Solar Analyst report:\n{solar_report.model_dump_json()}\n"
        f"Orbital Analyst report:\n{orbital_report.model_dump_json()}",
        validation_feedback,
    )
    response = await llm.complete(_FLIGHT_DIRECTOR_SYSTEM_PROMPT, user_prompt, json_mode=True)
    return MissionAssessment.model_validate_json(strip_markdown_fences(response.text))
