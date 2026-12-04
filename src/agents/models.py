from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from engines.orbital import OrbitalState
from engines.risk_engine import DeterministicRiskEvidence, RiskLevel
from ingestion.donki import DonkiEvents

ExecutionMode = Literal["REAL_DATA", "SIMULATION", "REPLAY"]
Recommendation = Literal["GO", "CAUTION", "NO_GO", "INSUFFICIENT_DATA"]


class TokenUsage(BaseModel):
    """Cumulative LLM token consumption for a mission run."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    def add(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens


class LLMResponse(BaseModel):
    """Structured response returned by any LLMClient implementation."""

    text: str
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class AgentReport(BaseModel):
    """Structured output produced by Solar Analyst and Orbital Analyst."""

    agent_name: str
    summary: str
    key_findings: list[str] = Field(default_factory=list)
    cited_event_ids: list[str] = Field(default_factory=list)
    data_status: Literal["NOMINAL", "INSUFFICIENT_DATA"] = "NOMINAL"
    confidence: float = Field(ge=0.0, le=1.0)


class MissionInput(BaseModel):
    """Deterministic mission payload passed into any orchestrator."""

    mission_id: str
    orbital_state: OrbitalState
    donki_events: DonkiEvents
    risk_evidence: DeterministicRiskEvidence
    execution_mode: ExecutionMode = "REAL_DATA"


class MissionAssessment(BaseModel):
    """Final Flight Director decision contract validated by the 3-layer evaluator."""

    risk_level: RiskLevel
    evidence: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    recommendation: Recommendation
    rationale: str = ""


class EvaluationResult(BaseModel):
    """Output of the 3-layer evaluator."""

    layer1_schema_valid: bool
    layer2_evidence_valid: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    semantic_score: float | None = Field(default=None, ge=0.0, le=1.0)
    judge_skipped: bool = False
    errors: list[str] = Field(default_factory=list)
    passed: bool


class MissionResult(BaseModel):
    """End-to-end execution result returned by BaseOrchestrator.run_mission."""

    mission_id: str
    execution_mode: ExecutionMode
    assessment: MissionAssessment
    evaluation: EvaluationResult
    solar_report: AgentReport | None = None
    orbital_report: AgentReport | None = None
    retry_count: int = Field(default=0, ge=0)
    llm_call_count: int = Field(default=0, ge=0)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    degraded: bool = False
