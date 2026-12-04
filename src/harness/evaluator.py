from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from agents.llm import LLMClient, strip_markdown_fences
from agents.models import EvaluationResult, MissionAssessment
from engines.risk_engine import DeterministicRiskEvidence

_JUDGE_SYSTEM_PROMPT = (
    "You are an independent Mission Safety Judge for Aether-Ops. Score the semantic "
    "fidelity of the MissionAssessment against the DeterministicRiskEvidence on a scale "
    "from 0.0 to 1.0. Penalize contradictions in risk_level, ignoring stale ephemeris, "
    "or unsupported recommendations. Respond strictly as JSON: "
    '{"score": float(0..1), "reason": str}.'
)


class _JudgeScore(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    reason: str = ""


def _parse_assessment_layer1(
    raw_assessment: str | Mapping[str, Any] | MissionAssessment,
) -> MissionAssessment:
    if isinstance(raw_assessment, MissionAssessment):
        return MissionAssessment.model_validate(raw_assessment.model_dump())
    if isinstance(raw_assessment, str):
        return MissionAssessment.model_validate_json(strip_markdown_fences(raw_assessment))
    return MissionAssessment.model_validate(raw_assessment)


async def evaluate_assessment(
    raw_assessment: str | Mapping[str, Any] | MissionAssessment,
    risk_evidence: DeterministicRiskEvidence,
    llm: LLMClient,
    *,
    semantic_threshold: float = 0.7,
) -> EvaluationResult:
    """Run the 3-layer evaluation (Schema -> Evidence IDs -> LLM Judge)."""
    # Layer 1: Deterministic Pydantic schema validation
    try:
        assessment = _parse_assessment_layer1(raw_assessment)
    except ValidationError as exc:
        return EvaluationResult(
            layer1_schema_valid=False,
            layer2_evidence_valid=False,
            judge_skipped=True,
            errors=[f"Layer 1 schema validation failed: {exc}"],
            passed=False,
        )

    # Layer 2: Deterministic evidence ID verification
    allowed_ids = set(risk_evidence.active_event_ids)
    unsupported = list(
        dict.fromkeys(event_id for event_id in assessment.evidence if event_id not in allowed_ids)
    )
    if unsupported:
        return EvaluationResult(
            layer1_schema_valid=True,
            layer2_evidence_valid=False,
            unsupported_claims=unsupported,
            judge_skipped=True,
            errors=[f"Layer 2 unsupported event IDs cited: {unsupported}"],
            passed=False,
        )

    # Layer 3: LLM-as-a-Judge semantic fidelity check (only reached if L1 & L2 pass)
    user_prompt = (
        f"DeterministicRiskEvidence:\n{risk_evidence.model_dump_json()}\n\n"
        f"MissionAssessment:\n{assessment.model_dump_json()}"
    )
    response = await llm.complete(_JUDGE_SYSTEM_PROMPT, user_prompt, json_mode=True)
    try:
        judge = _JudgeScore.model_validate_json(strip_markdown_fences(response.text))
    except ValidationError as exc:
        return EvaluationResult(
            layer1_schema_valid=True,
            layer2_evidence_valid=True,
            semantic_score=0.0,
            judge_skipped=False,
            errors=[f"Layer 3 judge response invalid: {exc}"],
            passed=False,
        )

    errors: list[str] = []
    passed = judge.score >= semantic_threshold
    if not passed:
        errors.append(
            f"Layer 3 semantic score {judge.score:.2f} below threshold {semantic_threshold:.2f}: "
            f"{judge.reason}"
        )

    return EvaluationResult(
        layer1_schema_valid=True,
        layer2_evidence_valid=True,
        semantic_score=judge.score,
        judge_skipped=False,
        errors=errors,
        passed=passed,
    )
