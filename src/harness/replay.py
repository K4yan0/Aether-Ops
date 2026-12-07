from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from agents.models import ExecutionMode, MissionInput, MissionResult
from engines.orbital import OrbitalState
from engines.risk_engine import DeterministicRiskEvidence
from harness.base import BaseOrchestrator
from ingestion.celestrak import OMMRecord
from ingestion.donki import DonkiEvents

DEFAULT_REPLAY_DIR = Path(".aether_replays")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class ReplaySnapshot(BaseModel):
    """Frozen mission snapshot persisted for deterministic replay and benchmarking."""

    mission_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    execution_mode: ExecutionMode
    model_metadata: dict[str, str] = Field(default_factory=dict)
    omm_record: OMMRecord
    donki_events: DonkiEvents
    orbital_state: OrbitalState
    risk_evidence: DeterministicRiskEvidence
    result: MissionResult

    def to_replay_input(self) -> MissionInput:
        """Build a MissionInput tagged with execution_mode='REPLAY' from frozen data."""
        return MissionInput(
            mission_id=self.mission_id,
            orbital_state=self.orbital_state,
            donki_events=self.donki_events,
            risk_evidence=self.risk_evidence,
            execution_mode="REPLAY",
        )


def current_model_metadata() -> dict[str, str]:
    """Capture non-secret LLM model/endpoint metadata from environment variables."""
    return {
        "llm_model": os.environ.get("LLM_MODEL", "").strip(),
        "llm_base_url": os.environ.get("LLM_BASE_URL", "").strip(),
    }


def _snapshot_path(mission_id: str, replay_dir: Path) -> Path:
    if not _SAFE_ID_RE.match(mission_id):
        raise ValueError(f"Invalid mission_id for replay storage: {mission_id!r}")
    return replay_dir / f"{mission_id}.json"


def save_snapshot(
    snapshot: ReplaySnapshot,
    *,
    replay_dir: Path = DEFAULT_REPLAY_DIR,
) -> Path:
    """Persist a frozen ReplaySnapshot as JSON."""
    replay_dir.mkdir(parents=True, exist_ok=True)
    path = _snapshot_path(snapshot.mission_id, replay_dir)
    path.write_text(snapshot.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_snapshot(
    mission_id: str,
    *,
    replay_dir: Path = DEFAULT_REPLAY_DIR,
) -> ReplaySnapshot:
    """Load a persisted ReplaySnapshot by mission_id."""
    path = _snapshot_path(mission_id, replay_dir)
    if not path.exists():
        raise FileNotFoundError(f"No replay snapshot found for mission_id={mission_id!r} at {path}")
    return ReplaySnapshot.model_validate_json(path.read_text(encoding="utf-8"))


def list_snapshots(*, replay_dir: Path = DEFAULT_REPLAY_DIR) -> list[str]:
    """Return sorted mission_ids available in replay_dir."""
    if not replay_dir.exists():
        return []
    return sorted(p.stem for p in replay_dir.glob("*.json") if p.is_file())


async def replay_snapshot(
    mission_id: str,
    orchestrator: BaseOrchestrator,
    *,
    replay_dir: Path = DEFAULT_REPLAY_DIR,
) -> MissionResult:
    """Load a saved snapshot and execute it in REPLAY mode via the given orchestrator."""
    snapshot = load_snapshot(mission_id, replay_dir=replay_dir)
    return await orchestrator.run_mission(snapshot.to_replay_input())
