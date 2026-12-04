from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from engines.orbital import OrbitalState
from ingestion.donki import CMEEvent, DonkiEvents, FlareEvent, GSTEvent

OrbitalRegime = Literal["LEO", "MEO", "GEO", "HEO"]
RiskLevel = Literal["LOW", "MODERATE", "HIGH", "SEVERE"]
HazardCategory = Literal[
    "ATMOSPHERIC_DRAG",
    "RADIATION_SEU",
    "RADIO_BLACKOUT",
    "GEOMAGNETIC_CHARGING",
]


class HazardAssessment(BaseModel):
    """Single deterministic space-weather hazard correlated to an orbit."""

    category: HazardCategory
    severity: RiskLevel
    score: float = Field(ge=0.0, le=100.0)
    supporting_event_ids: list[str]
    rationale: str


class DeterministicRiskEvidence(BaseModel):
    """Structured deterministic risk output consumed by downstream agents."""

    norad_cat_id: int
    orbital_regime: OrbitalRegime
    altitude_km: float
    inclination_deg: float
    is_stale_ephemeris: bool
    data_quality: Literal["NOMINAL", "STALE_EPHEMERIS"]
    active_event_ids: list[str]
    hazards: list[HazardAssessment]
    overall_risk_level: RiskLevel
    overall_risk_score: float = Field(ge=0.0, le=100.0)


def classify_orbital_regime(altitude_km: float) -> OrbitalRegime:
    """Classify spacecraft orbital regime from geodetic altitude in km."""
    if altitude_km < 2000.0:
        return "LEO"
    if altitude_km < 35000.0:
        return "MEO"
    if altitude_km <= 36500.0:
        return "GEO"
    return "HEO"


def _severity_from_score(score: float) -> RiskLevel:
    if score >= 75.0:
        return "SEVERE"
    if score >= 50.0:
        return "HIGH"
    if score >= 25.0:
        return "MODERATE"
    return "LOW"


def _max_kp(gsts: list[GSTEvent]) -> float:
    best = 0.0
    for gst in gsts:
        if not gst.all_kp_index:
            best = max(best, 5.0)
        else:
            best = max(best, *(entry.kp_index for entry in gst.all_kp_index))
    return best


def _max_cme_speed(cmes: list[CMEEvent]) -> float:
    best = 0.0
    for cme in cmes:
        accurate = [a for a in cme.cme_analyses if a.is_most_accurate]
        candidates = accurate or cme.cme_analyses
        for analysis in candidates:
            if analysis.speed is not None:
                best = max(best, analysis.speed)
    return best


def _flare_score(flare: FlareEvent) -> float:
    cleaned = flare.class_type.strip().upper()
    if not cleaned:
        return 10.0
    letter = cleaned[0]
    try:
        magnitude = float(cleaned[1:]) if len(cleaned) > 1 else 1.0
    except ValueError:
        magnitude = 1.0

    if letter == "X":
        return 85.0 if magnitude >= 5.0 else 65.0
    if letter == "M":
        return 45.0 if magnitude >= 5.0 else 30.0
    return 15.0


def _geomagnetic_hazard(
    regime: OrbitalRegime,
    altitude_km: float,
    gsts: list[GSTEvent],
    cmes: list[CMEEvent],
) -> HazardAssessment | None:
    fast_cmes = [c for c in cmes if _max_cme_speed([c]) >= 1000.0]
    supporting_ids = [g.gst_id for g in gsts] + [c.activity_id for c in fast_cmes]
    if not supporting_ids:
        return None

    max_kp = _max_kp(gsts)
    max_speed = _max_cme_speed(fast_cmes)

    if gsts:
        if max_kp >= 8.0:
            score = 85.0
        elif max_kp >= 7.0:
            score = 70.0
        elif max_kp >= 6.0:
            score = 55.0
        elif max_kp >= 5.0:
            score = 40.0
        else:
            score = 15.0
    else:
        score = 50.0 if max_speed >= 1500.0 else 35.0

    if regime == "LEO":
        if altitude_km < 500.0:
            score = min(100.0, score + 10.0)
        elif altitude_km > 800.0:
            score = max(5.0, score - 15.0)
        rationale = (
            f"Geomagnetic/CME activity (max Kp={max_kp:.1f}, max CME={max_speed:.0f} km/s) "
            f"increases thermospheric drag in LEO at {altitude_km:.1f} km."
        )
        category: HazardCategory = "ATMOSPHERIC_DRAG"
    else:
        rationale = (
            f"Geomagnetic/CME activity (max Kp={max_kp:.1f}, max CME={max_speed:.0f} km/s) "
            f"elevates surface/internal charging risk in {regime}."
        )
        category = "GEOMAGNETIC_CHARGING"

    return HazardAssessment(
        category=category,
        severity=_severity_from_score(score),
        score=score,
        supporting_event_ids=supporting_ids,
        rationale=rationale,
    )


def assess_space_weather_risk(
    orbital_state: OrbitalState,
    events: DonkiEvents,
) -> DeterministicRiskEvidence:
    """Correlate active DONKI space weather events with deterministic orbital state."""
    regime = classify_orbital_regime(orbital_state.altitude_km)
    hazards: list[HazardAssessment] = []

    geo_hazard = _geomagnetic_hazard(
        regime,
        orbital_state.altitude_km,
        events.gsts,
        events.cmes,
    )
    if geo_hazard is not None:
        hazards.append(geo_hazard)

    if events.seps:
        exposed = regime != "LEO" or orbital_state.inclination_deg >= 50.0
        base_sep_score = 65.0 if exposed else 35.0
        sep_score = min(95.0, base_sep_score + 10.0 * (len(events.seps) - 1))
        hazards.append(
            HazardAssessment(
                category="RADIATION_SEU",
                severity=_severity_from_score(sep_score),
                score=sep_score,
                supporting_event_ids=[sep.sep_id for sep in events.seps],
                rationale=(
                    f"{len(events.seps)} active SEP event(s) in {regime} "
                    f"(inclination {orbital_state.inclination_deg:.1f} deg) "
                    "elevate SEU/radiation risk."
                ),
            )
        )

    if events.flares:
        strongest = max(events.flares, key=_flare_score)
        flr_score = _flare_score(strongest)
        hazards.append(
            HazardAssessment(
                category="RADIO_BLACKOUT",
                severity=_severity_from_score(flr_score),
                score=flr_score,
                supporting_event_ids=[flr.flr_id for flr in events.flares],
                rationale=(
                    f"Solar flare activity peaking at {strongest.class_type} "
                    f"degrades sunlit HF/RF communications."
                ),
            )
        )

    active_ids = list(
        dict.fromkeys(
            [flr.flr_id for flr in events.flares]
            + [cme.activity_id for cme in events.cmes]
            + [sep.sep_id for sep in events.seps]
            + [gst.gst_id for gst in events.gsts]
        )
    )
    overall_score = max((h.score for h in hazards), default=0.0)

    return DeterministicRiskEvidence(
        norad_cat_id=orbital_state.norad_cat_id,
        orbital_regime=regime,
        altitude_km=orbital_state.altitude_km,
        inclination_deg=orbital_state.inclination_deg,
        is_stale_ephemeris=orbital_state.is_stale,
        data_quality="STALE_EPHEMERIS" if orbital_state.is_stale else "NOMINAL",
        active_event_ids=active_ids,
        hazards=hazards,
        overall_risk_level=_severity_from_score(overall_score),
        overall_risk_score=overall_score,
    )
