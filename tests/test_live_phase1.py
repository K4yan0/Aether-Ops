from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from engines.orbital import propagate_omm
from engines.risk_engine import DeterministicRiskEvidence, assess_space_weather_risk
from ingestion.celestrak import CelesTrakClient
from ingestion.donki import DonkiClient, DonkiEvents


@pytest.mark.live
def test_live_celestrak_and_donki_phase1_pipeline() -> None:
    celestrak = CelesTrakClient()
    donki = DonkiClient()
    try:
        omm = celestrak.fetch_omm(25544)
        end_date = datetime.now(UTC).date()
        start_date = end_date - timedelta(days=7)
        events = donki.fetch_all(start_date=start_date, end_date=end_date)
    finally:
        celestrak.close()
        donki.close()

    assert isinstance(events, DonkiEvents)

    orbital_state = propagate_omm(omm)
    assert 350.0 <= orbital_state.altitude_km <= 450.0
    assert -90.0 <= orbital_state.latitude_deg <= 90.0
    assert -180.0 <= orbital_state.longitude_deg <= 180.0

    evidence = assess_space_weather_risk(orbital_state, events)
    assert isinstance(evidence, DeterministicRiskEvidence)
    assert evidence.orbital_regime == "LEO"
