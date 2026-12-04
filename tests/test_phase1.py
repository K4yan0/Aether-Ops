from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx
import pytest
import redis

from engines.orbital import OrbitalState, propagate_omm
from engines.risk_engine import DeterministicRiskEvidence, assess_space_weather_risk
from ingestion.celestrak import DEFAULT_CELESTRAK_CACHE_TTL_SECONDS, CelesTrakClient
from ingestion.donki import DONKI_BASE_URL, DonkiClient, DonkiEvents


class _FakeRedis:
    """Minimal in-memory Redis stand-in for testing cache hits and outages."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.store: dict[str, tuple[int, str]] = {}

    def get(self, key: str) -> str | None:
        if self.fail:
            raise redis.ConnectionError("Redis unavailable")
        entry = self.store.get(key)
        return None if entry is None else entry[1]

    def setex(self, key: str, ttl: int, value: str) -> bool:
        if self.fail:
            raise redis.ConnectionError("Redis unavailable")
        self.store[key] = (ttl, value)
        return True


def _sample_iss_omm(
    epoch: str = "2026-12-03T06:00:00.000000", catnr: int = 25544
) -> dict[str, Any]:
    return {
        "OBJECT_NAME": "ISS (ZARYA)",
        "OBJECT_ID": "1998-067A",
        "EPOCH": epoch,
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


def test_donki_fetch_all_and_url_constraint() -> None:
    requested_urls: list[str] = []
    payloads: dict[str, list[dict[str, Any]]] = {
        "FLR": [
            {
                "flrID": "2026-12-03T01:00:00-FLR-001",
                "beginTime": "2026-12-03T01:00Z",
                "peakTime": "2026-12-03T01:15Z",
                "classType": "X2.1",
                "sourceLocation": "N15W30",
                "activeRegionNum": 13900,
            }
        ],
        "CME": [
            {
                "activityID": "2026-12-03T02:00:00-CME-001",
                "startTime": "2026-12-03T02:00Z",
                "cmeAnalyses": [{"speed": 1450.0, "type": "S", "isMostAccurate": True}],
            },
            {
                "activityID": "2026-12-03T03:00:00-CME-002",
                "startTime": "2026-12-03T03:00Z",
                "cmeAnalyses": None,
            },
        ],
        "SEP": [
            {
                "sepID": "2026-12-03T04:00:00-SEP-001",
                "eventTime": "2026-12-03T04:00Z",
            }
        ],
        "GST": [
            {
                "gstID": "2026-12-03T05:00:00-GST-001",
                "startTime": "2026-12-03T05:00Z",
                "allKpIndex": [{"observedTime": "2026-12-03T06:00Z", "kpIndex": 7.33}],
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested_urls.append(url)
        event_type = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, json=payloads[event_type])

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = DonkiClient(http_client=http_client, redis_client=_FakeRedis())  # type: ignore[arg-type]

    events = client.fetch_all(start_date=date(2026, 12, 1), end_date=date(2026, 12, 3))

    assert len(requested_urls) == 4
    assert all(url.startswith(DONKI_BASE_URL) for url in requested_urls)
    assert all("api.nasa.gov" not in url for url in requested_urls)
    assert events.flares[0].flr_id == "2026-12-03T01:00:00-FLR-001"
    assert events.flares[0].class_type == "X2.1"
    assert len(events.cmes) == 2
    assert events.cmes[1].cme_analyses == []
    assert events.seps[0].sep_id == "2026-12-03T04:00:00-SEP-001"
    assert events.gsts[0].all_kp_index[0].kp_index == 7.33


def test_donki_503_exponential_backoff_retry() -> None:
    attempts = 0
    delays: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(
            200,
            json=[
                {
                    "flrID": "2026-12-03T01:00:00-FLR-001",
                    "beginTime": "2026-12-03T01:00Z",
                    "classType": "M5.0",
                }
            ],
        )

    client = DonkiClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        redis_client=_FakeRedis(fail=True),  # type: ignore[arg-type]
        max_retries=3,
        base_delay=0.5,
        sleep_fn=delays.append,
    )

    flares = client.fetch_flr(start_date=date(2026, 12, 1), end_date=date(2026, 12, 3))

    assert attempts == 3
    assert delays == [0.5, 1.0]
    assert len(flares) == 1
    assert flares[0].class_type == "M5.0"


def test_donki_503_exhausted_raises() -> None:
    delays: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable")

    client = DonkiClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        redis_client=_FakeRedis(fail=True),  # type: ignore[arg-type]
        max_retries=2,
        base_delay=0.25,
        sleep_fn=delays.append,
    )

    with pytest.raises(httpx.HTTPStatusError):
        client.fetch_gst(start_date=date(2026, 12, 1), end_date=date(2026, 12, 3))

    assert delays == [0.25, 0.5]


def test_donki_redis_cache_hit_skips_http() -> None:
    http_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(
            200,
            json=[{"sepID": "2026-12-03T04:00:00-SEP-001", "eventTime": "2026-12-03T04:00Z"}],
        )

    fake_redis = _FakeRedis()
    client = DonkiClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        redis_client=fake_redis,  # type: ignore[arg-type]
    )

    first = client.fetch_sep(start_date=date(2026, 12, 1), end_date=date(2026, 12, 3))
    second = client.fetch_sep(start_date=date(2026, 12, 1), end_date=date(2026, 12, 3))

    assert http_calls == 1
    assert first == second


def test_celestrak_fetch_omm_supports_6_digit_and_caches() -> None:
    seen_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_params.append(dict(request.url.params))
        catnr = int(request.url.params["CATNR"])
        return httpx.Response(200, json=[_sample_iss_omm(catnr=catnr)])

    fake_redis = _FakeRedis()
    client = CelesTrakClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        redis_client=fake_redis,  # type: ignore[arg-type]
    )

    iss = client.fetch_omm()
    iss_cached = client.fetch_omm(25544)
    sat_6digit = client.fetch_omm(123456)

    assert iss.norad_cat_id == 25544
    assert iss_cached == iss
    assert sat_6digit.norad_cat_id == 123456
    assert len(seen_params) == 2
    assert seen_params[0] == {"CATNR": "25544", "FORMAT": "json"}
    assert seen_params[1] == {"CATNR": "123456", "FORMAT": "json"}
    ttl, raw_cached = fake_redis.store["aether:celestrak:omm:25544"]
    assert ttl == DEFAULT_CELESTRAK_CACHE_TTL_SECONDS
    assert json.loads(raw_cached)["NORAD_CAT_ID"] == 25544
    assert iss.epoch_age_hours(datetime(2026, 12, 3, 10, 0, tzinfo=UTC)) == pytest.approx(4.0)


def test_celestrak_redis_unavailable_fallback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[_sample_iss_omm()])

    client = CelesTrakClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        redis_client=_FakeRedis(fail=True),  # type: ignore[arg-type]
    )
    record = client.fetch_omm()
    assert record.norad_cat_id == 25544


def test_orbital_propagate_fresh_and_stale_omm() -> None:
    omm = _sample_iss_omm(epoch="2026-12-03T06:00:00.000000")

    fresh_state = propagate_omm(omm, at_time=datetime(2026, 12, 3, 10, 0, tzinfo=UTC))
    assert fresh_state.is_stale is False
    assert fresh_state.epoch_age_hours == pytest.approx(4.0)
    assert -90.0 <= fresh_state.latitude_deg <= 90.0
    assert -180.0 <= fresh_state.longitude_deg <= 180.0
    assert 350.0 <= fresh_state.altitude_km <= 460.0
    assert fresh_state.inclination_deg == pytest.approx(51.6416)

    stale_time = datetime(2026, 12, 3, 6, 0, tzinfo=UTC) + timedelta(hours=73)
    stale_state = propagate_omm(omm, at_time=stale_time)
    assert stale_state.is_stale is True
    assert stale_state.epoch_age_hours == pytest.approx(73.0)


def test_risk_engine_correlates_leo_hazards_and_geo_and_quiet() -> None:
    leo_state = propagate_omm(
        _sample_iss_omm(epoch="2026-12-01T00:00:00.000000"),
        at_time=datetime(2026, 12, 5, 0, 0, tzinfo=UTC),
    )
    assert leo_state.is_stale is True

    events = DonkiEvents.model_validate(
        {
            "flares": [
                {
                    "flrID": "FLR-1",
                    "beginTime": "2026-12-04T20:00Z",
                    "classType": "X2.0",
                }
            ],
            "cmes": [
                {
                    "activityID": "CME-1",
                    "startTime": "2026-12-04T20:15Z",
                    "cmeAnalyses": [{"speed": 1200.0, "isMostAccurate": True}],
                }
            ],
            "seps": [{"sepID": "SEP-1", "eventTime": "2026-12-04T21:00Z"}],
            "gsts": [
                {
                    "gstID": "GST-1",
                    "startTime": "2026-12-04T22:00Z",
                    "allKpIndex": [{"kpIndex": 7.5}],
                }
            ],
        }
    )

    evidence = assess_space_weather_risk(leo_state, events)
    assert isinstance(evidence, DeterministicRiskEvidence)
    assert evidence.orbital_regime == "LEO"
    assert evidence.is_stale_ephemeris is True
    assert evidence.data_quality == "STALE_EPHEMERIS"
    assert evidence.active_event_ids == ["FLR-1", "CME-1", "SEP-1", "GST-1"]
    categories = {h.category: h for h in evidence.hazards}
    assert set(categories) == {"ATMOSPHERIC_DRAG", "RADIATION_SEU", "RADIO_BLACKOUT"}
    assert categories["ATMOSPHERIC_DRAG"].severity == "SEVERE"
    assert categories["RADIATION_SEU"].severity == "HIGH"
    assert categories["RADIO_BLACKOUT"].severity == "HIGH"
    assert evidence.overall_risk_level == "SEVERE"

    quiet = assess_space_weather_risk(leo_state, DonkiEvents())
    assert quiet.overall_risk_level == "LOW"
    assert quiet.overall_risk_score == 0.0
    assert quiet.hazards == []

    geo_state = OrbitalState(
        norad_cat_id=999999,
        object_name="GEO-SAT",
        timestamp=datetime(2026, 12, 5, 0, 0, tzinfo=UTC),
        epoch=datetime(2026, 12, 4, 20, 0, tzinfo=UTC),
        epoch_age_hours=4.0,
        is_stale=False,
        latitude_deg=0.1,
        longitude_deg=-75.0,
        altitude_km=35786.0,
        inclination_deg=0.05,
    )
    geo_evidence = assess_space_weather_risk(geo_state, events)
    assert geo_evidence.orbital_regime == "GEO"
    assert geo_evidence.data_quality == "NOMINAL"
    geo_categories = {h.category for h in geo_evidence.hazards}
    assert "GEOMAGNETIC_CHARGING" in geo_categories
    assert "ATMOSPHERIC_DRAG" not in geo_categories
