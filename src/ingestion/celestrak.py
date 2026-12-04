from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import redis
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ingestion._utils import (
    cache_get_json,
    cache_set_json,
    default_redis_client,
    get_json_with_backoff,
)

CELESTRAK_OMM_URL = "https://celestrak.org/NORAD/elements/gp.php"
DEFAULT_NORAD_ID = 25544
DEFAULT_CELESTRAK_CACHE_TTL_SECONDS = 7200


class OMMRecord(BaseModel):
    """Orbital Mean-Elements Message (OMM) JSON record from CelesTrak."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    object_name: str = Field(alias="OBJECT_NAME")
    object_id: str = Field(alias="OBJECT_ID")
    epoch: datetime = Field(alias="EPOCH")
    mean_motion: float = Field(alias="MEAN_MOTION")
    eccentricity: float = Field(alias="ECCENTRICITY")
    inclination: float = Field(alias="INCLINATION")
    ra_of_asc_node: float = Field(alias="RA_OF_ASC_NODE")
    arg_of_pericenter: float = Field(alias="ARG_OF_PERICENTER")
    mean_anomaly: float = Field(alias="MEAN_ANOMALY")
    ephemeris_type: int = Field(default=0, alias="EPHEMERIS_TYPE")
    classification_type: str = Field(default="U", alias="CLASSIFICATION_TYPE")
    norad_cat_id: int = Field(alias="NORAD_CAT_ID", gt=0)
    element_set_no: int = Field(default=999, alias="ELEMENT_SET_NO")
    rev_at_epoch: int = Field(default=0, alias="REV_AT_EPOCH")
    bstar: float = Field(default=0.0, alias="BSTAR")
    mean_motion_dot: float = Field(default=0.0, alias="MEAN_MOTION_DOT")
    mean_motion_ddot: float = Field(default=0.0, alias="MEAN_MOTION_DDOT")

    @field_validator("epoch", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    def epoch_age_hours(self, reference_time: datetime | None = None) -> float:
        """Compute element epoch age in hours relative to reference_time (UTC)."""
        ref = reference_time or datetime.now(UTC)
        ref_utc = ref.replace(tzinfo=UTC) if ref.tzinfo is None else ref.astimezone(UTC)
        return (ref_utc - self.epoch).total_seconds() / 3600.0

    def to_sgp4_fields(self) -> dict[str, Any]:
        """Return uppercase OMM field mapping formatted for sgp4.omm.initialize."""
        data = self.model_dump(by_alias=True)
        data["EPOCH"] = self.epoch.strftime("%Y-%m-%dT%H:%M:%S.%f")
        return data


class CelesTrakClient:
    """Client for CelesTrak OMM JSON GP elements with 2-hour Redis caching."""

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        redis_client: redis.Redis | None = None,
        redis_url: str = "redis://localhost:6379/0",
        cache_ttl_seconds: int = DEFAULT_CELESTRAK_CACHE_TTL_SECONDS,
        max_retries: int = 3,
        base_delay: float = 0.5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http_client = http_client or httpx.Client(timeout=15.0)
        self._owns_http_client = http_client is None
        self._redis_client = (
            redis_client if redis_client is not None else default_redis_client(redis_url)
        )
        self._cache_ttl_seconds = cache_ttl_seconds
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._sleep_fn = sleep_fn

    def close(self) -> None:
        if self._owns_http_client:
            self._http_client.close()

    def fetch_omm(self, norad_id: int = DEFAULT_NORAD_ID) -> OMMRecord:
        """Fetch an OMM JSON record for a NORAD catalog ID (supports 6-digit IDs)."""
        if norad_id <= 0:
            raise ValueError(f"norad_id must be positive, got {norad_id}")

        cache_key = f"aether:celestrak:omm:{norad_id}"
        cached = cache_get_json(self._redis_client, cache_key)
        if isinstance(cached, dict):
            return OMMRecord.model_validate(cached)

        payload = get_json_with_backoff(
            self._http_client,
            CELESTRAK_OMM_URL,
            params={"CATNR": norad_id, "FORMAT": "json"},
            max_retries=self._max_retries,
            base_delay=self._base_delay,
            sleep_fn=self._sleep_fn,
        )
        if not isinstance(payload, list) or not payload:
            raise ValueError(f"No OMM data found for NORAD catalog ID {norad_id}")

        record = OMMRecord.model_validate(payload[0])
        cache_set_json(
            self._redis_client,
            cache_key,
            record.model_dump(by_alias=True, mode="json"),
            self._cache_ttl_seconds,
        )
        return record
