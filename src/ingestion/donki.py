from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal, TypeVar

import httpx
import redis
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ingestion._utils import (
    cache_get_json,
    cache_set_json,
    default_redis_client,
    get_json_with_backoff,
)

DONKI_BASE_URL = "https://ccmc.gsfc.nasa.gov/DONKI-API/get"
DEFAULT_DONKI_CACHE_TTL_SECONDS = 900

DonkiEventType = Literal["FLR", "CME", "SEP", "GST"]
ModelT = TypeVar("ModelT", bound=BaseModel)


class _DonkiModel(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")


def _none_to_empty_list(value: Any) -> Any:
    return [] if value is None else value


class FlareEvent(_DonkiModel):
    flr_id: str = Field(alias="flrID")
    begin_time: datetime = Field(alias="beginTime")
    peak_time: datetime | None = Field(default=None, alias="peakTime")
    end_time: datetime | None = Field(default=None, alias="endTime")
    class_type: str = Field(alias="classType")
    source_location: str | None = Field(default=None, alias="sourceLocation")
    active_region_num: int | None = Field(default=None, alias="activeRegionNum")


class CMEAnalysis(_DonkiModel):
    speed: float | None = None
    type: str | None = None
    half_angle: float | None = Field(default=None, alias="halfAngle")
    is_most_accurate: bool | None = Field(default=None, alias="isMostAccurate")


class CMEEvent(_DonkiModel):
    activity_id: str = Field(alias="activityID")
    start_time: datetime = Field(alias="startTime")
    source_location: str | None = Field(default=None, alias="sourceLocation")
    note: str | None = None
    cme_analyses: list[CMEAnalysis] = Field(default_factory=list, alias="cmeAnalyses")

    @field_validator("cme_analyses", mode="before")
    @classmethod
    def _coerce_analyses(cls, value: Any) -> Any:
        return _none_to_empty_list(value)


class SEPEvent(_DonkiModel):
    sep_id: str = Field(alias="sepID")
    event_time: datetime = Field(alias="eventTime")


class KpIndex(_DonkiModel):
    observed_time: datetime | None = Field(default=None, alias="observedTime")
    kp_index: float = Field(alias="kpIndex")
    source: str | None = None


class GSTEvent(_DonkiModel):
    gst_id: str = Field(alias="gstID")
    start_time: datetime = Field(alias="startTime")
    all_kp_index: list[KpIndex] = Field(default_factory=list, alias="allKpIndex")

    @field_validator("all_kp_index", mode="before")
    @classmethod
    def _coerce_kp_list(cls, value: Any) -> Any:
        return _none_to_empty_list(value)


class DonkiEvents(BaseModel):
    flares: list[FlareEvent] = Field(default_factory=list)
    cmes: list[CMEEvent] = Field(default_factory=list)
    seps: list[SEPEvent] = Field(default_factory=list)
    gsts: list[GSTEvent] = Field(default_factory=list)


class DonkiClient:
    """Client for the keyless NASA CCMC DONKI API with Redis caching and 5xx backoff."""

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        redis_client: redis.Redis | None = None,
        redis_url: str = "redis://localhost:6379/0",
        cache_ttl_seconds: int = DEFAULT_DONKI_CACHE_TTL_SECONDS,
        max_retries: int = 3,
        base_delay: float = 0.5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http_client = http_client or httpx.Client(timeout=15.0)
        self._owns_http_client = http_client is None
        self._redis_client = redis_client if redis_client is not None else default_redis_client(
            redis_url
        )
        self._cache_ttl_seconds = cache_ttl_seconds
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._sleep_fn = sleep_fn

    def close(self) -> None:
        if self._owns_http_client:
            self._http_client.close()

    def _fetch_typed(
        self,
        event_type: DonkiEventType,
        model_cls: type[ModelT],
        *,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> list[ModelT]:
        resolved_end = end_date or datetime.now(UTC).date()
        resolved_start = start_date or (resolved_end - timedelta(days=3))
        start_str = resolved_start.isoformat()
        end_str = resolved_end.isoformat()
        cache_key = f"aether:donki:{event_type}:{start_str}:{end_str}"

        cached = cache_get_json(self._redis_client, cache_key)
        if isinstance(cached, list):
            return [model_cls.model_validate(item) for item in cached]

        payload = get_json_with_backoff(
            self._http_client,
            f"{DONKI_BASE_URL}/{event_type}",
            params={"startDate": start_str, "endDate": end_str},
            max_retries=self._max_retries,
            base_delay=self._base_delay,
            sleep_fn=self._sleep_fn,
        )
        records = payload if isinstance(payload, list) else []
        cache_set_json(self._redis_client, cache_key, records, self._cache_ttl_seconds)
        return [model_cls.model_validate(item) for item in records]

    def fetch_flr(
        self, *, start_date: date | None = None, end_date: date | None = None
    ) -> list[FlareEvent]:
        return self._fetch_typed("FLR", FlareEvent, start_date=start_date, end_date=end_date)

    def fetch_cme(
        self, *, start_date: date | None = None, end_date: date | None = None
    ) -> list[CMEEvent]:
        return self._fetch_typed("CME", CMEEvent, start_date=start_date, end_date=end_date)

    def fetch_sep(
        self, *, start_date: date | None = None, end_date: date | None = None
    ) -> list[SEPEvent]:
        return self._fetch_typed("SEP", SEPEvent, start_date=start_date, end_date=end_date)

    def fetch_gst(
        self, *, start_date: date | None = None, end_date: date | None = None
    ) -> list[GSTEvent]:
        return self._fetch_typed("GST", GSTEvent, start_date=start_date, end_date=end_date)

    def fetch_all(
        self, *, start_date: date | None = None, end_date: date | None = None
    ) -> DonkiEvents:
        return DonkiEvents(
            flares=self.fetch_flr(start_date=start_date, end_date=end_date),
            cmes=self.fetch_cme(start_date=start_date, end_date=end_date),
            seps=self.fetch_sep(start_date=start_date, end_date=end_date),
            gsts=self.fetch_gst(start_date=start_date, end_date=end_date),
        )
