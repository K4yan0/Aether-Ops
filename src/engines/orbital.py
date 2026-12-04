from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel
from sgp4 import omm as sgp4_omm
from sgp4.api import SGP4_ERRORS, Satrec, jday

from ingestion.celestrak import OMMRecord

STALE_EPOCH_HOURS = 72.0

# WGS84 ellipsoid parameters (km)
_WGS84_A_KM = 6378.137
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


class OrbitalState(BaseModel):
    """Deterministic orbital propagation output from SGP4."""

    norad_cat_id: int
    object_name: str
    timestamp: datetime
    epoch: datetime
    epoch_age_hours: float
    is_stale: bool
    latitude_deg: float
    longitude_deg: float
    altitude_km: float
    inclination_deg: float


def _gmst_radians(jd_ut1: float) -> float:
    """Compute Greenwich Mean Sidereal Time in radians using IAU-82 / Vallado."""
    t_ut1 = (jd_ut1 - 2451545.0) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * t_ut1
        + 0.093104 * t_ut1**2
        - 6.2e-6 * t_ut1**3
    )
    return ((gmst_sec % 86400.0) / 86400.0) * 2.0 * math.pi


def _teme_to_geodetic(
    position_km: tuple[float, float, float], jd_ut1: float
) -> tuple[float, float, float]:
    """Convert TEME (x, y, z) km coordinates to WGS84 (lat_deg, lon_deg, alt_km)."""
    x, y, z = position_km
    gmst = _gmst_radians(jd_ut1)
    cos_g = math.cos(gmst)
    sin_g = math.sin(gmst)

    x_ecef = cos_g * x + sin_g * y
    y_ecef = -sin_g * x + cos_g * y
    z_ecef = z

    lon_rad = math.atan2(y_ecef, x_ecef)
    r_xy = math.hypot(x_ecef, y_ecef)

    if r_xy == 0.0:
        lat_rad = math.copysign(math.pi / 2.0, z_ecef)
        alt_km = abs(z_ecef) - _WGS84_A_KM * math.sqrt(1.0 - _WGS84_E2)
        return math.degrees(lat_rad), math.degrees(lon_rad), alt_km

    lat_rad = math.atan2(z_ecef, r_xy * (1.0 - _WGS84_E2))
    n = _WGS84_A_KM
    for _ in range(6):
        sin_lat = math.sin(lat_rad)
        n = _WGS84_A_KM / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
        lat_rad = math.atan2(z_ecef + _WGS84_E2 * n * sin_lat, r_xy)

    cos_lat = math.cos(lat_rad)
    if abs(cos_lat) > 1e-10:
        alt_km = r_xy / cos_lat - n
    else:
        alt_km = abs(z_ecef) - _WGS84_A_KM * math.sqrt(1.0 - _WGS84_E2)

    return math.degrees(lat_rad), math.degrees(lon_rad), alt_km


def propagate_omm(
    omm_record: OMMRecord | Mapping[str, Any],
    *,
    at_time: datetime | None = None,
) -> OrbitalState:
    """Propagate an OMM record deterministically with SGP4 and flag stale epochs (>72h)."""
    record = (
        omm_record
        if isinstance(omm_record, OMMRecord)
        else OMMRecord.model_validate(omm_record)
    )
    target = at_time or datetime.now(UTC)
    target_utc = target.replace(tzinfo=UTC) if target.tzinfo is None else target.astimezone(UTC)

    epoch_age = record.epoch_age_hours(target_utc)
    is_stale = epoch_age > STALE_EPOCH_HOURS

    sat = Satrec()
    sgp4_omm.initialize(sat, record.to_sgp4_fields())

    jd, fr = jday(
        target_utc.year,
        target_utc.month,
        target_utc.day,
        target_utc.hour,
        target_utc.minute,
        target_utc.second + target_utc.microsecond / 1_000_000.0,
    )
    error_code, position_km, _ = sat.sgp4(jd, fr)
    if error_code != 0:
        detail = SGP4_ERRORS.get(error_code, "unknown error")
        raise ValueError(f"SGP4 propagation failed (code {error_code}): {detail}")

    pos = (float(position_km[0]), float(position_km[1]), float(position_km[2]))
    lat_deg, lon_deg, alt_km = _teme_to_geodetic(pos, jd + fr)

    return OrbitalState(
        norad_cat_id=record.norad_cat_id,
        object_name=record.object_name,
        timestamp=target_utc,
        epoch=record.epoch,
        epoch_age_hours=epoch_age,
        is_stale=is_stale,
        latitude_deg=lat_deg,
        longitude_deg=lon_deg,
        altitude_km=alt_km,
        inclination_deg=record.inclination,
    )
