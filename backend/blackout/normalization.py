"""Strict unit normalization and artifact rejection for BLACKOUT sensor streams.

Guarantees:
    - Preserves ALL raw observations and source provenance columns untouched.
    - Never silently applies modulo 360 to invalid wind directions (e.g. 400.0, 721.0).
    - Treats -999 sentinel explicitly as missing (distinct from NaN and out-of-range).
    - Normalizes thermal readings ('pct' -> /100.0, 'fraction' -> as-is) with unit tracking.
    - Normalizes wind speed ('km/h' -> /3.6, 'm/s' -> as-is) with unit tracking.
    - Flags quality_hint explicitly as UNCALIBRATED (never treated as reliability probability).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from backend.blackout.schemas import (
    AuditStats,
    HUMIDITY_MAX_PCT,
    HUMIDITY_MIN_PCT,
    KMH_TO_MS,
    SENTINEL_MISSING,
    TEMP_MAX_C,
    TEMP_MIN_C,
    THERMAL_MAX_FRAC,
    THERMAL_MIN_FRAC,
    WIND_DIR_MAX_DEG,
    WIND_DIR_MIN_DEG,
    WIND_SPEED_MAX_MS,
    WIND_SPEED_MIN_MS,
)


def _is_sentinel(series: pd.Series) -> np.ndarray:
    num = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    return np.isfinite(num) & (num == SENTINEL_MISSING)


def normalize_thermal_packets(df: pd.DataFrame) -> Tuple[pd.DataFrame, AuditStats]:
    """Normalize thermal_packets without discarding raw values or provenance.

    Adds columns:
        - thermal_raw_value (copy of original thermal_value)
        - thermal_raw_unit (copy of original thermal_unit)
        - thermal_norm (float64 in [0, 1] or NaN if invalid/missing)
        - thermal_status ('valid' | 'missing_nan' | 'missing_sentinel' |
                          'unknown_unit' | 'out_of_range_low' | 'out_of_range_high')
        - is_valid_thermal (bool)
        - quality_hint_is_calibrated (always False — explicit safeguard)
    """
    required = {
        "scenario_id",
        "packet_id",
        "source_id",
        "cell_id",
        "event_step",
        "available_step",
        "thermal_value",
        "thermal_unit",
        "quality_hint",
    }
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise ValueError(f"thermal_packets missing required column(s): {missing_cols}")

    out = df.copy()
    out["thermal_raw_value"] = out["thermal_value"]
    out["thermal_raw_unit"] = out["thermal_unit"]

    raw_num = pd.to_numeric(out["thermal_value"], errors="coerce").to_numpy(dtype=np.float64)
    units = out["thermal_unit"].astype(str).str.strip().str.lower().to_numpy()

    is_nan = ~np.isfinite(raw_num)
    is_sent = (~is_nan) & (raw_num == SENTINEL_MISSING)
    is_pct = units == "pct"
    is_frac = units == "fraction"
    unknown_unit = ~(is_pct | is_frac)

    norm = np.full(len(out), np.nan, dtype=np.float64)
    valid_unit_num = (~is_nan) & (~is_sent) & (~unknown_unit)
    norm[valid_unit_num & is_frac] = raw_num[valid_unit_num & is_frac]
    norm[valid_unit_num & is_pct] = raw_num[valid_unit_num & is_pct] / 100.0

    is_low = valid_unit_num & (norm < THERMAL_MIN_FRAC)
    is_high = valid_unit_num & (norm > THERMAL_MAX_FRAC)
    is_valid = valid_unit_num & (~is_low) & (~is_high)

    # Set rejected out-of-range readings to NaN in normalized column (raw kept intact!)
    norm_clean = np.where(is_valid, norm, np.nan)

    status = np.full(len(out), "valid", dtype=object)
    status[is_nan] = "missing_nan"
    status[is_sent] = "missing_sentinel"
    status[unknown_unit & (~is_nan) & (~is_sent)] = "unknown_unit"
    status[is_low] = "out_of_range_low"
    status[is_high] = "out_of_range_high"

    out["thermal_norm"] = norm_clean
    out["thermal_status"] = status
    out["is_valid_thermal"] = is_valid
    out["quality_hint_is_calibrated"] = False

    stats = AuditStats(
        stage="normalize_thermal_packets",
        input_rows=len(df),
        output_rows=len(out),
        counts={
            "valid": int(is_valid.sum()),
            "pct_normalized": int((valid_unit_num & is_pct).sum()),
            "fraction_kept": int((valid_unit_num & is_frac).sum()),
            "missing_nan": int(is_nan.sum()),
            "missing_sentinel_neg999": int(is_sent.sum()),
            "unknown_unit": int((unknown_unit & (~is_nan) & (~is_sent)).sum()),
            "out_of_range_low": int(is_low.sum()),
            "out_of_range_high": int(is_high.sum()),
        },
        notes=[
            "Raw thermal_value and thermal_unit preserved in thermal_raw_value/thermal_raw_unit.",
            "quality_hint is explicitly marked uncalibrated (quality_hint_is_calibrated=False).",
        ],
    )
    return out, stats


def normalize_weather_packets(df: pd.DataFrame) -> Tuple[pd.DataFrame, AuditStats]:
    """Normalize weather_packets strictly rejecting sentinels, outliers, and invalid angles.

    CRITICAL: Never applies `% 360` to out-of-range wind directions (e.g. 400.0 or 721.0).
    Those are recorded as `invalid_direction_range` with `wind_from_deg_clean = NaN`.
    """
    required = {
        "scenario_id",
        "packet_id",
        "station_id",
        "event_step",
        "available_step",
        "x_m",
        "y_m",
        "wind_speed",
        "speed_unit",
        "wind_from_deg",
        "temp_c",
        "humidity_pct",
    }
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise ValueError(f"weather_packets missing required column(s): {missing_cols}")

    out = df.copy()
    # Preserve raw columns explicitly
    out["wind_speed_raw"] = out["wind_speed"]
    out["speed_unit_raw"] = out["speed_unit"]
    out["wind_from_deg_raw"] = out["wind_from_deg"]
    out["temp_c_raw"] = out["temp_c"]
    out["humidity_pct_raw"] = out["humidity_pct"]

    n = len(out)
    units = out["speed_unit"].astype(str).str.strip().str.lower().to_numpy()
    is_kmh = units == "km/h"
    is_ms = units == "m/s"
    unknown_speed_unit = ~(is_kmh | is_ms)

    # 1. Wind speed -> m/s
    ws_raw = pd.to_numeric(out["wind_speed"], errors="coerce").to_numpy(dtype=np.float64)
    ws_nan = ~np.isfinite(ws_raw)
    ws_sent = (~ws_nan) & (ws_raw == SENTINEL_MISSING)
    ws_conv = np.full(n, np.nan, dtype=np.float64)
    ws_ok_unit = (~ws_nan) & (~ws_sent) & (~unknown_speed_unit)
    ws_conv[ws_ok_unit & is_ms] = ws_raw[ws_ok_unit & is_ms]
    ws_conv[ws_ok_unit & is_kmh] = ws_raw[ws_ok_unit & is_kmh] * KMH_TO_MS
    ws_low = ws_ok_unit & (ws_conv < WIND_SPEED_MIN_MS)
    ws_high = ws_ok_unit & (ws_conv > WIND_SPEED_MAX_MS)
    ws_valid = ws_ok_unit & (~ws_low) & (~ws_high)
    ws_status = np.full(n, "valid", dtype=object)
    ws_status[ws_nan] = "missing_nan"
    ws_status[ws_sent] = "missing_sentinel"
    ws_status[unknown_speed_unit & (~ws_nan) & (~ws_sent)] = "unknown_unit"
    ws_status[ws_low] = "out_of_range_low"
    ws_status[ws_high] = "out_of_range_high"

    # 2. Wind direction — STRICT [0, 360] check; NEVER modulo 360!
    wd_raw = pd.to_numeric(out["wind_from_deg"], errors="coerce").to_numpy(dtype=np.float64)
    wd_nan = ~np.isfinite(wd_raw)
    wd_sent = (~wd_nan) & (wd_raw == SENTINEL_MISSING)
    wd_oob = (~wd_nan) & (~wd_sent) & ((wd_raw < WIND_DIR_MIN_DEG) | (wd_raw > WIND_DIR_MAX_DEG))
    wd_valid = (~wd_nan) & (~wd_sent) & (~wd_oob)
    wd_status = np.full(n, "valid", dtype=object)
    wd_status[wd_nan] = "missing_nan"
    wd_status[wd_sent] = "missing_sentinel"
    wd_status[wd_oob] = "invalid_direction_range"

    # 3. Temperature (C)
    t_raw = pd.to_numeric(out["temp_c"], errors="coerce").to_numpy(dtype=np.float64)
    t_nan = ~np.isfinite(t_raw)
    t_sent = (~t_nan) & (t_raw == SENTINEL_MISSING)
    t_oob = (~t_nan) & (~t_sent) & ((t_raw < TEMP_MIN_C) | (t_raw > TEMP_MAX_C))
    t_valid = (~t_nan) & (~t_sent) & (~t_oob)
    t_status = np.full(n, "valid", dtype=object)
    t_status[t_nan] = "missing_nan"
    t_status[t_sent] = "missing_sentinel"
    t_status[t_oob] = "out_of_range"

    # 4. Humidity (%)
    rh_raw = pd.to_numeric(out["humidity_pct"], errors="coerce").to_numpy(dtype=np.float64)
    rh_nan = ~np.isfinite(rh_raw)
    rh_sent = (~rh_nan) & (rh_raw == SENTINEL_MISSING)
    rh_oob = (~rh_nan) & (~rh_sent) & ((rh_raw < HUMIDITY_MIN_PCT) | (rh_raw > HUMIDITY_MAX_PCT))
    rh_valid = (~rh_nan) & (~rh_sent) & (~rh_oob)
    rh_status = np.full(n, "valid", dtype=object)
    rh_status[rh_nan] = "missing_nan"
    rh_status[rh_sent] = "missing_sentinel"
    rh_status[rh_oob] = "out_of_range"

    out["wind_speed_ms"] = np.where(ws_valid, ws_conv, np.nan)
    out["wind_speed_status"] = ws_status
    out["is_valid_wind_speed"] = ws_valid

    out["wind_from_deg_clean"] = np.where(wd_valid, wd_raw, np.nan)
    out["wind_dir_status"] = wd_status
    out["is_valid_wind_dir"] = wd_valid

    # Blowing-TOWARD velocity vectors (only when BOTH speed and direction are valid)
    both_wind = ws_valid & wd_valid
    rad = np.radians(np.where(both_wind, wd_raw, 0.0))
    out["wind_u_east_ms"] = np.where(both_wind, -ws_conv * np.sin(rad), np.nan)
    out["wind_v_north_ms"] = np.where(both_wind, -ws_conv * np.cos(rad), np.nan)
    out["is_valid_wind_vector"] = both_wind

    out["temp_c_clean"] = np.where(t_valid, t_raw, np.nan)
    out["temp_status"] = t_status
    out["is_valid_temp"] = t_valid

    out["humidity_pct_clean"] = np.where(rh_valid, rh_raw, np.nan)
    out["humidity_status"] = rh_status
    out["is_valid_humidity"] = rh_valid

    notes: List[str] = [
        "Wind speeds converted from km/h to m/s (* 1/3.6); extreme spikes > 40 m/s rejected.",
        "Invalid wind directions outside [0, 360] rejected explicitly (NEVER modulo 360).",
        "-999 sentinel values converted to NaN in cleaned columns with raw values preserved.",
    ]
    stats = AuditStats(
        stage="normalize_weather_packets",
        input_rows=len(df),
        output_rows=len(out),
        counts={
            "wind_speed_valid": int(ws_valid.sum()),
            "wind_speed_kmh_converted": int((ws_ok_unit & is_kmh).sum()),
            "wind_speed_missing_sentinel": int(ws_sent.sum()),
            "wind_speed_missing_nan": int(ws_nan.sum()),
            "wind_speed_out_of_range": int((ws_low | ws_high).sum()),
            "wind_dir_valid": int(wd_valid.sum()),
            "wind_dir_missing_sentinel": int(wd_sent.sum()),
            "wind_dir_missing_nan": int(wd_nan.sum()),
            "wind_dir_invalid_range": int(wd_oob.sum()),
            "wind_vector_valid": int(both_wind.sum()),
            "temp_valid": int(t_valid.sum()),
            "temp_missing_sentinel": int(t_sent.sum()),
            "temp_missing_nan": int(t_nan.sum()),
            "humidity_valid": int(rh_valid.sum()),
            "humidity_missing_sentinel": int(rh_sent.sum()),
            "humidity_missing_nan": int(rh_nan.sum()),
            "humidity_out_of_range": int(rh_oob.sum()),
        },
        notes=notes,
    )
    return out, stats
