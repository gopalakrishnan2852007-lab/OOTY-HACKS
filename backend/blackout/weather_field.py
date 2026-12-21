"""Causal spatial IDW weather-field reconstruction and wind-shift trend models.

Guarantees:
    - Consumes ONLY weather packets already filtered to `available_step <= cutoff_step`.
    - Uses exact station coordinates `(x_m, y_m)` and grid cell coordinates
      `x_m = col * 100.0`, `y_m = row * 100.0`.
    - Performs local Inverse-Distance Weighting (IDW) on valid blowing-TOWARD
      wind vectors `(u_east_ms, v_north_ms)` with explicit regional fallback when
      local station coverage is insufficient.
    - Provides persistence + damped trend baseline AND experimental wind-cone
      ensemble vectors without ever touching future weather packets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.blackout.reliability import fuse_weather_observations
from backend.blackout.schemas import CELL_SIZE_M, GRID_COLS, GRID_ROWS


@dataclass
class WeatherFieldState:
    """Reconstructed causal 64x64 weather field at or before cutoff_step."""

    cutoff_step: int
    target_step: int
    wind_u_east_ms: np.ndarray        # (64, 64) float64
    wind_v_north_ms: np.ndarray       # (64, 64) float64
    wind_speed_ms: np.ndarray         # (64, 64) float64
    wind_from_deg: np.ndarray         # (64, 64) float64
    temp_c: np.ndarray                # (64, 64) float64
    humidity_pct: np.ndarray          # (64, 64) float64
    local_idw_mask: np.ndarray        # (64, 64) bool (True=local IDW, False=regional fallback)
    uncertainty: np.ndarray           # (64, 64) float64 in [0, 1]
    method: str
    n_valid_stations_used: int
    regional_fallback_cells: int
    notes: List[str] = field(default_factory=list)


def _grid_xy() -> Tuple[np.ndarray, np.ndarray]:
    rows, cols = np.meshgrid(
        np.arange(GRID_ROWS, dtype=np.float64),
        np.arange(GRID_COLS, dtype=np.float64),
        indexing="ij",
    )
    return cols * CELL_SIZE_M, rows * CELL_SIZE_M


def _idw_interpolate_field(
    station_x: np.ndarray,
    station_y: np.ndarray,
    values: np.ndarray,
    weights: np.ndarray,
    fallback_value: float,
    *,
    radius_m: float = 2200.0,
    min_local_stations: int = 2,
    power: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate scalar station field onto 64x64 grid with local IDW + regional fallback."""
    gx, gy = _grid_xy()
    out = np.full((GRID_ROWS, GRID_COLS), float(fallback_value), dtype=np.float64)
    local_mask = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
    if len(values) == 0:
        return out, local_mask

    # Compute distance matrix: (4096, n_stations)
    dx = gx.ravel()[:, None] - station_x[None, :]
    dy = gy.ravel()[:, None] - station_y[None, :]
    dist = np.hypot(dx, dy)
    in_radius = dist <= radius_m
    local_counts = in_radius.sum(axis=1)
    has_local = local_counts >= min_local_stations

    # Exact hit protection (avoid divide-by-zero)
    inv_d = np.where(in_radius, 1.0 / np.maximum(dist, 10.0) ** power, 0.0)
    eff_w = inv_d * weights[None, :]
    w_sum = eff_w.sum(axis=1)

    flat_out = np.full(GRID_ROWS * GRID_COLS, float(fallback_value), dtype=np.float64)
    ok = has_local & (w_sum > 0.0)
    if np.any(ok):
        flat_out[ok] = (eff_w[ok] @ values) / w_sum[ok]
    return flat_out.reshape((GRID_ROWS, GRID_COLS)), ok.reshape((GRID_ROWS, GRID_COLS))


def build_causal_weather_field(
    causal_weather_df: pd.DataFrame,
    *,
    cutoff_step: int,
    target_step: Optional[int] = None,
    recency_half_life_steps: float = 3.0,
    radius_m: float = 2200.0,
    min_local_stations: int = 2,
    trend_damping: float = 0.5,
    max_trend_deg_per_step: float = 8.0,
) -> WeatherFieldState:
    """Reconstruct a 64x64 causal weather field using local IDW + regional fallback.

    When `target_step > cutoff_step`, applies persistence + damped angular/speed trend
    estimated strictly from causal weather packets (`event_step <= cutoff_step`).
    Uncertainty increases explicitly with `horizon = max(0, target_step - cutoff_step)`.
    """
    eff_target = int(cutoff_step) if target_step is None else int(target_step)
    horizon = max(0, eff_target - int(cutoff_step))

    if len(causal_weather_df) > 0 and (causal_weather_df["available_step"] > cutoff_step).any():
        raise AssertionError("CAUSAL LEAK in build_causal_weather_field: available_step > cutoff_step")

    regional = fuse_weather_observations(
        causal_weather_df, recency_half_life_steps=recency_half_life_steps
    )
    reg_u = float(regional["wind_u_east_ms"]) if regional["wind_u_east_ms"] is not None else 0.0
    reg_v = float(regional["wind_v_north_ms"]) if regional["wind_v_north_ms"] is not None else 0.0
    reg_t = float(regional["temp_c"]) if regional["temp_c"] is not None else 25.0
    reg_rh = float(regional["humidity_pct"]) if regional["humidity_pct"] is not None else 45.0

    # Aggregate valid latest vector per station using ONLY causal packets
    valid_vec = causal_weather_df[causal_weather_df["is_valid_wind_vector"]].copy()
    decay_k = float(np.log(2.0) / max(recency_half_life_steps, 0.5))
    notes: List[str] = []

    if valid_vec.empty:
        zeros = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float64)
        return WeatherFieldState(
            cutoff_step=int(cutoff_step),
            target_step=eff_target,
            wind_u_east_ms=zeros,
            wind_v_north_ms=zeros,
            wind_speed_ms=zeros,
            wind_from_deg=zeros,
            temp_c=np.full((GRID_ROWS, GRID_COLS), reg_t, dtype=np.float64),
            humidity_pct=np.full((GRID_ROWS, GRID_COLS), reg_rh, dtype=np.float64),
            local_idw_mask=np.zeros((GRID_ROWS, GRID_COLS), dtype=bool),
            uncertainty=np.full((GRID_ROWS, GRID_COLS), 0.95, dtype=np.float64),
            method="empty_zero_fallback",
            n_valid_stations_used=0,
            regional_fallback_cells=GRID_ROWS * GRID_COLS,
            notes=["No valid causal wind vectors available; explicit zero-wind fallback used."],
        )

    # For IDW at target_step, filter to most recent event window at each station
    st_rows = []
    for st_id, grp in valid_vec.groupby("station_id"):
        g_sort = grp.sort_values(["event_step", "available_step"], ascending=[False, False])
        # Use exponential recency-weighted mean per station on valid vectors
        ages = np.maximum(float(cutoff_step) - g_sort["event_step"].to_numpy(dtype=np.float64), 0.0)
        sw = np.exp(-decay_k * ages)
        sw_sum = float(sw.sum())
        st_rows.append(
            {
                "station_id": str(st_id),
                "x_m": float(g_sort["x_m"].iloc[0]),
                "y_m": float(g_sort["y_m"].iloc[0]),
                "u": float((sw * g_sort["wind_u_east_ms"].to_numpy(dtype=np.float64)).sum() / sw_sum),
                "v": float((sw * g_sort["wind_v_north_ms"].to_numpy(dtype=np.float64)).sum() / sw_sum),
                "w": float(np.exp(-decay_k * float(ages.min()))),
                "min_age": float(ages.min()),
            }
        )
    st_df = pd.DataFrame(st_rows)
    sx = st_df["x_m"].to_numpy(dtype=np.float64)
    sy = st_df["y_m"].to_numpy(dtype=np.float64)
    sw_arr = st_df["w"].to_numpy(dtype=np.float64)

    u_grid, local_mask = _idw_interpolate_field(
        sx, sy, st_df["u"].to_numpy(dtype=np.float64), sw_arr, reg_u,
        radius_m=radius_m, min_local_stations=min_local_stations,
    )
    v_grid, _ = _idw_interpolate_field(
        sx, sy, st_df["v"].to_numpy(dtype=np.float64), sw_arr, reg_v,
        radius_m=radius_m, min_local_stations=min_local_stations,
    )

    # Interpolate temp & humidity similarly when valid
    t_df = causal_weather_df[causal_weather_df["is_valid_temp"]].copy()
    if not t_df.empty:
        tg = t_df.groupby("station_id").agg(
            x_m=("x_m", "first"),
            y_m=("y_m", "first"),
            val=("temp_c_clean", "mean"),
        )
        t_grid, _ = _idw_interpolate_field(
            tg["x_m"].to_numpy(dtype=np.float64),
            tg["y_m"].to_numpy(dtype=np.float64),
            tg["val"].to_numpy(dtype=np.float64),
            np.ones(len(tg), dtype=np.float64),
            reg_t,
            radius_m=radius_m,
            min_local_stations=min_local_stations,
        )
    else:
        t_grid = np.full((GRID_ROWS, GRID_COLS), reg_t, dtype=np.float64)

    rh_df = causal_weather_df[causal_weather_df["is_valid_humidity"]].copy()
    if not rh_df.empty:
        rg = rh_df.groupby("station_id").agg(
            x_m=("x_m", "first"),
            y_m=("y_m", "first"),
            val=("humidity_pct_clean", "mean"),
        )
        rh_grid, _ = _idw_interpolate_field(
            rg["x_m"].to_numpy(dtype=np.float64),
            rg["y_m"].to_numpy(dtype=np.float64),
            rg["val"].to_numpy(dtype=np.float64),
            np.ones(len(rg), dtype=np.float64),
            reg_rh,
            radius_m=radius_m,
            min_local_stations=min_local_stations,
        )
    else:
        rh_grid = np.full((GRID_ROWS, GRID_COLS), reg_rh, dtype=np.float64)

    # Optional damped trend extrapolation strictly for horizon > 0 (causal history only!)
    method = "local_idw_with_regional_fallback"
    if horizon > 0:
        recent_steps = sorted(valid_vec["event_step"].unique())
        if len(recent_steps) >= 2:
            s_hi = int(recent_steps[-1])
            s_lo = int(recent_steps[max(0, len(recent_steps) - 4)])
            if s_hi > s_lo:
                def _circ_mean(sub: pd.DataFrame) -> float:
                    u_m = float(sub["wind_u_east_ms"].mean())
                    v_m = float(sub["wind_v_north_ms"].mean())
                    return float((np.degrees(np.arctan2(-u_m, -v_m)) + 360.0) % 360.0)

                deg_hi = _circ_mean(valid_vec[valid_vec["event_step"] == s_hi])
                deg_lo = _circ_mean(valid_vec[valid_vec["event_step"] == s_lo])
                delta_deg = ((deg_hi - deg_lo + 180.0) % 360.0) - 180.0
                d_per_step = float(
                    np.clip(delta_deg / float(s_hi - s_lo), -max_trend_deg_per_step, max_trend_deg_per_step)
                )
                # Geometric damped rotation across horizon steps
                rot_deg = d_per_step * sum(trend_damping ** (k + 1) for k in range(horizon))
                rot_rad = np.radians(rot_deg)
                # Rotate blowing-TOWARD vector clockwise by rot_deg (meteorological convention)
                cos_r, sin_r = float(np.cos(rot_rad)), float(np.sin(rot_rad))
                u_rot = u_grid * cos_r + v_grid * sin_r
                v_rot = -u_grid * sin_r + v_grid * cos_r
                u_grid, v_grid = u_rot, v_rot
                method = "local_idw_persistence_plus_damped_trend"
                notes.append(f"Applied damped wind-shift rotation of {rot_deg:.2f} deg over horizon={horizon} steps.")

    speed_grid = np.hypot(u_grid, v_grid)
    from_deg_grid = (np.degrees(np.arctan2(-u_grid, -v_grid)) + 360.0) % 360.0

    # Explicit uncertainty: base dispersion + fallback penalty + monotonic horizon growth
    dir_spread = float(regional["wind_dir_spread_deg"] or 45.0)
    base_unc = np.clip(dir_spread / 180.0, 0.08, 0.75)
    unc_grid = np.full((GRID_ROWS, GRID_COLS), base_unc, dtype=np.float64)
    unc_grid[~local_mask] += 0.15
    unc_grid += 0.06 * min(horizon, 12)
    unc_grid = np.clip(unc_grid, 0.0, 1.0)

    return WeatherFieldState(
        cutoff_step=int(cutoff_step),
        target_step=eff_target,
        wind_u_east_ms=u_grid,
        wind_v_north_ms=v_grid,
        wind_speed_ms=speed_grid,
        wind_from_deg=from_deg_grid,
        temp_c=t_grid,
        humidity_pct=rh_grid,
        local_idw_mask=local_mask,
        uncertainty=unc_grid,
        method=method,
        n_valid_stations_used=int(len(st_df)),
        regional_fallback_cells=int((~local_mask).sum()),
        notes=notes,
    )


def build_wind_cone_ensemble(
    base_field: WeatherFieldState,
    *,
    cone_half_angle_deg: float = 25.0,
) -> List[Tuple[str, np.ndarray, np.ndarray, float]]:
    """Experimental wind-cone ensemble: returns list of (label, u_grid, v_grid, weight)."""
    specs = (
        ("cone_left", -abs(cone_half_angle_deg), 0.25),
        ("cone_center", 0.0, 0.50),
        ("cone_right", abs(cone_half_angle_deg), 0.25),
    )
    out: List[Tuple[str, np.ndarray, np.ndarray, float]] = []
    for label, ang_deg, weight in specs:
        if ang_deg == 0.0:
            out.append((label, base_field.wind_u_east_ms.copy(), base_field.wind_v_north_ms.copy(), weight))
        else:
            rad = np.radians(ang_deg)
            c, s = float(np.cos(rad)), float(np.sin(rad))
            u_r = base_field.wind_u_east_ms * c + base_field.wind_v_north_ms * s
            v_r = -base_field.wind_u_east_ms * s + base_field.wind_v_north_ms * c
            out.append((label, u_r, v_r, weight))
    return out
