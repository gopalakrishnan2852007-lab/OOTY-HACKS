"""Sensor conflict detection, robust fusion, and CAL01-only reliability calibration.

Design guarantees:
    - NEVER treats `quality_hint` as a calibrated reliability probability.
    - Detects and reports conflicting multi-source observations for the same
      (scenario_id, cell_id, event_step) and (scenario_id, station_id, event_step).
    - Robust fusion uses weighted median + MAD uncertainty + explicit conflict flags.
    - Source reliability calibration STRICTLY refuses BLIND01/BLIND02 truth and
      supports checkpoint-grouped held-out evaluation on CAL01.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.blackout.schemas import BLIND_SCENARIOS, CALIBRATION_SCENARIO


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cum_w = np.cumsum(w_sorted)
    cutoff = 0.5 * cum_w[-1]
    idx = int(np.searchsorted(cum_w, cutoff))
    idx = min(idx, len(v_sorted) - 1)
    return float(v_sorted[idx])


def detect_thermal_conflicts(
    thermal_df: pd.DataFrame,
    *,
    conflict_threshold: float = 0.25,
) -> pd.DataFrame:
    """Detect conflicting valid thermal observations for the same (scenario_id, cell_id, event_step)."""
    valid = thermal_df[thermal_df["is_valid_thermal"]].copy()
    if valid.empty:
        return pd.DataFrame(
            columns=[
                "scenario_id",
                "cell_id",
                "event_step",
                "n_obs",
                "n_sources",
                "sources",
                "min_val",
                "max_val",
                "spread",
                "is_major_conflict",
            ]
        )

    rows: List[Dict[str, Any]] = []
    for (sid, cid, ev_step), grp in valid.groupby(["scenario_id", "cell_id", "event_step"]):
        if len(grp) < 2:
            continue
        vals = grp["thermal_norm"].to_numpy(dtype=np.float64)
        spread = float(vals.max() - vals.min())
        if spread <= 1e-12:
            continue
        rows.append(
            {
                "scenario_id": str(sid),
                "cell_id": str(cid),
                "event_step": int(ev_step),
                "n_obs": int(len(grp)),
                "n_sources": int(grp["source_id"].nunique()),
                "sources": ",".join(sorted(grp["source_id"].astype(str).unique().tolist())),
                "min_val": round(float(vals.min()), 4),
                "max_val": round(float(vals.max()), 4),
                "spread": round(spread, 4),
                "is_major_conflict": bool(spread >= conflict_threshold),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "scenario_id",
                "cell_id",
                "event_step",
                "n_obs",
                "n_sources",
                "sources",
                "min_val",
                "max_val",
                "spread",
                "is_major_conflict",
            ]
        )
    return pd.DataFrame(rows).sort_values("spread", ascending=False).reset_index(drop=True)


def detect_weather_conflicts(
    weather_df: pd.DataFrame,
    *,
    speed_conflict_ms: float = 4.0,
    dir_conflict_deg: float = 35.0,
) -> pd.DataFrame:
    """Detect conflicting valid weather observations for the same (scenario_id, station_id, event_step)."""
    rows: List[Dict[str, Any]] = []
    for (sid, st_id, ev_step), grp in weather_df.groupby(["scenario_id", "station_id", "event_step"]):
        if len(grp) < 2:
            continue
        ws = grp.loc[grp["is_valid_wind_speed"], "wind_speed_ms"].to_numpy(dtype=np.float64)
        wd = grp.loc[grp["is_valid_wind_dir"], "wind_from_deg_clean"].to_numpy(dtype=np.float64)
        ws_spread = float(ws.max() - ws.min()) if len(ws) >= 2 else 0.0
        wd_spread = 0.0
        if len(wd) >= 2:
            # Circular max angular separation
            diffs = np.abs(wd[:, None] - wd[None, :]) % 360.0
            circ_diffs = np.minimum(diffs, 360.0 - diffs)
            wd_spread = float(circ_diffs.max())
        if ws_spread >= speed_conflict_ms or wd_spread >= dir_conflict_deg:
            rows.append(
                {
                    "scenario_id": str(sid),
                    "station_id": str(st_id),
                    "event_step": int(ev_step),
                    "n_obs": int(len(grp)),
                    "wind_speed_spread_ms": round(ws_spread, 3),
                    "wind_dir_spread_deg": round(wd_spread, 2),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "scenario_id",
                "station_id",
                "event_step",
                "n_obs",
                "wind_speed_spread_ms",
                "wind_dir_spread_deg",
            ]
        )
    return pd.DataFrame(rows).reset_index(drop=True)


@dataclass
class SourceReliabilityModel:
    """Empirical source reliability weights calibrated strictly on CAL01.

    Explicitly separates empirical reliability weights from raw `quality_hint`.
    """

    source_weights: Dict[str, float]
    source_metrics: Dict[str, Dict[str, Any]]
    calibration_cutoffs: Tuple[int, ...]
    shrinkage_alpha: float
    quality_hint_used_as_probability: bool = False
    calibration_scenario: str = CALIBRATION_SCENARIO
    held_out_evaluation: List[Dict[str, Any]] = field(default_factory=list)

    def weight_for(self, source_id: str) -> float:
        return float(self.source_weights.get(str(source_id), 1.0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calibration_scenario": self.calibration_scenario,
            "calibration_cutoffs": list(self.calibration_cutoffs),
            "shrinkage_alpha": self.shrinkage_alpha,
            "quality_hint_used_as_probability": False,
            "source_weights": dict(self.source_weights),
            "source_metrics": dict(self.source_metrics),
            "held_out_evaluation": list(self.held_out_evaluation),
        }


def _fit_weights_from_matched(
    matched: pd.DataFrame,
    *,
    shrinkage_alpha: float = 0.5,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]]]:
    """Compute shrunk inverse-Brier reliability weights on matched CAL01 rows only."""
    raw_scores: Dict[str, float] = {}
    metrics: Dict[str, Dict[str, Any]] = {}

    for src, grp in matched.groupby("source_id"):
        p = np.clip(grp["thermal_norm"].to_numpy(dtype=np.float64), 0.0, 1.0)
        y = grp["burning_now"].to_numpy(dtype=np.float64)
        qh = grp["quality_hint"].to_numpy(dtype=np.float64)
        brier = float(np.mean((p - y) ** 2))
        mae = float(np.mean(np.abs(p - y)))
        err_big = np.abs(p - y) > 0.30
        unaff = grp["affected_now"].to_numpy(dtype=np.float64) == 0.0
        fp_rate = float(np.mean(p[unaff] >= 0.5)) if np.any(unaff) else None

        # Raw reliability inversely proportional to Brier score
        inv_brier = 1.0 / max(brier, 1e-4)
        raw_scores[str(src)] = inv_brier
        metrics[str(src)] = {
            "n_matched": int(len(grp)),
            "brier_vs_burning_now": round(brier, 5),
            "mae_vs_burning_now": round(mae, 5),
            "fp_rate_ge_05_on_unaffected": round(fp_rate, 4) if fp_rate is not None else None,
            "quality_hint_mean_on_big_error": round(float(np.mean(qh[err_big])), 4) if np.any(err_big) else None,
            "quality_hint_mean_on_small_error": round(float(np.mean(qh[~err_big])), 4) if np.any(~err_big) else None,
            "quality_hint_is_calibrated": False,
        }

    if not raw_scores:
        return {}, {}
    mean_raw = float(np.mean(list(raw_scores.values())))
    norm_raw = {k: v / mean_raw for k, v in raw_scores.items()}
    # Shrink toward uniform 1.0 to avoid overfitting a single calibration scenario
    weights = {
        k: round(float((1.0 - shrinkage_alpha) * v + shrinkage_alpha * 1.0), 4)
        for k, v in sorted(norm_raw.items())
    }
    return weights, metrics


def calibrate_sources_cal01_only(
    cal01_thermal_normalized: pd.DataFrame,
    calibration_truth: pd.DataFrame,
    *,
    train_cutoffs: Optional[Tuple[int, ...]] = None,
    shrinkage_alpha: float = 0.5,
) -> SourceReliabilityModel:
    """Calibrate thermal source reliability strictly on CAL01 with held-out cutoff evaluation.

    Hard guard: refuses any DataFrame containing BLIND01 or BLIND02 rows in `calibration_truth`.
    """
    truth_scens = set(calibration_truth["scenario_id"].astype(str).unique())
    if truth_scens.intersection(BLIND_SCENARIOS):
        raise PermissionError(
            f"Refusing to calibrate on blind scenario truth: {sorted(truth_scens.intersection(BLIND_SCENARIOS))}"
        )
    if truth_scens != {CALIBRATION_SCENARIO}:
        raise PermissionError(
            f"Source calibration requires strictly {CALIBRATION_SCENARIO} truth, got {sorted(truth_scens)}"
        )

    cal_tp = cal01_thermal_normalized[
        (cal01_thermal_normalized["scenario_id"] == CALIBRATION_SCENARIO)
        & (cal01_thermal_normalized["is_valid_thermal"])
    ].copy()

    # Exact observation-time match (event_step == cutoff_step) — zero leakage!
    truth_ren = calibration_truth[
        ["cutoff_step", "cell_id", "burning_now", "affected_now"]
    ].rename(columns={"cutoff_step": "event_step"})
    matched = cal_tp.merge(truth_ren, on=["cell_id", "event_step"], how="inner")

    all_cutoffs = tuple(sorted(int(c) for c in calibration_truth["cutoff_step"].unique()))
    eff_train_cutoffs = tuple(train_cutoffs) if train_cutoffs is not None else all_cutoffs

    train_matched = matched[matched["event_step"].isin(eff_train_cutoffs)]
    weights, metrics = _fit_weights_from_matched(train_matched, shrinkage_alpha=shrinkage_alpha)

    # Leave-one-cutoff-out held-out evaluation strictly inside CAL01
    held_out_eval: List[Dict[str, Any]] = []
    for hold_c in all_cutoffs:
        tr_sub = matched[matched["event_step"] != hold_c]
        va_sub = matched[matched["event_step"] == hold_c]
        if tr_sub.empty or va_sub.empty:
            continue
        w_fold, _ = _fit_weights_from_matched(tr_sub, shrinkage_alpha=shrinkage_alpha)
        p_va = np.clip(va_sub["thermal_norm"].to_numpy(dtype=np.float64), 0.0, 1.0)
        y_va = va_sub["burning_now"].to_numpy(dtype=np.float64)
        unweighted_brier = float(np.mean((p_va - y_va) ** 2))
        sample_w = np.array([w_fold.get(str(s), 1.0) for s in va_sub["source_id"]], dtype=np.float64)
        weighted_brier = float(np.average((p_va - y_va) ** 2, weights=sample_w))
        held_out_eval.append(
            {
                "held_out_cutoff_step": int(hold_c),
                "n_val_matched": int(len(va_sub)),
                "unweighted_brier": round(unweighted_brier, 5),
                "reliability_weighted_brier": round(weighted_brier, 5),
                "fold_weights": w_fold,
            }
        )

    return SourceReliabilityModel(
        source_weights=weights,
        source_metrics=metrics,
        calibration_cutoffs=eff_train_cutoffs,
        shrinkage_alpha=float(shrinkage_alpha),
        quality_hint_used_as_probability=False,
        held_out_evaluation=held_out_eval,
    )


def fuse_thermal_observations(
    causal_thermal_df: pd.DataFrame,
    *,
    reliability: Optional[SourceReliabilityModel] = None,
    recency_half_life_steps: float = 3.0,
    conflict_threshold: float = 0.25,
) -> pd.DataFrame:
    """Robustly fuse valid causal thermal packets per cell with explicit uncertainty.

    Combines empirical CAL01 source weights (uniform 1.0 if not provided) with
    exponential recency decay on TRUE measurement age (`obs_age_steps`, derived
    from `event_step`). NEVER uses `quality_hint` as a calibrated probability.
    """
    valid = causal_thermal_df[causal_thermal_df["is_valid_thermal"]].copy()
    if valid.empty:
        return pd.DataFrame(
            columns=[
                "cell_id",
                "fused_thermal",
                "uncertainty",
                "n_valid_obs",
                "n_sources",
                "max_spread",
                "has_conflict",
                "min_obs_age_steps",
                "sources_used",
            ]
        )

    decay_k = float(np.log(2.0) / max(recency_half_life_steps, 0.5))
    rows: List[Dict[str, Any]] = []
    for cid, grp in valid.groupby("cell_id"):
        vals = grp["thermal_norm"].to_numpy(dtype=np.float64)
        ages = (
            grp["obs_age_steps"].to_numpy(dtype=np.float64)
            if "obs_age_steps" in grp.columns
            else np.zeros(len(grp), dtype=np.float64)
        )
        src_w = np.array(
            [
                reliability.weight_for(str(s)) if reliability is not None else 1.0
                for s in grp["source_id"]
            ],
            dtype=np.float64,
        )
        rec_w = np.exp(-decay_k * np.maximum(ages, 0.0))
        weights = np.maximum(src_w * rec_w, 1e-6)

        fused = _weighted_median(vals, weights)
        mad = float(np.median(np.abs(vals - fused)))
        spread = float(vals.max() - vals.min())
        min_age = float(ages.min())
        # Explicit uncertainty combines dispersion (MAD) + recency staleness + low count penalty
        staleness_unc = 0.03 * min(min_age, 12.0)
        count_unc = 0.12 if len(vals) == 1 else 0.05 if len(vals) == 2 else 0.02
        uncertainty = float(np.clip(1.4826 * mad + staleness_unc + count_unc, 0.0, 1.0))

        rows.append(
            {
                "cell_id": str(cid),
                "fused_thermal": round(fused, 5),
                "uncertainty": round(uncertainty, 5),
                "n_valid_obs": int(len(vals)),
                "n_sources": int(grp["source_id"].nunique()),
                "max_spread": round(spread, 5),
                "has_conflict": bool(spread >= conflict_threshold),
                "min_obs_age_steps": int(round(min_age)),
                "sources_used": ",".join(sorted(grp["source_id"].astype(str).unique().tolist())),
            }
        )
    return pd.DataFrame(rows).sort_values("cell_id").reset_index(drop=True)


def fuse_weather_observations(
    causal_weather_df: pd.DataFrame,
    *,
    recency_half_life_steps: float = 3.0,
) -> Dict[str, Any]:
    """Robustly summarize valid causal weather vectors & scalars with explicit uncertainty."""
    valid_vec = causal_weather_df[causal_weather_df["is_valid_wind_vector"]].copy()
    valid_temp = causal_weather_df[causal_weather_df["is_valid_temp"]].copy()
    valid_rh = causal_weather_df[causal_weather_df["is_valid_humidity"]].copy()

    decay_k = float(np.log(2.0) / max(recency_half_life_steps, 0.5))

    result: Dict[str, Any] = {
        "n_wind_vectors_valid": int(len(valid_vec)),
        "wind_available": len(valid_vec) > 0,
        "wind_speed_ms": None,
        "wind_from_deg": None,
        "wind_u_east_ms": None,
        "wind_v_north_ms": None,
        "wind_dir_spread_deg": None,
        "wind_min_obs_age_steps": None,
        "temp_c": None,
        "humidity_pct": None,
        "quality_note": "Robust recency-weighted vector median; invalid angles/spikes excluded.",
    }

    if len(valid_vec) > 0:
        ages = (
            valid_vec["obs_age_steps"].to_numpy(dtype=np.float64)
            if "obs_age_steps" in valid_vec.columns
            else np.zeros(len(valid_vec), dtype=np.float64)
        )
        w = np.exp(-decay_k * np.maximum(ages, 0.0))
        u = valid_vec["wind_u_east_ms"].to_numpy(dtype=np.float64)
        v = valid_vec["wind_v_north_ms"].to_numpy(dtype=np.float64)
        u_med = _weighted_median(u, w)
        v_med = _weighted_median(v, w)
        speed_mag = float(np.hypot(u_med, v_med))
        # Convert blowing-TOWARD (u_east, v_north) back to meteorological blowing-FROM degrees
        from_deg = float((np.degrees(np.arctan2(-u_med, -v_med)) + 360.0) % 360.0)

        # Circular dispersion from median direction
        wd_vals = valid_vec["wind_from_deg_clean"].to_numpy(dtype=np.float64)
        ang_diff = np.abs(wd_vals - from_deg) % 360.0
        ang_diff = np.minimum(ang_diff, 360.0 - ang_diff)

        result.update(
            {
                "wind_speed_ms": round(speed_mag, 4),
                "wind_from_deg": round(from_deg, 2),
                "wind_u_east_ms": round(u_med, 4),
                "wind_v_north_ms": round(v_med, 4),
                "wind_dir_spread_deg": round(float(np.median(ang_diff)), 2),
                "wind_min_obs_age_steps": int(round(float(ages.min()))),
            }
        )

    if len(valid_temp) > 0:
        ages_t = (
            valid_temp["obs_age_steps"].to_numpy(dtype=np.float64)
            if "obs_age_steps" in valid_temp.columns
            else np.zeros(len(valid_temp), dtype=np.float64)
        )
        wt = np.exp(-decay_k * np.maximum(ages_t, 0.0))
        result["temp_c"] = round(_weighted_median(valid_temp["temp_c_clean"].to_numpy(dtype=np.float64), wt), 3)

    if len(valid_rh) > 0:
        ages_h = (
            valid_rh["obs_age_steps"].to_numpy(dtype=np.float64)
            if "obs_age_steps" in valid_rh.columns
            else np.zeros(len(valid_rh), dtype=np.float64)
        )
        wh = np.exp(-decay_k * np.maximum(ages_h, 0.0))
        result["humidity_pct"] = round(
            _weighted_median(valid_rh["humidity_pct_clean"].to_numpy(dtype=np.float64), wh), 3
        )

    return result
