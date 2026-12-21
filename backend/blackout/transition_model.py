"""Isolated pure-NumPy pairwise transition model fit on historical_transitions.csv.

Why pure NumPy?
    - Zero dependency on scikit-learn DLLs (runs cleanly under Windows Application Control).
    - Transparent, exact L2-regularized logistic regression matching the 5 physical
      pairwise transition features.
    - Completely isolated from production `FireSimulator` and `BLIND01`/`BLIND02`.

Leakage & quality controls:
    - Removes exact duplicate rows (120 detected in archive audit).
    - Explicitly DROPS rows with missing `moisture` (303 rows) — never invents values.
    - Evaluates with 5-fold scenario-grouped cross-validation across the 120 integer
      scenario IDs (`0..119`) so no scenario ever appears in both train and validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


TRANSITION_FEATURES: Tuple[str, ...] = (
    "fuel_density",
    "moisture",
    "slope_deg",
    "wind_toward_target_ms",
    "distance_m",
)
TARGET_COL: str = "ignited_next_step"


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _fit_logistic_newton(
    X_std: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 1.0,
    max_iter: int = 25,
) -> Tuple[np.ndarray, float]:
    """Fit exact L2-regularized binary logistic regression via Newton-Raphson (IRLS)."""
    n, d = X_std.shape
    X_b = np.column_stack([np.ones(n, dtype=np.float64), X_std])
    w = np.zeros(d + 1, dtype=np.float64)
    reg = np.diag([0.0] + [float(l2)] * d)

    for _ in range(max_iter):
        p = _sigmoid(X_b @ w)
        g = X_b.T @ (p - y) + reg @ w
        s = np.maximum(p * (1.0 - p), 1e-8)
        H = (X_b * s[:, None]).T @ X_b + reg
        step = np.linalg.solve(H, g)
        w -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return w[1:], float(w[0])


@dataclass
class HistoricalTransitionAudit:
    """Audit & scenario-grouped CV report for historical_transitions.csv."""

    raw_rows: int
    exact_duplicates_removed: int
    missing_moisture_dropped: int
    clean_rows_used: int
    unique_scenarios: int
    positive_rate: float
    cv_folds: int
    cv_brier_mean: float
    cv_brier_baseline: float
    cv_log_loss_mean: float
    cv_roc_auc_mean: float
    cv_feature_names: Tuple[str, ...]
    notes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_rows": self.raw_rows,
            "exact_duplicates_removed": self.exact_duplicates_removed,
            "missing_moisture_dropped": self.missing_moisture_dropped,
            "clean_rows_used": self.clean_rows_used,
            "unique_scenarios": self.unique_scenarios,
            "positive_rate": round(self.positive_rate, 5),
            "cv_folds": self.cv_folds,
            "cv_brier_mean": round(self.cv_brier_mean, 5),
            "cv_brier_baseline": round(self.cv_brier_baseline, 5),
            "cv_log_loss_mean": round(self.cv_log_loss_mean, 5),
            "cv_roc_auc_mean": round(self.cv_roc_auc_mean, 5),
            "cv_feature_names": list(self.cv_feature_names),
            "notes": list(self.notes),
        }


def _roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


class HistoricalTransitionModel:
    """Pure-NumPy pairwise ignition probability model calibrated on historical_transitions.csv."""

    def __init__(
        self,
        mean: np.ndarray,
        scale: np.ndarray,
        coef: np.ndarray,
        intercept: float,
        audit: HistoricalTransitionAudit,
    ) -> None:
        self.mean = mean
        self.scale = scale
        self.coef = coef
        self.intercept = intercept
        self.audit = audit

    def predict_pairwise(
        self,
        fuel_density: np.ndarray,
        moisture: np.ndarray,
        slope_deg: np.ndarray,
        wind_toward_target_ms: np.ndarray,
        distance_m: np.ndarray,
    ) -> np.ndarray:
        """Return pairwise ignition probability array matching input broadcast shape."""
        fd, mo, sl, wt, dm = np.broadcast_arrays(
            np.asarray(fuel_density, dtype=np.float64),
            np.asarray(moisture, dtype=np.float64),
            np.asarray(slope_deg, dtype=np.float64),
            np.asarray(wind_toward_target_ms, dtype=np.float64),
            np.asarray(distance_m, dtype=np.float64),
        )
        shape = fd.shape
        X = np.column_stack([fd.ravel(), mo.ravel(), sl.ravel(), wt.ravel(), dm.ravel()])
        X_std = (X - self.mean[None, :]) / self.scale[None, :]
        p = _sigmoid(X_std @ self.coef + self.intercept)
        return np.clip(p.reshape(shape), 0.0, 1.0)


def fit_historical_transition_model(
    df: pd.DataFrame,
    *,
    n_folds: int = 5,
    l2: float = 1.0,
) -> HistoricalTransitionModel:
    """Audit, scenario-CV validate, and fit pure-NumPy logistic transition model."""
    required = {"scenario_id", *TRANSITION_FEATURES, TARGET_COL}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"historical_transitions missing required column(s): {missing}")

    raw_rows = len(df)
    dedup = df.drop_duplicates().copy()
    exact_dups = raw_rows - len(dedup)

    # Strictly drop rows missing moisture (never fabricate values!)
    miss_moist = int(dedup["moisture"].isna().sum())
    clean = dedup.dropna(subset=[*TRANSITION_FEATURES, TARGET_COL]).copy()
    clean = clean.reset_index(drop=True)

    X = clean[list(TRANSITION_FEATURES)].to_numpy(dtype=np.float64)
    y = clean[TARGET_COL].to_numpy(dtype=np.float64)
    groups = clean["scenario_id"].to_numpy()
    uniq_groups = np.sort(np.unique(groups))

    # Deterministic scenario-grouped k-fold CV (zero scenario leakage!)
    fold_briers: List[float] = []
    fold_base_briers: List[float] = []
    fold_logloss: List[float] = []
    fold_aucs: List[float] = []

    for f in range(n_folds):
        val_scens = set(uniq_groups[f::n_folds].tolist())
        is_val = np.isin(groups, list(val_scens))
        is_tr = ~is_val
        mu = X[is_tr].mean(axis=0)
        sd = np.maximum(X[is_tr].std(axis=0), 1e-8)
        coef_f, b_f = _fit_logistic_newton((X[is_tr] - mu) / sd, y[is_tr], l2=l2)
        p_va = _sigmoid(((X[is_val] - mu) / sd) @ coef_f + b_f)
        p_va_c = np.clip(p_va, 1e-7, 1.0 - 1e-7)
        y_va = y[is_val]
        tr_prev = float(y[is_tr].mean())

        fold_briers.append(float(np.mean((p_va - y_va) ** 2)))
        fold_base_briers.append(float(np.mean((tr_prev - y_va) ** 2)))
        fold_logloss.append(float(-np.mean(y_va * np.log(p_va_c) + (1.0 - y_va) * np.log(1.0 - p_va_c))))
        fold_aucs.append(_roc_auc_numpy(y_va, p_va))

    # Final fit on all clean deduplicated historical rows (zero BLIND/CAL01 rows involved)
    mu_full = X.mean(axis=0)
    sd_full = np.maximum(X.std(axis=0), 1e-8)
    coef_full, b_full = _fit_logistic_newton((X - mu_full) / sd_full, y, l2=l2)

    audit = HistoricalTransitionAudit(
        raw_rows=raw_rows,
        exact_duplicates_removed=exact_dups,
        missing_moisture_dropped=miss_moist,
        clean_rows_used=len(clean),
        unique_scenarios=len(uniq_groups),
        positive_rate=float(y.mean()),
        cv_folds=n_folds,
        cv_brier_mean=float(np.mean(fold_briers)),
        cv_brier_baseline=float(np.mean(fold_base_briers)),
        cv_log_loss_mean=float(np.mean(fold_logloss)),
        cv_roc_auc_mean=float(np.nanmean(fold_aucs)),
        cv_feature_names=TRANSITION_FEATURES,
        notes=[
            "Scenario IDs (0..119) are strictly disjoint from CAL01/BLIND01/BLIND02.",
            "Missing moisture rows dropped explicitly (never imputed).",
            "Completely isolated from production FireSimulator and scikit-learn DLLs.",
        ],
    )
    return HistoricalTransitionModel(mu_full, sd_full, coef_full, b_full, audit)
