"""Controlled, zero-leakage ML baseline training & evaluation for FIRELINE AI.

Implements the recommendations from `reports/ml_dataset_readiness_audit.md`:
    - Strictly excludes `next_state` and all ID/coordinate/redundant/cyclic columns
    - Masks non-burnable cells (`fuel_type == 0`) deterministically to p = 0.0
      outside the classifier
    - Uses 12-fold Leave-One-Scenario-Out (`LeaveOneGroupOut` by `scenario_id`)
      as primary validation (eliminating single-split skew)
    - Diagnoses the default `GroupShuffleSplit(test_size=0.25, random_state=42)`
      imbalance without reusing it for model selection
    - Fits all scaling, one-hot encoding, and inner-CV probability calibration
      strictly inside each outer training fold (zero validation leakage)
    - Compares Logistic Regression, Random Forest (unweighted vs balanced vs
      sigmoid-calibrated), and regularized Gradient Boosting (uncalibrated vs
      sigmoid-calibrated) against an always-negative baseline
    - Explicitly labels every artifact as synthetic-data-trained and unvalidated
      against real-world wildfires

Run from repository root:
    .\\.venv\\Scripts\\python.exe -m backend.simulation.train_baselines
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.linear_model")

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_SEED: int = 42
THRESHOLD: float = 0.50

GROUP_COLUMN: str = "scenario_id"
TARGET_COLUMN: str = "next_step_ignited"

NUMERIC_FEATURES: Tuple[str, ...] = (
    "elevation_m",
    "slope_deg",
    "vegetation_density",
    "fuel_moisture",
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "wind_u_ms",
    "wind_v_ms",
    "burning_cardinal_count",
    "burning_diagonal_count",
    "burned_neighbors_count",
    "contained_neighbors_count",
    "max_uphill_burning_slope",
    "max_downwind_alignment",
)

CATEGORICAL_FEATURES: Tuple[str, ...] = ("fuel_type",)

FEATURE_COLUMNS: Tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FORBIDDEN_COLUMNS: Tuple[str, ...] = (
    "next_state",
    "next_step_ignited",
    "scenario_id",
    "timestep",
    "time_minutes",
    "row",
    "col",
    "x_m",
    "y_m",
    "current_state",
    "wind_direction_deg",
    "burning_neighbors_count",
)


def _assert_no_forbidden_features(cols: Tuple[str, ...]) -> None:
    bad = sorted(set(cols) & set(FORBIDDEN_COLUMNS))
    if bad:
        raise ValueError(f"Forbidden/leaking columns present in feature list: {bad}")


def _build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Create unfitted preprocessing transformer (fitted strictly per fold)."""
    num_step: Any = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", num_step, list(NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(
                    categories=[[1, 2, 3, 4]],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )


def _make_model_specs() -> List[Tuple[str, str, Callable[[], Pipeline], bool]]:
    """Return (model_id, family, builder_fn, use_inner_sigmoid_calibration)."""

    def _lr_unweighted() -> Pipeline:
        return Pipeline(
            [
                ("prep", _build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        class_weight=None,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )

    def _lr_balanced() -> Pipeline:
        return Pipeline(
            [
                ("prep", _build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )

    def _rf_unweighted() -> Pipeline:
        return Pipeline(
            [
                ("prep", _build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=8,
                        min_samples_leaf=8,
                        class_weight=None,
                        random_state=RANDOM_SEED,
                        n_jobs=1,
                    ),
                ),
            ]
        )

    def _rf_balanced() -> Pipeline:
        return Pipeline(
            [
                ("prep", _build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=8,
                        min_samples_leaf=8,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                        n_jobs=1,
                    ),
                ),
            ]
        )

    def _gb_regularized() -> Pipeline:
        return Pipeline(
            [
                ("prep", _build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=100,
                        learning_rate=0.05,
                        max_depth=3,
                        min_samples_leaf=15,
                        subsample=0.8,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )

    return [
        ("logreg_unweighted", "LogisticRegression", _lr_unweighted, False),
        ("logreg_balanced", "LogisticRegression", _lr_balanced, False),
        ("logreg_balanced_sigmoid", "LogisticRegression", _lr_balanced, True),
        ("rf_unweighted", "RandomForest", _rf_unweighted, False),
        ("rf_balanced", "RandomForest", _rf_balanced, False),
        ("rf_balanced_sigmoid", "RandomForest", _rf_balanced, True),
        ("gb_regularized", "GradientBoosting", _gb_regularized, False),
        ("gb_regularized_sigmoid", "GradientBoosting", _gb_regularized, True),
    ]


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, List[Dict[str, Any]]]:
    """Compute ECE and reliability curve bin statistics."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    bin_rows: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(bins[i]), float(bins[i + 1])
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_p = float(np.mean(y_prob[mask]))
            frac_pos = float(np.mean(y_true[mask]))
            ece += (cnt / n) * abs(frac_pos - mean_p)
            bin_rows.append(
                {
                    "bin_lo": round(lo, 2),
                    "bin_hi": round(hi, 2),
                    "count": cnt,
                    "mean_pred_prob": round(mean_p, 4),
                    "observed_pos_rate": round(frac_pos, 4),
                    "abs_gap": round(abs(frac_pos - mean_p), 4),
                }
            )
        else:
            bin_rows.append(
                {
                    "bin_lo": round(lo, 2),
                    "bin_hi": round(hi, 2),
                    "count": 0,
                    "mean_pred_prob": None,
                    "observed_pos_rate": None,
                    "abs_gap": None,
                }
            )
    return float(ece), bin_rows


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = THRESHOLD) -> Dict[str, Any]:
    """Compute comprehensive binary & probability metrics."""
    y_prob_clip = np.clip(y_prob.astype(np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    two_classes = len(np.unique(y_true)) == 2
    ece, _ = _expected_calibration_error(y_true, y_prob, n_bins=10)
    return {
        "rows": int(len(y_true)),
        "positives": int(np.sum(y_true == 1)),
        "negatives": int(np.sum(y_true == 0)),
        "prevalence": round(float(np.mean(y_true)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4) if two_classes else None,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if two_classes else None,
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if two_classes else None,
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob_clip, labels=[0, 1])), 4),
        "ece_10bin": round(float(ece), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _diagnose_default_gss(frontier_df: pd.DataFrame) -> Dict[str, Any]:
    """Document the imbalance of the legacy GroupShuffleSplit(test_size=0.25, seed=42)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_SEED)
    tr_idx, te_idx = next(
        gss.split(frontier_df, frontier_df[TARGET_COLUMN], groups=frontier_df[GROUP_COLUMN])
    )
    tr = frontier_df.iloc[tr_idx]
    te = frontier_df.iloc[te_idx]
    return {
        "train_scenarios": sorted(tr[GROUP_COLUMN].unique().tolist()),
        "test_scenarios": sorted(te[GROUP_COLUMN].unique().tolist()),
        "train_rows": int(len(tr)),
        "test_rows": int(len(te)),
        "train_pos_rate": round(float(tr[TARGET_COLUMN].mean()), 4),
        "test_pos_rate": round(float(te[TARGET_COLUMN].mean()), 4),
        "train_non_burnable_rows": int((tr["fuel_type"] == 0).sum()),
        "test_non_burnable_rows": int((te["fuel_type"] == 0).sum()),
    }


def _fit_fold_model(
    builder_fn: Callable[[], Pipeline],
    use_calibration: bool,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
) -> Any:
    """Fit a fold model, applying inner scenario-grouped calibration when requested."""
    base_pipe = builder_fn()
    if not use_calibration:
        base_pipe.fit(X_tr, y_tr)
        return base_pipe

    # Strictly inner scenario-grouped CV splits (zero outer validation leakage)
    inner_gkf = GroupKFold(n_splits=3)
    inner_splits = list(inner_gkf.split(X_tr, y_tr, groups=groups_tr))
    cal = CalibratedClassifierCV(
        estimator=base_pipe,
        method="sigmoid",
        cv=inner_splits,
    )
    cal.fit(X_tr, y_tr)
    return cal


def run_experiment(
    training_csv: Path = Path("data/synthetic/fire_training.csv"),
    reports_dir: Path = Path("reports"),
    models_dir: Path = Path("models"),
) -> Dict[str, Any]:
    _assert_no_forbidden_features(FEATURE_COLUMNS)
    training_csv = Path(training_csv)
    reports_dir = Path(reports_dir)
    models_dir = Path(models_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(training_csv)
    # Active spread frontier: unburned cells adjacent to >=1 burning cell
    frontier_df = raw_df[
        (raw_df["current_state"] == 0) & (raw_df["burning_neighbors_count"] > 0)
    ].copy().reset_index(drop=True)

    # Deterministic masking rule: fuel_type == 0 is non-burnable (p = 0.0)
    burnable_mask = (frontier_df["fuel_type"] != 0).to_numpy()
    burnable_df = frontier_df.loc[burnable_mask].copy().reset_index(drop=True)

    X_burn = burnable_df[list(FEATURE_COLUMNS)]
    y_burn = burnable_df[TARGET_COLUMN].to_numpy(dtype=np.int8)
    g_burn = burnable_df[GROUP_COLUMN].to_numpy()

    X_all_f = frontier_df[list(FEATURE_COLUMNS)]
    y_all_f = frontier_df[TARGET_COLUMN].to_numpy(dtype=np.int8)
    g_all_f = frontier_df[GROUP_COLUMN].to_numpy()

    # Safety assertions: no NaNs, no forbidden columns, strict binary target
    assert not X_burn.isna().any().any(), "Unexpected NaN in burnable features"
    assert set(np.unique(y_burn)).issubset({0, 1}), "Target must be binary {0,1}"
    assert "next_state" not in X_burn.columns, "next_state leaked!"

    gss_diag = _diagnose_default_gss(frontier_df)

    logo = LeaveOneGroupOut()
    outer_splits_burn = list(logo.split(X_burn, y_burn, groups=g_burn))
    fold_assignments: List[Dict[str, Any]] = []
    for fold_idx, (tr_i, va_i) in enumerate(outer_splits_burn):
        tr_scens = set(np.unique(g_burn[tr_i]).tolist())
        va_scens = sorted(np.unique(g_burn[va_i]).tolist())
        assert not (tr_scens & set(va_scens)), f"Scenario leakage in fold {fold_idx}"
        fold_assignments.append(
            {
                "fold": fold_idx,
                "val_scenario": va_scens[0],
                "train_rows": int(len(tr_i)),
                "val_rows": int(len(va_i)),
                "val_positives": int(np.sum(y_burn[va_i])),
                "val_pos_rate": round(float(np.mean(y_burn[va_i])), 4),
            }
        )

    comparison_rows: List[Dict[str, Any]] = []
    validation_rows: List[Dict[str, Any]] = []
    calibration_curves: Dict[str, List[Dict[str, Any]]] = {}
    oof_probs_burn_map: Dict[str, np.ndarray] = {}

    # Baseline 0: Always-negative predictor
    zero_burn = np.zeros_like(y_burn, dtype=np.float64)
    zero_all_f = np.zeros_like(y_all_f, dtype=np.float64)
    m_z_burn = _compute_metrics(y_burn, zero_burn)
    m_z_all = _compute_metrics(y_all_f, zero_all_f)
    comparison_rows.append(
        {
            "model_id": "always_negative_baseline",
            "family": "Baseline",
            "calibrated": False,
            "eval_scope": "burnable_frontier",
            **m_z_burn,
            "masked_full_frontier_brier": m_z_all["brier_score"],
            "masked_full_frontier_pr_auc": m_z_all["pr_auc"],
            "masked_full_frontier_roc_auc": m_z_all["roc_auc"],
        }
    )

    model_specs = _make_model_specs()
    for model_id, family, builder_fn, use_cal in model_specs:
        t0 = time.perf_counter()
        print(f"Running 12-fold LOGO CV for {model_id} (calibrated={use_cal})...", flush=True)
        oof_burn = np.zeros(len(y_burn), dtype=np.float64)

        for fold_idx, (tr_i, va_i) in enumerate(outer_splits_burn):
            va_scen = fold_assignments[fold_idx]["val_scenario"]
            X_tr = X_burn.iloc[tr_i]
            y_tr = y_burn[tr_i]
            g_tr = g_burn[tr_i]
            X_va = X_burn.iloc[va_i]
            y_va = y_burn[va_i]

            est = _fit_fold_model(builder_fn, use_cal, X_tr, y_tr, g_tr)
            probs = est.predict_proba(X_va)[:, 1]
            oof_burn[va_i] = probs

            sc_metrics = _compute_metrics(y_va, probs)
            validation_rows.append(
                {
                    "model_id": model_id,
                    "family": family,
                    "calibrated": use_cal,
                    "fold": fold_idx,
                    "scenario_id": va_scen,
                    **sc_metrics,
                }
            )

        # Build masked full-frontier predictions (fuel_type == 0 deterministically 0.0)
        oof_all_f = np.zeros(len(y_all_f), dtype=np.float64)
        oof_all_f[burnable_mask] = oof_burn

        m_burn = _compute_metrics(y_burn, oof_burn)
        m_all = _compute_metrics(y_all_f, oof_all_f)
        _, cal_bins = _expected_calibration_error(y_burn, oof_burn, n_bins=10)
        calibration_curves[model_id] = cal_bins
        oof_probs_burn_map[model_id] = oof_burn
        print(f"  done {model_id} in {time.perf_counter() - t0:.1f}s | brier={m_burn['brier_score']} pr_auc={m_burn['pr_auc']} roc_auc={m_burn['roc_auc']}", flush=True)

        comparison_rows.append(
            {
                "model_id": model_id,
                "family": family,
                "calibrated": use_cal,
                "eval_scope": "burnable_frontier",
                **m_burn,
                "masked_full_frontier_brier": m_all["brier_score"],
                "masked_full_frontier_pr_auc": m_all["pr_auc"],
                "masked_full_frontier_roc_auc": m_all["roc_auc"],
            }
        )

    comp_df = pd.DataFrame(comparison_rows)
    val_df = pd.DataFrame(validation_rows)

    # Select best model WITHOUT using accuracy alone:
    # Rank by lowest Brier score (probability quality) then highest PR-AUC, then highest ROC-AUC
    candidates = comp_df[comp_df["model_id"] != "always_negative_baseline"].copy()
    candidates = candidates.sort_values(
        by=["brier_score", "pr_auc", "roc_auc", "log_loss"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)
    selected_id = str(candidates.iloc[0]["model_id"])
    selected_spec = next(s for s in model_specs if s[0] == selected_id)

    # Refit selected pipeline on all burnable active-frontier synthetic rows
    print(f"Refitting selected model '{selected_id}' on all {len(burnable_df)} burnable frontier rows...")
    final_est = _fit_fold_model(
        selected_spec[2], selected_spec[3], X_burn, y_burn, g_burn
    )

    # Save tabular outputs
    comp_path = reports_dir / "ml_model_comparison.csv"
    val_path = reports_dir / "ml_validation_results.csv"
    comp_df.to_csv(comp_path, index=False)
    val_df.to_csv(val_path, index=False)

    # Save selected model artifact + transparent metadata
    model_path = models_dir / "fire_spread_baseline_selected.joblib"
    meta_path = models_dir / "fire_spread_baseline_metadata.json"

    metadata: Dict[str, Any] = {
        "model_id": selected_id,
        "family": selected_spec[1],
        "inner_sigmoid_calibrated": selected_spec[3],
        "selection_criterion": "Lowest OOF Brier score, tie-broken by highest PR-AUC, highest ROC-AUC, lowest log-loss (NOT accuracy)",
        "is_synthetic": True,
        "validated_on_real_wildfires": False,
        "training_data_path": str(training_csv),
        "raw_rows": int(len(raw_df)),
        "active_frontier_rows": int(len(frontier_df)),
        "burnable_frontier_rows_used": int(len(burnable_df)),
        "non_burnable_frontier_rows_masked": int((~burnable_mask).sum()),
        "non_burnable_mask_rule": "if fuel_type == 0: ignition_probability = 0.0 (deterministic outside classifier)",
        "target_column": TARGET_COLUMN,
        "group_column": GROUP_COLUMN,
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "feature_columns": list(FEATURE_COLUMNS),
        "excluded_forbidden_columns": list(FORBIDDEN_COLUMNS),
        "validation_strategy": "12-fold LeaveOneGroupOut by scenario_id; inner 3-fold GroupKFold for sigmoid calibration",
        "random_seed": RANDOM_SEED,
        "decision_threshold": THRESHOLD,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "default_gss_skew_diagnostic": gss_diag,
        "fold_assignments": fold_assignments,
        "selected_model_oof_metrics": comp_df[comp_df["model_id"] == selected_id].iloc[0].to_dict(),
    }

    joblib.dump(
        {
            "pipeline": final_est,
            "metadata": metadata,
        },
        model_path,
    )
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Save calibration diagnostics for report generation
    diag_path = reports_dir / "ml_baseline_diagnostics.json"
    diag_path.write_text(
        json.dumps(
            {
                "default_gss_skew_diagnostic": gss_diag,
                "fold_assignments": fold_assignments,
                "calibration_curves": calibration_curves,
                "selected_model_id": selected_id,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== OOF MODEL COMPARISON (12-fold LOGO, burnable active frontier, n=13389) ===")
    cols_show = [
        "model_id",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "brier_score",
        "log_loss",
        "ece_10bin",
        "fp",
        "fn",
    ]
    print(comp_df[cols_show].to_string(index=False))
    print(f"\nSELECTED MODEL: {selected_id}")
    print(f"Saved model: {model_path}")
    print(f"Saved metadata: {meta_path}")
    print(f"Saved comparison: {comp_path}")
    print(f"Saved per-scenario validation: {val_path}")

    return {
        "selected_model_id": selected_id,
        "comparison": comp_df.to_dict(orient="records"),
        "model_path": str(model_path),
        "metadata_path": str(meta_path),
    }


if __name__ == "__main__":
    run_experiment()
