"""Random Forest training and evaluation pipeline with scenario-level splitting.

Prevents spatial and temporal data leakage by splitting COMPLETE scenarios
between training and test sets using GroupShuffleSplit.

Feature & filtering notes:
    - When `frontier_only=True` (default), training and evaluation use all
      unburned (`current_state == 0`) cells adjacent to >= 1 burning cell,
      INCLUDING adjacent non-burnable cells (`fuel_type == 0`), whose spread
      probability and `next_step_ignited` label are always 0.
    - `current_state` is retained in `FEATURE_COLUMNS` for schema consistency
      with `frontier_only=False`; when `frontier_only=True`, it is constant `0`
      and contributes zero importance in tree splits.

IMPORTANT:
Models trained on synthetic data are strictly for pipeline verification and
prototyping. Metrics MUST NOT be presented as validated real-world wildfire
prediction accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit


FEATURE_COLUMNS: Tuple[str, ...] = (
    "elevation_m",
    "slope_deg",
    "vegetation_density",
    "fuel_type",
    "fuel_moisture",
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "wind_u_ms",
    "wind_v_ms",
    "current_state",
    "burning_neighbors_count",
    "burning_cardinal_count",
    "burning_diagonal_count",
    "burned_neighbors_count",
    "contained_neighbors_count",
    "max_uphill_burning_slope",
    "max_downwind_alignment",
)

TARGET_COLUMN: str = "next_step_ignited"
GROUP_COLUMN: str = "scenario_id"


def _validate_dataset(df: pd.DataFrame) -> None:
    """Validate required columns, finite feature values, and binary label validity."""
    required = [GROUP_COLUMN, TARGET_COLUMN, *FEATURE_COLUMNS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Training dataset missing required columns: {missing}")

    if df.empty:
        raise ValueError("Training dataset is empty")

    if df[list(FEATURE_COLUMNS)].isna().any().any():
        raise ValueError("Feature columns contain NaN values")
    if not np.all(np.isfinite(df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64))):
        raise ValueError("Feature columns contain infinite values")

    labels = set(df[TARGET_COLUMN].unique().tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Target '{TARGET_COLUMN}' must be binary {{0, 1}}, got {sorted(labels)}")
    if len(labels) < 2:
        raise ValueError(
            f"Target '{TARGET_COLUMN}' contains only one class {sorted(labels)}; "
            "cannot train a binary classifier."
        )


def train_and_evaluate(
    training_csv: Path = Path("data/synthetic/fire_training.csv"),
    models_dir: Path = Path("models"),
    *,
    test_size: float = 0.25,
    random_state: int = 42,
    n_estimators: int = 200,
    max_depth: int = 16,
    min_samples_leaf: int = 5,
    frontier_only: bool = True,
) -> Dict[str, Any]:
    """Train and evaluate a Random Forest ignition classifier with zero scenario leakage."""
    training_csv = Path(training_csv)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(training_csv)
    _validate_dataset(raw_df)

    # Filter to active spread frontier (unburned cells adjacent to >=1 burning cell)
    # because non-frontier cells have deterministic next_step_ignited == 0 in CA rules.
    if frontier_only:
        df = raw_df[
            (raw_df["current_state"] == 0) & (raw_df["burning_neighbors_count"] > 0)
        ].copy()
        filter_description = "unburned cells with burning_neighbors_count > 0"
    else:
        df = raw_df.copy()
        filter_description = "all saved records (no frontier filtering)"

    _validate_dataset(df)

    unique_scenarios = sorted(df[GROUP_COLUMN].unique().tolist())
    if len(unique_scenarios) < 4:
        raise ValueError(
            f"Need at least 4 distinct scenarios for scenario-level split, got {len(unique_scenarios)}"
        )

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, df[TARGET_COLUMN], groups=df[GROUP_COLUMN]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    train_scenarios = sorted(train_df[GROUP_COLUMN].unique().tolist())
    test_scenarios = sorted(test_df[GROUP_COLUMN].unique().tolist())
    overlap = set(train_scenarios) & set(test_scenarios)
    if overlap:
        raise AssertionError(f"Scenario data leakage detected: {sorted(overlap)}")

    for split_name, split_df in (("train", train_df), ("test", test_df)):
        classes = set(split_df[TARGET_COLUMN].unique().tolist())
        if len(classes) < 2:
            raise ValueError(
                f"{split_name} split contains only class(es) {sorted(classes)}; "
                "adjust scenarios or split seed."
            )

    X_train = train_df[list(FEATURE_COLUMNS)]
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int8)
    X_test = test_df[list(FEATURE_COLUMNS)]
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.int8)

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(np.int8)

    # Always-negative baseline for transparent comparison
    dummy_pred = np.zeros_like(y_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    per_scenario: List[Dict[str, Any]] = []
    for sc_id in test_scenarios:
        mask = test_df[GROUP_COLUMN] == sc_id
        ys = y_test[mask.to_numpy()]
        ps = y_prob[mask.to_numpy()]
        preds = y_pred[mask.to_numpy()]
        sc_auc = float(roc_auc_score(ys, ps)) if len(np.unique(ys)) == 2 else None
        per_scenario.append(
            {
                "scenario_id": sc_id,
                "rows": int(mask.sum()),
                "positive_rate": round(float(np.mean(ys)), 4),
                "accuracy": round(float(accuracy_score(ys, preds)), 4),
                "f1": round(float(f1_score(ys, preds, zero_division=0)), 4),
                "roc_auc": round(sc_auc, 4) if sc_auc is not None else None,
            }
        )

    importances_df = (
        pd.DataFrame(
            {
                "feature": list(FEATURE_COLUMNS),
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importances_path = models_dir / "feature_importances.csv"
    importances_df.to_csv(importances_path, index=False)

    model_path = models_dir / "fire_spread_rf.joblib"
    joblib.dump(
        {
            "model": model,
            "feature_columns": list(FEATURE_COLUMNS),
            "target_column": TARGET_COLUMN,
            "frontier_only": frontier_only,
            "is_synthetic": True,
            "validated_on_real_wildfires": False,
            "train_scenarios": train_scenarios,
            "test_scenarios": test_scenarios,
            "random_state": random_state,
        },
        model_path,
    )

    metrics: Dict[str, Any] = {
        "model_type": "RandomForestClassifier",
        "data_source": "synthetic",
        "validated_on_real_wildfires": False,
        "training_csv": str(training_csv),
        "filter_applied": filter_description,
        "raw_rows": int(len(raw_df)),
        "filtered_rows": int(len(df)),
        "split_strategy": "GroupShuffleSplit by complete scenario_id (no scenario overlap)",
        "train_scenarios": train_scenarios,
        "test_scenarios": test_scenarios,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_positive_rate": round(float(np.mean(y_train)), 4),
        "test_positive_rate": round(float(np.mean(y_test)), 4),
        "hyperparameters": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "class_weight": "balanced",
            "random_state": random_state,
        },
        "test_metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "average_precision_pr_auc": round(
                float(average_precision_score(y_test, y_prob)), 4
            ),
            "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
            "confusion_matrix": {
                "labels": [0, 1],
                "matrix": cm.tolist(),
            },
        },
        "always_zero_baseline_test_metrics": {
            "accuracy": round(float(accuracy_score(y_test, dummy_pred)), 4),
            "f1": round(float(f1_score(y_test, dummy_pred, zero_division=0)), 4),
        },
        "per_scenario_test_metrics": per_scenario,
        "artifacts": {
            "model_joblib": str(model_path),
            "feature_importances_csv": str(importances_path),
        },
    }

    metrics_path = models_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
