r"""Standalone dataset profiling utility for synthetic and official datasets.

Strictly read-only with respect to input datasets and uses ZERO scikit-learn
imports (NumPy + Pandas + stdlib only).

Examples:
    .\.venv\Scripts\python.exe -m backend.data.profiler --csv data/synthetic/fire_training.csv --dataset-type synthetic
    .\.venv\Scripts\python.exe -m backend.data.profiler --csv data/synthetic/environment.csv --dataset-type synthetic --key-columns row col
    .\.venv\Scripts\python.exe -m backend.data.profiler --csv path/to/official.csv --dataset-type official --schema-mapping path/to/mapping.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from backend.data.schema_mapping import apply_schema_mapping, load_schema_mapping


def _compute_class_distribution(
    df: pd.DataFrame, target_column: str
) -> Dict[str, Any]:
    """Summarize binary/multiclass label counts, percentages, and imbalance ratio."""
    series = df[target_column]
    total = int(len(series))
    non_null = series.dropna()
    counts = non_null.value_counts().sort_index()
    count_dict = {str(k): int(v) for k, v in counts.items()}
    pct_dict = {
        str(k): round(float(v / len(non_null) * 100.0), 4) if len(non_null) else 0.0
        for k, v in counts.items()
    }

    majority_count = int(counts.max()) if not counts.empty else 0
    majority_baseline_acc = (
        round(float(majority_count / len(non_null)), 4) if len(non_null) else None
    )

    imbalance_ratio: Optional[float] = None
    minority_class: Optional[str] = None
    if len(counts) == 2:
        min_v = int(counts.min())
        max_v = int(counts.max())
        imbalance_ratio = round(float(max_v / min_v), 4) if min_v > 0 else None
        minority_class = str(counts.idxmin())

    return {
        "target_column": target_column,
        "total_rows": total,
        "missing_target_rows": int(series.isna().sum()),
        "counts": count_dict,
        "percentages": pct_dict,
        "majority_class_baseline_accuracy": majority_baseline_acc,
        "minority_class": minority_class,
        "majority_to_minority_ratio": imbalance_ratio,
    }


def _compute_scenario_distribution(
    df: pd.DataFrame,
    scenario_column: str,
    target_column: Optional[str],
) -> Dict[str, Any]:
    """Summarize per-scenario row counts and optional label breakdown."""
    grouped = df.groupby(scenario_column, sort=True)
    per_scenario: List[Dict[str, Any]] = []
    single_class_scenarios: List[str] = []

    has_frontier = {"current_state", "burning_neighbors_count"}.issubset(df.columns)

    for sc_id, group in grouped:
        entry: Dict[str, Any] = {
            "scenario_id": str(sc_id),
            "rows": int(len(group)),
        }
        if has_frontier:
            fr_mask = (group["current_state"] == 0) & (group["burning_neighbors_count"] > 0)
            entry["frontier_rows"] = int(fr_mask.sum())
        if target_column and target_column in group.columns:
            vc = group[target_column].dropna().value_counts()
            pos = int(vc.get(1, 0))
            neg = int(vc.get(0, 0))
            valid_n = int(vc.sum())
            entry["positive_count"] = pos
            entry["negative_count"] = neg
            entry["positive_rate"] = round(float(pos / valid_n), 4) if valid_n else None
            if len(vc) < 2:
                single_class_scenarios.append(str(sc_id))
            if has_frontier:
                fr_y = group.loc[fr_mask, target_column].dropna()
                entry["frontier_positive_rate"] = (
                    round(float((fr_y == 1).mean()), 4) if len(fr_y) else None
                )
        per_scenario.append(entry)

    return {
        "scenario_column": scenario_column,
        "num_scenarios": int(len(per_scenario)),
        "single_class_scenarios": single_class_scenarios,
        "scenarios": per_scenario,
    }


def profile_dataframe(
    df: pd.DataFrame,
    *,
    dataset_name: str,
    data_source: str,
    target_column: Optional[str] = "next_step_ignited",
    scenario_column: Optional[str] = "scenario_id",
    key_columns: Optional[Sequence[str]] = None,
    schema_mapping_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate a comprehensive, read-only profile dictionary for a DataFrame."""
    if data_source not in ("synthetic", "official"):
        raise ValueError(f"data_source must be 'synthetic' or 'official', got '{data_source}'")

    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    columns = list(df.columns)
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    missing_counts = {col: int(df[col].isna().sum()) for col in columns}
    missing_pct = {
        col: round(float(cnt / n_rows * 100.0), 4) if n_rows > 0 else 0.0
        for col, cnt in missing_counts.items()
    }
    total_missing = int(sum(missing_counts.values()))

    exact_duplicate_rows = int(df.duplicated().sum())
    key_duplicate_info: Optional[Dict[str, Any]] = None
    if key_columns:
        valid_keys = [col for col in key_columns if col in df.columns]
        missing_keys = [col for col in key_columns if col not in df.columns]
        key_duplicate_info = {
            "key_columns_checked": valid_keys,
            "missing_key_columns": missing_keys,
            "duplicate_key_rows": int(df.duplicated(subset=valid_keys).sum()) if valid_keys else None,
        }
    else:
        # Auto-check natural composite keys without mutating the dataset
        if {"scenario_id", "timestep", "row", "col"}.issubset(df.columns):
            auto_keys = ["scenario_id", "timestep", "row", "col"]
            key_duplicate_info = {
                "key_columns_checked": auto_keys,
                "missing_key_columns": [],
                "duplicate_key_rows": int(df.duplicated(subset=auto_keys).sum()),
            }
        elif {"row", "col"}.issubset(df.columns):
            auto_keys = ["row", "col"]
            key_duplicate_info = {
                "key_columns_checked": auto_keys,
                "missing_key_columns": [],
                "duplicate_key_rows": int(df.duplicated(subset=auto_keys).sum()),
            }

    numeric_summary: Dict[str, Dict[str, Optional[float]]] = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        vals = df[col].dropna()
        if vals.empty:
            numeric_summary[col] = {"min": None, "max": None, "mean": None, "std": None}
        else:
            numeric_summary[col] = {
                "min": round(float(vals.min()), 4),
                "max": round(float(vals.max()), 4),
                "mean": round(float(vals.mean()), 4),
                "std": round(float(vals.std(ddof=0)), 4),
            }

    profile: Dict[str, Any] = {
        "dataset_name": dataset_name,
        "data_source": data_source,
        "shape": {"rows": n_rows, "columns": n_cols},
        "columns": columns,
        "dtypes": dtypes,
        "missing_values": {
            "total_missing_cells": total_missing,
            "columns_with_missing": [c for c, cnt in missing_counts.items() if cnt > 0],
            "counts": missing_counts,
            "percentages": missing_pct,
        },
        "duplicates": {
            "exact_duplicate_rows": exact_duplicate_rows,
            "key_duplicates": key_duplicate_info,
        },
        "class_distribution": None,
        "frontier_class_distribution": None,
        "scenario_distribution": None,
        "state_distribution": None,
        "numeric_summary": numeric_summary,
    }

    if "current_state" in df.columns:
        st_counts = df["current_state"].dropna().value_counts().sort_index()
        profile["state_distribution"] = {str(k): int(v) for k, v in st_counts.items()}

    if target_column and target_column in df.columns:
        profile["class_distribution"] = _compute_class_distribution(df, target_column)
        if {"current_state", "burning_neighbors_count"}.issubset(df.columns):
            frontier_df = df[(df["current_state"] == 0) & (df["burning_neighbors_count"] > 0)]
            if not frontier_df.empty:
                profile["frontier_class_distribution"] = _compute_class_distribution(
                    frontier_df, target_column
                )
            if "fuel_type" in frontier_df.columns:
                profile["frontier_non_burnable_rows"] = int((frontier_df["fuel_type"] == 0).sum())

    if scenario_column and scenario_column in df.columns:
        profile["scenario_distribution"] = _compute_scenario_distribution(
            df,
            scenario_column=scenario_column,
            target_column=target_column if (target_column and target_column in df.columns) else None,
        )

    if schema_mapping_report is not None:
        profile["schema_mapping_report"] = schema_mapping_report

    return profile


def profile_csv(
    csv_path: Path,
    *,
    dataset_type: str = "synthetic",
    schema_mapping_path: Optional[Path] = None,
    target_column: Optional[str] = "next_step_ignited",
    scenario_column: Optional[str] = "scenario_id",
    key_columns: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Read and profile a CSV file without modifying it."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    mapping_report: Optional[Dict[str, Any]] = None

    if dataset_type == "official":
        if schema_mapping_path is not None:
            mapping = load_schema_mapping(schema_mapping_path)
            df, mapping_report = apply_schema_mapping(
                df,
                mapping,
                target_column=target_column,
            )
    elif dataset_type != "synthetic":
        raise ValueError(f"dataset_type must be 'synthetic' or 'official', got '{dataset_type}'")

    return profile_dataframe(
        df,
        dataset_name=str(csv_path),
        data_source=dataset_type,
        target_column=target_column,
        scenario_column=scenario_column,
        key_columns=key_columns,
        schema_mapping_report=mapping_report,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only dataset profiler for synthetic and official CSV datasets (no sklearn)."
    )
    parser.add_argument("--csv", type=Path, required=True, help="Path to CSV dataset to profile")
    parser.add_argument(
        "--dataset-type",
        choices=("synthetic", "official"),
        default="synthetic",
        help="Keep synthetic and official dataset profiling separate",
    )
    parser.add_argument(
        "--schema-mapping",
        type=Path,
        default=None,
        help="Optional JSON schema mapping file (used when --dataset-type official)",
    )
    parser.add_argument("--target-column", type=str, default="next_step_ignited")
    parser.add_argument("--scenario-column", type=str, default="scenario_id")
    parser.add_argument("--key-columns", nargs="*", default=None)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write JSON profile report (never overwrites input CSV)",
    )
    args = parser.parse_args()

    profile = profile_csv(
        args.csv,
        dataset_type=args.dataset_type,
        schema_mapping_path=args.schema_mapping,
        target_column=args.target_column,
        scenario_column=args.scenario_column,
        key_columns=args.key_columns,
    )

    rendered = json.dumps(profile, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
        print(f"Saved profile report to: {args.output_json}")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
