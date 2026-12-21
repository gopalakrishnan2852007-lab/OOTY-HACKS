"""Reproducible Linux ONNX Conversion & Parity Validation for FIRELINE AI.

Designed for the isolated GitHub Actions workflow `.github/workflows/onnx-export.yml`
running on `ubuntu-24.04` with `Python 3.12.10` and pinned training dependencies.

Guarantees:
    - Verifies exact SHA-256 of the source `.joblib` artifact BEFORE calling `joblib.load()`.
    - Verifies metadata JSON, exact 16-feature ordering, target column, and dataset presence.
    - Never retrains or modifies the original `.joblib` artifact.
    - Exports numeric probability tensor (`zipmap=False`) via `skl2onnx` while preserving
      exact 16-feature ordering, numeric passthrough, `fuel_type` OneHotEncoder,
      `handle_unknown="ignore"`, and positive class `1`.
    - Compares `sklearn.predict_proba` vs `onnxruntime` (`CPUExecutionProvider`) across
      all burnable active-frontier validation rows (`13,389`) plus edge cases.
    - Writes `onnx_parity_report.json` and `model_integrity_report.txt` even when parity
      exceeds the strict `1e-6` target; never rounds or hides numerical discrepancies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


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
EXPECTED_TARGET_COLUMN = "next_step_ignited"
PARITY_TARGET_ABS_DIFF = 1e-6


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _to_onnx_inputs(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Build named per-column inputs matching ColumnTransformer order & dtypes."""
    feed: Dict[str, np.ndarray] = {}
    for col in NUMERIC_FEATURES:
        feed[col] = df[col].to_numpy(dtype=np.float32).reshape(-1, 1)
    for col in CATEGORICAL_FEATURES:
        feed[col] = df[col].to_numpy(dtype=np.int64).reshape(-1, 1)
    return feed


def _verify_integrity(
    *,
    model_path: Path,
    metadata_path: Path,
    data_path: Path,
    expected_sha256: str,
    integrity_report_path: Path,
) -> Dict[str, Any]:
    """Verify SHA-256, metadata contract, and dataset BEFORE calling joblib.load()."""
    lines: List[str] = [
        "FIRELINE AI — Pre-Load Model Integrity Report",
        f"Timestamp (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"Python: {platform.python_version()} ({platform.machine()})",
        "",
    ]
    for label, p in (
        ("model_artifact", model_path),
        ("metadata_json", metadata_path),
        ("training_dataset", data_path),
    ):
        if not p.exists() or not p.is_file():
            lines.append(f"[FAIL] Missing {label}: {p}")
            integrity_report_path.parent.mkdir(parents=True, exist_ok=True)
            integrity_report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            raise FileNotFoundError(f"Required file missing ({label}): {p}")
        lines.append(f"[OK] {label}: {p} ({p.stat().st_size} bytes)")

    actual_sha = _sha256(model_path)
    expected_norm = expected_sha256.strip().upper()
    lines.append(f"Expected model SHA-256: {expected_norm}")
    lines.append(f"Actual   model SHA-256: {actual_sha}")
    if actual_sha != expected_norm:
        lines.append("[FAIL] Model SHA-256 MISMATCH — refusing to unpickle artifact!")
        integrity_report_path.parent.mkdir(parents=True, exist_ok=True)
        integrity_report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        raise ValueError(
            f"Model SHA-256 mismatch: expected {expected_norm}, got {actual_sha}"
        )
    lines.append("[PASS] Model SHA-256 exact match verified.")

    meta_sha = _sha256(metadata_path)
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    lines.append(f"Metadata SHA-256: {meta_sha}")
    lines.append(f"model_id: {meta.get('model_id')}")
    lines.append(f"family: {meta.get('family')}")
    lines.append(f"target_column: {meta.get('target_column')}")
    lines.append(f"is_synthetic: {meta.get('is_synthetic')}")
    lines.append(f"validated_on_real_wildfires: {meta.get('validated_on_real_wildfires')}")

    meta_features = tuple(meta.get("feature_columns", []))
    if meta_features != FEATURE_COLUMNS:
        lines.append(f"[FAIL] Feature order mismatch: {list(meta_features)}")
        integrity_report_path.parent.mkdir(parents=True, exist_ok=True)
        integrity_report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        raise ValueError(
            f"Metadata feature_columns mismatch: expected {list(FEATURE_COLUMNS)}, got {list(meta_features)}"
        )
    if meta.get("target_column") != EXPECTED_TARGET_COLUMN:
        lines.append(f"[FAIL] Unexpected target_column: {meta.get('target_column')}")
        integrity_report_path.parent.mkdir(parents=True, exist_ok=True)
        integrity_report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        raise ValueError(
            f"Unexpected target_column: expected {EXPECTED_TARGET_COLUMN}, got {meta.get('target_column')}"
        )

    lines.append(f"[PASS] Exact 16-feature contract verified: {list(FEATURE_COLUMNS)}")

    raw_df = pd.read_csv(data_path)
    lines.append(f"Training dataset rows: {len(raw_df)}, columns: {len(raw_df.columns)}")
    lines.append(f"Training dataset SHA-256: {_sha256(data_path)}")
    integrity_report_path.parent.mkdir(parents=True, exist_ok=True)
    integrity_report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "model_sha256": actual_sha,
        "metadata_sha256": meta_sha,
        "meta": meta,
        "raw_df": raw_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--expected-sha256", type=str, required=True)
    parser.add_argument("--out-onnx", type=Path, required=True)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument("--out-integrity", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    # Phase 4: Verify integrity BEFORE importing/calling joblib.load()
    verified = _verify_integrity(
        model_path=args.model,
        metadata_path=args.metadata,
        data_path=args.data,
        expected_sha256=args.expected_sha256,
        integrity_report_path=args.out_integrity,
    )
    raw_df: pd.DataFrame = verified["raw_df"]

    import joblib
    import onnx
    import onnxruntime as ort
    import scipy
    import sklearn
    import skl2onnx
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType, Int64TensorType

    # Load ONLY the SHA-verified trusted artifact
    bundle = joblib.load(args.model)
    pipeline = bundle["pipeline"] if isinstance(bundle, dict) else bundle
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]

    classes = [int(c) for c in clf.classes_]
    if 1 not in classes:
        raise ValueError(f"Positive class 1 missing from clf.classes_={classes}")
    pos_idx = classes.index(1)

    # Confirm exact preprocessing structure & categorical handling
    ohe = prep.named_transformers_["cat"]
    ohe_categories = [list(map(int, arr)) for arr in ohe.categories_]

    # Phase 5: Convert full pipeline with zipmap=False (numeric probability tensor)
    initial_types: List[Tuple[str, Any]] = [
        (col, FloatTensorType([None, 1])) for col in NUMERIC_FEATURES
    ] + [
        (col, Int64TensorType([None, 1])) for col in CATEGORICAL_FEATURES
    ]
    options = {id(clf): {"zipmap": False}}

    onnx_model = convert_sklearn(
        pipeline,
        initial_types=initial_types,
        target_opset=args.opset,
        options=options,
    )
    onnx.checker.check_model(onnx_model)
    args.out_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(onnx_model, args.out_onnx)

    opset_imports = {
        (imp.domain or "ai.onnx"): int(imp.version)
        for imp in onnx_model.opset_import
    }

    # Phase 6: Parity validation on all burnable active-frontier rows + edge cases
    frontier = raw_df[
        (raw_df["current_state"] == 0)
        & (raw_df["burning_neighbors_count"] > 0)
        & (raw_df["fuel_type"] != 0)
    ]
    X_val = frontier[list(FEATURE_COLUMNS)].reset_index(drop=True)

    # Edge cases: unknown fuel_type (handle_unknown="ignore"), high wind, zero moisture
    edge_df = X_val.iloc[:3].copy().reset_index(drop=True)
    edge_labels = ["unknown_fuel_type_99", "extreme_wind_25ms", "zero_fuel_moisture"]
    edge_df.loc[0, "fuel_type"] = 99
    edge_df.loc[1, "wind_speed_ms"] = 25.0
    edge_df.loc[2, "fuel_moisture"] = 0.0
    X_all = pd.concat([X_val, edge_df], ignore_index=True)

    # Reference scikit-learn predictions (float64)
    t_sk0 = time.perf_counter()
    sk_probs_full = np.asarray(pipeline.predict_proba(X_all), dtype=np.float64)
    sk_ms = (time.perf_counter() - t_sk0) * 1000.0
    p_sk = sk_probs_full[:, pos_idx]
    y_sk = np.asarray(pipeline.predict(X_all), dtype=np.int64)

    # ONNX Runtime CPU predictions
    sess = ort.InferenceSession(str(args.out_onnx), providers=["CPUExecutionProvider"])
    outputs_meta = [
        {"name": o.name, "type": o.type, "shape": list(o.shape)}
        for o in sess.get_outputs()
    ]
    prob_out_name = next(
        (o.name for o in sess.get_outputs() if "prob" in o.name.lower()),
        sess.get_outputs()[1].name if len(sess.get_outputs()) > 1 else sess.get_outputs()[0].name,
    )
    feed_all = _to_onnx_inputs(X_all)

    # Warm-up
    _ = sess.run([prob_out_name], feed_all)

    raw_prob_out = sess.run([prob_out_name], feed_all)[0]
    if not isinstance(raw_prob_out, np.ndarray):
        raise TypeError(
            f"Expected numeric tensor output with zipmap=False, got {type(raw_prob_out).__name__}"
        )
    onnx_probs_full = np.asarray(raw_prob_out, dtype=np.float64)
    p_onnx = onnx_probs_full[:, pos_idx]
    y_onnx = np.asarray([classes[i] for i in np.argmax(onnx_probs_full, axis=1)], dtype=np.int64)

    # Latency benchmarks (CPUExecutionProvider)
    full_latencies: List[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = sess.run([prob_out_name], feed_all)
        full_latencies.append((time.perf_counter() - t0) * 1000.0)

    feed_256 = _to_onnx_inputs(X_val.iloc[: min(256, len(X_val))])
    batch_latencies: List[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = sess.run([prob_out_name], feed_256)
        batch_latencies.append((time.perf_counter() - t0) * 1000.0)

    # Compute exact unrounded parity metrics
    abs_diff = np.abs(p_sk - p_onnx)
    rel_diff = abs_diff / np.maximum(np.abs(p_sk), 1e-12)
    worst_idx = int(np.argmax(abs_diff))
    class_agree_mask = y_sk == y_onnx
    disagreements = int(np.sum(~class_agree_mask))

    edge_results: List[Dict[str, Any]] = []
    for i, lbl in enumerate(edge_labels):
        row_idx = len(X_val) + i
        edge_results.append(
            {
                "case": lbl,
                "p_sklearn": float(p_sk[row_idx]),
                "p_onnx": float(p_onnx[row_idx]),
                "abs_diff": float(abs_diff[row_idx]),
                "class_sklearn": int(y_sk[row_idx]),
                "class_onnx": int(y_onnx[row_idx]),
                "class_match": bool(y_sk[row_idx] == y_onnx[row_idx]),
            }
        )

    # Probability extreme rows from validation set
    val_p = p_sk[: len(X_val)]
    min_i = int(np.argmin(val_p))
    max_i = int(np.argmax(val_p))

    max_abs = float(np.max(abs_diff))
    class_agree_rate = float(np.mean(class_agree_mask))
    parity_pass_1e6 = bool(max_abs <= PARITY_TARGET_ABS_DIFF and disagreements == 0)

    report: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_model_path": str(args.model),
        "source_model_sha256": verified["model_sha256"],
        "metadata_sha256": verified["metadata_sha256"],
        "onnx_model_path": str(args.out_onnx),
        "onnx_model_sha256": _sha256(args.out_onnx),
        "onnx_size_bytes": int(args.out_onnx.stat().st_size),
        "opset_imports": opset_imports,
        "versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "pandas": pd.__version__,
            "skl2onnx": skl2onnx.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "estimator_class": type(clf).__name__,
        "n_estimators": int(getattr(clf, "n_estimators", -1)),
        "ohe_categories": ohe_categories,
        "ohe_handle_unknown": str(ohe.handle_unknown),
        "feature_columns": list(FEATURE_COLUMNS),
        "classes_": classes,
        "positive_class_label": 1,
        "positive_class_index": pos_idx,
        "zipmap_disabled": True,
        "output_tensor_name": prob_out_name,
        "output_tensor_shape": list(onnx_probs_full.shape),
        "outputs_meta": outputs_meta,
        "execution_providers": sess.get_providers(),
        "validation_counts": {
            "total_samples_checked": int(len(X_all)),
            "burnable_frontier_rows": int(len(X_val)),
            "edge_case_rows": int(len(edge_df)),
        },
        "parity": {
            "target_max_abs_diff": PARITY_TARGET_ABS_DIFF,
            "parity_passed_1e6": parity_pass_1e6,
            "max_abs_diff": max_abs,
            "mean_abs_diff": float(np.mean(abs_diff)),
            "max_rel_diff": float(np.max(rel_diff)),
            "class_agreement_rate": class_agree_rate,
            "class_disagreements": disagreements,
            "worst_row": {
                "index": worst_idx,
                "is_edge_case": worst_idx >= len(X_val),
                "p_sklearn": float(p_sk[worst_idx]),
                "p_onnx": float(p_onnx[worst_idx]),
                "abs_diff": float(abs_diff[worst_idx]),
            },
            "extremes": {
                "min_prob": {
                    "row": min_i,
                    "p_sklearn": float(p_sk[min_i]),
                    "p_onnx": float(p_onnx[min_i]),
                    "abs_diff": float(abs_diff[min_i]),
                },
                "max_prob": {
                    "row": max_i,
                    "p_sklearn": float(p_sk[max_i]),
                    "p_onnx": float(p_onnx[max_i]),
                    "abs_diff": float(abs_diff[max_i]),
                },
            },
            "edge_cases": edge_results,
        },
        "latency_ms": {
            "sklearn_full_single_ms": round(sk_ms, 3),
            "onnx_full_median_ms": round(float(np.median(full_latencies)), 3),
            "onnx_full_p95_ms": round(float(np.percentile(full_latencies, 95)), 3),
            "onnx_256_median_ms": round(float(np.median(batch_latencies)), 4),
            "onnx_256_p95_ms": round(float(np.percentile(batch_latencies, 95)), 4),
        },
        "disclaimer": (
            "Synthetic-data-trained model export experiment ONLY. "
            "NOT validated against real-world wildfires. "
            "Do NOT enable in production until parity and Windows runtime execution are verified."
        ),
    }

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if not parity_pass_1e6:
        print(
            f"::warning::Parity did not meet strict max_abs_diff <= {PARITY_TARGET_ABS_DIFF} "
            f"(actual max_abs_diff={max_abs:.6e}, disagreements={disagreements}). "
            "Inspect onnx_parity_report.json to justify float32 tolerance or diagnose mismatch.",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
