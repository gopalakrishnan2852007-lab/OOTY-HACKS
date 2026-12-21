"""Automatic multi-format data ingestion and structural inspection.

Supported formats:
    - CSV (.csv)
    - JSON (.json) — array of records, object wrapping record array, or GeoJSON FeatureCollection
    - JSONL / NDJSON (.jsonl, .ndjson)
    - Excel (.xlsx, .xls) — only when an approved dependency (openpyxl/xlrd) is already installed

Preserves raw column names and values without silent coercion or fabrication.
Uses ZERO scikit-learn imports.
"""

from __future__ import annotations

import importlib.util
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".csv", ".json", ".jsonl", ".ndjson", ".xlsx", ".xls")

_LAT_HINTS = re.compile(r"(^|[_\s-])(lat|latitude|lat_deg|y_lat)($|[_\s-])", re.IGNORECASE)
_LON_HINTS = re.compile(r"(^|[_\s-])(lon|lng|long|longitude|lon_deg|x_lon)($|[_\s-])", re.IGNORECASE)
_ROW_HINTS = re.compile(r"(^|[_\s-])(row|row_id|row_idx|grid_row|grid_y|y_idx|i)($|[_\s-])", re.IGNORECASE)
_COL_HINTS = re.compile(r"(^|[_\s-])(col|column|col_id|col_idx|grid_col|grid_x|x_idx|j)($|[_\s-])", re.IGNORECASE)
_XY_HINTS = re.compile(r"(^|[_\s-])(x|y|x_m|y_m|easting|northing|coord_x|coord_y)($|[_\s-])", re.IGNORECASE)
_TIME_NAME_HINTS = re.compile(
    r"(date|time|timestamp|datetime|ts|observed|acquired|acq_date|step|timestep|epoch|hour|minute)",
    re.IGNORECASE,
)
_TARGET_NAME_HINTS = re.compile(
    r"(ignit|fire|burn|wildfire|status|state|occur|target|label|risk|hazard|alarm|detect|active|frp|alert|class|outcome)",
    re.IGNORECASE,
)

_COMMON_DATE_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("ISO-8601 datetime", r"^\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}"),
    ("YYYY-MM-DD", r"^\d{4}-\d{2}-\d{2}$"),
    ("YYYY/MM/DD", r"^\d{4}/\d{2}/\d{2}"),
    ("DD/MM/YYYY", r"^\d{2}/\d{2}/\d{4}"),
    ("DD-MM-YYYY", r"^\d{2}-\d{2}-\d{4}"),
    ("Compact YYYYMMDD", r"^\d{8}$"),
)


@dataclass
class IngestedDataset:
    """Loaded raw DataFrame plus automatic structural inspection summary."""

    df: pd.DataFrame
    summary: Dict[str, Any]
    file_path: Path
    file_type: str


def _detect_date_format_label(samples: List[str]) -> Optional[str]:
    if not samples:
        return None
    for label, pattern in _COMMON_DATE_PATTERNS:
        regex = re.compile(pattern)
        matches = sum(1 for s in samples if regex.match(s))
        if matches >= max(1, int(0.6 * len(samples))):
            return label
    return None


def _probe_temporal_column(series: pd.Series, col_name: str) -> Optional[Dict[str, Any]]:
    """Detect whether a column behaves as a date/time or simulation timestep field."""
    non_null = series.dropna()
    if non_null.empty:
        return None

    name_hint = bool(_TIME_NAME_HINTS.search(col_name))

    # Already datetime dtype
    if pd.api.types.is_datetime64_any_dtype(series):
        return {
            "column": col_name,
            "kind": "datetime",
            "detected_format": "native_datetime64",
            "parse_success_rate": 1.0,
            "min": str(non_null.min()),
            "max": str(non_null.max()),
        }

    # Numeric timestep or Unix epoch check
    if pd.api.types.is_numeric_dtype(series):
        vals = non_null.to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return None
        lo, hi = float(np.min(vals)), float(np.max(vals))
        # Unix epoch seconds (2000-01-01 to 2100-01-01)
        if name_hint and 9.4e8 <= lo and hi <= 4.2e9:
            return {
                "column": col_name,
                "kind": "unix_epoch_seconds",
                "detected_format": "epoch_seconds",
                "parse_success_rate": 1.0,
                "min": lo,
                "max": hi,
            }
        # Unix epoch milliseconds
        if name_hint and 9.4e11 <= lo and hi <= 4.2e12:
            return {
                "column": col_name,
                "kind": "unix_epoch_milliseconds",
                "detected_format": "epoch_ms",
                "parse_success_rate": 1.0,
                "min": lo,
                "max": hi,
            }
        if re.search(r"(timestep|time_step|step|time_min|elapsed|frame|hour_idx)", col_name, re.I):
            return {
                "column": col_name,
                "kind": "numeric_timestep",
                "detected_format": "numeric_sequence",
                "parse_success_rate": 1.0,
                "min": lo,
                "max": hi,
            }
        return None

    # String/object parsing across sample values
    str_samples = [str(v).strip() for v in non_null.head(200).tolist() if str(v).strip() != ""]
    if not str_samples:
        return None
    fmt_label = _detect_date_format_label(str_samples)
    if not name_hint and fmt_label is None:
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed_iso = pd.to_datetime(pd.Series(str_samples), errors="coerce", format="mixed")
        success_rate = float(parsed_iso.notna().mean())
        if fmt_label in ("DD/MM/YYYY", "DD-MM-YYYY") and success_rate < 0.8:
            parsed_dmy = pd.to_datetime(
                pd.Series(str_samples), errors="coerce", dayfirst=True, format="mixed"
            )
            if float(parsed_dmy.notna().mean()) > success_rate:
                parsed_iso = parsed_dmy
                success_rate = float(parsed_dmy.notna().mean())

    if success_rate >= 0.7 or (name_hint and success_rate >= 0.4):
        valid = parsed_iso.dropna()
        return {
            "column": col_name,
            "kind": "datetime_string",
            "detected_format": fmt_label or "mixed_date_string",
            "parse_success_rate": round(success_rate, 4),
            "min": str(valid.min()) if not valid.empty else None,
            "max": str(valid.max()) if not valid.empty else None,
        }
    return None


def _load_json_records(path: Path) -> pd.DataFrame:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return pd.json_normalize(raw)
    if isinstance(raw, dict):
        # GeoJSON FeatureCollection support
        if raw.get("type") == "FeatureCollection" and isinstance(raw.get("features"), list):
            rows: List[Dict[str, Any]] = []
            for feat in raw["features"]:
                if not isinstance(feat, dict):
                    continue
                item = dict(feat.get("properties") or {})
                geom = feat.get("geometry") or {}
                if geom.get("type") == "Point" and isinstance(geom.get("coordinates"), list):
                    coords = geom["coordinates"]
                    if len(coords) >= 2:
                        item.setdefault("longitude", coords[0])
                        item.setdefault("latitude", coords[1])
                rows.append(item)
            return pd.json_normalize(rows)
        # Wrapped records dict: {"data": [...]}, {"records": [...]}, etc.
        for key in ("records", "data", "items", "rows", "observations"):
            if isinstance(raw.get(key), list):
                return pd.json_normalize(raw[key])
        # Single record dict
        return pd.json_normalize([raw])
    raise ValueError(f"Unsupported JSON root type: {type(raw).__name__}")


def _load_jsonl_records(path: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"JSONL line {line_no} must be a JSON object, got {type(obj).__name__}")
        rows.append(obj)
    return pd.json_normalize(rows) if rows else pd.DataFrame()


def _load_dataframe(path: Path) -> Tuple[pd.DataFrame, str]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin-1")
        return df, "csv"

    if suffix == ".json":
        return _load_json_records(path), "json"

    if suffix in (".jsonl", ".ndjson"):
        return _load_jsonl_records(path), "jsonl"

    if suffix in (".xlsx", ".xls"):
        engine_needed = "openpyxl" if suffix == ".xlsx" else "xlrd"
        if importlib.util.find_spec(engine_needed) is None:
            raise RuntimeError(
                f"Excel file '{path.name}' cannot be read because optional dependency "
                f"'{engine_needed}' is not installed in this environment. "
                "Convert the file to CSV/JSON/JSONL or install an approved Excel reader."
            )
        return pd.read_excel(path, engine=engine_needed), "excel"

    raise ValueError(
        f"Unsupported file format '{suffix}' for '{path.name}'. "
        f"Supported extensions: {SUPPORTED_EXTENSIONS}"
    )


def inspect_dataframe(
    df: pd.DataFrame,
    *,
    file_path: Path,
    file_type: str,
) -> Dict[str, Any]:
    """Produce automatic structural summary for an ingested DataFrame."""
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    columns = [str(c) for c in df.columns]
    dtypes = {str(c): str(dt) for c, dt in df.dtypes.items()}

    missing_counts = {str(c): int(df[c].isna().sum()) for c in df.columns}
    missing_pct = {
        str(c): round(float(cnt / n_rows * 100.0), 4) if n_rows > 0 else 0.0
        for c, cnt in missing_counts.items()
    }
    duplicate_records = int(df.duplicated().sum()) if n_rows > 0 else 0

    numerical_features: List[str] = []
    categorical_features: List[str] = []
    spatial_lat_lon: Dict[str, List[str]] = {"latitude": [], "longitude": []}
    spatial_grid: Dict[str, List[str]] = {"row": [], "col": [], "xy": []}
    temporal_columns: List[Dict[str, Any]] = []
    potential_targets: List[Dict[str, Any]] = []

    for col in df.columns:
        col_name = str(col)
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            categorical_features.append(col_name)
        elif pd.api.types.is_numeric_dtype(series):
            numerical_features.append(col_name)
        else:
            categorical_features.append(col_name)

        if _LAT_HINTS.search(col_name):
            spatial_lat_lon["latitude"].append(col_name)
        if _LON_HINTS.search(col_name):
            spatial_lat_lon["longitude"].append(col_name)
        if _ROW_HINTS.search(col_name):
            spatial_grid["row"].append(col_name)
        if _COL_HINTS.search(col_name):
            spatial_grid["col"].append(col_name)
        if _XY_HINTS.search(col_name):
            spatial_grid["xy"].append(col_name)

        t_info = _probe_temporal_column(series, col_name)
        if t_info is not None:
            temporal_columns.append(t_info)

        # Potential target detection (conservative, evidence-based)
        non_null = series.dropna()
        nunique = int(non_null.nunique()) if not non_null.empty else 0
        name_matches_target = bool(_TARGET_NAME_HINTS.search(col_name))
        is_binary = nunique == 2 and n_rows >= 2
        if (name_matches_target and 1 <= nunique <= 10) or (is_binary and not _ROW_HINTS.search(col_name) and not _COL_HINTS.search(col_name)):
            vc = non_null.value_counts().head(10)
            potential_targets.append(
                {
                    "column": col_name,
                    "dtype": str(series.dtype),
                    "unique_non_null_values": nunique,
                    "is_binary": bool(nunique == 2),
                    "name_matches_fire_target_pattern": name_matches_target,
                    "value_counts": {str(k): int(v) for k, v in vc.items()},
                }
            )

    file_size = int(file_path.stat().st_size) if file_path.exists() else None
    return {
        "file_path": str(file_path),
        "file_type": file_type,
        "file_size_bytes": file_size,
        "num_records": n_rows,
        "num_columns": n_cols,
        "columns": columns,
        "dtypes": dtypes,
        "missing_values": {
            "total_missing_cells": int(sum(missing_counts.values())),
            "columns_with_missing": [c for c, cnt in missing_counts.items() if cnt > 0],
            "counts": missing_counts,
            "percentages": missing_pct,
        },
        "duplicate_records": duplicate_records,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "spatial_coordinates": {
            "lat_lon_candidates": spatial_lat_lon,
            "grid_candidates": spatial_grid,
        },
        "temporal_columns": temporal_columns,
        "potential_target_columns": potential_targets,
    }


def ingest_file(path: Path) -> IngestedDataset:
    """Automatically load and inspect a supported dataset file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    df, file_type = _load_dataframe(file_path)
    summary = inspect_dataframe(df, file_path=file_path, file_type=file_type)
    return IngestedDataset(
        df=df,
        summary=summary,
        file_path=file_path,
        file_type=file_type,
    )
