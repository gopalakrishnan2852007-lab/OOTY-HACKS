"""Confidence-scored automatic semantic schema inference.

Infers candidate mappings for wildfire-relevant canonical concepts using:
    1. Column name tokens and aliases
    2. Unit hints embedded in column names (e.g., _c, _k, _kmh, _pct, _deg)
    3. Data type compatibility (numeric vs categorical vs datetime-like)
    4. Empirical value distribution plausibility

SAFETY:
    - Never silently converts ambiguous fields or units.
    - Never fabricates missing environmental fields or target labels.
    - Preserves raw values and explicitly surfaces ambiguities & unit warnings.
    - Uses ZERO scikit-learn imports.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ConceptSpec:
    canonical: str
    exact_aliases: Tuple[str, ...]
    partial_tokens: Tuple[str, ...]
    expected_kind: str  # "numeric", "categorical_or_int", "binary_or_cat", "datetime", "id"
    plausible_range: Optional[Tuple[float, float]] = None
    expected_unit: Optional[str] = None
    alt_unit_hints: Tuple[Tuple[str, str, Optional[Tuple[float, float]]], ...] = ()


CONCEPT_SPECS: Tuple[ConceptSpec, ...] = (
    ConceptSpec(
        "elevation_m",
        ("elevation", "elevation_m", "elev", "elev_m", "altitude", "alt_m", "dem", "height_m"),
        ("elev", "altit", "dem", "terrain_h"),
        "numeric",
        (-500.0, 9000.0),
        "m",
        (("ft", "feet (needs *0.3048 to m)", (-1500.0, 30000.0)),),
    ),
    ConceptSpec(
        "slope_deg",
        ("slope", "slope_deg", "slope_angle", "gradient_deg", "terrain_slope"),
        ("slope", "grad", "inclin"),
        "numeric",
        (0.0, 90.0),
        "deg",
        (
            ("pct", "percent slope (not degrees)", (0.0, 500.0)),
            ("rad", "radians (needs *180/pi to deg)", (0.0, 1.58)),
            ("ratio", "grade ratio (needs atan to deg)", (0.0, 5.0)),
        ),
    ),
    ConceptSpec(
        "vegetation_density",
        (
            "vegetation_density",
            "vegetation",
            "veg_density",
            "veg",
            "ndvi",
            "canopy_cover",
            "veg_cover",
            "biomass",
        ),
        ("veg", "ndvi", "canopy", "foliage", "cover"),
        "numeric",
        (0.0, 1.0),
        "fraction_0_1",
        (("pct", "percentage 0-100 (needs /100)", (0.0, 100.0)),),
    ),
    ConceptSpec(
        "fuel_type",
        ("fuel_type", "fuel", "fuel_class", "fuel_code", "land_cover", "landcover", "veg_type", "fuel_model"),
        ("fuel_t", "fuel_c", "land_cov", "landcov", "veg_t", "biome"),
        "categorical_or_int",
        None,
        "category",
    ),
    ConceptSpec(
        "fuel_moisture",
        ("fuel_moisture", "moisture", "fmc", "fuel_moist", "ffmc", "soil_moisture", "dryness"),
        ("moist", "fmc", "ffmc", "dmc"),
        "numeric",
        (0.0, 1.0),
        "fraction_0_1",
        (("pct", "percentage 0-100 (needs /100)", (0.0, 100.0)),),
    ),
    ConceptSpec(
        "temperature_c",
        ("temperature_c", "temperature", "temp", "temp_c", "t2m", "air_temp", "air_temp_c", "ambient_temp"),
        ("temp", "t2m"),
        "numeric",
        (-40.0, 60.0),
        "degC",
        (
            ("k", "Kelvin (needs -273.15 to degC)", (230.0, 340.0)),
            ("kelvin", "Kelvin (needs -273.15 to degC)", (230.0, 340.0)),
            ("f", "Fahrenheit (needs (F-32)*5/9 to degC)", (-40.0, 140.0)),
        ),
    ),
    ConceptSpec(
        "humidity_pct",
        ("humidity_pct", "humidity", "rh", "rel_humidity", "relative_humidity", "rh_pct", "hum"),
        ("humid", "rh"),
        "numeric",
        (0.0, 100.0),
        "pct",
        (("frac", "fraction 0-1 (needs *100)", (0.0, 1.0)),),
    ),
    ConceptSpec(
        "wind_speed_ms",
        ("wind_speed_ms", "wind_speed", "windspeed", "ws", "ws_ms", "wind_vel", "wind_spd"),
        ("wind_sp", "windsp", "wspd", "wind_vel", "ws_"),
        "numeric",
        (0.0, 75.0),
        "m/s",
        (
            ("kmh", "km/h (needs /3.6 to m/s)", (0.0, 250.0)),
            ("kph", "km/h (needs /3.6 to m/s)", (0.0, 250.0)),
            ("mph", "mph (needs *0.44704 to m/s)", (0.0, 170.0)),
            ("kt", "knots (needs *0.51444 to m/s)", (0.0, 150.0)),
        ),
    ),
    ConceptSpec(
        "wind_direction_deg",
        ("wind_direction_deg", "wind_direction", "wind_dir", "winddir", "wdir", "wd", "wind_bearing"),
        ("wind_dir", "winddir", "wdir", "bearing"),
        "numeric",
        (0.0, 360.0),
        "deg",
        (("rad", "radians (needs *180/pi to deg)", (0.0, 6.3)),),
    ),
    ConceptSpec(
        "latitude",
        ("latitude", "lat", "lat_deg", "y_lat"),
        ("latit",),
        "numeric",
        (-90.0, 90.0),
        "deg",
    ),
    ConceptSpec(
        "longitude",
        ("longitude", "lon", "lng", "long", "lon_deg", "x_lon"),
        ("longit",),
        "numeric",
        (-180.0, 180.0),
        "deg",
    ),
    ConceptSpec(
        "row",
        ("row", "row_id", "row_idx", "grid_row", "y_idx"),
        ("grid_row",),
        "categorical_or_int",
        (0.0, 100000.0),
        "index",
    ),
    ConceptSpec(
        "col",
        ("col", "column", "col_id", "col_idx", "grid_col", "x_idx"),
        ("grid_col",),
        "categorical_or_int",
        (0.0, 100000.0),
        "index",
    ),
    ConceptSpec(
        "fire_status",
        ("current_state", "fire_status", "fire_state", "burn_status", "cell_state", "state", "status"),
        ("fire_stat", "burn_stat", "cell_stat"),
        "categorical_or_int",
        None,
        "state_code",
    ),
    ConceptSpec(
        "fire_occurrence",
        (
            "next_step_ignited",
            "fire_occurrence",
            "fire_occurred",
            "ignition",
            "ignited",
            "is_fire",
            "fire_flag",
            "active_fire",
            "burned_flag",
            "wildfire_occurred",
            "fire_label",
            "next_state",
        ),
        ("ignit", "fire_occ", "is_fire", "fire_label", "burn_flag"),
        "binary_or_cat",
        None,
        "label",
    ),
    ConceptSpec(
        "observation_datetime",
        (
            "observation_datetime",
            "observation_date",
            "observed_at",
            "datetime",
            "timestamp",
            "date",
            "acq_date",
            "event_time",
            "time",
        ),
        ("date", "time", "timestamp", "acq_d", "observ"),
        "datetime",
        None,
        "datetime",
    ),
    ConceptSpec(
        "scenario_id",
        ("scenario_id", "scenario", "episode_id", "run_id", "event_id", "fire_id"),
        ("scenario", "episode", "fire_id"),
        "id",
        None,
        "id",
    ),
    ConceptSpec(
        "timestep",
        ("timestep", "time_step", "step", "step_idx", "time_minutes", "frame"),
        ("timestep", "time_step", "time_min"),
        "numeric",
        (0.0, 1e6),
        "step",
    ),
)

_HIGH_CONFIDENCE = 0.78
_AMBIGUOUS_FLOOR = 0.45


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _extract_unit_token(raw_name: str) -> Optional[str]:
    lower = raw_name.strip().lower()
    paren = re.search(r"\(([^)]+)\)", lower)
    if paren:
        token = paren.group(1).strip().replace("/", "").replace("°", "")
        if token:
            return token
    parts = _normalize_name(raw_name).split("_")
    unit_tokens = {"m", "ft", "deg", "rad", "pct", "percent", "c", "degc", "k", "kelvin", "f", "ms", "mps", "kmh", "kph", "mph", "kt", "ha"}
    for part in reversed(parts):
        if part in unit_tokens:
            return part
    return None


def _numeric_in_range_fraction(series: pd.Series, bounds: Tuple[float, float]) -> Optional[float]:
    if not pd.api.types.is_numeric_dtype(series):
        return None
    vals = series.dropna().to_numpy(dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    lo, hi = bounds
    return float(np.mean((vals >= lo) & (vals <= hi)))


def _is_datetime_like(series: pd.Series) -> float:
    if pd.api.types.is_datetime64_any_dtype(series):
        return 1.0
    if pd.api.types.is_numeric_dtype(series):
        return 0.0
    samples = [str(v).strip() for v in series.dropna().head(100).tolist() if str(v).strip() != ""]
    if not samples:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(pd.Series(samples), errors="coerce", format="mixed")
    return float(parsed.notna().mean())


def _score_candidate(col_name: str, series: pd.Series, spec: ConceptSpec) -> Tuple[float, List[str], Optional[str]]:
    """Return (confidence_0_to_1, evidence_list, unit_warning)."""
    norm = _normalize_name(col_name)
    unit_token = _extract_unit_token(col_name)
    evidence: List[str] = []
    unit_warning: Optional[str] = None
    score = 0.0

    # 1. Name match signal
    if norm == spec.canonical or norm in spec.exact_aliases:
        score += 0.55
        evidence.append(f"exact_name_match:{norm}")
    elif any(tok in norm for tok in spec.partial_tokens):
        score += 0.35
        evidence.append(f"partial_name_match:{norm}")
    else:
        return 0.0, [], None

    # 2. Dtype compatibility signal
    is_num = pd.api.types.is_numeric_dtype(series)
    is_bool = pd.api.types.is_bool_dtype(series)
    non_null = series.dropna()
    nunique = int(non_null.nunique()) if not non_null.empty else 0

    if spec.expected_kind == "numeric":
        if is_num and not is_bool:
            score += 0.20
            evidence.append("dtype_numeric_ok")
        else:
            coerced = pd.to_numeric(non_null, errors="coerce") if not non_null.empty else pd.Series(dtype=float)
            parse_frac = float(coerced.notna().mean()) if not non_null.empty else 0.0
            if parse_frac >= 0.5:
                # Dirty/mixed numeric column (e.g., bad strings mixed into latitude) — keep as ambiguous so validation catches it!
                score += 0.15
                evidence.append(f"mixed_or_dirty_numeric_values:{parse_frac:.2f}")
            else:
                score -= 0.25
                evidence.append(f"dtype_mismatch:{series.dtype}")
    elif spec.expected_kind == "categorical_or_int":
        if is_num or pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
            if is_num and not is_bool and not non_null.empty:
                vals = non_null.to_numpy(dtype=np.float64)
                if np.all(np.isfinite(vals)) and np.all(np.floor(vals) == vals):
                    score += 0.20
                    evidence.append("dtype_integer_ok")
                    if spec.canonical in ("fuel_type", "fire_status") and 1 <= nunique <= 20:
                        score += 0.10
                        evidence.append(f"discrete_code_cardinality_ok:{nunique}")
                else:
                    score -= 0.15
                    evidence.append("non_integer_numeric_values")
            else:
                score += 0.18
                evidence.append("dtype_categorical_ok")
    elif spec.expected_kind == "binary_or_cat":
        if nunique == 2:
            score += 0.25
            evidence.append("binary_values_detected")
        elif 2 < nunique <= 10:
            score += 0.15
            evidence.append(f"low_cardinality_categorical:{nunique}")
        elif nunique == 1:
            score += 0.05
            evidence.append("single_value_only_warning")
        else:
            score -= 0.20
            evidence.append(f"high_cardinality_for_label:{nunique}")
    elif spec.expected_kind == "datetime":
        dt_rate = _is_datetime_like(series)
        if dt_rate >= 0.7:
            score += 0.30
            evidence.append(f"datetime_parse_rate:{dt_rate:.2f}")
        elif dt_rate >= 0.3:
            score += 0.10
            evidence.append(f"partial_datetime_parse_rate:{dt_rate:.2f}")
        else:
            score -= 0.25
            evidence.append(f"low_datetime_parse_rate:{dt_rate:.2f}")
    elif spec.expected_kind == "id":
        score += 0.20
        evidence.append("id_column_name_match")

    # 3. Value distribution & unit hint checks
    if spec.plausible_range is not None and is_num and not is_bool:
        in_range = _numeric_in_range_fraction(series, spec.plausible_range)
        if in_range is not None:
            if in_range >= 0.98:
                score += 0.20
                evidence.append(f"values_in_expected_range:{in_range:.2f}")
            elif in_range >= 0.75:
                score += 0.05
                evidence.append(f"most_values_in_expected_range:{in_range:.2f}")
            else:
                # Check if values match an alternate unit range
                matched_alt = False
                for alt_tok, alt_msg, alt_range in spec.alt_unit_hints:
                    if alt_range is not None:
                        alt_frac = _numeric_in_range_fraction(series, alt_range)
                        if alt_frac is not None and alt_frac >= 0.90:
                            unit_warning = f"Suspected {alt_msg} (raw values preserved)"
                            evidence.append(f"alt_unit_range_match:{alt_tok}")
                            score -= 0.15
                            matched_alt = True
                            break
                if not matched_alt:
                    score -= 0.25
                    evidence.append(f"out_of_expected_range:{in_range:.2f}")
                else:
                    # Keep alternate-unit matches visible as ambiguous for human review
                    score = max(score, 0.55)

    # Explicit unit token hint check in column name
    if unit_token:
        for alt_tok, alt_msg, _ in spec.alt_unit_hints:
            if unit_token == alt_tok:
                unit_warning = f"Column name indicates {alt_msg} (raw values preserved)"
                evidence.append(f"alt_unit_name_hint:{alt_tok}")
                score = min(score, 0.72)  # Force review/ambiguity so unit is never silently assumed

    return round(float(np.clip(score, 0.0, 0.99)), 4), evidence, unit_warning


def infer_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """Infer wildfire-relevant semantic schema mappings with confidence scores."""
    column_candidates: Dict[str, List[Dict[str, Any]]] = {}
    concept_hits: Dict[str, List[Dict[str, Any]]] = {}

    for col in df.columns:
        col_name = str(col)
        series = df[col]
        scored: List[Dict[str, Any]] = []
        for spec in CONCEPT_SPECS:
            conf, evidence, unit_warning = _score_candidate(col_name, series, spec)
            if conf >= _AMBIGUOUS_FLOOR:
                item = {
                    "source_column": col_name,
                    "canonical_field": spec.canonical,
                    "confidence": conf,
                    "evidence": evidence,
                    "unit_warning": unit_warning,
                    "expected_unit": spec.expected_unit,
                }
                scored.append(item)
                concept_hits.setdefault(spec.canonical, []).append(item)
        scored.sort(key=lambda x: x["confidence"], reverse=True)
        if scored:
            column_candidates[col_name] = scored

    inferred_mappings: Dict[str, Dict[str, Any]] = {}
    ambiguities: List[Dict[str, Any]] = []
    unit_warnings: List[Dict[str, Any]] = []
    mapped_source_cols = set()

    for canonical, hits in sorted(concept_hits.items()):
        hits_sorted = sorted(hits, key=lambda x: x["confidence"], reverse=True)
        best = hits_sorted[0]
        competing = [h for h in hits_sorted[1:] if best["confidence"] - h["confidence"] <= 0.15]

        # Mark ambiguous if score < high confidence, competing columns exist, or unit warning present
        if competing:
            status = "ambiguous"
            ambiguities.append(
                {
                    "canonical_field": canonical,
                    "reason": "multiple_competing_columns",
                    "candidates": [
                        {"source_column": h["source_column"], "confidence": h["confidence"]}
                        for h in hits_sorted
                    ],
                }
            )
        elif best["unit_warning"] is not None:
            status = "ambiguous"
            unit_warnings.append(
                {
                    "canonical_field": canonical,
                    "source_column": best["source_column"],
                    "warning": best["unit_warning"],
                }
            )
        elif best["confidence"] >= _HIGH_CONFIDENCE:
            status = "high_confidence"
        else:
            status = "ambiguous"
            ambiguities.append(
                {
                    "canonical_field": canonical,
                    "reason": "low_or_moderate_confidence",
                    "candidates": [
                        {"source_column": best["source_column"], "confidence": best["confidence"]}
                    ],
                }
            )

        inferred_mappings[canonical] = {
            **best,
            "status": status,
            "competing_columns": [h["source_column"] for h in competing],
            "raw_values_preserved": True,
        }
        mapped_source_cols.add(best["source_column"])

    unrecognized_columns = [str(c) for c in df.columns if str(c) not in mapped_source_cols]

    # Note any column that wasn't top hit for its concept but did match something
    high_conf_map = {
        k: v["source_column"]
        for k, v in inferred_mappings.items()
        if v["status"] == "high_confidence"
    }
    return {
        "inferred_mappings": inferred_mappings,
        "high_confidence_mapping": high_conf_map,
        "ambiguities": ambiguities,
        "unit_warnings": unit_warnings,
        "unrecognized_columns": unrecognized_columns,
        "column_candidates": column_candidates,
        "policy": {
            "silent_unit_conversion": False,
            "fabricate_missing_fields": False,
            "high_confidence_threshold": _HIGH_CONFIDENCE,
            "ambiguous_threshold": _AMBIGUOUS_FLOOR,
        },
    }
