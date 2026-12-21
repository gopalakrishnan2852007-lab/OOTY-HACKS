"""Terrain cleaning, unit normalization, rock mask, and provenance-tracked imputation.

Design guarantees:
    - Removes exact duplicate rows and explicitly reports conflicting duplicates
      sharing the same cell_id (never silently drops conflicting rows).
    - Converts elevation from feet to metres (x 0.3048) only where elevation_unit == 'ft'.
    - Derives non_burnable_mask strictly from validated land_cover == 'rock'
      (NEVER from fuel_density == 0, which is false in BLACKOUT).
    - Treats fuel_density == -999.0 and NaN fuel_moisture as missing.
    - Imputes fuel_density and fuel_moisture independently using valid 8-connected
      spatial neighbours (matching land_cover preferred, then any valid neighbour,
      then land_cover median) while keeping RAW arrays intact, recording explicit
      imputation flags, method provenance strings, and confidence scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from backend.blackout.schemas import (
    AuditStats,
    CELL_SIZE_M,
    FT_TO_M,
    FUEL_DENSITY_MAX,
    FUEL_DENSITY_MIN,
    FUEL_MOISTURE_MAX,
    FUEL_MOISTURE_MIN,
    GRID_COLS,
    GRID_ROWS,
    NON_BURNABLE_LAND_COVERS,
    SENTINEL_MISSING,
    VALID_LAND_COVERS,
    cell_id_to_row_col,
)


@dataclass
class CleanedTerrainGrid:
    """Validated 64x64 BLACKOUT terrain with raw/imputed separation and provenance."""

    elevation_m: np.ndarray            # (64, 64) float64, unit-normalized to metres
    slope_deg: np.ndarray              # (64, 64) float64, computed from elevation_m at 100 m
    land_cover: np.ndarray             # (64, 64) object strings
    burnable_mask: np.ndarray          # (64, 64) bool (False strictly for 'rock')
    non_burnable_mask: np.ndarray      # (64, 64) bool (True strictly for 'rock')

    # Raw cleaned arrays (NaN where missing/sentinel — never silently overwritten)
    fuel_density_raw: np.ndarray       # (64, 64) float64
    fuel_moisture_raw: np.ndarray      # (64, 64) float64

    # Field-specific imputed arrays (populated ONLY for flagged missing cells)
    fuel_density: np.ndarray           # (64, 64) float64
    fuel_moisture: np.ndarray          # (64, 64) float64

    # Explicit masks, method provenance, and confidence in [0, 1]
    fuel_density_imputed_mask: np.ndarray
    fuel_moisture_imputed_mask: np.ndarray
    fuel_density_confidence: np.ndarray
    fuel_moisture_confidence: np.ndarray
    fuel_density_provenance: np.ndarray
    fuel_moisture_provenance: np.ndarray

    conflicting_duplicates: List[Dict[str, Any]]
    audit_stats: AuditStats

    def to_provenance_records(self) -> pd.DataFrame:
        """Return tabular provenance report for all cells that required imputation."""
        rows: List[Dict[str, Any]] = []
        for field_name, raw_arr, imp_arr, mask, conf, prov in (
            (
                "fuel_density",
                self.fuel_density_raw,
                self.fuel_density,
                self.fuel_density_imputed_mask,
                self.fuel_density_confidence,
                self.fuel_density_provenance,
            ),
            (
                "fuel_moisture",
                self.fuel_moisture_raw,
                self.fuel_moisture,
                self.fuel_moisture_imputed_mask,
                self.fuel_moisture_confidence,
                self.fuel_moisture_provenance,
            ),
        ):
            r_idx, c_idx = np.where(mask)
            for r, c in zip(r_idx.tolist(), c_idx.tolist()):
                rows.append(
                    {
                        "field": field_name,
                        "row": r,
                        "col": c,
                        "cell_id": f"C{r * GRID_COLS + c:04d}",
                        "land_cover": str(self.land_cover[r, c]),
                        "raw_is_missing": bool(np.isnan(raw_arr[r, c])),
                        "imputed_value": round(float(imp_arr[r, c]), 5),
                        "method": str(prov[r, c]),
                        "confidence": round(float(conf[r, c]), 3),
                    }
                )
        return pd.DataFrame(rows)


def _impute_field_spatial(
    raw_grid: np.ndarray,
    land_cover_grid: np.ndarray,
    valid_min: float,
    valid_max: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Field-specific imputation using valid neighbours & matching land_cover.

    Priority order (never uses already-imputed values during neighbor lookup):
        1. Observed valid value -> confidence 1.0, provenance 'observed'
        2. Median of valid 8-connected neighbours with SAME land_cover
           -> confidence = min(0.85, 0.55 + 0.06 * k), provenance 'spatial_neighbor_same_landcover'
        3. Median of ANY valid 8-connected neighbour
           -> confidence = min(0.65, 0.40 + 0.05 * k), provenance 'spatial_neighbor_any_landcover'
        4. Median of all valid cells in SAME land_cover
           -> confidence = 0.45, provenance 'landcover_global_median'
        5. Global median of all valid cells
           -> confidence = 0.25, provenance 'global_valid_median'
    """
    valid_mask = np.isfinite(raw_grid) & (raw_grid >= valid_min) & (raw_grid <= valid_max)
    imputed = np.where(valid_mask, raw_grid, np.nan).astype(np.float64)
    imputed_mask = ~valid_mask
    confidence = np.where(valid_mask, 1.0, 0.0).astype(np.float64)
    provenance = np.where(valid_mask, "observed", "missing").astype(object)

    if not np.any(valid_mask):
        raise ValueError("Cannot impute terrain field: zero valid observed values exist.")

    global_median = float(np.median(raw_grid[valid_mask]))
    lc_medians: Dict[str, float] = {}
    for lc in np.unique(land_cover_grid):
        m = valid_mask & (land_cover_grid == lc)
        if np.any(m):
            lc_medians[str(lc)] = float(np.median(raw_grid[m]))

    counts = {
        "observed": int(valid_mask.sum()),
        "spatial_neighbor_same_landcover": 0,
        "spatial_neighbor_any_landcover": 0,
        "landcover_global_median": 0,
        "global_valid_median": 0,
    }

    r_miss, c_miss = np.where(imputed_mask)
    for r, c in zip(r_miss.tolist(), c_miss.tolist()):
        lc = str(land_cover_grid[r, c])
        same_lc_vals: List[float] = []
        any_vals: List[float] = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS and valid_mask[nr, nc]:
                    val = float(raw_grid[nr, nc])
                    any_vals.append(val)
                    if str(land_cover_grid[nr, nc]) == lc:
                        same_lc_vals.append(val)

        if same_lc_vals:
            imputed[r, c] = float(np.median(same_lc_vals))
            confidence[r, c] = min(0.85, 0.55 + 0.06 * len(same_lc_vals))
            provenance[r, c] = "spatial_neighbor_same_landcover"
            counts["spatial_neighbor_same_landcover"] += 1
        elif any_vals:
            imputed[r, c] = float(np.median(any_vals))
            confidence[r, c] = min(0.65, 0.40 + 0.05 * len(any_vals))
            provenance[r, c] = "spatial_neighbor_any_landcover"
            counts["spatial_neighbor_any_landcover"] += 1
        elif lc in lc_medians:
            imputed[r, c] = lc_medians[lc]
            confidence[r, c] = 0.45
            provenance[r, c] = "landcover_global_median"
            counts["landcover_global_median"] += 1
        else:
            imputed[r, c] = global_median
            confidence[r, c] = 0.25
            provenance[r, c] = "global_valid_median"
            counts["global_valid_median"] += 1

    return imputed, imputed_mask, confidence, provenance, counts


def build_cleaned_terrain_grid(
    df: pd.DataFrame,
    *,
    allow_conflicting_duplicates: bool = False,
) -> CleanedTerrainGrid:
    """Validate, deduplicate, unit-normalize, mask, and impute a BLACKOUT terrain table."""
    required = {
        "cell_id",
        "x_m",
        "y_m",
        "elevation",
        "elevation_unit",
        "fuel_density",
        "fuel_moisture",
        "land_cover",
    }
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise ValueError(f"terrain DataFrame missing required column(s): {missing_cols}")

    input_rows = len(df)
    dedup = df.drop_duplicates().copy()
    exact_dups_removed = input_rows - len(dedup)

    # Report conflicting duplicates sharing the same cell_id
    dup_mask = dedup.duplicated(subset=["cell_id"], keep=False)
    conflicting_records: List[Dict[str, Any]] = []
    if dup_mask.any():
        conflicting_records = (
            dedup[dup_mask].sort_values("cell_id").to_dict(orient="records")
        )
        if not allow_conflicting_duplicates:
            cids = sorted(dedup.loc[dup_mask, "cell_id"].astype(str).unique().tolist())
            raise ValueError(
                f"terrain contains {len(cids)} cell_id(s) with conflicting duplicate rows: "
                f"{cids[:10]}"
            )
        dedup = dedup.drop_duplicates(subset=["cell_id"], keep="first").copy()

    # Validate exact 4,096-cell 64x64 coverage and cell_id <-> (x_m, y_m) consistency
    if len(dedup) != GRID_ROWS * GRID_COLS:
        raise ValueError(
            f"Expected {GRID_ROWS * GRID_COLS} unique terrain cells, got {len(dedup)}"
        )

    elevation_m = np.full((GRID_ROWS, GRID_COLS), np.nan, dtype=np.float64)
    land_cover = np.full((GRID_ROWS, GRID_COLS), "", dtype=object)
    fd_raw = np.full((GRID_ROWS, GRID_COLS), np.nan, dtype=np.float64)
    fm_raw = np.full((GRID_ROWS, GRID_COLS), np.nan, dtype=np.float64)

    ft_converted = 0
    fd_sentinels = 0
    fm_missing = 0
    unknown_lc: List[str] = []

    for row in dedup.to_dict(orient="records"):
        cid = str(row["cell_id"])
        r, c = cell_id_to_row_col(cid)
        x_m = int(row["x_m"])
        y_m = int(row["y_m"])
        if x_m != c * int(CELL_SIZE_M) or y_m != r * int(CELL_SIZE_M):
            raise ValueError(
                f"Coordinate mismatch for {cid}: expected (x_m={c*100}, y_m={r*100}), "
                f"got ({x_m}, {y_m})"
            )

        elev_val = float(row["elevation"])
        elev_unit = str(row["elevation_unit"]).strip().lower()
        if elev_unit == "ft":
            elevation_m[r, c] = elev_val * FT_TO_M
            ft_converted += 1
        elif elev_unit == "m":
            elevation_m[r, c] = elev_val
        else:
            raise ValueError(f"Unsupported elevation_unit {elev_unit!r} at {cid}")

        lc = str(row["land_cover"]).strip().lower()
        if lc not in VALID_LAND_COVERS:
            unknown_lc.append(lc)
            raise ValueError(f"Unknown land_cover {lc!r} at {cid}; expected {VALID_LAND_COVERS}")
        land_cover[r, c] = lc

        fd_val = pd.to_numeric(row["fuel_density"], errors="coerce")
        if pd.isna(fd_val):
            fd_raw[r, c] = np.nan
        elif float(fd_val) == SENTINEL_MISSING:
            fd_raw[r, c] = np.nan
            fd_sentinels += 1
        elif not (FUEL_DENSITY_MIN <= float(fd_val) <= FUEL_DENSITY_MAX):
            fd_raw[r, c] = np.nan
        else:
            fd_raw[r, c] = float(fd_val)

        fm_val = pd.to_numeric(row["fuel_moisture"], errors="coerce")
        if pd.isna(fm_val) or float(fm_val) == SENTINEL_MISSING:
            fm_raw[r, c] = np.nan
            fm_missing += 1
        elif not (FUEL_MOISTURE_MIN <= float(fm_val) <= FUEL_MOISTURE_MAX):
            fm_raw[r, c] = np.nan
        else:
            fm_raw[r, c] = float(fm_val)

    if not np.all(np.isfinite(elevation_m)):
        raise ValueError("elevation_m grid contains non-finite values after conversion")

    dz_dy, dz_dx = np.gradient(elevation_m, CELL_SIZE_M, CELL_SIZE_M)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dy, dz_dx))).astype(np.float64)

    # Non-burnable mask strictly from validated land_cover == 'rock' (NEVER fuel_density == 0!)
    non_burnable_mask = np.isin(land_cover, NON_BURNABLE_LAND_COVERS)
    burnable_mask = ~non_burnable_mask

    # Field-specific provenance-tracked imputation
    fd_imp, fd_imp_mask, fd_conf, fd_prov, fd_counts = _impute_field_spatial(
        fd_raw, land_cover, FUEL_DENSITY_MIN, FUEL_DENSITY_MAX
    )
    fm_imp, fm_imp_mask, fm_conf, fm_prov, fm_counts = _impute_field_spatial(
        fm_raw, land_cover, FUEL_MOISTURE_MIN, FUEL_MOISTURE_MAX
    )

    stats = AuditStats(
        stage="build_cleaned_terrain_grid",
        input_rows=input_rows,
        output_rows=GRID_ROWS * GRID_COLS,
        counts={
            "exact_duplicates_removed": exact_dups_removed,
            "conflicting_duplicate_rows": len(conflicting_records),
            "elevation_ft_converted_to_m": ft_converted,
            "burnable_cells": int(burnable_mask.sum()),
            "non_burnable_rock_cells": int(non_burnable_mask.sum()),
            "fuel_density_sentinel_neg999": fd_sentinels,
            "fuel_density_imputed_total": int(fd_imp_mask.sum()),
            "fuel_moisture_missing_or_sentinel": fm_missing,
            "fuel_moisture_imputed_total": int(fm_imp_mask.sum()),
            **{f"fd_{k}": v for k, v in fd_counts.items()},
            **{f"fm_{k}": v for k, v in fm_counts.items()},
        },
        notes=[
            "non_burnable_mask derived strictly from land_cover == 'rock' (never fuel_density == 0).",
            "elevation_unit == 'ft' converted using * 0.3048.",
            "Raw missing/sentinel arrays preserved separately from imputed arrays with method provenance and confidence.",
        ],
    )

    return CleanedTerrainGrid(
        elevation_m=elevation_m,
        slope_deg=slope_deg,
        land_cover=land_cover,
        burnable_mask=burnable_mask,
        non_burnable_mask=non_burnable_mask,
        fuel_density_raw=fd_raw,
        fuel_moisture_raw=fm_raw,
        fuel_density=fd_imp,
        fuel_moisture=fm_imp,
        fuel_density_imputed_mask=fd_imp_mask,
        fuel_moisture_imputed_mask=fm_imp_mask,
        fuel_density_confidence=fd_conf,
        fuel_moisture_confidence=fm_conf,
        fuel_density_provenance=fd_prov,
        fuel_moisture_provenance=fm_prov,
        conflicting_duplicates=conflicting_records,
        audit_stats=stats,
    )
