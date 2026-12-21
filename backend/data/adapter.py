"""Dataset adapter interface for decoupling simulation from data sources.

This module defines a single standardized 64x64 environment schema so the
synthetic generator can be replaced by the official OOTY HACKS dataset later
without modifying the fire simulator or ML training architecture.

No column names, file formats, or coordinate assumptions about the future
official dataset are hardcoded here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from backend.simulation.config import (
    CELL_SIZE_M,
    GRID_COLS,
    GRID_ROWS,
    TIMESTEP_MINUTES,
    FuelType,
)


REQUIRED_ENV_FIELDS: Tuple[str, ...] = (
    "elevation_m",
    "slope_deg",
    "vegetation_density",
    "fuel_type",
    "fuel_moisture",
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "wind_direction_deg",
)


def _validate_grid_coordinates(df: pd.DataFrame, grid_rows: int, grid_cols: int) -> pd.DataFrame:
    """Validate row/col presence, integer values, bounds, uniqueness, and full coverage."""
    missing_coords = [col for col in ("row", "col") if col not in df.columns]
    if missing_coords:
        raise ValueError(f"Environment DataFrame is missing coordinate columns: {missing_coords}")

    expected_count = grid_rows * grid_cols
    if len(df) != expected_count:
        raise ValueError(
            f"Expected {expected_count} cells ({grid_rows}x{grid_cols}), got {len(df)}"
        )

    out = df.copy()
    for coord_col, limit in (("row", grid_rows), ("col", grid_cols)):
        raw_vals = pd.to_numeric(out[coord_col], errors="raise").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(raw_vals)):
            raise ValueError(f"Coordinate column '{coord_col}' contains NaN or infinite values")
        if not np.all(np.floor(raw_vals) == raw_vals):
            raise ValueError(f"Coordinate column '{coord_col}' must contain integer values")
        int_vals = raw_vals.astype(np.int32)
        if np.any((int_vals < 0) | (int_vals >= limit)):
            raise ValueError(
                f"Coordinate column '{coord_col}' has values outside valid bounds [0, {limit - 1}]"
            )
        out[coord_col] = int_vals

    if out.duplicated(subset=["row", "col"]).any():
        dup_count = int(out.duplicated(subset=["row", "col"]).sum())
        raise ValueError(
            f"Environment DataFrame contains {dup_count} duplicate (row, col) coordinate pair(s)"
        )

    return out.sort_values(["row", "col"]).reset_index(drop=True)


def compute_slope_deg(elevation_m: np.ndarray, cell_size_m: float = CELL_SIZE_M) -> np.ndarray:
    """Compute terrain slope angle in degrees from a 2D elevation grid (metres)."""
    if elevation_m.ndim != 2:
        raise ValueError(f"elevation_m must be 2D, got shape {elevation_m.shape}")
    if cell_size_m <= 0:
        raise ValueError(f"cell_size_m must be positive, got {cell_size_m}")
    dz_dy, dz_dx = np.gradient(elevation_m.astype(np.float64), cell_size_m, cell_size_m)
    gradient_mag = np.hypot(dz_dy, dz_dx)
    return np.degrees(np.arctan(gradient_mag)).astype(np.float64)


@dataclass
class StandardizedEnvironment:
    """Validated 2D grid representation consumed by the fire simulator.

    Coordinate convention:
        - Array indexing is [row, col] with shape (grid_rows, grid_cols).
        - row increases Southward (+y from top-left grid origin).
        - col increases Eastward (+x from top-left grid origin).
        - x_m = col * cell_size_m, y_m = row * cell_size_m.

    Wind direction convention:
        - wind_direction_deg follows meteorological blowing-FROM degrees
          clockwise from North (0=from N blowing S, 90=from E blowing W,
          180=from S blowing N, 270=from W blowing E).
    """

    elevation_m: np.ndarray
    slope_deg: np.ndarray
    vegetation_density: np.ndarray
    fuel_type: np.ndarray
    fuel_moisture: np.ndarray
    temperature_c: np.ndarray
    humidity_pct: np.ndarray
    wind_speed_ms: np.ndarray
    wind_direction_deg: np.ndarray
    source_name: str = "synthetic"
    is_synthetic: bool = True
    grid_rows: int = GRID_ROWS
    grid_cols: int = GRID_COLS
    cell_size_m: float = CELL_SIZE_M
    timestep_minutes: int = TIMESTEP_MINUTES
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.elevation_m = np.asarray(self.elevation_m, dtype=np.float64)
        self.slope_deg = np.asarray(self.slope_deg, dtype=np.float64)
        self.vegetation_density = np.asarray(self.vegetation_density, dtype=np.float64)
        self.fuel_type = np.asarray(self.fuel_type, dtype=np.int32)
        self.fuel_moisture = np.asarray(self.fuel_moisture, dtype=np.float64)
        self.temperature_c = np.asarray(self.temperature_c, dtype=np.float64)
        self.humidity_pct = np.asarray(self.humidity_pct, dtype=np.float64)
        self.wind_speed_ms = np.asarray(self.wind_speed_ms, dtype=np.float64)
        self.wind_direction_deg = np.mod(
            np.asarray(self.wind_direction_deg, dtype=np.float64), 360.0
        )
        self.validate()

    def validate(self) -> None:
        """Validate array shapes, finiteness, and physical value bounds."""
        expected = (self.grid_rows, self.grid_cols)
        for name in REQUIRED_ENV_FIELDS:
            arr = getattr(self, name)
            if arr.shape != expected:
                raise ValueError(f"{name} must have shape {expected}, got {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains NaN or infinite values")

        if np.any((self.slope_deg < 0.0) | (self.slope_deg > 90.0)):
            raise ValueError("slope_deg values must be within [0, 90]")
        if np.any((self.vegetation_density < 0.0) | (self.vegetation_density > 1.0)):
            raise ValueError("vegetation_density values must be within [0, 1]")
        if np.any((self.fuel_moisture < 0.0) | (self.fuel_moisture > 1.0)):
            raise ValueError("fuel_moisture values must be within [0, 1]")
        if np.any((self.humidity_pct < 0.0) | (self.humidity_pct > 100.0)):
            raise ValueError("humidity_pct values must be within [0, 100]")
        if np.any(self.wind_speed_ms < 0.0):
            raise ValueError("wind_speed_ms values must be non-negative")

        valid_fuel_codes = {int(ft) for ft in FuelType}
        present_codes = set(np.unique(self.fuel_type).tolist())
        unknown = present_codes - valid_fuel_codes
        if unknown:
            raise ValueError(
                f"fuel_type contains unmapped codes {sorted(unknown)}; "
                f"expected subset of {sorted(valid_fuel_codes)}"
            )

    def wind_toward_vectors(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (wind_u_east_ms, wind_v_north_ms) vectors wind blows TOWARD."""
        rad = np.radians(self.wind_direction_deg)
        u_east = -self.wind_speed_ms * np.sin(rad)
        v_north = -self.wind_speed_ms * np.cos(rad)
        return u_east, v_north

    def to_dataframe(self) -> pd.DataFrame:
        """Flatten the 2D grid into one row per cell."""
        rows_idx, cols_idx = np.meshgrid(
            np.arange(self.grid_rows, dtype=np.int32),
            np.arange(self.grid_cols, dtype=np.int32),
            indexing="ij",
        )
        u_east, v_north = self.wind_toward_vectors()
        return pd.DataFrame(
            {
                "row": rows_idx.ravel(),
                "col": cols_idx.ravel(),
                "x_m": cols_idx.ravel().astype(np.float64) * self.cell_size_m,
                "y_m": rows_idx.ravel().astype(np.float64) * self.cell_size_m,
                "elevation_m": np.round(self.elevation_m.ravel(), 3),
                "slope_deg": np.round(self.slope_deg.ravel(), 3),
                "vegetation_density": np.round(self.vegetation_density.ravel(), 4),
                "fuel_type": self.fuel_type.ravel().astype(np.int32),
                "fuel_moisture": np.round(self.fuel_moisture.ravel(), 4),
                "temperature_c": np.round(self.temperature_c.ravel(), 3),
                "humidity_pct": np.round(self.humidity_pct.ravel(), 3),
                "wind_speed_ms": np.round(self.wind_speed_ms.ravel(), 3),
                "wind_direction_deg": np.round(self.wind_direction_deg.ravel(), 3),
                "wind_u_ms": np.round(u_east.ravel(), 4),
                "wind_v_ms": np.round(v_north.ravel(), 4),
            }
        )

    def save_csv(self, path: Path) -> Path:
        """Persist the flattened environment grid to CSV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(path, index=False)
        return path

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        source_name: str = "csv",
        is_synthetic: bool = True,
        grid_rows: int = GRID_ROWS,
        grid_cols: int = GRID_COLS,
        cell_size_m: float = CELL_SIZE_M,
        timestep_minutes: int = TIMESTEP_MINUTES,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "StandardizedEnvironment":
        """Reconstruct a validated 2D environment from a cell-level DataFrame."""
        missing = [col for col in ("row", "col", *REQUIRED_ENV_FIELDS) if col not in df.columns]
        if missing:
            raise ValueError(f"Environment DataFrame is missing required columns: {missing}")

        sorted_df = _validate_grid_coordinates(df, grid_rows, grid_cols)

        def reshape(col: str, dtype: Any) -> np.ndarray:
            return sorted_df[col].to_numpy(dtype=dtype).reshape((grid_rows, grid_cols))

        return cls(
            elevation_m=reshape("elevation_m", np.float64),
            slope_deg=reshape("slope_deg", np.float64),
            vegetation_density=reshape("vegetation_density", np.float64),
            fuel_type=reshape("fuel_type", np.int32),
            fuel_moisture=reshape("fuel_moisture", np.float64),
            temperature_c=reshape("temperature_c", np.float64),
            humidity_pct=reshape("humidity_pct", np.float64),
            wind_speed_ms=reshape("wind_speed_ms", np.float64),
            wind_direction_deg=reshape("wind_direction_deg", np.float64),
            source_name=source_name,
            is_synthetic=is_synthetic,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            cell_size_m=cell_size_m,
            timestep_minutes=timestep_minutes,
            metadata=metadata or {},
        )

    @classmethod
    def load_csv(
        cls,
        path: Path,
        *,
        source_name: str = "csv",
        is_synthetic: bool = True,
        grid_rows: int = GRID_ROWS,
        grid_cols: int = GRID_COLS,
        cell_size_m: float = CELL_SIZE_M,
        timestep_minutes: int = TIMESTEP_MINUTES,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "StandardizedEnvironment":
        """Load and validate a flattened environment CSV."""
        df = pd.read_csv(Path(path))
        return cls.from_dataframe(
            df,
            source_name=source_name,
            is_synthetic=is_synthetic,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            cell_size_m=cell_size_m,
            timestep_minutes=timestep_minutes,
            metadata=metadata,
        )


class EnvironmentDatasetAdapter(ABC):
    """Abstract adapter interface for environment data sources."""

    @abstractmethod
    def load_environment(self, **kwargs: Any) -> StandardizedEnvironment:
        """Load, map, and validate an environment grid into StandardizedEnvironment."""

    @abstractmethod
    def describe(self) -> Dict[str, Any]:
        """Return metadata describing this adapter and its data provenance."""


class OfficialDatasetAdapter(EnvironmentDatasetAdapter):
    """Configurable adapter template for the upcoming official organiser dataset.

    This class intentionally makes NO hardcoded assumptions about the official
    dataset's file format, column names, coordinate projection, or units.

    Once the official dataset is released, integrate it by either:
      1. Providing a `source_path`, `column_mapping`, and optional
         `unit_converters` / `fuel_type_mapping` for tabular cell CSVs, OR
      2. Providing a `custom_loader` callable returning a dict matching
         `REQUIRED_ENV_FIELDS` (each as a 2D array of shape 64x64).
    """

    def __init__(
        self,
        source_path: Optional[Path] = None,
        column_mapping: Optional[Mapping[str, str]] = None,
        fuel_type_mapping: Optional[Mapping[Any, int]] = None,
        unit_converters: Optional[Mapping[str, Callable[[np.ndarray], np.ndarray]]] = None,
        custom_loader: Optional[Callable[[Path], Mapping[str, np.ndarray]]] = None,
        grid_rows: int = GRID_ROWS,
        grid_cols: int = GRID_COLS,
        cell_size_m: float = CELL_SIZE_M,
        timestep_minutes: int = TIMESTEP_MINUTES,
    ) -> None:
        self.source_path = Path(source_path) if source_path is not None else None
        self.column_mapping = dict(column_mapping or {})
        self.fuel_type_mapping = dict(fuel_type_mapping or {})
        self.unit_converters = dict(unit_converters or {})
        self.custom_loader = custom_loader
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.cell_size_m = cell_size_m
        self.timestep_minutes = timestep_minutes

    def load_environment(self, **kwargs: Any) -> StandardizedEnvironment:
        if self.source_path is None:
            raise NotImplementedError(
                "OfficialDatasetAdapter requires `source_path` and either a "
                "`custom_loader` or `column_mapping` once the official dataset schema "
                "is provided by the organisers."
            )

        if self.custom_loader is not None:
            raw = dict(self.custom_loader(self.source_path))
            if "slope_deg" not in raw and "elevation_m" in raw:
                raw["slope_deg"] = compute_slope_deg(
                    np.asarray(raw["elevation_m"], dtype=np.float64), self.cell_size_m
                )
            for field_name, converter in self.unit_converters.items():
                if field_name in raw:
                    raw[field_name] = converter(np.asarray(raw[field_name]))
            missing = [f for f in REQUIRED_ENV_FIELDS if f not in raw]
            if missing:
                raise ValueError(f"custom_loader output missing required fields: {missing}")
            return StandardizedEnvironment(
                elevation_m=raw["elevation_m"],
                slope_deg=raw["slope_deg"],
                vegetation_density=raw["vegetation_density"],
                fuel_type=raw["fuel_type"],
                fuel_moisture=raw["fuel_moisture"],
                temperature_c=raw["temperature_c"],
                humidity_pct=raw["humidity_pct"],
                wind_speed_ms=raw["wind_speed_ms"],
                wind_direction_deg=raw["wind_direction_deg"],
                source_name=f"official:{self.source_path.name}",
                is_synthetic=False,
                grid_rows=self.grid_rows,
                grid_cols=self.grid_cols,
                cell_size_m=self.cell_size_m,
                timestep_minutes=self.timestep_minutes,
                metadata={"source_path": str(self.source_path)},
            )

        if not self.column_mapping:
            raise NotImplementedError(
                "OfficialDatasetAdapter requires `column_mapping` (mapping standardized "
                f"names {list(REQUIRED_ENV_FIELDS)} plus 'row'/'col' to official column names) "
                "or a `custom_loader` callable."
            )

        df = pd.read_csv(self.source_path)
        renamed = df.rename(columns={src: dst for dst, src in self.column_mapping.items()})

        required_input_cols = [
            "row",
            "col",
            *(
                field_name
                for field_name in REQUIRED_ENV_FIELDS
                if not (field_name == "slope_deg" and "slope_deg" not in renamed.columns and "elevation_m" in renamed.columns)
            ),
        ]
        missing_cols = [col for col in required_input_cols if col not in renamed.columns]
        if missing_cols:
            raise ValueError(
                f"Official dataset is missing required mapped columns: {missing_cols}"
            )

        renamed = _validate_grid_coordinates(renamed, self.grid_rows, self.grid_cols)

        if "slope_deg" not in renamed.columns and "elevation_m" in renamed.columns:
            elev = renamed["elevation_m"].to_numpy(dtype=np.float64).reshape(
                (self.grid_rows, self.grid_cols)
            )
            renamed["slope_deg"] = compute_slope_deg(elev, self.cell_size_m).ravel()

        if self.fuel_type_mapping and "fuel_type" in renamed.columns:
            renamed["fuel_type"] = renamed["fuel_type"].map(self.fuel_type_mapping)
            if renamed["fuel_type"].isna().any():
                raise ValueError("fuel_type_mapping did not cover all values in the dataset")

        for field_name, converter in self.unit_converters.items():
            if field_name in renamed.columns:
                renamed[field_name] = converter(renamed[field_name].to_numpy())

        return StandardizedEnvironment.from_dataframe(
            renamed,
            source_name=f"official:{self.source_path.name}",
            is_synthetic=False,
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            cell_size_m=self.cell_size_m,
            timestep_minutes=self.timestep_minutes,
            metadata={
                "source_path": str(self.source_path),
                "column_mapping": self.column_mapping,
            },
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "adapter": self.__class__.__name__,
            "is_synthetic": False,
            "configured": self.source_path is not None
            and (bool(self.column_mapping) or self.custom_loader is not None),
            "source_path": str(self.source_path) if self.source_path else None,
            "required_fields": list(REQUIRED_ENV_FIELDS),
        }
