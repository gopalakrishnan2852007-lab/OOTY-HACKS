"""Configurable schema mapping for future organiser datasets (zero sklearn imports).

Keeps official organiser dataset ingestion strictly separate from synthetic
data generation. No column names, file formats, units, or categorical labels
about the future organiser dataset are assumed or hardcoded here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from backend.data.adapter import OfficialDatasetAdapter, REQUIRED_ENV_FIELDS
from backend.simulation.config import CELL_SIZE_M, GRID_COLS, GRID_ROWS, TIMESTEP_MINUTES


@dataclass(frozen=True)
class LinearUnitConversion:
    """Generic affine unit converter: canonical = raw * scale + offset."""

    scale: float = 1.0
    offset: float = 0.0

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return values.astype(np.float64) * self.scale + self.offset


@dataclass(frozen=True)
class DatasetSchemaMapping:
    """Serializable schema mapping definition for an external dataset."""

    dataset_name: str
    source_format: str = "csv"
    column_mapping: Dict[str, str] = field(default_factory=dict)  # canonical -> source
    fuel_type_mapping: Dict[str, int] = field(default_factory=dict)  # str(source) -> 0..4
    label_mapping: Dict[str, int] = field(default_factory=dict)  # str(source) -> 0/1
    unit_conversions: Dict[str, LinearUnitConversion] = field(default_factory=dict)
    grid_rows: int = GRID_ROWS
    grid_cols: int = GRID_COLS
    cell_size_m: float = CELL_SIZE_M
    timestep_minutes: int = TIMESTEP_MINUTES
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "source_format": self.source_format,
            "column_mapping": dict(self.column_mapping),
            "fuel_type_mapping": dict(self.fuel_type_mapping),
            "label_mapping": dict(self.label_mapping),
            "unit_conversions": {
                k: {"scale": v.scale, "offset": v.offset}
                for k, v in self.unit_conversions.items()
            },
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "cell_size_m": self.cell_size_m,
            "timestep_minutes": self.timestep_minutes,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DatasetSchemaMapping":
        conv_raw = raw.get("unit_conversions") or {}
        conversions = {
            name: LinearUnitConversion(
                scale=float(cfg.get("scale", 1.0)),
                offset=float(cfg.get("offset", 0.0)),
            )
            for name, cfg in conv_raw.items()
            if isinstance(cfg, Mapping)
        }
        col_map = {
            str(dst): str(src)
            for dst, src in (raw.get("column_mapping") or {}).items()
            if src is not None and str(src).strip() != ""
        }
        fuel_map = {
            str(src): int(dst)
            for src, dst in (raw.get("fuel_type_mapping") or {}).items()
            if dst is not None
        }
        label_map = {
            str(src): int(dst)
            for src, dst in (raw.get("label_mapping") or {}).items()
            if dst is not None
        }
        return cls(
            dataset_name=str(raw.get("dataset_name") or "official_dataset"),
            source_format=str(raw.get("source_format") or "csv"),
            column_mapping=col_map,
            fuel_type_mapping=fuel_map,
            label_mapping=label_map,
            unit_conversions=conversions,
            grid_rows=int(raw.get("grid_rows", GRID_ROWS)),
            grid_cols=int(raw.get("grid_cols", GRID_COLS)),
            cell_size_m=float(raw.get("cell_size_m", CELL_SIZE_M)),
            timestep_minutes=int(raw.get("timestep_minutes", TIMESTEP_MINUTES)),
            notes=str(raw.get("notes") or ""),
        )


def load_schema_mapping(path: Path) -> DatasetSchemaMapping:
    """Load a DatasetSchemaMapping from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Schema mapping JSON must be an object, got {type(raw).__name__}")
    return DatasetSchemaMapping.from_dict(raw)


def save_schema_mapping(mapping: DatasetSchemaMapping, path: Path) -> Path:
    """Save a DatasetSchemaMapping to a JSON file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(mapping.to_dict(), indent=2), encoding="utf-8")
    return out_path


def apply_schema_mapping(
    df: pd.DataFrame,
    mapping: DatasetSchemaMapping,
    *,
    required_columns: Optional[Tuple[str, ...]] = None,
    target_column: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Rename columns, map categorical values, and apply linear unit conversions.

    Returns:
        (mapped_dataframe, mapping_report)
    """
    if not mapping.column_mapping:
        raise ValueError(
            "Schema mapping has no configured column_mapping entries. "
            "Populate column_mapping once the official dataset schema is known."
        )

    # Reject ambiguous many-to-one source column mappings
    sources = list(mapping.column_mapping.values())
    if len(sources) != len(set(sources)):
        raise ValueError("column_mapping contains duplicate source column names")

    missing_sources = [src for src in sources if src not in df.columns]
    if missing_sources:
        raise ValueError(
            f"Source dataset is missing columns referenced by column_mapping: {missing_sources}"
        )

    rename_dict = {src: dst for dst, src in mapping.column_mapping.items()}
    mapped = df.rename(columns=rename_dict).copy()

    if mapping.fuel_type_mapping and "fuel_type" in mapped.columns:
        raw_keys = mapped["fuel_type"].astype(str)
        unmapped = sorted(set(raw_keys.unique()) - set(mapping.fuel_type_mapping.keys()))
        if unmapped:
            raise ValueError(f"fuel_type_mapping missing entries for values: {unmapped}")
        mapped["fuel_type"] = raw_keys.map(mapping.fuel_type_mapping).astype(np.int32)

    if mapping.label_mapping and target_column and target_column in mapped.columns:
        raw_labels = mapped[target_column].astype(str)
        unmapped_labels = sorted(set(raw_labels.unique()) - set(mapping.label_mapping.keys()))
        if unmapped_labels:
            raise ValueError(f"label_mapping missing entries for values: {unmapped_labels}")
        mapped[target_column] = raw_labels.map(mapping.label_mapping).astype(np.int8)

    applied_conversions: List[str] = []
    for col_name, converter in mapping.unit_conversions.items():
        if col_name in mapped.columns:
            mapped[col_name] = converter(mapped[col_name].to_numpy())
            applied_conversions.append(col_name)

    if required_columns:
        missing_req = [col for col in required_columns if col not in mapped.columns]
        if missing_req:
            raise ValueError(
                f"Mapped dataset is missing required canonical columns: {missing_req}"
            )

    report: Dict[str, Any] = {
        "dataset_name": mapping.dataset_name,
        "source_rows": int(len(df)),
        "source_columns": list(df.columns),
        "mapped_columns": list(mapped.columns),
        "renamed_fields": mapping.column_mapping,
        "unit_conversions_applied": applied_conversions,
        "fuel_type_mapping_applied": bool(mapping.fuel_type_mapping and "fuel_type" in mapped.columns),
        "label_mapping_applied": bool(
            mapping.label_mapping and target_column and target_column in mapped.columns
        ),
    }
    return mapped, report


def build_official_adapter_from_mapping(
    source_path: Path,
    mapping: DatasetSchemaMapping,
) -> OfficialDatasetAdapter:
    """Create a configured OfficialDatasetAdapter from a DatasetSchemaMapping."""
    unit_converters: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        col: conv for col, conv in mapping.unit_conversions.items()
    }
    # Preserve raw-key compatibility in OfficialDatasetAdapter.fuel_type_mapping
    fuel_map: Dict[Any, int] = dict(mapping.fuel_type_mapping)
    return OfficialDatasetAdapter(
        source_path=source_path,
        column_mapping=mapping.column_mapping,
        fuel_type_mapping=fuel_map,
        unit_converters=unit_converters,
        grid_rows=mapping.grid_rows,
        grid_cols=mapping.grid_cols,
        cell_size_m=mapping.cell_size_m,
        timestep_minutes=mapping.timestep_minutes,
    )


def describe_canonical_requirements() -> Dict[str, Any]:
    """Return canonical environment field names expected by the simulator."""
    return {
        "coordinate_fields": ["row", "col"],
        "required_environment_fields": list(REQUIRED_ENV_FIELDS),
        "default_grid": {
            "grid_rows": GRID_ROWS,
            "grid_cols": GRID_COLS,
            "cell_size_m": CELL_SIZE_M,
            "timestep_minutes": TIMESTEP_MINUTES,
        },
    }
