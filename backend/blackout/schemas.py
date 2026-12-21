"""Shared constants, schemas, and read-only ZIP loader for the BLACKOUT dataset.

Zero extraction to production directories; all CSV tables are loaded in memory
after verifying the archive SHA-256 hash when requested.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd


BLACKOUT_ARCHIVE_PATH = Path("scratch/blackout_dataset/PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip")
BLACKOUT_ARCHIVE_SHA256 = "ECC1ED79B0552878BA48B84152E3237C7B8B811C6AA6060655DC225BC7123E08"

GRID_ROWS: int = 64
GRID_COLS: int = 64
CELL_SIZE_M: float = 100.0
TIMESTEP_MINUTES: int = 10
SENTINEL_MISSING: float = -999.0

SCENARIO_IDS: Tuple[str, ...] = ("CAL01", "BLIND01", "BLIND02")
CALIBRATION_SCENARIO: str = "CAL01"
BLIND_SCENARIOS: Tuple[str, ...] = ("BLIND01", "BLIND02")
CHECKPOINT_STEPS: Tuple[int, ...] = (18, 30, 42, 54, 66)

VALID_LAND_COVERS: Tuple[str, ...] = ("forest", "grass", "shrub", "rock")
NON_BURNABLE_LAND_COVERS: Tuple[str, ...] = ("rock",)
KNOWN_THERMAL_SOURCES: Tuple[str, ...] = ("DRONE_A", "DRONE_B", "SAT_A", "GROUND_A")

# Physical validity bounds documented from the BLACKOUT forensic audit
FT_TO_M: float = 0.3048
KMH_TO_MS: float = 1.0 / 3.6
THERMAL_MIN_FRAC: float = 0.0
THERMAL_MAX_FRAC: float = 1.0
WIND_SPEED_MIN_MS: float = 0.0
WIND_SPEED_MAX_MS: float = 40.0  # Rejects injected 55 m/s (198 km/h) and 95 m/s (342 km/h) spikes
WIND_DIR_MIN_DEG: float = 0.0
WIND_DIR_MAX_DEG: float = 360.0  # Rejects injected 400.0 and 721.0 — NEVER modulo 360
TEMP_MIN_C: float = -50.0
TEMP_MAX_C: float = 65.0
HUMIDITY_MIN_PCT: float = 0.0
HUMIDITY_MAX_PCT: float = 100.0  # Rejects injected 145.0% spikes
FUEL_DENSITY_MIN: float = 0.0
FUEL_DENSITY_MAX: float = 1.0
FUEL_MOISTURE_MIN: float = 0.0
FUEL_MOISTURE_MAX: float = 1.0


def cell_id_to_row_col(cell_id: str) -> Tuple[int, int]:
    """Convert canonical BLACKOUT cell_id ('C0000'..'C4095') to (row, col)."""
    if not isinstance(cell_id, str) or len(cell_id) != 5 or not cell_id.startswith("C"):
        raise ValueError(f"Invalid BLACKOUT cell_id format: {cell_id!r}")
    num_part = cell_id[1:]
    if not num_part.isdigit():
        raise ValueError(f"Invalid numeric suffix in cell_id: {cell_id!r}")
    idx = int(num_part)
    if not (0 <= idx < GRID_ROWS * GRID_COLS):
        raise ValueError(f"cell_id out of 64x64 bounds: {cell_id!r}")
    return idx // GRID_COLS, idx % GRID_COLS


def row_col_to_cell_id(row: int, col: int) -> str:
    """Convert (row, col) inside 64x64 grid to canonical BLACKOUT cell_id."""
    if not (0 <= int(row) < GRID_ROWS and 0 <= int(col) < GRID_COLS):
        raise ValueError(f"(row, col)=({row}, {col}) outside 64x64 grid bounds")
    return f"C{int(row) * GRID_COLS + int(col):04d}"


def verify_archive_sha256(
    archive_path: Path = BLACKOUT_ARCHIVE_PATH,
    expected_sha256: str = BLACKOUT_ARCHIVE_SHA256,
) -> str:
    """Compute and verify SHA-256 of the BLACKOUT ZIP without extracting files."""
    archive_path = Path(archive_path)
    if not archive_path.exists() or not archive_path.is_file():
        raise FileNotFoundError(f"BLACKOUT archive not found: {archive_path}")
    actual = hashlib.sha256(archive_path.read_bytes()).hexdigest().upper()
    if actual != expected_sha256.strip().upper():
        raise ValueError(
            f"BLACKOUT archive SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    return actual


def load_blackout_table(
    member_name: str,
    *,
    archive_path: Path = BLACKOUT_ARCHIVE_PATH,
    verify_hash: bool = False,
) -> pd.DataFrame:
    """Load one CSV table strictly read-only in memory from the BLACKOUT ZIP archive."""
    if verify_hash:
        verify_archive_sha256(archive_path)
    with zipfile.ZipFile(Path(archive_path), "r") as zf:
        if member_name not in zf.namelist():
            raise FileNotFoundError(f"Member {member_name!r} not found in {archive_path}")
        raw = zf.read(member_name)
    return pd.read_csv(io.BytesIO(raw))


def load_calibration_truth_only(
    *,
    archive_path: Path = BLACKOUT_ARCHIVE_PATH,
) -> pd.DataFrame:
    """Load calibration_truth.csv and strictly assert ZERO blind scenario rows exist."""
    df = load_blackout_table("calibration_truth.csv", archive_path=archive_path)
    bad = set(df["scenario_id"].astype(str).unique()).intersection(BLIND_SCENARIOS)
    if bad:
        raise PermissionError(
            f"Refusing to load ground truth containing blind scenario(s): {sorted(bad)}"
        )
    non_cal = set(df["scenario_id"].astype(str).unique()) - {CALIBRATION_SCENARIO}
    if non_cal:
        raise PermissionError(
            f"Expected strictly {CALIBRATION_SCENARIO} in calibration truth, found {sorted(non_cal)}"
        )
    return df


@dataclass
class AuditStats:
    """Structured provenance/accounting summary emitted by every Phase 1 stage."""

    stage: str
    input_rows: int
    output_rows: int
    counts: Dict[str, int] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "input_rows": self.input_rows,
            "output_rows": self.output_rows,
            "counts": dict(self.counts),
            "notes": list(self.notes),
        }
