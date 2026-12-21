"""Isolated BLACKOUT Resilience Engine package (Phase 1: Ingestion, Causality, Quality & Terrain).

Strict boundaries:
    - Does NOT modify FireSimulator, MultiAgentCoordinator, production API, or ML artifacts.
    - Reads the organiser ZIP archive strictly read-only in memory.
    - Never accesses BLIND01 or BLIND02 ground truth.
    - Does NOT perform forecasting or ML model training in Phase 1.
"""

from backend.blackout.normalization import (
    normalize_thermal_packets,
    normalize_weather_packets,
)
from backend.blackout.reliability import (
    SourceReliabilityModel,
    calibrate_sources_cal01_only,
    detect_thermal_conflicts,
    detect_weather_conflicts,
    fuse_thermal_observations,
    fuse_weather_observations,
)
from backend.blackout.schemas import (
    BLACKOUT_ARCHIVE_PATH,
    BLACKOUT_ARCHIVE_SHA256,
    CHECKPOINT_STEPS,
    GRID_COLS,
    GRID_ROWS,
    SCENARIO_IDS,
    cell_id_to_row_col,
    load_blackout_table,
    row_col_to_cell_id,
)
from backend.blackout.temporal_processor import (
    CausalSnapshot,
    TemporalObservationProcessor,
)
from backend.blackout.terrain_adapter import (
    CleanedTerrainGrid,
    build_cleaned_terrain_grid,
)

__all__ = [
    "BLACKOUT_ARCHIVE_PATH",
    "BLACKOUT_ARCHIVE_SHA256",
    "CHECKPOINT_STEPS",
    "GRID_COLS",
    "GRID_ROWS",
    "SCENARIO_IDS",
    "CausalSnapshot",
    "CleanedTerrainGrid",
    "SourceReliabilityModel",
    "TemporalObservationProcessor",
    "build_cleaned_terrain_grid",
    "calibrate_sources_cal01_only",
    "cell_id_to_row_col",
    "detect_thermal_conflicts",
    "detect_weather_conflicts",
    "fuse_thermal_observations",
    "fuse_weather_observations",
    "load_blackout_table",
    "normalize_thermal_packets",
    "normalize_weather_packets",
    "row_col_to_cell_id",
]
