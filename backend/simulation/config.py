"""Configuration constants, enums, and dataclasses for FIRELINE AI simulation.

IMPORTANT:
All spread-probability weights and coefficients in this module are explicit,
configurable synthetic approximations intended for offline software and ML
pipeline prototyping prior to receiving the official organiser dataset.
They are NOT empirically calibrated or scientifically validated physical
wildfire constants.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Dict, Tuple


# Mandatory environment constants
GRID_ROWS: int = 64
GRID_COLS: int = 64
CELL_SIZE_M: float = 100.0
TIMESTEP_MINUTES: int = 10


class FireState(IntEnum):
    """Discrete cellular-automata fire states."""

    UNBURNED = 0
    BURNING = 1
    BURNED = 2
    CONTAINED = 3


FIRE_STATE_LABELS: Dict[int, str] = {
    FireState.UNBURNED: "unburned",
    FireState.BURNING: "burning",
    FireState.BURNED: "burned",
    FireState.CONTAINED: "contained",
}


class FuelType(IntEnum):
    """Synthetic categorical fuel classes."""

    NON_BURNABLE = 0
    GRASSLAND = 1
    SHRUBLAND = 2
    FOREST = 3
    DENSE_TIMBER = 4


FUEL_TYPE_LABELS: Dict[int, str] = {
    FuelType.NON_BURNABLE: "non_burnable",
    FuelType.GRASSLAND: "grassland",
    FuelType.SHRUBLAND: "shrubland",
    FuelType.FOREST: "forest",
    FuelType.DENSE_TIMBER: "dense_timber",
}


def default_fuel_multipliers() -> Dict[int, float]:
    """Synthetic relative ignitability multipliers by fuel class (unvalidated)."""
    return {
        int(FuelType.NON_BURNABLE): 0.00,
        int(FuelType.GRASSLAND): 1.15,
        int(FuelType.SHRUBLAND): 1.00,
        int(FuelType.FOREST): 0.85,
        int(FuelType.DENSE_TIMBER): 0.72,
    }


@dataclass(frozen=True)
class EnvironmentConfig:
    """Configurable parameters for spatially correlated synthetic landscapes."""

    grid_rows: int = GRID_ROWS
    grid_cols: int = GRID_COLS
    cell_size_m: float = CELL_SIZE_M
    timestep_minutes: int = TIMESTEP_MINUTES

    # Terrain elevation range (metres) and multi-scale smoothing sigmas (in cells)
    elevation_min_m: float = 800.0
    elevation_max_m: float = 2200.0
    terrain_sigmas: Tuple[float, ...] = (12.0, 6.0, 3.0, 1.5)
    terrain_weights: Tuple[float, ...] = (0.50, 0.25, 0.15, 0.10)

    # Vegetation density and fuel patch smoothing
    vegetation_sigmas: Tuple[float, ...] = (8.0, 4.0, 2.0)
    vegetation_weights: Tuple[float, ...] = (0.55, 0.30, 0.15)
    non_burnable_threshold: float = 0.14
    grassland_threshold: float = 0.36
    shrubland_threshold: float = 0.56
    forest_threshold: float = 0.76

    # Fuel moisture (fraction 0..1)
    moisture_base_min: float = 0.08
    moisture_base_max: float = 0.52

    # Weather base ranges (before scenario offsets)
    temp_sea_level_ref_c: float = 26.0
    temp_lapse_rate_c_per_km: float = 4.5
    temp_spatial_variation_c: float = 2.0
    humidity_base_pct: float = 48.0
    humidity_spatial_variation_pct: float = 10.0
    wind_spatial_speed_jitter_ms: float = 0.6
    wind_spatial_dir_jitter_deg: float = 10.0

    # Safety bounds
    min_temp_c: float = 2.0
    max_temp_c: float = 48.0
    min_humidity_pct: float = 5.0
    max_humidity_pct: float = 100.0
    min_moisture: float = 0.02
    max_moisture: float = 0.90
    min_wind_speed_ms: float = 0.0
    max_wind_speed_ms: float = 40.0

    def __post_init__(self) -> None:
        if self.grid_rows <= 0 or self.grid_cols <= 0:
            raise ValueError("grid_rows and grid_cols must be positive integers")
        if self.cell_size_m <= 0:
            raise ValueError("cell_size_m must be positive")
        if self.timestep_minutes <= 0:
            raise ValueError("timestep_minutes must be positive")
        if self.elevation_max_m <= self.elevation_min_m:
            raise ValueError("elevation_max_m must be greater than elevation_min_m")
        if not self.terrain_sigmas or len(self.terrain_sigmas) != len(self.terrain_weights):
            raise ValueError("terrain_sigmas and terrain_weights must be non-empty and equal length")
        if not self.vegetation_sigmas or len(self.vegetation_sigmas) != len(self.vegetation_weights):
            raise ValueError(
                "vegetation_sigmas and vegetation_weights must be non-empty and equal length"
            )
        if not (
            0.0
            < self.non_burnable_threshold
            < self.grassland_threshold
            < self.shrubland_threshold
            < self.forest_threshold
            < 1.0
        ):
            raise ValueError("Fuel type thresholds must be strictly increasing within (0, 1)")
        if not (
            0.0
            <= self.min_moisture
            <= self.moisture_base_min
            <= self.moisture_base_max
            <= self.max_moisture
            <= 1.0
        ):
            raise ValueError("Moisture bounds must satisfy 0 <= min <= base_min <= base_max <= max <= 1")
        if not (0.0 <= self.min_humidity_pct <= self.humidity_base_pct <= self.max_humidity_pct <= 100.0):
            raise ValueError("Humidity bounds must satisfy 0 <= min <= base <= max <= 100")
        if self.min_temp_c >= self.max_temp_c:
            raise ValueError("min_temp_c must be less than max_temp_c")
        if self.wind_spatial_speed_jitter_ms < 0.0 or self.wind_spatial_dir_jitter_deg < 0.0:
            raise ValueError("Wind spatial jitter parameters must be non-negative")
        if self.min_wind_speed_ms < 0.0 or self.max_wind_speed_ms <= self.min_wind_speed_ms:
            raise ValueError("Wind speed bounds must satisfy 0 <= min_wind_speed_ms < max_wind_speed_ms")

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass(frozen=True)
class SpreadModelConfig:
    """Configurable parameters for the synthetic cellular-automata spread model.

    Approximate pairwise spread probability from burning neighbour i to
    unburned cell j during one 10-minute timestep:

        p(i -> j) = clip(
            base_spread_prob
            * dist_factor(i, j)
            * fuel_multiplier(fuel_j)
            * (veg_min_factor + veg_density_weight * veg_j)
            * exp(-moisture_decay * moisture_j)
            * weather_factor(temp_j, humidity_j)
            * wind_factor(wind_toward_j, unit_step_ij)
            * slope_factor((elev_j - elev_i) / dist_ij),
            0.0,
            max_pairwise_prob,
        )

    Combined ignition probability assuming independent neighbour attempts:

        P(ignite_j) = 1 - prod_{i in burning_neighbours(j)} (1 - p(i -> j))

    All coefficients below are synthetic approximations, NOT validated physics.
    """

    base_spread_prob: float = 0.32
    max_pairwise_prob: float = 0.95
    diagonal_distance_factor: float = 0.7071067811865475  # 1 / sqrt(2)

    veg_min_factor: float = 0.30
    veg_density_weight: float = 1.00

    moisture_decay: float = 3.20

    temp_ref_c: float = 25.0
    temp_coeff: float = 0.020
    humidity_ref_pct: float = 45.0
    humidity_coeff: float = 0.012
    weather_factor_min: float = 0.55
    weather_factor_max: float = 1.65

    wind_speed_coeff: float = 0.14
    wind_factor_min: float = 0.35
    wind_factor_max: float = 2.80

    slope_coeff: float = 2.20
    slope_factor_min: float = 0.50
    slope_factor_max: float = 2.20

    burn_duration_steps: int = 3  # 3 * 10 min = 30 min active burning phase

    fuel_multipliers: Dict[int, float] = field(default_factory=default_fuel_multipliers)

    def __post_init__(self) -> None:
        if not (0.0 <= self.base_spread_prob <= 1.0):
            raise ValueError("base_spread_prob must be within [0, 1]")
        if not (0.0 <= self.max_pairwise_prob <= 1.0):
            raise ValueError("max_pairwise_prob must be within [0, 1]")
        if not (0.0 < self.diagonal_distance_factor <= 1.0):
            raise ValueError("diagonal_distance_factor must be within (0, 1]")
        if self.veg_min_factor < 0.0 or self.veg_density_weight < 0.0:
            raise ValueError("veg_min_factor and veg_density_weight must be non-negative")
        if self.moisture_decay < 0.0:
            raise ValueError("moisture_decay must be non-negative")
        if self.temp_coeff < 0.0 or self.humidity_coeff < 0.0:
            raise ValueError("temp_coeff and humidity_coeff must be non-negative")
        if not (0.0 <= self.weather_factor_min <= self.weather_factor_max):
            raise ValueError("weather_factor_min/max must satisfy 0 <= min <= max")
        if self.wind_speed_coeff < 0.0:
            raise ValueError("wind_speed_coeff must be non-negative")
        if not (0.0 <= self.wind_factor_min <= self.wind_factor_max):
            raise ValueError("wind_factor_min/max must satisfy 0 <= min <= max")
        if self.slope_coeff < 0.0:
            raise ValueError("slope_coeff must be non-negative")
        if not (0.0 <= self.slope_factor_min <= self.slope_factor_max):
            raise ValueError("slope_factor_min/max must satisfy 0 <= min <= max")
        if isinstance(self.burn_duration_steps, bool) or not isinstance(self.burn_duration_steps, int) or self.burn_duration_steps < 1:
            raise ValueError("burn_duration_steps must be an integer >= 1")
        for code, mult in self.fuel_multipliers.items():
            if mult < 0.0:
                raise ValueError(f"fuel_multipliers[{code}] must be non-negative, got {mult}")

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["fuel_multipliers"] = {str(k): v for k, v in self.fuel_multipliers.items()}
        return data


@dataclass(frozen=True)
class ContainmentAction:
    """Scheduled containment barrier applied before a simulation step."""

    step: int
    cells: Tuple[Tuple[int, int], ...]
    suppress_burning: bool = False


@dataclass(frozen=True)
class ScenarioSpec:
    """Definition of a single reproducible wildfire simulation scenario."""

    scenario_id: str
    description: str
    seed: int
    terrain_seed: int
    num_steps: int
    ignition_points: Tuple[Tuple[int, int], ...]
    wind_speed_ms: float
    wind_direction_deg: float  # Meteorological blowing-FROM degrees (0=N, 90=E, 180=S, 270=W)
    temperature_offset_c: float = 0.0
    humidity_offset_pct: float = 0.0
    moisture_offset: float = 0.0
    containment_actions: Tuple[ContainmentAction, ...] = ()

    def to_dict(self) -> Dict:
        return {
            "scenario_id": self.scenario_id,
            "description": self.description,
            "seed": self.seed,
            "terrain_seed": self.terrain_seed,
            "num_steps": self.num_steps,
            "ignition_points": [list(pt) for pt in self.ignition_points],
            "wind_speed_ms": self.wind_speed_ms,
            "wind_direction_deg": self.wind_direction_deg,
            "temperature_offset_c": self.temperature_offset_c,
            "humidity_offset_pct": self.humidity_offset_pct,
            "moisture_offset": self.moisture_offset,
            "containment_actions": [
                {
                    "step": action.step,
                    "cells_count": len(action.cells),
                    "suppress_burning": action.suppress_burning,
                    "cells": [list(c) for c in action.cells],
                }
                for action in self.containment_actions
            ],
        }
