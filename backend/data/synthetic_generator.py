"""Spatially correlated synthetic environment generator (pure NumPy).

Generates coherent 64x64 landscapes (100 m cell resolution) using multi-scale
separable Gaussian smoothing so terrain, vegetation, fuel classes, moisture,
and weather vary smoothly across space rather than independently per cell.

Synthetic values are designed for offline prototyping and are NOT claimed to
represent calibrated measurements from any real location.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from backend.data.adapter import (
    REQUIRED_ENV_FIELDS,
    EnvironmentDatasetAdapter,
    StandardizedEnvironment,
    compute_slope_deg,
)
from backend.simulation.config import EnvironmentConfig, FuelType


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Create a normalized 1D Gaussian kernel."""
    if sigma <= 0:
        return np.array([1.0], dtype=np.float64)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    return kernel


def _smooth_field_2d(field: np.ndarray, sigma: float) -> np.ndarray:
    """Apply separable 2D Gaussian smoothing with reflect padding."""
    if sigma <= 0:
        return field.copy()
    kernel = _gaussian_kernel_1d(sigma)
    pad = len(kernel) // 2

    # Smooth along rows (axis=0)
    padded_r = np.pad(field, ((pad, pad), (0, 0)), mode="reflect")
    smooth_r = np.apply_along_axis(
        lambda col: np.convolve(col, kernel, mode="valid"), axis=0, arr=padded_r
    )

    # Smooth along columns (axis=1)
    padded_c = np.pad(smooth_r, ((0, 0), (pad, pad)), mode="reflect")
    smooth_rc = np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode="valid"), axis=1, arr=padded_c
    )
    return smooth_rc


def _normalize_01(field: np.ndarray) -> np.ndarray:
    """Min-max normalize an array to [0, 1]."""
    lo = float(np.min(field))
    hi = float(np.max(field))
    if hi - lo < 1e-12:
        return np.full_like(field, 0.5, dtype=np.float64)
    return (field - lo) / (hi - lo)


def _fractal_noise_2d(
    rng: np.random.Generator,
    shape: Tuple[int, int],
    sigmas: Sequence[float],
    weights: Sequence[float],
) -> np.ndarray:
    """Generate normalized multi-scale spatially correlated noise in [0, 1]."""
    if len(sigmas) != len(weights):
        raise ValueError("sigmas and weights must have the same length")
    combined = np.zeros(shape, dtype=np.float64)
    for sigma, weight in zip(sigmas, weights):
        white = rng.standard_normal(shape)
        octave = _smooth_field_2d(white, sigma)
        std = float(np.std(octave))
        if std > 1e-12:
            octave = (octave - float(np.mean(octave))) / std
        combined += weight * octave
    return _normalize_01(combined)


class SyntheticEnvironmentGenerator:
    """Reproducible generator for correlated synthetic wildfire environments."""

    def __init__(
        self,
        seed: int = 42,
        config: Optional[EnvironmentConfig] = None,
    ) -> None:
        self.seed = int(seed)
        self.config = config or EnvironmentConfig()

    def _generate_base_terrain(
        self, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate terrain, vegetation, fuel class, and baseline moisture field."""
        cfg = self.config
        shape = (cfg.grid_rows, cfg.grid_cols)

        # Elevation: multi-scale ridges plus gentle directional incline
        raw_elev = _fractal_noise_2d(rng, shape, cfg.terrain_sigmas, cfg.terrain_weights)
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, cfg.grid_rows),
            np.linspace(0.0, 1.0, cfg.grid_cols),
            indexing="ij",
        )
        angle = rng.uniform(0.0, 2.0 * np.pi)
        tilt = 0.5 + 0.5 * (
            np.cos(angle) * (xx - 0.5) + np.sin(angle) * (yy - 0.5)
        )
        elev_norm = _normalize_01(0.75 * raw_elev + 0.25 * tilt)
        elevation_m = cfg.elevation_min_m + elev_norm * (
            cfg.elevation_max_m - cfg.elevation_min_m
        )
        slope_deg = compute_slope_deg(elevation_m, cfg.cell_size_m)

        # Vegetation density: correlated patch field, slightly thinned on steep/high ridges
        veg_noise = _fractal_noise_2d(
            rng, shape, cfg.vegetation_sigmas, cfg.vegetation_weights
        )
        ridge_penalty = 0.20 * np.clip((elev_norm - 0.72) / 0.28, 0.0, 1.0)
        steep_penalty = 0.15 * np.clip((slope_deg - 28.0) / 25.0, 0.0, 1.0)
        vegetation_density = np.clip(
            _normalize_01(veg_noise - ridge_penalty - steep_penalty), 0.0, 1.0
        )

        # Fuel type: contiguous classes derived from vegetation density + mild patch shift
        fuel_shift = 0.06 * (
            _smooth_field_2d(rng.standard_normal(shape), 5.0)
        )
        fuel_score = np.clip(vegetation_density + fuel_shift, 0.0, 1.0)
        fuel_type = np.full(shape, int(FuelType.DENSE_TIMBER), dtype=np.int32)
        fuel_type[fuel_score < cfg.forest_threshold] = int(FuelType.FOREST)
        fuel_type[fuel_score < cfg.shrubland_threshold] = int(FuelType.SHRUBLAND)
        fuel_type[fuel_score < cfg.grassland_threshold] = int(FuelType.GRASSLAND)
        fuel_type[fuel_score < cfg.non_burnable_threshold] = int(FuelType.NON_BURNABLE)

        # Enforce zero vegetation density on strictly non-burnable cells (water/rock/cleared)
        vegetation_density = np.where(
            fuel_type == int(FuelType.NON_BURNABLE), 0.0, vegetation_density
        )

        # Baseline moisture: correlated with elevation and canopy cover (shaded denser fuel)
        moist_noise = _fractal_noise_2d(rng, shape, (9.0, 4.0), (0.65, 0.35))
        moist_score = _normalize_01(
            0.50 * moist_noise + 0.25 * elev_norm + 0.25 * vegetation_density
        )
        base_moisture = cfg.moisture_base_min + moist_score * (
            cfg.moisture_base_max - cfg.moisture_base_min
        )
        return elevation_m, slope_deg, vegetation_density, fuel_type, base_moisture

    def generate(
        self,
        *,
        base_wind_speed_ms: float = 5.0,
        base_wind_direction_deg: float = 225.0,
        temperature_offset_c: float = 0.0,
        humidity_offset_pct: float = 0.0,
        moisture_offset: float = 0.0,
        weather_seed: Optional[int] = None,
    ) -> StandardizedEnvironment:
        """Generate a validated spatially correlated synthetic environment."""
        cfg = self.config
        shape = (cfg.grid_rows, cfg.grid_cols)

        terrain_rng = np.random.default_rng(self.seed)
        elevation_m, slope_deg, vegetation_density, fuel_type, base_moisture = (
            self._generate_base_terrain(terrain_rng)
        )

        wx_rng = np.random.default_rng(
            self.seed + 10_000 if weather_seed is None else int(weather_seed)
        )

        # Temperature: elevation lapse rate + smooth weather field + scenario offset
        temp_noise = _smooth_field_2d(wx_rng.standard_normal(shape), 10.0)
        temp_noise = temp_noise / max(float(np.std(temp_noise)), 1e-12)
        temperature_c = (
            cfg.temp_sea_level_ref_c
            - cfg.temp_lapse_rate_c_per_km * (elevation_m / 1000.0)
            + cfg.temp_spatial_variation_c * temp_noise
            + temperature_offset_c
        )
        temperature_c = np.clip(temperature_c, cfg.min_temp_c, cfg.max_temp_c)

        # Humidity: inversely linked to temperature anomalies + smooth noise
        hum_noise = _smooth_field_2d(wx_rng.standard_normal(shape), 10.0)
        hum_noise = hum_noise / max(float(np.std(hum_noise)), 1e-12)
        temp_anomaly = temperature_c - float(np.mean(temperature_c))
        humidity_pct = (
            cfg.humidity_base_pct
            - 1.4 * temp_anomaly
            + cfg.humidity_spatial_variation_pct * hum_noise
            + humidity_offset_pct
        )
        humidity_pct = np.clip(humidity_pct, cfg.min_humidity_pct, cfg.max_humidity_pct)

        # Fuel moisture adjusted gently by scenario offset and local humidity anomaly
        hum_anomaly = (humidity_pct - cfg.humidity_base_pct) / 100.0
        fuel_moisture = np.clip(
            base_moisture + 0.25 * hum_anomaly + moisture_offset,
            cfg.min_moisture,
            cfg.max_moisture,
        )

        # Wind speed and direction (blowing-FROM meteorological convention)
        ws_noise = _smooth_field_2d(wx_rng.standard_normal(shape), 12.0)
        ws_noise = ws_noise / max(float(np.std(ws_noise)), 1e-12)
        wind_speed_ms = np.clip(
            base_wind_speed_ms + cfg.wind_spatial_speed_jitter_ms * ws_noise,
            cfg.min_wind_speed_ms,
            cfg.max_wind_speed_ms,
        )

        wd_noise = _smooth_field_2d(wx_rng.standard_normal(shape), 12.0)
        wd_noise = wd_noise / max(float(np.std(wd_noise)), 1e-12)
        wind_direction_deg = np.mod(
            base_wind_direction_deg + cfg.wind_spatial_dir_jitter_deg * wd_noise,
            360.0,
        )

        return StandardizedEnvironment(
            elevation_m=elevation_m,
            slope_deg=slope_deg,
            vegetation_density=vegetation_density,
            fuel_type=fuel_type,
            fuel_moisture=fuel_moisture,
            temperature_c=temperature_c,
            humidity_pct=humidity_pct,
            wind_speed_ms=wind_speed_ms,
            wind_direction_deg=wind_direction_deg,
            source_name=f"synthetic_seed_{self.seed}",
            is_synthetic=True,
            grid_rows=cfg.grid_rows,
            grid_cols=cfg.grid_cols,
            cell_size_m=cfg.cell_size_m,
            timestep_minutes=cfg.timestep_minutes,
            metadata={
                "terrain_seed": self.seed,
                "weather_seed": self.seed + 10_000 if weather_seed is None else int(weather_seed),
                "base_wind_speed_ms": base_wind_speed_ms,
                "base_wind_direction_deg": base_wind_direction_deg,
                "temperature_offset_c": temperature_offset_c,
                "humidity_offset_pct": humidity_offset_pct,
                "moisture_offset": moisture_offset,
                "wind_direction_convention": "meteorological_blowing_from_deg_clockwise_from_north",
            },
        )


class SyntheticDatasetAdapter(EnvironmentDatasetAdapter):
    """Adapter that serves synthetic environments from CSV or live generator.

    Lives alongside SyntheticEnvironmentGenerator to keep the dependency graph
    strictly acyclic (adapter.py <- synthetic_generator.py).
    """

    def __init__(
        self,
        csv_path: Optional[Path] = None,
        config: Optional[EnvironmentConfig] = None,
    ) -> None:
        self.csv_path = Path(csv_path) if csv_path is not None else None
        self.config = config

    def load_environment(self, **kwargs: Any) -> StandardizedEnvironment:
        if self.csv_path is not None and self.csv_path.exists():
            return StandardizedEnvironment.load_csv(
                self.csv_path,
                source_name=f"synthetic_csv:{self.csv_path.name}",
                is_synthetic=True,
                metadata={"csv_path": str(self.csv_path)},
            )

        seed = int(kwargs.get("seed", 42))
        generator = SyntheticEnvironmentGenerator(seed=seed, config=self.config)
        return generator.generate(
            base_wind_speed_ms=float(kwargs.get("base_wind_speed_ms", 5.0)),
            base_wind_direction_deg=float(kwargs.get("base_wind_direction_deg", 225.0)),
            temperature_offset_c=float(kwargs.get("temperature_offset_c", 0.0)),
            humidity_offset_pct=float(kwargs.get("humidity_offset_pct", 0.0)),
            moisture_offset=float(kwargs.get("moisture_offset", 0.0)),
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "adapter": self.__class__.__name__,
            "is_synthetic": True,
            "csv_path": str(self.csv_path) if self.csv_path else None,
            "required_fields": list(REQUIRED_ENV_FIELDS),
        }
