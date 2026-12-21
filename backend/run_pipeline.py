"""CLI entry point for FIRELINE AI offline synthetic data, simulation, and ML pipeline.

Execution order:
    1. Verify simulation & adapter behaviour (including reproducibility and wind/slope checks)
    2. Generate synthetic 64x64 environment, multiple scenarios, and cell-level training CSV
    3. Validate generated labels and train/evaluate the Random Forest classifier
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np

from backend.data.adapter import OfficialDatasetAdapter
from backend.data.synthetic_generator import (
    SyntheticDatasetAdapter,
    SyntheticEnvironmentGenerator,
)
from backend.simulation.config import ContainmentAction, FireState, SpreadModelConfig
from backend.simulation.fire_simulator import FireSimulator
from backend.simulation.scenario_runner import generate_synthetic_suite


def verify_simulation_sanity() -> Dict[str, object]:
    """Run deterministic checks on grid dimensions, reproducibility, wind, slope, containment."""
    gen = SyntheticEnvironmentGenerator(seed=42)
    env = gen.generate(base_wind_speed_ms=8.0, base_wind_direction_deg=270.0)  # W wind -> blows E

    assert env.elevation_m.shape == (64, 64)
    assert env.cell_size_m == 100.0
    assert env.timestep_minutes == 10

    # Spatial correlation check: adjacent cell correlation should be strongly positive
    corr_h = float(np.corrcoef(env.elevation_m[:, :-1].ravel(), env.elevation_m[:, 1:].ravel())[0, 1])
    veg_corr_h = float(
        np.corrcoef(env.vegetation_density[:, :-1].ravel(), env.vegetation_density[:, 1:].ravel())[0, 1]
    )
    assert corr_h > 0.85, f"Expected spatially correlated elevation, got r={corr_h:.3f}"
    assert veg_corr_h > 0.75, f"Expected spatially correlated vegetation, got r={veg_corr_h:.3f}"

    # Reproducibility check
    env_repeat = SyntheticEnvironmentGenerator(seed=42).generate(
        base_wind_speed_ms=8.0, base_wind_direction_deg=270.0
    )
    assert np.array_equal(env.elevation_m, env_repeat.elevation_m)
    assert np.array_equal(env.fuel_type, env_repeat.fuel_type)

    # Flat uniform environment check: West wind (270 deg) must push fire faster East than West
    flat_env = gen.generate(base_wind_speed_ms=10.0, base_wind_direction_deg=270.0)
    flat_env.elevation_m[:] = 1000.0
    flat_env.slope_deg[:] = 0.0
    flat_env.vegetation_density[:] = 0.7
    flat_env.fuel_type[:] = 2
    flat_env.fuel_moisture[:] = 0.15
    flat_env.temperature_c[:] = 30.0
    flat_env.humidity_pct[:] = 30.0
    flat_env.wind_speed_ms[:] = 10.0
    flat_env.wind_direction_deg[:] = 270.0
    flat_env.validate()

    sim_wind = FireSimulator(flat_env, SpreadModelConfig())
    state_center = sim_wind.create_initial_state(((32, 32),))
    p_wind = sim_wind.compute_ignition_probabilities(state_center)
    p_east = float(p_wind[32, 33])
    p_west = float(p_wind[32, 31])
    assert p_east > p_west, f"Expected downwind (E) prob > upwind (W), got {p_east} vs {p_west}"

    # Calm sloped environment check: uphill (East higher) must spread faster than downhill (West lower)
    slope_env = gen.generate(base_wind_speed_ms=0.0, base_wind_direction_deg=0.0)
    slope_env.elevation_m[:] = 1000.0 + np.arange(64)[None, :] * 35.0
    slope_env.slope_deg[:] = np.degrees(np.arctan(35.0 / 100.0))
    slope_env.vegetation_density[:] = 0.7
    slope_env.fuel_type[:] = 2
    slope_env.fuel_moisture[:] = 0.15
    slope_env.temperature_c[:] = 25.0
    slope_env.humidity_pct[:] = 45.0
    slope_env.wind_speed_ms[:] = 0.0
    slope_env.validate()
    p_slope = FireSimulator(slope_env, SpreadModelConfig()).compute_ignition_probabilities(state_center)
    p_uphill = float(p_slope[32, 33])
    p_downhill = float(p_slope[32, 31])
    assert p_uphill > p_downhill, f"Expected uphill prob > downhill, got {p_uphill} vs {p_downhill}"

    # Moisture & non-burnable fuel check
    dry_env = gen.generate(base_wind_speed_ms=0.0, base_wind_direction_deg=0.0)
    dry_env.elevation_m[:] = 1000.0
    dry_env.slope_deg[:] = 0.0
    dry_env.vegetation_density[:] = 0.7
    dry_env.fuel_type[:] = 1
    dry_env.fuel_type[32, 31] = 0  # non-burnable barrier west of ignition
    dry_env.fuel_moisture[:] = 0.10
    dry_env.temperature_c[:] = 25.0
    dry_env.humidity_pct[:] = 45.0
    dry_env.wind_speed_ms[:] = 0.0
    dry_env.validate()
    p_dry_grid = FireSimulator(dry_env, SpreadModelConfig()).compute_ignition_probabilities(state_center)
    p_dry = float(p_dry_grid[32, 33])
    p_nonburn = float(p_dry_grid[32, 31])
    assert p_nonburn == 0.0, f"Non-burnable cell must have 0 probability, got {p_nonburn}"

    wet_env = gen.generate(base_wind_speed_ms=0.0, base_wind_direction_deg=0.0)
    wet_env.elevation_m[:] = 1000.0
    wet_env.slope_deg[:] = 0.0
    wet_env.vegetation_density[:] = 0.7
    wet_env.fuel_type[:] = 1
    wet_env.fuel_moisture[:] = 0.55
    wet_env.temperature_c[:] = 25.0
    wet_env.humidity_pct[:] = 45.0
    wet_env.wind_speed_ms[:] = 0.0
    wet_env.validate()
    p_wet = float(FireSimulator(wet_env, SpreadModelConfig()).compute_ignition_probabilities(state_center)[32, 33])
    assert p_dry > p_wet, f"Expected dry fuel prob > wet fuel prob, got {p_dry} vs {p_wet}"

    # Containment barrier check: cell (32, 33) marked contained must never ignite
    init_contained = sim_wind.create_initial_state(((32, 32),), initial_contained=((32, 33),))
    res1 = sim_wind.run(init_contained, num_steps=5, seed=7)
    res2 = sim_wind.run(init_contained, num_steps=5, seed=7)
    assert np.array_equal(res1.states, res2.states), "Simulation must be seed-reproducible"
    assert int(res1.states[-1, 32, 33]) == int(FireState.CONTAINED)
    assert int(np.sum(res1.states[-1] == int(FireState.BURNED))) > 0

    # Adapter interface check (official stub fails explicitly without schema config)
    syn_adapter = SyntheticDatasetAdapter()
    assert syn_adapter.describe()["is_synthetic"] is True
    off_adapter = OfficialDatasetAdapter()
    official_raises = False
    try:
        off_adapter.load_environment()
    except NotImplementedError:
        official_raises = True
    assert official_raises, "Unconfigured OfficialDatasetAdapter must raise NotImplementedError"

    # Verify scheduled containment action works cleanly
    res_action = sim_wind.run(
        state_center,
        num_steps=6,
        seed=9,
        containment_actions=(ContainmentAction(step=1, cells=((32, 34), (31, 34))),),
    )
    assert int(np.sum(res_action.states[-1] == int(FireState.CONTAINED))) == 2

    return {
        "elevation_horizontal_corr": round(corr_h, 4),
        "vegetation_horizontal_corr": round(veg_corr_h, 4),
        "downwind_east_prob": round(p_east, 4),
        "upwind_west_prob": round(p_west, 4),
        "uphill_prob": round(p_uphill, 4),
        "downhill_prob": round(p_downhill, 4),
        "dry_fuel_prob": round(p_dry, 4),
        "wet_fuel_prob": round(p_wet, 4),
        "non_burnable_prob": round(p_nonburn, 4),
        "reproducible": True,
        "containment_verified": True,
        "official_adapter_stub_verified": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FIRELINE AI offline synthetic pipeline")
    parser.add_argument(
        "--stage",
        choices=("all", "verify", "generate", "train"),
        default="all",
        help="Pipeline stage to execute (default: all)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--num-steps", type=int, default=24)
    parser.add_argument(
        "--sampling-mode",
        choices=("frontier_plus_background", "full"),
        default="frontier_plus_background",
    )
    parser.add_argument("--background-fraction", type=float, default=0.015)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    if args.stage in ("all", "verify"):
        print("\n=== Stage 1: Simulation & Adapter Verification ===")
        checks = verify_simulation_sanity()
        print(json.dumps(checks, indent=2))

    if args.stage in ("all", "generate"):
        print("\n=== Stage 2: Synthetic Environment, Scenarios & Training Data ===")
        gen_summary = generate_synthetic_suite(
            output_root=args.data_dir,
            num_steps=args.num_steps,
            sampling_mode=args.sampling_mode,
            background_fraction=args.background_fraction,
        )
        print(json.dumps(gen_summary, indent=2))

    if args.stage in ("all", "train"):
        print("\n=== Stage 3: Random Forest Training & Evaluation (Scenario Split) ===")
        from backend.simulation.train_model import train_and_evaluate

        metrics = train_and_evaluate(
            training_csv=args.data_dir / "fire_training.csv",
            models_dir=args.models_dir,
            test_size=args.test_size,
            random_state=args.random_state,
        )
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
