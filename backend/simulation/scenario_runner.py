"""Reproducible scenario runner and cell-level training dataset generator.

Saves:
    - data/synthetic/environment.csv                (canonical base 64x64 grid)
    - data/synthetic/scenarios/<id>.npz             (full trajectories + env arrays)
    - data/synthetic/scenarios/<id>_summary.csv     (per-timestep state counts)
    - data/synthetic/scenarios/<id>_metadata.json   (seed, config, final counts)
    - data/synthetic/scenarios/scenarios_index.csv  (overview across scenarios)
    - data/synthetic/fire_training.csv              (cell-level supervised records)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from backend.data.adapter import StandardizedEnvironment
from backend.data.synthetic_generator import SyntheticEnvironmentGenerator
from backend.simulation.config import (
    ContainmentAction,
    EnvironmentConfig,
    FireState,
    ScenarioSpec,
    SpreadModelConfig,
)
from backend.simulation.fire_simulator import FireSimulator, SimulationResult


def _line_cells(
    start: Tuple[int, int], end: Tuple[int, int]
) -> Tuple[Tuple[int, int], ...]:
    """Generate integer grid coordinates along a straight containment line."""
    r0, c0 = start
    r1, c1 = end
    steps = max(abs(r1 - r0), abs(c1 - c0))
    if steps == 0:
        return ((r0, c0),)
    rows = np.rint(np.linspace(r0, r1, steps + 1)).astype(int)
    cols = np.rint(np.linspace(c0, c1, steps + 1)).astype(int)
    seen = set()
    cells: List[Tuple[int, int]] = []
    for r, c in zip(rows.tolist(), cols.tolist()):
        if (r, c) not in seen:
            seen.add((r, c))
            cells.append((r, c))
    return tuple(cells)


def _find_nearest_burnable(
    env: StandardizedEnvironment, target: Tuple[int, int]
) -> Tuple[int, int]:
    """Return target if burnable, else deterministically pick nearest burnable cell."""
    tr, tc = target
    if int(env.fuel_type[tr, tc]) != 0:
        return (tr, tc)
    burnable_r, burnable_c = np.nonzero(env.fuel_type != 0)
    if len(burnable_r) == 0:
        raise ValueError("Generated environment contains no burnable cells")
    dist_sq = (burnable_r - tr) ** 2 + (burnable_c - tc) ** 2
    idx = int(np.argmin(dist_sq))
    return (int(burnable_r[idx]), int(burnable_c[idx]))


def build_default_scenarios(num_steps: int = 24) -> List[ScenarioSpec]:
    """Build 12 diverse, reproducible scenarios across distinct landscapes & weather."""
    return [
        ScenarioSpec(
            scenario_id="scenario_00_baseline",
            description="Moderate SW wind (blowing NE) on canonical base landscape, center ignition",
            seed=100,
            terrain_seed=42,
            num_steps=num_steps,
            ignition_points=((32, 32),),
            wind_speed_ms=5.0,
            wind_direction_deg=225.0,
            temperature_offset_c=0.0,
            humidity_offset_pct=0.0,
            moisture_offset=0.0,
        ),
        ScenarioSpec(
            scenario_id="scenario_01_calm_humid",
            description="Calm wind, cool and humid conditions",
            seed=101,
            terrain_seed=43,
            num_steps=num_steps,
            ignition_points=((28, 34),),
            wind_speed_ms=1.5,
            wind_direction_deg=90.0,
            temperature_offset_c=-5.0,
            humidity_offset_pct=18.0,
            moisture_offset=0.10,
        ),
        ScenarioSpec(
            scenario_id="scenario_02_hot_dry_west_wind",
            description="Hot, dry afternoon with strong West wind (blowing East)",
            seed=102,
            terrain_seed=44,
            num_steps=num_steps,
            ignition_points=((30, 18),),
            wind_speed_ms=11.0,
            wind_direction_deg=270.0,
            temperature_offset_c=8.0,
            humidity_offset_pct=-18.0,
            moisture_offset=-0.08,
        ),
        ScenarioSpec(
            scenario_id="scenario_03_north_wind_ridge",
            description="Strong North wind (blowing South) with dual ignition",
            seed=103,
            terrain_seed=45,
            num_steps=num_steps,
            ignition_points=((16, 26), (18, 40)),
            wind_speed_ms=8.5,
            wind_direction_deg=0.0,
            temperature_offset_c=4.0,
            humidity_offset_pct=-10.0,
            moisture_offset=-0.04,
        ),
        ScenarioSpec(
            scenario_id="scenario_04_contained_east_line",
            description="SE wind (blowing NW) with a containment firebreak line at step 3",
            seed=104,
            terrain_seed=46,
            num_steps=num_steps,
            ignition_points=((42, 42),),
            wind_speed_ms=7.0,
            wind_direction_deg=135.0,
            temperature_offset_c=3.0,
            humidity_offset_pct=-8.0,
            moisture_offset=-0.03,
            containment_actions=(
                ContainmentAction(
                    step=3,
                    cells=_line_cells((28, 30), (42, 24)),
                    suppress_burning=False,
                ),
            ),
        ),
        ScenarioSpec(
            scenario_id="scenario_05_east_wind_dry",
            description="Dry moderate-to-strong East wind (blowing West)",
            seed=105,
            terrain_seed=47,
            num_steps=num_steps,
            ignition_points=((34, 48),),
            wind_speed_ms=9.0,
            wind_direction_deg=90.0,
            temperature_offset_c=6.0,
            humidity_offset_pct=-15.0,
            moisture_offset=-0.06,
        ),
        ScenarioSpec(
            scenario_id="scenario_06_south_wind_mild",
            description="Mild South wind (blowing North) in moderate moisture",
            seed=106,
            terrain_seed=48,
            num_steps=num_steps,
            ignition_points=((46, 30),),
            wind_speed_ms=4.0,
            wind_direction_deg=180.0,
            temperature_offset_c=1.0,
            humidity_offset_pct=6.0,
            moisture_offset=0.04,
        ),
        ScenarioSpec(
            scenario_id="scenario_07_contained_box_partial",
            description="High-risk NW wind (blowing SE) with angled containment line",
            seed=107,
            terrain_seed=49,
            num_steps=num_steps,
            ignition_points=((22, 22),),
            wind_speed_ms=10.0,
            wind_direction_deg=315.0,
            temperature_offset_c=7.0,
            humidity_offset_pct=-16.0,
            moisture_offset=-0.07,
            containment_actions=(
                ContainmentAction(
                    step=2,
                    cells=_line_cells((20, 32), (38, 22)),
                    suppress_burning=False,
                ),
                ContainmentAction(
                    step=6,
                    cells=_line_cells((26, 38), (44, 28)),
                    suppress_burning=False,
                ),
            ),
        ),
        ScenarioSpec(
            scenario_id="scenario_08_multi_ignition_variable",
            description="Three ignition points under shifting NE wind",
            seed=108,
            terrain_seed=50,
            num_steps=num_steps,
            ignition_points=((20, 44), (36, 20), (48, 36)),
            wind_speed_ms=6.0,
            wind_direction_deg=45.0,
            temperature_offset_c=2.5,
            humidity_offset_pct=-6.0,
            moisture_offset=-0.02,
        ),
        ScenarioSpec(
            scenario_id="scenario_09_very_dry_windy",
            description="Extreme synthetic dry & windy case (held-out stress scenario)",
            seed=109,
            terrain_seed=51,
            num_steps=num_steps,
            ignition_points=((38, 16),),
            wind_speed_ms=12.5,
            wind_direction_deg=250.0,
            temperature_offset_c=9.0,
            humidity_offset_pct=-22.0,
            moisture_offset=-0.10,
        ),
        ScenarioSpec(
            scenario_id="scenario_10_wet_breezy",
            description="Moist fuels with brisk breezy wind from SSW",
            seed=110,
            terrain_seed=52,
            num_steps=num_steps,
            ignition_points=((44, 24),),
            wind_speed_ms=7.5,
            wind_direction_deg=200.0,
            temperature_offset_c=-3.0,
            humidity_offset_pct=15.0,
            moisture_offset=0.08,
        ),
        ScenarioSpec(
            scenario_id="scenario_11_contained_corridor",
            description="Central ignition with two flanking containment lines",
            seed=111,
            terrain_seed=53,
            num_steps=num_steps,
            ignition_points=((30, 30),),
            wind_speed_ms=5.5,
            wind_direction_deg=300.0,
            temperature_offset_c=3.5,
            humidity_offset_pct=-9.0,
            moisture_offset=-0.03,
            containment_actions=(
                ContainmentAction(
                    step=2,
                    cells=_line_cells((24, 38), (40, 38)),
                    suppress_burning=False,
                ),
                ContainmentAction(
                    step=4,
                    cells=_line_cells((40, 22), (40, 38)),
                    suppress_burning=False,
                ),
            ),
        ),
    ]


def _extract_training_records_for_scenario(
    scenario_id: str,
    sim: FireSimulator,
    result: SimulationResult,
    sampling_mode: str,
    background_fraction: float,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Extract cell-level transition records without any future feature leakage."""
    env = result.environment
    rows_idx, cols_idx = np.meshgrid(
        np.arange(env.grid_rows, dtype=np.int32),
        np.arange(env.grid_cols, dtype=np.int32),
        indexing="ij",
    )
    x_m = cols_idx.astype(np.float64) * env.cell_size_m
    y_m = rows_idx.astype(np.float64) * env.cell_size_m
    wind_u, wind_v = env.wind_toward_vectors()

    frames: List[pd.DataFrame] = []
    total_cell_steps = 0
    frontier_rows = 0
    background_rows = 0

    num_steps = result.ignition_probs.shape[0]
    for t in range(num_steps):
        curr_state = result.states[t]
        next_state = result.states[t + 1]
        nbr = sim.compute_neighbor_features(curr_state)
        total_cell_steps += curr_state.size

        # Active spread frontier: all unburned cells adjacent to >=1 burning cell.
        # NOTE: Includes non-burnable adjacent cells (fuel_type == 0), which always
        # have spread probability 0.0 and next_step_ignited == 0 under CA rules.
        frontier_mask = (curr_state == int(FireState.UNBURNED)) & (
            nbr["burning_neighbors_count"] > 0
        )
        if sampling_mode == "full":
            keep_mask = np.ones_like(frontier_mask, dtype=bool)
        elif sampling_mode == "frontier_plus_background":
            bg_mask = (~frontier_mask) & (rng.random(frontier_mask.shape) < background_fraction)
            keep_mask = frontier_mask | bg_mask
            background_rows += int(np.sum(bg_mask))
        else:
            raise ValueError(
                f"Unknown sampling_mode '{sampling_mode}'. Use 'frontier_plus_background' or 'full'."
            )

        frontier_rows += int(np.sum(frontier_mask))
        if not np.any(keep_mask):
            continue

        ignited = (
            (curr_state[keep_mask] == int(FireState.UNBURNED))
            & (next_state[keep_mask] == int(FireState.BURNING))
        ).astype(np.int8)

        frames.append(
            pd.DataFrame(
                {
                    "scenario_id": scenario_id,
                    "timestep": np.int32(t),
                    "time_minutes": np.int32(t * env.timestep_minutes),
                    "row": rows_idx[keep_mask],
                    "col": cols_idx[keep_mask],
                    "x_m": x_m[keep_mask],
                    "y_m": y_m[keep_mask],
                    "elevation_m": np.round(env.elevation_m[keep_mask], 3),
                    "slope_deg": np.round(env.slope_deg[keep_mask], 3),
                    "vegetation_density": np.round(env.vegetation_density[keep_mask], 4),
                    "fuel_type": env.fuel_type[keep_mask].astype(np.int32),
                    "fuel_moisture": np.round(env.fuel_moisture[keep_mask], 4),
                    "temperature_c": np.round(env.temperature_c[keep_mask], 3),
                    "humidity_pct": np.round(env.humidity_pct[keep_mask], 3),
                    "wind_speed_ms": np.round(env.wind_speed_ms[keep_mask], 3),
                    "wind_direction_deg": np.round(env.wind_direction_deg[keep_mask], 3),
                    "wind_u_ms": np.round(wind_u[keep_mask], 4),
                    "wind_v_ms": np.round(wind_v[keep_mask], 4),
                    "current_state": curr_state[keep_mask].astype(np.int8),
                    "burning_neighbors_count": nbr["burning_neighbors_count"][keep_mask].astype(np.int8),
                    "burning_cardinal_count": nbr["burning_cardinal_count"][keep_mask].astype(np.int8),
                    "burning_diagonal_count": nbr["burning_diagonal_count"][keep_mask].astype(np.int8),
                    "burned_neighbors_count": nbr["burned_neighbors_count"][keep_mask].astype(np.int8),
                    "contained_neighbors_count": nbr["contained_neighbors_count"][keep_mask].astype(np.int8),
                    "max_uphill_burning_slope": np.round(
                        nbr["max_uphill_burning_slope"][keep_mask], 4
                    ),
                    "max_downwind_alignment": np.round(
                        nbr["max_downwind_alignment"][keep_mask], 4
                    ),
                    "next_state": next_state[keep_mask].astype(np.int8),
                    "next_step_ignited": ignited,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    counts = {
        "total_cell_steps_simulated": total_cell_steps,
        "frontier_rows": frontier_rows,
        "background_rows_sampled": background_rows,
        "rows_saved": int(len(df)),
        "positive_ignitions": int(df["next_step_ignited"].sum()) if len(df) else 0,
    }
    return df, counts


def generate_synthetic_suite(
    output_root: Path = Path("data/synthetic"),
    *,
    num_steps: int = 24,
    sampling_mode: str = "frontier_plus_background",
    background_fraction: float = 0.015,
    sampling_seed: int = 2026,
    env_config: Optional[EnvironmentConfig] = None,
    spread_config: Optional[SpreadModelConfig] = None,
    scenarios: Optional[Sequence[ScenarioSpec]] = None,
) -> Dict[str, Any]:
    """Run all scenarios and save environment, scenario outputs, and training CSV."""
    output_root = Path(output_root)
    scenarios_dir = output_root / "scenarios"
    scenarios_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = env_config or EnvironmentConfig()
    spread_cfg = spread_config or SpreadModelConfig()
    scenario_list = list(scenarios) if scenarios is not None else build_default_scenarios(num_steps)
    if not scenario_list:
        raise ValueError("scenarios collection must not be empty")
    sample_rng = np.random.default_rng(int(sampling_seed))

    training_frames: List[pd.DataFrame] = []
    index_rows: List[Dict[str, Any]] = []
    base_env_saved = False
    total_simulated_steps = 0

    for idx, spec in enumerate(scenario_list):
        generator = SyntheticEnvironmentGenerator(seed=spec.terrain_seed, config=env_cfg)
        env = generator.generate(
            base_wind_speed_ms=spec.wind_speed_ms,
            base_wind_direction_deg=spec.wind_direction_deg,
            temperature_offset_c=spec.temperature_offset_c,
            humidity_offset_pct=spec.humidity_offset_pct,
            moisture_offset=spec.moisture_offset,
            weather_seed=spec.seed + 5000,
        )

        # Save the canonical base environment CSV from the first (baseline) scenario
        if idx == 0:
            env.save_csv(output_root / "environment.csv")
            base_env_saved = True

        sim = FireSimulator(env, config=spread_cfg)
        resolved_ignitions = [_find_nearest_burnable(env, pt) for pt in spec.ignition_points]
        initial_state = sim.create_initial_state(resolved_ignitions)
        result = sim.run(
            initial_state=initial_state,
            num_steps=spec.num_steps,
            seed=spec.seed,
            containment_actions=spec.containment_actions,
        )

        # Persist full scenario trajectory (.npz), step summary (.csv), metadata (.json)
        npz_path = scenarios_dir / f"{spec.scenario_id}.npz"
        np.savez_compressed(
            npz_path,
            states=result.states,
            ignition_probs=result.ignition_probs,
            newly_ignited=result.newly_ignited,
            elevation_m=env.elevation_m.astype(np.float32),
            slope_deg=env.slope_deg.astype(np.float32),
            vegetation_density=env.vegetation_density.astype(np.float32),
            fuel_type=env.fuel_type.astype(np.int8),
            fuel_moisture=env.fuel_moisture.astype(np.float32),
            temperature_c=env.temperature_c.astype(np.float32),
            humidity_pct=env.humidity_pct.astype(np.float32),
            wind_speed_ms=env.wind_speed_ms.astype(np.float32),
            wind_direction_deg=env.wind_direction_deg.astype(np.float32),
        )

        summary_df = pd.DataFrame(result.step_summaries)
        summary_path = scenarios_dir / f"{spec.scenario_id}_summary.csv"
        summary_df.to_csv(summary_path, index=False)

        sc_df, sc_counts = _extract_training_records_for_scenario(
            scenario_id=spec.scenario_id,
            sim=sim,
            result=result,
            sampling_mode=sampling_mode,
            background_fraction=background_fraction,
            rng=sample_rng,
        )
        training_frames.append(sc_df)
        total_simulated_steps += sc_counts["total_cell_steps_simulated"]

        final_row = result.step_summaries[-1]
        meta = {
            "scenario": spec.to_dict(),
            "resolved_ignition_points": [list(pt) for pt in resolved_ignitions],
            "grid": {
                "rows": env.grid_rows,
                "cols": env.grid_cols,
                "cell_size_m": env.cell_size_m,
                "timestep_minutes": env.timestep_minutes,
            },
            "is_synthetic": True,
            "environment_config": env_cfg.to_dict(),
            "spread_model_config": spread_cfg.to_dict(),
            "sampling_mode": sampling_mode,
            "record_counts": sc_counts,
            "final_step_summary": final_row,
            "files": {
                "trajectory_npz": str(npz_path.name),
                "summary_csv": str(summary_path.name),
            },
        }
        meta_path = scenarios_dir / f"{spec.scenario_id}_metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        index_rows.append(
            {
                "scenario_id": spec.scenario_id,
                "seed": spec.seed,
                "terrain_seed": spec.terrain_seed,
                "num_steps": spec.num_steps,
                "wind_speed_ms": spec.wind_speed_ms,
                "wind_direction_deg": spec.wind_direction_deg,
                "temperature_offset_c": spec.temperature_offset_c,
                "humidity_offset_pct": spec.humidity_offset_pct,
                "moisture_offset": spec.moisture_offset,
                "final_unburned": final_row["unburned_cells"],
                "final_burning": final_row["burning_cells"],
                "final_burned": final_row["burned_cells"],
                "final_contained": final_row["contained_cells"],
                "final_affected_area_ha": final_row["affected_area_ha"],
                "frontier_rows": sc_counts["frontier_rows"],
                "rows_saved": sc_counts["rows_saved"],
                "positive_ignitions": sc_counts["positive_ignitions"],
            }
        )

    non_empty_frames = [frame for frame in training_frames if not frame.empty]
    if not non_empty_frames:
        raise ValueError("No training records were generated across the provided scenarios")
    training_df = pd.concat(non_empty_frames, ignore_index=True)
    training_path = output_root / "fire_training.csv"
    training_df.to_csv(training_path, index=False)

    index_df = pd.DataFrame(index_rows)
    index_path = scenarios_dir / "scenarios_index.csv"
    index_df.to_csv(index_path, index=False)

    return {
        "environment_csv": str(output_root / "environment.csv") if base_env_saved else None,
        "training_csv": str(training_path),
        "scenarios_dir": str(scenarios_dir),
        "scenarios_index_csv": str(index_path),
        "num_scenarios": len(scenario_list),
        "sampling_mode": sampling_mode,
        "background_fraction": background_fraction,
        "total_cell_steps_simulated": total_simulated_steps,
        "training_rows_saved": int(len(training_df)),
        "positive_ignitions": int(training_df["next_step_ignited"].sum()),
        "negative_records": int((training_df["next_step_ignited"] == 0).sum()),
        "state_counts_in_training": {
            str(int(k)): int(v)
            for k, v in training_df["current_state"].value_counts().sort_index().items()
        },
    }
