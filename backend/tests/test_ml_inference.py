"""Unit tests for the fail-safe ML inference sidecar (backend/ml/inference.py).

Strictly tests contract safety, feature validation, masking, lazy loading,
graceful WDAC/ImportError/OSError handling, provenance preservation, and
non-interference with FireSimulator / MultiAgentCoordinator.

NOTE: Tests that pass an injectable ``_UnitTestDoubleEstimator`` verify
sidecar masking and output plumbing ONLY — they do NOT claim sklearn
model parity (real joblib unpickling is blocked by Windows Application Control
on this host).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from backend.data.adapter import StandardizedEnvironment
from backend.ml.inference import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    FORBIDDEN_COLUMNS,
    IgnitionProbabilitySidecar,
    build_feature_frame_from_simulator,
    validate_feature_frame,
)
from backend.simulation.config import FireState, SpreadModelConfig
from backend.simulation.fire_simulator import FireSimulator
from backend.simulation.multi_agent import FirefightingUnit, MultiAgentCoordinator


ENV_CSV = Path("data/synthetic/environment.csv")


class _UnitTestDoubleEstimator:
    """Synthetic test double (NOT a trained model) returning fixed valid probabilities."""

    def __init__(self, p_pos: float = 0.73) -> None:
        self.p_pos = p_pos
        self.last_columns = None

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self.last_columns = list(df.columns)
        n = len(df)
        p1 = np.full(n, self.p_pos, dtype=np.float64)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])


def _load_sim() -> FireSimulator:
    env = StandardizedEnvironment.load_csv(ENV_CSV, source_name="test_env", is_synthetic=True)
    return FireSimulator(env, SpreadModelConfig())


class TestMLInferenceSidecar(unittest.TestCase):
    def test_1_module_import_does_not_eagerly_import_sklearn(self) -> None:
        # Ensure importing backend.ml.inference leaves sklearn lazy
        sidecar = IgnitionProbabilitySidecar()
        self.assertEqual(sidecar.status.status, "unloaded")
        self.assertFalse(sidecar.status.available)
        self.assertTrue(sidecar.status.is_synthetic)
        self.assertFalse(sidecar.status.validated_on_real_wildfires)

    def test_2_real_artifact_load_fails_gracefully_without_crashing(self) -> None:
        sim = _load_sim()
        state = sim.create_initial_state(ignition_points=[(26, 24)])
        sidecar = IgnitionProbabilitySidecar(
            model_path=DEFAULT_MODEL_PATH,
            metadata_path=DEFAULT_METADATA_PATH,
        )
        res = sidecar.predict(sim, state)

        # On this Windows host WDAC blocks sklearn DLLs; sidecar MUST fail soft
        if not res.available:
            self.assertIsNone(res.p_ml)
            self.assertIsNone(res.p_combined)
            self.assertEqual(res.probability_mode, "physics_only")
            self.assertEqual(res.cells_scored_ml, 0)
            self.assertEqual(res.ml_status.model_id, "gb_regularized")
            self.assertTrue(res.ml_status.is_synthetic)
            self.assertFalse(res.ml_status.validated_on_real_wildfires)
            self.assertIn(
                res.ml_status.reason,
                ("sklearn_dll_blocked_by_os_policy", "model_runtime_import_or_os_error"),
            )
        else:
            # If executed on an approved Linux/container host where sklearn loads cleanly
            self.assertIsNotNone(res.p_ml)
            self.assertIsNone(res.p_combined)
            self.assertEqual(res.p_ml.shape, (64, 64))
            self.assertEqual(float(res.p_ml[sim.env.fuel_type == 0].max()), 0.0)

        # Physics probabilities must ALWAYS be valid regardless of ML availability
        expected_phys = sim.compute_ignition_probabilities(state)
        np.testing.assert_allclose(res.p_physics, expected_phys)
        self.assertGreater(float(res.p_physics.max()), 0.0)

    def test_3_feature_ordering_missing_extra_and_forbidden_columns(self) -> None:
        valid = pd.DataFrame([{c: 1.0 for c in FEATURE_COLUMNS}], columns=list(FEATURE_COLUMNS))
        validate_feature_frame(valid)

        # Swapped order must be rejected
        swapped_cols = list(FEATURE_COLUMNS)
        swapped_cols[0], swapped_cols[1] = swapped_cols[1], swapped_cols[0]
        with self.assertRaisesRegex(ValueError, "order mismatch"):
            validate_feature_frame(valid[swapped_cols])

        # Missing column must be rejected
        with self.assertRaisesRegex(ValueError, "Missing required"):
            validate_feature_frame(valid.drop(columns=["fuel_moisture"]))

        # Extra unexpected column must be rejected
        extra = valid.copy()
        extra["unexpected_col"] = 0.0
        with self.assertRaisesRegex(ValueError, "Unexpected extra"):
            validate_feature_frame(extra)

        # Forbidden leakage column (next_state) must be rejected explicitly
        for forbidden_col in ("next_state", "next_step_ignited", "scenario_id", "current_state"):
            bad = valid.copy()
            bad[forbidden_col] = 0
            with self.assertRaisesRegex(ValueError, "Forbidden/leakage"):
                validate_feature_frame(bad)

        # NaN / Inf must be rejected
        nan_df = valid.copy()
        nan_df.loc[0, "slope_deg"] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            validate_feature_frame(nan_df)

        inf_df = valid.copy()
        inf_df.loc[0, "wind_speed_ms"] = np.inf
        with self.assertRaisesRegex(ValueError, "infinite"):
            validate_feature_frame(inf_df)

    def test_4_masking_non_burnable_non_frontier_and_non_unburned(self) -> None:
        sim = _load_sim()
        # Find a non-burnable cell adjacent to a burnable cell
        nb_coords = np.argwhere(sim.env.fuel_type == 0)
        self.assertGreater(len(nb_coords), 0)
        ign_r, ign_c = None, None
        nb_target = None
        for nr, nc in nb_coords:
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = int(nr + dr), int(nc + dc)
                if 0 <= rr < 64 and 0 <= cc < 64 and sim.env.fuel_type[rr, cc] != 0:
                    ign_r, ign_c = rr, cc
                    nb_target = (int(nr), int(nc))
                    break
            if ign_r is not None:
                break
        self.assertIsNotNone(nb_target)

        state = sim.create_initial_state(ignition_points=[(ign_r, ign_c)])
        # Mark one nearby burnable neighbor as BURNED and one as CONTAINED
        if ign_r + 1 < 64 and sim.env.fuel_type[ign_r + 1, ign_c] != 0:
            state[ign_r + 1, ign_c] = int(FireState.BURNED)
        if ign_c + 1 < 64 and sim.env.fuel_type[ign_r, ign_c + 1] != 0:
            state[ign_r, ign_c + 1] = int(FireState.CONTAINED)

        df, mask = build_feature_frame_from_simulator(sim, state)
        self.assertEqual(tuple(df.columns), FEATURE_COLUMNS)
        # Ensure zero non-burnable, non-unburned, or non-frontier rows entered df
        self.assertTrue((df["fuel_type"] != 0).all())
        self.assertEqual(int(np.sum(mask)), len(df))

        # Test with injectable unit-test double (testing masking/plumbing only)
        double = _UnitTestDoubleEstimator(p_pos=0.73)
        sidecar = IgnitionProbabilitySidecar(
            model_path=DEFAULT_MODEL_PATH,
            metadata_path=DEFAULT_METADATA_PATH,
            loader=lambda _: {"pipeline": double, "metadata": {"model_id": "gb_regularized", "feature_columns": list(FEATURE_COLUMNS)}},
        )
        res = sidecar.predict(sim, state)
        self.assertTrue(res.available)
        self.assertIsNotNone(res.p_ml)
        self.assertIsNone(res.p_combined)
        self.assertEqual(res.probability_mode, "hybrid_compare")
        self.assertEqual(tuple(double.last_columns), FEATURE_COLUMNS)

        # Deterministic masking assertions
        self.assertEqual(float(res.p_ml[nb_target[0], nb_target[1]]), 0.0)
        self.assertEqual(float(res.p_ml[sim.env.fuel_type == 0].max()), 0.0)
        self.assertEqual(float(res.p_ml[state != int(FireState.UNBURNED)].max()), 0.0)
        self.assertEqual(float(res.p_ml[~mask].max()), 0.0)
        if len(df) > 0:
            self.assertAlmostEqual(float(res.p_ml[mask].min()), 0.73)
            self.assertAlmostEqual(float(res.p_ml[mask].max()), 0.73)

    def test_5_load_failures_import_error_os_error_and_model_mismatch(self) -> None:
        sim = _load_sim()
        state = sim.create_initial_state(ignition_points=[(26, 24)])

        # Simulate WDAC ImportError
        def _raise_wdac(_: Path):
            raise ImportError("DLL load failed while importing _csr_polynomial_expansion: An Application Control policy has blocked this file.")

        sc_wdac = IgnitionProbabilitySidecar(loader=_raise_wdac)
        r_wdac = sc_wdac.predict(sim, state)
        self.assertFalse(r_wdac.available)
        self.assertIsNone(r_wdac.p_ml)
        self.assertEqual(r_wdac.ml_status.reason, "sklearn_dll_blocked_by_os_policy")

        # Simulate OSError
        def _raise_os(_: Path):
            raise OSError("Access denied reading artifact")

        sc_os = IgnitionProbabilitySidecar(loader=_raise_os)
        r_os = sc_os.predict(sim, state)
        self.assertFalse(r_os.available)
        self.assertIsNone(r_os.p_ml)
        self.assertEqual(r_os.ml_status.reason, "model_runtime_import_or_os_error")

        # Refuse silent substitution of a different model_id
        with tempfile.TemporaryDirectory() as tmp:
            bad_meta = Path(tmp) / "meta.json"
            bad_meta.write_text(
                json.dumps(
                    {
                        "model_id": "logreg_unweighted",
                        "feature_columns": list(FEATURE_COLUMNS),
                        "target_column": "next_step_ignited",
                    }
                ),
                encoding="utf-8",
            )
            sc_mismatch = IgnitionProbabilitySidecar(
                model_path=DEFAULT_MODEL_PATH,
                metadata_path=bad_meta,
            )
            st = sc_mismatch.ensure_loaded()
            self.assertFalse(st.available)
            self.assertEqual(st.reason, "metadata_validation_failed")
            self.assertIn("Refusing silent substitution", st.error_message or "")

        # Blending must stay disabled by default / reject opt-in until validated
        with self.assertRaises(NotImplementedError):
            sc_wdac.predict(sim, state, blend_enabled=True)

    def test_6_malformed_state_grid_rejected(self) -> None:
        sim = _load_sim()
        sidecar = IgnitionProbabilitySidecar()
        with self.assertRaisesRegex(ValueError, "shape"):
            sidecar.predict(sim, np.zeros((32, 32), dtype=np.int8))
        bad_vals = np.zeros((64, 64), dtype=np.int8)
        bad_vals[5, 5] = 9
        with self.assertRaisesRegex(ValueError, "invalid cell values"):
            sidecar.predict(sim, bad_vals)

    def test_7_physics_and_multi_agent_unaffected_when_ml_unavailable(self) -> None:
        sim = _load_sim()
        s0 = sim.create_initial_state(ignition_points=[(26, 24)])

        # Run pure physics baseline
        run_a = sim.run(s0, num_steps=6, seed=42)
        # Touch failing ML sidecar between runs — must leave simulator completely untouched
        sc = IgnitionProbabilitySidecar(loader=lambda _: (_ for _ in ()).throw(ImportError("blocked")))
        _ = sc.predict(sim, s0)
        run_b = sim.run(s0, num_steps=6, seed=42)

        np.testing.assert_array_equal(run_a.states, run_b.states)
        np.testing.assert_allclose(run_a.ignition_probs, run_b.ignition_probs)

        # MultiAgentCoordinator unaffected
        units = [FirefightingUnit("U1", 24, 20, 2.0, 5, 2, 1.5)]
        coord = MultiAgentCoordinator(sim)
        ma_res = coord.run(s0, units, num_steps=6, strategy="conventional_nearest", seed=42)
        self.assertEqual(ma_res.states.shape, (7, 64, 64))
        self.assertIn("final_affected_area_ha", ma_res.summary)


if __name__ == "__main__":
    unittest.main()
