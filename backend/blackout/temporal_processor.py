"""Strictly causal temporal observation processor for BLACKOUT packet streams.

Core invariant (zero future leakage):
    At checkpoint cutoff step `T`, ONLY packets satisfying:
        scenario_id == S  AND  available_step <= T
    are exposed. `event_step` is ALWAYS preserved separately from `available_step`
    so delayed observations retain their true measurement time and recency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from backend.blackout.normalization import (
    normalize_thermal_packets,
    normalize_weather_packets,
)
from backend.blackout.schemas import AuditStats, SCENARIO_IDS


def _validate_and_dedup_packets(
    df: pd.DataFrame,
    *,
    stream_name: str,
) -> Tuple[pd.DataFrame, AuditStats]:
    """Validate event_step/available_step timestamps and deduplicate packet_ids."""
    required = {"scenario_id", "packet_id", "event_step", "available_step"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{stream_name} missing required temporal column(s): {missing}")

    work = df.copy()
    ev = pd.to_numeric(work["event_step"], errors="coerce").to_numpy(dtype=np.float64)
    av = pd.to_numeric(work["available_step"], errors="coerce").to_numpy(dtype=np.float64)

    bad_non_num = (~np.isfinite(ev)) | (~np.isfinite(av))
    bad_non_int = (~bad_non_num) & (((ev % 1) != 0) | ((av % 1) != 0))
    bad_neg = (~bad_non_num) & ((ev < 0) | (av < 0))
    bad_impossible_delay = (~bad_non_num) & (av < ev)
    invalid_ts = bad_non_num | bad_non_int | bad_neg | bad_impossible_delay

    valid_df = work.loc[~invalid_ts].copy()
    valid_df["event_step"] = valid_df["event_step"].astype(np.int64)
    valid_df["available_step"] = valid_df["available_step"].astype(np.int64)
    valid_df["arrival_delay_steps"] = (valid_df["available_step"] - valid_df["event_step"]).astype(np.int64)

    # Exact duplicate removal
    before_dedup = len(valid_df)
    dedup_exact = valid_df.drop_duplicates().copy()
    exact_dups_removed = before_dedup - len(dedup_exact)

    # Check for conflicting duplicate packet_ids (same packet_id, different payload)
    conflicting_pid_mask = dedup_exact.duplicated(subset=["packet_id"], keep=False)
    conflicting_pid_count = int(dedup_exact.loc[conflicting_pid_mask, "packet_id"].nunique())
    if conflicting_pid_count > 0:
        raise ValueError(
            f"{stream_name} contains {conflicting_pid_count} conflicting duplicate packet_id(s) "
            "with differing payloads."
        )

    delayed_cnt = int((dedup_exact["arrival_delay_steps"] > 0).sum())
    stats = AuditStats(
        stage=f"temporal_clean_{stream_name}",
        input_rows=len(df),
        output_rows=len(dedup_exact),
        counts={
            "invalid_non_numeric_ts": int(bad_non_num.sum()),
            "invalid_non_integer_ts": int(bad_non_int.sum()),
            "invalid_negative_ts": int(bad_neg.sum()),
            "invalid_negative_delay": int(bad_impossible_delay.sum()),
            "invalid_total_rejected": int(invalid_ts.sum()),
            "exact_duplicates_removed": int(exact_dups_removed),
            "conflicting_packet_ids": conflicting_pid_count,
            "realtime_packets": int((dedup_exact["arrival_delay_steps"] == 0).sum()),
            "delayed_packets": delayed_cnt,
            "max_delay_steps": int(dedup_exact["arrival_delay_steps"].max()) if len(dedup_exact) else 0,
        },
        notes=[
            "event_step preserved strictly separate from available_step.",
            "arrival_delay_steps = available_step - event_step.",
        ],
    )
    return dedup_exact.reset_index(drop=True), stats


@dataclass
class CausalSnapshot:
    """Strictly causal view of thermal & weather packets at (scenario_id, cutoff_step)."""

    scenario_id: str
    cutoff_step: int
    thermal_packets: pd.DataFrame
    weather_packets: pd.DataFrame
    thermal_excluded_future_count: int
    weather_excluded_future_count: int
    thermal_delayed_included_count: int
    weather_delayed_included_count: int

    def assert_zero_leakage(self) -> None:
        """Hard runtime invariant: no packet with available_step > cutoff_step or event_step > cutoff_step."""
        if len(self.thermal_packets) > 0:
            if (self.thermal_packets["available_step"] > self.cutoff_step).any():
                raise AssertionError("CAUSAL LEAK in thermal_packets: available_step > cutoff_step")
            if (self.thermal_packets["event_step"] > self.cutoff_step).any():
                raise AssertionError("CAUSAL LEAK in thermal_packets: event_step > cutoff_step")
        if len(self.weather_packets) > 0:
            if (self.weather_packets["available_step"] > self.cutoff_step).any():
                raise AssertionError("CAUSAL LEAK in weather_packets: available_step > cutoff_step")
            if (self.weather_packets["event_step"] > self.cutoff_step).any():
                raise AssertionError("CAUSAL LEAK in weather_packets: event_step > cutoff_step")

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "cutoff_step": int(self.cutoff_step),
            "thermal_rows_exposed": int(len(self.thermal_packets)),
            "thermal_rows_valid": int(self.thermal_packets["is_valid_thermal"].sum()) if len(self.thermal_packets) else 0,
            "thermal_delayed_included": int(self.thermal_delayed_included_count),
            "thermal_excluded_future": int(self.thermal_excluded_future_count),
            "thermal_unique_cells_valid": (
                int(self.thermal_packets.loc[self.thermal_packets["is_valid_thermal"], "cell_id"].nunique())
                if len(self.thermal_packets)
                else 0
            ),
            "weather_rows_exposed": int(len(self.weather_packets)),
            "weather_rows_valid_vector": (
                int(self.weather_packets["is_valid_wind_vector"].sum()) if len(self.weather_packets) else 0
            ),
            "weather_delayed_included": int(self.weather_delayed_included_count),
            "weather_excluded_future": int(self.weather_excluded_future_count),
        }


class TemporalObservationProcessor:
    """Ingests, validates, deduplicates, normalizes, and causally slices BLACKOUT packets."""

    def __init__(
        self,
        thermal_raw: pd.DataFrame,
        weather_raw: pd.DataFrame,
    ) -> None:
        t_clean, self.thermal_temporal_stats = _validate_and_dedup_packets(
            thermal_raw, stream_name="thermal_packets"
        )
        w_clean, self.weather_temporal_stats = _validate_and_dedup_packets(
            weather_raw, stream_name="weather_packets"
        )
        self.thermal_df, self.thermal_norm_stats = normalize_thermal_packets(t_clean)
        self.weather_df, self.weather_norm_stats = normalize_weather_packets(w_clean)

        self.scenarios: Tuple[str, ...] = tuple(
            sorted(
                set(self.thermal_df["scenario_id"].astype(str).unique())
                | set(self.weather_df["scenario_id"].astype(str).unique())
            )
        )

    def get_snapshot(self, scenario_id: str, cutoff_step: int) -> CausalSnapshot:
        """Return strictly causal snapshot containing ONLY packets with available_step <= cutoff_step."""
        if scenario_id not in self.scenarios:
            raise ValueError(
                f"Unknown scenario_id {scenario_id!r}. Available: {self.scenarios}"
            )
        if isinstance(cutoff_step, bool) or int(cutoff_step) < 0:
            raise ValueError(f"cutoff_step must be a non-negative integer, got {cutoff_step!r}")
        T = int(cutoff_step)

        t_scen = self.thermal_df[self.thermal_df["scenario_id"] == scenario_id]
        w_scen = self.weather_df[self.weather_df["scenario_id"] == scenario_id]

        t_avail = t_scen[t_scen["available_step"] <= T].copy()
        w_avail = w_scen[w_scen["available_step"] <= T].copy()

        # Add explicit packet age relative to cutoff T (using true measurement event_step!)
        t_avail["obs_age_steps"] = (T - t_avail["event_step"]).astype(np.int64)
        w_avail["obs_age_steps"] = (T - w_avail["event_step"]).astype(np.int64)

        snap = CausalSnapshot(
            scenario_id=scenario_id,
            cutoff_step=T,
            thermal_packets=t_avail.reset_index(drop=True),
            weather_packets=w_avail.reset_index(drop=True),
            thermal_excluded_future_count=int(len(t_scen) - len(t_avail)),
            weather_excluded_future_count=int(len(w_scen) - len(w_avail)),
            thermal_delayed_included_count=int((t_avail["arrival_delay_steps"] > 0).sum()),
            weather_delayed_included_count=int((w_avail["arrival_delay_steps"] > 0).sum()),
        )
        snap.assert_zero_leakage()
        return snap

    def audit_all_checkpoints(
        self,
        checkpoint_steps: Tuple[int, ...] = (18, 30, 42, 54, 66),
        scenarios: Tuple[str, ...] = SCENARIO_IDS,
    ) -> List[Dict[str, Any]]:
        """Run strict causal audit across every (scenario_id, cutoff_step) checkpoint."""
        out: List[Dict[str, Any]] = []
        for sid in scenarios:
            for T in checkpoint_steps:
                snap = self.get_snapshot(sid, T)
                out.append(snap.summary_dict())
        return out
