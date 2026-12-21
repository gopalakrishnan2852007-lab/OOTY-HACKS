# FIRELINE AI — Autonomous Intelligence Report

> **Advisory Notice:** Advisory output only. Not an autonomous firefighting controller.

- **Dataset:** `data\synthetic\fire_training.csv` (`csv`)
- **Data Source Tag:** `synthetic`
- **Records × Columns:** `30965` × `28`
- **Primary Identified Task:** `fire_spread_forecasting` (confidence: `0.72`)
- **Selected Method:** `pure_numpy_risk_index_and_kmeans`
- **Supervised ML Training Executed:** `False`

## 1. Data Quality Findings

- Missing cells: `0` across `0` column(s)
- Duplicate rows: `0`
- Invalid coordinate issues: `0`
- Grid simulation ready: `False`

**Quality Warnings:**
- Grid contains 26894 repeated (row, col) pairs (multi-timestep or duplicate rows); direct single-grid CA simulation skipped.
- 3 ambiguous schema mapping(s) detected.
- 13 unrecognized column(s) preserved raw.

## 2. Detected Feature Mappings

| Canonical Field | Source Column | Confidence | Status | Unit Warning |
| --- | --- | ---: | --- | --- |
| `col` | `col` | 0.95 | `high_confidence` | — |
| `elevation_m` | `elevation_m` | 0.95 | `high_confidence` | — |
| `fire_occurrence` | `next_step_ignited` | 0.80 | `ambiguous` | — |
| `fire_status` | `current_state` | 0.85 | `high_confidence` | — |
| `fuel_moisture` | `fuel_moisture` | 0.95 | `high_confidence` | — |
| `fuel_type` | `fuel_type` | 0.85 | `high_confidence` | — |
| `humidity_pct` | `humidity_pct` | 0.95 | `high_confidence` | — |
| `row` | `row` | 0.95 | `high_confidence` | — |
| `scenario_id` | `scenario_id` | 0.75 | `ambiguous` | — |
| `slope_deg` | `slope_deg` | 0.95 | `high_confidence` | — |
| `temperature_c` | `temperature_c` | 0.95 | `high_confidence` | — |
| `timestep` | `timestep` | 0.95 | `ambiguous` | — |
| `vegetation_density` | `vegetation_density` | 0.95 | `high_confidence` | — |
| `wind_direction_deg` | `wind_direction_deg` | 0.95 | `high_confidence` | — |
| `wind_speed_ms` | `wind_speed_ms` | 0.95 | `high_confidence` | — |

**Unrecognized columns (preserved raw):** `['time_minutes', 'x_m', 'y_m', 'wind_u_ms', 'wind_v_ms', 'burning_neighbors_count', 'burning_cardinal_count', 'burning_diagonal_count', 'burned_neighbors_count', 'contained_neighbors_count', 'max_uphill_burning_slope', 'max_downwind_alignment', 'next_state']`

## 3. Task Identification

- **Primary Task:** `fire_spread_forecasting` → strategy: `temporal_spread_modeling`
- **Supervised Learning Possible:** `True`
- **Target Label Confirmed:** `False`
- **Supported Tasks:** `['ignition_prediction', 'fire_spread_forecasting', 'spatial_fire_risk_estimation', 'fire_progression_analysis', 'resource_allocation', 'dataset_quality_analysis']`
- **Unsupported Tasks:** `['fire_containment_planning']`
**Target Column Ambiguities:**
- `fire_occurrence` (multiple_competing_columns): `[{'source_column': 'next_step_ignited', 'confidence': 0.8}, {'source_column': 'next_state', 'confidence': 0.7}]`
- **Fallback Note:** Target column has competing/ambiguous schema candidates; do NOT train until explicitly confirmed via --schema-mapping.

## 4. Method Selection & Analytical Findings

- **Selected Method:** `pure_numpy_risk_index_and_kmeans`
- **Rationale:** Supervised labels are valid, but full ML training is intentionally deferred until the scikit-learn environment restriction is resolved. Running transparent pure-NumPy risk estimation, unsupervised k-means grouping, and statistical baseline.
- **scikit-learn Runtime:** `blocked_or_unavailable`
- **Relative Risk Index (heuristic, NOT calibrated probability):** mean=`0.562`, p90=`0.7355`, factors=`['fuel_moisture', 'humidity_pct', 'wind_speed_ms', 'temperature_c', 'vegetation_density', 'slope_deg']`

## 5. High-Risk Regions & Recommended Actions

| Region | Records | Mean Rel. Risk | P90 Rel. Risk |
| --- | ---: | ---: | ---: |
| `SW` | 7327 | 0.5998 | 0.7775 |
| `NW` | 7436 | 0.5634 | 0.7253 |
| `SE` | 8191 | 0.553 | 0.6982 |
| `NE` | 8011 | 0.5354 | 0.6885 |

**Recommended Actions:**
- Review ambiguous schema mappings and unit warnings before running predictive training or operational decisions.
- Prioritize monitoring in region SW (highest mean relative risk index: 0.5998).
- Review 13507 pooled front/positive records across 12 scenario(s) and 24 timestep(s) individually (not a single active fire front).
- Confirm the target column explicitly via --schema-mapping before training because competing candidate labels were detected.

## 6. Resource Allocation

- Basis: `relative_regional_risk_share_only`

| Region | Mean Rel. Risk | Priority Share |
| --- | ---: | ---: |
| `SW` | 0.5998 | 0.2664 |
| `NW` | 0.5634 | 0.2502 |
| `SE` | 0.553 | 0.2456 |
| `NE` | 0.5354 | 0.2378 |

- Note: Supply --available-teams <N> to compute integer team counts. No travel times or logistics assumed.

## 7. Evaluation Metrics

- **Evaluation Type:** `heuristic_relative_risk_index_vs_observed_label_NOT_trained_ML_or_calibrated_probability`
- **Evaluation Subset:** `active_frontier_only (current_state == 0 and burning_neighbors_count > 0)` (`13507` / `30965` rows)
- **Note:** Heuristic relative risk index [0..1] is NOT a calibrated probability or trained ML prediction.

| Metric | Heuristic Index (thr=0.5) | Always-Negative Baseline |
| --- | ---: | ---: |
| Accuracy | 0.3907 | 0.6842 |
| Balanced Accuracy | 0.5463 | 0.5 |
| Precision | 0.3379 | 0.0 |
| Recall | 0.9688 | 0.0 |
| F1 | 0.5011 | 0.0 |
| PR-AUC (Average Precision) | 0.478164 | 0.3158 (prevalence) |
| ROC-AUC | 0.678562 | 0.5 (chance) |

## 8. Limitations & Uncertainty

- Decision-support recommendations only; requires human incident commander verification.
- No road network, travel time, water source, or real-time crew GPS data were provided.
- Synthetic dataset input: results are NOT validated against real-world wildfires.
- Observed correlations and heuristic risk indices do NOT establish causal relationships.
- No supervised ML model was trained during this run; ML metrics are NOT reported.
