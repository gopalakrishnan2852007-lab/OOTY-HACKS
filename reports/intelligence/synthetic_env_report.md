# FIRELINE AI — Autonomous Intelligence Report

> **Advisory Notice:** Advisory output only. Not an autonomous firefighting controller.

- **Dataset:** `data\synthetic\environment.csv` (`csv`)
- **Data Source Tag:** `synthetic`
- **Records × Columns:** `4096` × `15`
- **Primary Identified Task:** `fire_spread_forecasting` (confidence: `0.88`)
- **Selected Method:** `physics_informed_ca_simulation (synthetic approximation — unvalidated)`
- **Supervised ML Training Executed:** `False`

## 1. Data Quality Findings

- Missing cells: `0` across `0` column(s)
- Duplicate rows: `0`
- Invalid coordinate issues: `0`
- Grid simulation ready: `True`

**Quality Warnings:**
- 4 unrecognized column(s) preserved raw.

## 2. Detected Feature Mappings

| Canonical Field | Source Column | Confidence | Status | Unit Warning |
| --- | --- | ---: | --- | --- |
| `col` | `col` | 0.95 | `high_confidence` | — |
| `elevation_m` | `elevation_m` | 0.95 | `high_confidence` | — |
| `fuel_moisture` | `fuel_moisture` | 0.95 | `high_confidence` | — |
| `fuel_type` | `fuel_type` | 0.85 | `high_confidence` | — |
| `humidity_pct` | `humidity_pct` | 0.95 | `high_confidence` | — |
| `row` | `row` | 0.95 | `high_confidence` | — |
| `slope_deg` | `slope_deg` | 0.95 | `high_confidence` | — |
| `temperature_c` | `temperature_c` | 0.95 | `high_confidence` | — |
| `vegetation_density` | `vegetation_density` | 0.95 | `high_confidence` | — |
| `wind_direction_deg` | `wind_direction_deg` | 0.95 | `high_confidence` | — |
| `wind_speed_ms` | `wind_speed_ms` | 0.95 | `high_confidence` | — |

**Unrecognized columns (preserved raw):** `['x_m', 'y_m', 'wind_u_ms', 'wind_v_ms']`

## 3. Task Identification

- **Primary Task:** `fire_spread_forecasting` → strategy: `physics_informed_ca_simulation`
- **Supervised Learning Possible:** `False`
- **Target Label Confirmed:** `False`
- **Supported Tasks:** `['fire_spread_forecasting', 'spatial_fire_risk_estimation', 'resource_allocation', 'fire_containment_planning', 'dataset_quality_analysis']`
- **Unsupported Tasks:** `['ignition_prediction', 'fire_progression_analysis']`
- **Fallback Note:** No valid supervised target labels found; system will NOT fabricate labels or claim supervised training. Using non-supervised analytical/risk/simulation fallback.

## 4. Method Selection & Analytical Findings

- **Selected Method:** `physics_informed_ca_simulation (synthetic approximation — unvalidated)`
- **Rationale:** Dataset supplies a complete validated 2D environment grid; using the explicit, configurable cellular-automata simulator (synthetic approximation) plus relative environmental risk ranking.
- **scikit-learn Runtime:** `not_probed_training_disabled`
- **Relative Risk Index (heuristic, NOT calibrated probability):** mean=`0.5532`, p90=`0.7148`, factors=`['fuel_moisture', 'humidity_pct', 'wind_speed_ms', 'temperature_c', 'vegetation_density', 'slope_deg']`
- **CA Simulation Comparison (Synthetic Approx., unvalidated):** ignition=`[6, 63]` (edge=`True`), baseline=`30.0 ha` vs downwind firebreak=`24.0 ha` (diff: `6.0 ha` — **boundary clipped:** `3/9` barrier cells in bounds)

## 5. High-Risk Regions & Recommended Actions

| Region | Records | Mean Rel. Risk | P90 Rel. Risk |
| --- | ---: | ---: | ---: |
| `NE` | 1024 | 0.6746 | 0.7352 |
| `NW` | 1024 | 0.5624 | 0.727 |
| `SE` | 1024 | 0.4983 | 0.6239 |
| `SW` | 1024 | 0.4773 | 0.5703 |

**Recommended Actions:**
- Prioritize monitoring in region NE (highest mean relative risk index: 0.6746).
- Collect verified binary/discrete fire-outcome labels before attempting supervised ignition/spread training.
- Compare simulated downwind firebreak against baseline (simulated difference: 6.0 ha under synthetic approximation; firebreak clipped at grid boundary (3/9 cells)).

## 6. Resource Allocation

- Basis: `relative_regional_risk_share_only`
- Available teams provided: `6`

| Region | Mean Rel. Risk | Priority Share | Allocated Teams |
| --- | ---: | ---: | ---: |
| `NE` | 0.6746 | 0.3049 | 2 |
| `NW` | 0.5624 | 0.2542 | 2 |
| `SE` | 0.4983 | 0.2252 | 1 |
| `SW` | 0.4773 | 0.2157 | 1 |

- Note: Proportional heuristic allocation only; adjust for access roads, travel times, and safety zones.

## 7. Evaluation Metrics

- Not evaluated: `no_valid_binary_labels_for_evaluation`

## 8. Limitations & Uncertainty

- Decision-support recommendations only; requires human incident commander verification.
- No road network, travel time, water source, or real-time crew GPS data were provided.
- Simulated downwind firebreak was clipped by the grid boundary (3/9 requested cells stayed in bounds).
- Synthetic dataset input: results are NOT validated against real-world wildfires.
- Observed correlations and heuristic risk indices do NOT establish causal relationships.
- No supervised ML model was trained during this run; ML metrics are NOT reported.
