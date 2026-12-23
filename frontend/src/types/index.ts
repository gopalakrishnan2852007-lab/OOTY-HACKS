export type PageId =
  | 'overview'
  | 'simulation'
  | 'prediction'
  | 'units'
  | 'performance'
  | 'dataset'
  | 'blackout';

export type DataMode = 'demo' | 'live';

/**
 * Explicit provenance tag attached to every data payload rendered in the UI.
 * Prevents live mode from silently masquerading as demo data or vice versa.
 */
export type DataSourceTag = 'demo' | 'live' | 'uploaded' | 'unavailable';

export type ConnectionState =
  | 'demo'
  | 'connecting'
  | 'connected'
  | 'disconnected';

export type RealEndpointKey =
  | 'health'
  | 'capabilities'
  | 'datasets'
  | 'datasetUpload'
  | 'analyze'
  | 'simulate'
  | 'simulationStatus'
  | 'simulationResult'
  | 'simulationWs'
  | 'blackoutSummary'
  | 'blackoutCheckpoint'
  | 'blackoutRun'
  | 'blackoutRunStatus';

export interface BackendErrorInfo {
  code:
    | 'NOT_CONFIGURED'
    | 'NETWORK_ERROR'
    | 'TIMEOUT'
    | 'HTTP_ERROR'
    | 'VALIDATION_ERROR'
    | 'SIMULATION_FAILED'
    | 'SIMULATION_TIMED_OUT'
    | 'WS_ERROR'
    | 'INVALID_RESPONSE';
  message: string;
  endpointKey?: RealEndpointKey;
  status?: number;
  details?: Record<string, unknown>;
  timestamp: string;
}

export interface BackendConnectionConfig {
  mode: DataMode;
  baseUrl: string;
  wsBaseUrl: string;
  timeoutMs: number;
}

export interface BackendStatusSnapshot {
  mode: DataMode;
  connectionState: ConnectionState;
  lastCheckedAt: string | null;
  lastError: BackendErrorInfo | null;
  configuredEndpointCount: number;
  totalEndpointCount: number;
  health?: ApiHealthResponse | null;
  capabilities?: ApiCapabilitiesResponse | null;
}

export interface ProviderResult<T> {
  source: DataSourceTag;
  data: T | null;
  error: BackendErrorInfo | null;
}

// =============================================================================
// Real FastAPI Backend Contract Types
// =============================================================================

export interface ApiComponentStatus {
  available: boolean;
  status: string;
  details: Record<string, unknown>;
}

export interface ApiHealthResponse {
  status: 'ok' | 'degraded';
  service: string;
  version: string;
  simulator: ApiComponentStatus;
  ml_model: ApiComponentStatus;
  intelligence: ApiComponentStatus;
  validated_on_real_wildfires: boolean;
}

export interface ApiEndpointDescriptor {
  method: string;
  path: string;
  purpose: string;
}

export interface ApiCapabilitiesResponse {
  service: string;
  version: string;
  grid: {
    rows: number;
    cols: number;
    cell_size_m: number;
    timestep_minutes: number;
  };
  supported_input_formats: string[];
  implemented_endpoints: ApiEndpointDescriptor[];
  planned_endpoints: ApiEndpointDescriptor[];
  available_simulation_strategies: string[];
  ml_status: Record<string, unknown>;
  limitations: string[];
}

export interface ApiAnalyzeRequest {
  dataset_ref: string;
  data_source: 'synthetic' | 'official';
  schema_mapping_ref?: string | null;
  available_teams?: number | null;
}

export interface ApiDetectedMapping {
  canonical_field: string;
  source_column: string | null;
  confidence: number | null;
  status: string | null;
  unit_warning: string | null;
}

export interface ApiAnalyzeResponse {
  status: 'completed';
  dataset_ref: string;
  data_source: 'synthetic' | 'official';
  record_count: number;
  column_count: number;
  file_type: string;
  primary_task: string | null;
  task_confidence: number | null;
  recommended_strategy: string | null;
  supervised_learning_possible: boolean;
  target_label_confirmed: boolean;
  selected_method: string | null;
  ml_training_executed: boolean;
  quality_summary: {
    missing_cells_total?: number;
    missing_columns_count?: number;
    duplicate_rows?: number;
    invalid_coordinate_issues?: number;
    grid_simulation_ready?: boolean;
    [key: string]: unknown;
  };
  detected_mappings: ApiDetectedMapping[];
  target_ambiguities: Array<Record<string, unknown>>;
  risk_regions: Array<Record<string, unknown>>;
  resource_allocation: Record<string, unknown>;
  recommended_actions: string[];
  evaluation_summary: Record<string, unknown> | null;
  warnings: string[];
  limitations: string[];
  disclaimer: string;
}

export interface ApiMlReadiness {
  artifact_present: boolean;
  runtime_loadable: boolean;
  available: boolean;
  status: string;
  model_id?: string | null;
  reason?: string | null;
  is_synthetic?: boolean | null;
  validated_on_real_wildfires: boolean;
}

export interface ApiDatasetUploadResponse {
  upload_id: string;
  original_filename: string;
  file_type: string;
  size_bytes: number;
  data_source: 'synthetic' | 'official';
  dataset_ref: string;
  environment_ref: string | null;
  grid_simulation_ready: boolean;
  grid_shape: [number, number] | null;
  missing_required_fields: string[];
  validation_errors: string[];
  warnings: string[];
  created_at_utc: string;
  analysis: ApiAnalyzeResponse | null;
  ml_readiness: ApiMlReadiness;
}

export interface ApiDatasetListEntry {
  dataset_ref: string;
  environment_ref: string | null;
  data_source: 'synthetic' | 'official';
  grid_simulation_ready: boolean;
  origin: 'builtin' | 'uploaded';
  upload_id?: string;
  original_filename?: string;
  file_type?: string;
  created_at_utc?: string;
}

export interface ApiDatasetListResponse {
  builtins: ApiDatasetListEntry[];
  uploads: ApiDatasetListEntry[];
}

export interface ApiUnitSpec {
  unit_id: string;
  row: number;
  col: number;
  speed_cells_per_step: number;
  suppression_capacity: number;
  cooldown_steps: number;
  operating_range_cells: number;
}

export interface ApiSimulationRequest {
  environment_ref: string;
  data_source: 'synthetic' | 'official';
  ignition_points: Array<[number, number]>;
  initial_contained?: Array<[number, number]>;
  units: ApiUnitSpec[];
  strategy: string;
  num_steps: number;
  seed: number;
  timeout_seconds?: number;
}

export type ApiJobStatus = 'queued' | 'running' | 'completed' | 'failed' | 'timed_out';

export interface ApiSimulationStatusResponse {
  simulation_id: string;
  status: ApiJobStatus;
  strategy: string;
  environment_ref: string;
  data_source: string;
  current_step: number;
  total_steps: number;
  progress_pct: number;
  seed: number;
  timeout_seconds: number;
  created_at_utc: string;
  started_at_utc: string | null;
  completed_at_utc: string | null;
  duration_ms: number | null;
  error: { error_code?: string; message?: string } | null;
}

export interface ApiSimulationAcceptedResponse extends ApiSimulationStatusResponse {
  status_url: string;
  result_url: string;
}

export interface ApiUnitStatistic {
  unit_id: string;
  final_row: number;
  final_col: number;
  base_position: [number, number] | null;
  status: string;
  suppression_capacity: number;
  remaining_capacity: number;
  cells_suppressed: number;
  travel_distance_cells: number;
  travel_distance_m: number;
  cooldown_remaining: number;
}

export interface ApiSimulationResultResponse {
  simulation_id: string;
  status: 'completed';
  metadata: {
    strategy_requested: string;
    environment_ref: string;
    data_source: string;
    is_synthetic: boolean;
    validated_on_real_wildfires: boolean;
    ml_model_used: boolean;
    ml_status?: {
      available: boolean;
      status: string;
      model_id?: string | null;
      configured_model_id?: string | null;
      is_synthetic?: boolean;
      validated_on_real_wildfires?: boolean;
      reason?: string | null;
      error_type?: string | null;
      probability_mode?: string;
      p_combined_enabled?: boolean;
    };
    metric_classification: string;
    grid: {
      rows: number;
      cols: number;
      cell_size_m: number;
      timestep_minutes: number;
    };
    num_steps: number;
    seed: number;
    ignition_points: Array<[number, number]>;
    initial_contained: Array<[number, number]>;
    duration_ms?: number;
  };
  final_grid_state: number[][];
  final_state_encoding: string;
  affected_area_ha: number;
  containment_info: {
    contained_cells: number;
    total_cells_suppressed: number;
    containment_time_step: number | null;
    containment_time_minutes: number | null;
    action_type_counts: Record<string, number>;
  };
  unit_statistics: ApiUnitStatistic[];
  simulation_metrics: {
    final_unburned_cells: number;
    final_burning_cells: number;
    final_burned_cells: number;
    final_contained_cells: number;
    final_affected_area_ha: number;
    total_travel_distance_cells: number;
    total_travel_distance_m: number;
    target_reassignments: number;
    zero_action_steps: number;
    fallback_steps: number;
  };
  step_count_executed: number;
  heuristic_notes: string[];
  disclaimer: string;
}

// WebSocket Contract Types (WS /ws/simulation/{simulation_id})
export interface WsEnvelopeBase {
  simulation_id: string;
  seq: number;
  timestep: number;
  time_minutes: number;
  timestamp_utc: string;
}

export interface WsInitialStatePayload {
  rows: number;
  cols: number;
  cell_size_m: number;
  encoding: string;
  burning_cells: Array<[number, number]>;
  contained_cells: Array<[number, number]>;
  non_burnable_cells_count: number;
  units: Array<{
    unit_id: string;
    row: number;
    col: number;
    status: string;
    remaining_capacity: number;
  }>;
}

export interface WsGridDeltaPayload {
  changes: Array<[number, number, number, number]>; // [row, col, prev, new]
  change_tuple_schema: string[];
  summary: {
    burning: number;
    burned: number;
    contained: number;
    affected_area_ha: number;
  };
}

export interface WsFrontPredictionCell {
  row: number;
  col: number;
  p_physics: number;
  p_ml: number | null;
  p_combined: number | null;
}

export interface WsFrontPredictionPayload {
  probability_mode: 'physics_only' | 'hybrid_compare' | string;
  model_id: string | null;
  ml_available?: boolean;
  ml_status?: string | null;
  ml_reason?: string | null;
  cells_scored_ml?: number;
  is_synthetic: boolean;
  top_k: number;
  cells: WsFrontPredictionCell[];
}

export interface WsUnitMoveItem {
  unit_id: string;
  from: [number, number];
  to: [number, number];
  step_dist_cells: number;
  assigned_target: [number, number] | null;
  assigned_role: string | null;
  assigned_reason: string | null;
}

export interface WsUnitStatusItem {
  unit_id: string;
  prev_status: string;
  new_status: string;
  remaining_capacity: number;
  cooldown_remaining: number;
}

export interface WsCompletedPayload {
  summary_ref: string;
  containment_time_step: number | null;
  final_affected_area_ha: number;
  total_events_emitted: number;
}

export interface WsErrorPayload {
  error_code: string;
  message: string;
  recoverable: boolean;
}

export type WsSimulationEvent =
  | (WsEnvelopeBase & { type: 'initial_state'; payload: WsInitialStatePayload })
  | (WsEnvelopeBase & { type: 'grid_delta'; payload: WsGridDeltaPayload })
  | (WsEnvelopeBase & { type: 'front_prediction'; payload: WsFrontPredictionPayload })
  | (WsEnvelopeBase & { type: 'unit_move'; payload: { moves: WsUnitMoveItem[] } })
  | (WsEnvelopeBase & { type: 'unit_status'; payload: { changes: WsUnitStatusItem[] } })
  | (WsEnvelopeBase & { type: 'simulation_completed'; payload: WsCompletedPayload })
  | (WsEnvelopeBase & { type: 'simulation_error'; payload: WsErrorPayload });

// Live UI State Snapshot
export interface LiveRunParams {
  environmentRef: string;
  dataSource: 'synthetic' | 'official';
  strategy: string;
  ignitionPoints: Array<[number, number]>;
  numSteps: number;
  seed: number;
  units: ApiUnitSpec[];
}

export interface LiveTrajectoryStep {
  step: number;
  timeLabel: string;
  timeMinutes: number;
  burning: number;
  burned: number;
  contained: number;
  affectedAreaHa: number;
}

export interface LiveSimulationState {
  simulationId: string | null;
  jobStatus: ApiJobStatus | 'idle' | 'submitting';
  wsStatus: 'idle' | 'connecting' | 'open' | 'closed' | 'error';
  wsDeliveryMode: 'post_run_replay_stream';
  strategy: string | null;
  seed: number | null;
  environmentRef: string | null;
  currentStep: number;
  totalSteps: number;
  progressPct: number | null; // Strictly from backend /status or null when unavailable
  nonBurnableCount: number | null;
  eventsReceived: number;
  eventsReplayedAfterCompletion: number;
  lastSeq: number;
  frames: SimulationFrame[];
  trajectory: LiveTrajectoryStep[];
  latestFrontCells: WsFrontPredictionCell[];
  frontProbabilityMode: string | null;
  frontIsSynthetic: boolean;
  events: SimulationEvent[];
  result: ApiSimulationResultResponse | null;
  gridMatchesResult: boolean | null;
  error: BackendErrorInfo | null;
  comparisonRuns: Record<string, ApiSimulationResultResponse>;
  comparisonTrajectories: Record<string, LiveTrajectoryStep[]>;
  isSubmitting: boolean;
  isComparing: boolean;
}

// =============================================================================
// Shared UI / Demo Visualization Types
// =============================================================================

/**
 * Cell states matching the FIRELINE backend specification:
 * 0 = Unburned
 * 1 = Burning
 * 2 = Burned
 * 3 = Contained
 */
export type CellState = 0 | 1 | 2 | 3;

export const GRID_SIZE = 64;
export const TOTAL_CELLS = GRID_SIZE * GRID_SIZE; // 4096
export const CELL_SIZE_METRES = 100;
export const INTERVAL_MINUTES = 10;

export type FuelType =
  | 'Shola Grass'
  | 'Eucalyptus'
  | 'Pine Stand'
  | 'Scrubland'
  | 'Wetland'
  | 'Bare Rock';

export interface EnvironmentCell {
  row: number;
  col: number;
  elevationM: number;
  slopeDeg: number;
  fuelType: FuelType;
  fuelDensity: number; // 0..1
  moisturePct: number; // 0..100
  windExposure: number; // 0..1
  /** Heuristic Risk Index (0..1). Not a trained ML output unless backend explicitly confirms trained_ml. */
  heuristicRiskIndex: number;
}

export interface AmbientConditions {
  temperatureC: number;
  humidityPct: number;
  windSpeedKmh: number;
  windDirectionDeg: number;
  windDirectionLabel: string;
  fuelMoistureIndex: number;
  elevationRangeM: [number, number];
  sectorName: string;
  statusLabel: string;
  observedAt: string;
  dataSourceNote: string;
  source?: DataSourceTag;
}

export type UnitStatus = 'Available' | 'Moving' | 'Fighting' | 'Cooldown' | 'Returning';

export interface GridPosition {
  row: number;
  col: number;
}

export interface UnitMovementRecord {
  timestep: number;
  timeLabel?: string;
  row: number;
  col: number;
  action?: string;
}

export interface FirefightingUnit {
  id: string;
  callsign: string;
  type: 'Ground Crew' | 'Tanker Truck' | 'Air Tanker' | 'Line Bulldozer' | 'Simulation Unit';
  position: GridPosition;
  destination: GridPosition | null;
  assignedTarget?: GridPosition | null;
  assignedTargetLabel?: string | null;
  assignedRole?: string | null;
  assignedReason?: string | null;
  suppressionAction?: string | null;
  suppressionRate?: string | null;
  movementHistory?: UnitMovementRecord[];
  status: UnitStatus;
  capacityPct: number; // 0..100
  maxCapacityL: number;
  remainingCapacityUnits?: number;
  maxCapacityUnits?: number;
  cooldownRemaining?: number;
  cellsSuppressed?: number;
  distanceTravelledKm: number;
  distanceTravelledCells?: number;
  etaMinutes: number | null;
  sector: string;
  notes: string;
}

export interface SimulationEvent {
  id: string;
  step: number;
  timeLabel: string;
  severity: 'info' | 'warning' | 'critical' | 'resolved';
  message: string;
  location?: GridPosition;
}

export interface SimulationFrame {
  step: number;
  timestep: number;
  timeLabel: string; // e.g. T+00:00
  elapsedMinutes: number;
  seed: number | string;
  gridWidth: number;
  gridHeight: number;
  cellSizeMetres: number;
  scenarioId: string;
  scenarioName: string;
  source: DataSourceTag;
  cells: Uint8Array;
  counts: {
    unburned: number;
    burning: number;
    burned: number;
    contained: number;
  };
  units: FirefightingUnit[];
  events: SimulationEvent[];
}

export interface SimulationScenario {
  id: string;
  name: string;
  description: string;
  seed: number | string;
  gridWidth: number;
  gridHeight: number;
  cellSizeMetres: number;
  intervalMinutes: number;
  windSummary: string;
  ignitionOrigin: GridPosition;
  source: DataSourceTag;
  totalSteps: number;
  frames: SimulationFrame[];
}

export type SimulationStatus = 'idle' | 'running' | 'paused' | 'completed';

export interface RiskFactorItem {
  factor: string;
  weightPct: number;
  summary: string;
}

export interface InterceptionLocation {
  id: string;
  row: number;
  col: number;
  priority: 'High' | 'Medium' | 'Low';
  recommendedAction: string;
  rationale: string;
  sourceLabel?: string;
}

export interface PredictedFireFrontPoint {
  id: string;
  row: number;
  col: number;
  leadTimeMinutes: number;
  sector: string;
  intensityIndex?: number; // 0..1 physics or heuristic probability
  pPhysics?: number;
  pMl?: number | null;
  pCombined?: number | null;
}

export interface PredictionPayload {
  source: DataSourceTag;
  modelType: 'heuristic' | 'physics_only' | 'trained_ml' | 'unavailable';
  modelName: string;
  note: string;
  timestep: number | null;
  scenarioId: string | null;
  scores?: Float32Array | number[] | null;
  factors: RiskFactorItem[];
  interceptionLocations: InterceptionLocation[];
  predictedFireFront: PredictedFireFrontPoint[];
  mlAvailableInLiveSim?: boolean;
}

export interface PerformanceStrategyPoint {
  step: number;
  timeLabel: string;
  uncontrolledBurnedHa: number;
  conventionalBurnedHa: number;
  firelineBurnedHa: number;
  uncontrolledActiveCells: number;
  conventionalActiveCells: number;
  firelineActiveCells: number;
}

export interface StrategySummary {
  id: 'uncontrolled' | 'conventional' | 'fireline';
  name: string;
  shortLabel: string;
  burnedAreaHa: number;
  burnedFractionPct: number;
  activeBurningFinalCells: number;
  containedCells: number;
  containmentTimeMin: number | null;
  containmentRatePct: number;
  resourceConsumptionKL: number;
  unitTravelDistanceKm: number;
  meanResponseTimeMin: number | null;
  suppressionEvents: number;
  description: string;
}

export interface PerformancePayload {
  source: DataSourceTag;
  scenarioId: string | null;
  seed: number | string | null;
  note: string;
  series: PerformanceStrategyPoint[];
  summaries: StrategySummary[];
}

export type DatasetRow = Record<string, unknown>;

export interface DatasetColumnMeta {
  name: string;
  dataType: string;
  missingCount: number;
  uniqueNote?: string;
  role?: 'Feature' | 'Metadata' | 'Target Label' | 'Unknown' | string;
  confidence?: number | null;
  status?: string | null;
  description?: string;
}

export interface SchemaAmbiguityWarning {
  id: string;
  severity: 'info' | 'warning';
  column?: string;
  message: string;
}

export interface DatasetAnalysisReport {
  identifiedTask: string;
  selectedMethod: string;
  reportStatus:
    | 'Not started'
    | 'Pending backend'
    | 'Draft (demo context)'
    | 'Completed'
    | 'Unavailable';
  ambiguityWarnings: SchemaAmbiguityWarning[];
}

export interface DatasetMetadata {
  datasetName: string;
  totalRecords: number;
  featureCount: number;
  scenarioCount: number | null;
  positiveLabels: number | null;
  negativeLabels: number | null;
  missingValues: number;
  duplicateRecords: number | null;
  gridSize: string | null;
  totalCells: number | null;
  modelStatus: string;
  schemaNote: string;
  source?: DataSourceTag;
  columns: DatasetColumnMeta[];
  analysisReport: DatasetAnalysisReport;
  liveAnalysis?: ApiAnalyzeResponse | null;
}

export interface NotificationItem {
  id: string;
  title: string;
  detail: string;
  timeLabel: string;
  severity: 'info' | 'warning' | 'critical';
  read: boolean;
}

// =============================================================================
// BLACKOUT Command Center Types
// =============================================================================

export type BlackoutScenarioId = 'CAL01' | 'BLIND01' | 'BLIND02';
export type BlackoutCheckpoint = 18 | 30 | 42 | 54 | 66;
export type BlackoutLayerMode =
  | 'p_burning_now'
  | 'p_affected_now'
  | 'p_new_affected_30m'
  | 'p_new_affected_60m'
  | 'uncertainty_30m'
  | 'uncertainty_60m';

export type BlackoutStrategyId =
  | 'no_intervention'
  | 'conventional_nearest'
  | 'probability_greedy'
  | 'uncertainty_aware'
  | 'robust_ensemble';

export interface BlackoutCellForecast {
  row: number;
  col: number;
  p_burning_now: number;
  p_affected_now: number;
  p_new_affected_30m: number;
  p_new_affected_60m: number;
  uncertainty_30m: number;
  uncertainty_60m: number;
  burnable: boolean;
  model_id: string;
  provenance: string;
}

export interface BlackoutUnitSpec {
  unit_id: string;
  start_row: number;
  start_col: number;
  speed_m_per_min: number;
  speed_cells_per_step: number;
  suppression_capacity: number;
  cooldown_min: number;
  cooldown_steps: number;
}

export interface BlackoutUnitAllocation {
  unit_id: string;
  target_row: number | null;
  target_col: number | null;
  utility: number;
  expected_prevented_spread: number;
  uncertainty_penalty: number;
  travel_steps: number;
  reason: string;
}

export interface BlackoutStrategyOutput {
  expected_prevented_spread_total: number;
  actual_outcome: number | null;
  actual_outcome_note: string;
  decision_stability: number;
  cooldown_violations: number;
  allocation_conflicts: number;
  allocations: BlackoutUnitAllocation[];
}

export interface BlackoutJobStatus {
  job_id: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  forecast_model_id: string;
  scenarios: string[];
  seed: number;
  created_at_utc: string;
  started_at_utc: string | null;
  completed_at_utc: string | null;
  duration_seconds: number | null;
  error: string | null;
  result_summary: Record<string, unknown> | null;
}

export interface BlackoutSummaryResponse {
  available: boolean;
  output_dir: string;
  message?: string;
  scenarios: BlackoutScenarioId[];
  checkpoints: BlackoutCheckpoint[];
  report: {
    status: string;
    offline_execution: boolean;
    total_runtime_seconds: number;
    output_generation_seconds: number;
    peak_traced_memory_mb: number;
    peak_process_working_set_mb: number | null;
    per_scenario_runtime: Record<
      string,
      { scenario_wall_seconds: number; per_checkpoint_seconds: Record<string, number> }
    >;
    forecast_validation: Record<string, Record<string, Record<string, unknown>>>;
  } | null;
  manifest: {
    pipeline: string;
    git_commit: string;
    seed: number;
    archive_path: string;
    archive_sha256: string;
    chosen_methods: Record<string, unknown>;
    output_files_sha256: Record<string, string>;
  } | null;
  cal01_evaluation_metrics: Record<string, unknown> | null;
  cal01_baseline_comparison?: {
    selected_baseline_30m: string;
    selected_baseline_60m: string;
    rolling_origin_checkpoints: number[];
    cold_start_checkpoint: number;
    rolling_origin_summary: Record<
      string,
      Record<
        '30m' | '60m',
        {
          brier_score: number;
          pr_auc_average_precision: number;
          ece_10bin: number;
        }
      >
    >;
  } | null;
  active_job: BlackoutJobStatus | null;
}

export interface BlackoutScenarioCheckpointResponse {
  scenario_id: BlackoutScenarioId;
  checkpoint_step: BlackoutCheckpoint;
  grid: { rows: number; cols: number };
  blind_truth_isolated: boolean;
  actual_outcome_available: boolean;
  provenance_counts: Record<string, number>;
  sensor_intelligence: {
    causal_thermal_packets: number | null;
    causal_weather_packets: number | null;
    weather_method: string | null;
    directly_observed_cells?: number | null;
    unobserved_cells: number | null;
    sensor_provenance_counts?: Record<string, number> | null;
    mean_uncertainty_30m: number;
    mean_uncertainty_60m: number;
  };
  containment: {
    forecast_model_id: string | null;
    units_count: number;
    strategies: Record<string, BlackoutStrategyOutput>;
  };
  units: BlackoutUnitSpec[];
  cells: BlackoutCellForecast[];
}
