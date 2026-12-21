import {
  ApiSimulationRequest,
  ApiSimulationResultResponse,
  ApiUnitSpec,
  BackendErrorInfo,
  CELL_SIZE_METRES,
  FirefightingUnit,
  GRID_SIZE,
  LiveRunParams,
  LiveSimulationState,
  LiveTrajectoryStep,
  SimulationEvent,
  SimulationFrame,
  UnitMovementRecord,
  UnitStatus,
  WsFrontPredictionCell,
  WsSimulationEvent,
} from '../types';
import { firelineApi, getDefaultEnvironmentRef, makeBackendError } from './api';

/**
 * Zero-mock Live Simulation & WebSocket Trajectory Client.
 *
 * Strictly connects to:
 *   POST /simulate
 *   GET  /simulation/{id}/status
 *   GET  /simulation/{id}/result
 *   WS   /ws/simulation/{id}
 *
 * Never imports src/data/mock* and never fabricates intermediate progress,
 * metrics, weather values, or ML predictions.
 */

export const DEFAULT_LIVE_UNITS: ApiUnitSpec[] = [
  {
    unit_id: 'U1',
    row: 24,
    col: 20,
    speed_cells_per_step: 2.0,
    suppression_capacity: 5,
    cooldown_steps: 2,
    operating_range_cells: 1.5,
  },
  {
    unit_id: 'U2',
    row: 28,
    col: 28,
    speed_cells_per_step: 2.0,
    suppression_capacity: 5,
    cooldown_steps: 2,
    operating_range_cells: 1.5,
  },
  {
    unit_id: 'U3',
    row: 32,
    col: 22,
    speed_cells_per_step: 2.0,
    suppression_capacity: 5,
    cooldown_steps: 2,
    operating_range_cells: 1.5,
  },
];

export function createDefaultLiveRunParams(strategy = 'predictive_interception_v2_3'): LiveRunParams {
  return {
    environmentRef: getDefaultEnvironmentRef(),
    dataSource: 'synthetic',
    strategy,
    ignitionPoints: [[26, 24]],
    numSteps: 18,
    seed: 42,
    units: DEFAULT_LIVE_UNITS.map((u) => ({ ...u })),
  };
}

export function createEmptyLiveSimulationState(): LiveSimulationState {
  return {
    simulationId: null,
    jobStatus: 'idle',
    wsStatus: 'idle',
    wsDeliveryMode: 'post_run_replay_stream',
    strategy: null,
    seed: null,
    environmentRef: null,
    currentStep: 0,
    totalSteps: 0,
    progressPct: null,
    nonBurnableCount: null,
    eventsReceived: 0,
    eventsReplayedAfterCompletion: 0,
    lastSeq: -1,
    frames: [],
    trajectory: [],
    latestFrontCells: [],
    frontProbabilityMode: null,
    frontIsSynthetic: true,
    events: [],
    result: null,
    gridMatchesResult: null,
    error: null,
    comparisonRuns: {},
    comparisonTrajectories: {},
    isSubmitting: false,
    isComparing: false,
  };
}

export function formatTimeLabel(minutes: number): string {
  const hrs = Math.floor(minutes / 60);
  const rem = minutes % 60;
  return `T+${String(hrs).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

export function mapBackendUnitStatus(raw: string): UnitStatus {
  const upper = (raw || '').toUpperCase();
  if (upper === 'MOVING') return 'Moving';
  if (upper === 'FIGHTING') return 'Fighting';
  if (upper === 'COOLDOWN') return 'Cooldown';
  if (upper === 'RETURNING') return 'Returning';
  return 'Available';
}

export function countStates(cells: Uint8Array) {
  let unburned = 0;
  let burning = 0;
  let burned = 0;
  let contained = 0;
  for (let i = 0; i < cells.length; i++) {
    const v = cells[i];
    if (v === 1) burning++;
    else if (v === 2) burned++;
    else if (v === 3) contained++;
    else unburned++;
  }
  return { unburned, burning, burned, contained };
}

function cloneUnits(units: FirefightingUnit[]): FirefightingUnit[] {
  return units.map((u) => ({
    ...u,
    position: { ...u.position },
    destination: u.destination ? { ...u.destination } : null,
    assignedTarget: u.assignedTarget ? { ...u.assignedTarget } : null,
    movementHistory: u.movementHistory ? u.movementHistory.map((h) => ({ ...h })) : [],
  }));
}

function verifyGridMatchesResult(lastGrid: Uint8Array | undefined, result: ApiSimulationResultResponse): boolean {
  if (!lastGrid) return false;
  const mat = result.final_grid_state;
  const rows = mat.length;
  if (rows === 0) return false;
  const cols = mat[0].length;
  if (lastGrid.length !== rows * cols) return false;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (lastGrid[r * cols + c] !== mat[r][c]) return false;
    }
  }
  return true;
}

export function buildFrameFromResult(
  result: ApiSimulationResultResponse,
  previousUnits?: FirefightingUnit[]
): SimulationFrame {
  const rows = result.metadata.grid.rows || GRID_SIZE;
  const cols = result.metadata.grid.cols || GRID_SIZE;
  const cellSizeM = result.metadata.grid.cell_size_m || CELL_SIZE_METRES;
  const dtMin = result.metadata.grid.timestep_minutes || 10;
  const cells = new Uint8Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = result.final_grid_state[r]?.[c] ?? 0;
      cells[r * cols + c] = v === 1 || v === 2 || v === 3 ? v : 0;
    }
  }
  const prevById = new Map((previousUnits ?? []).map((u) => [u.id, u]));
  const units: FirefightingUnit[] = result.unit_statistics.map((stat) => {
    const prev = prevById.get(stat.unit_id);
    const maxCap = Math.max(1, stat.suppression_capacity);
    return {
      id: stat.unit_id,
      callsign: stat.unit_id,
      type: 'Simulation Unit',
      position: { row: stat.final_row, col: stat.final_col },
      destination: prev?.destination ?? null,
      assignedTarget: prev?.assignedTarget ?? null,
      assignedRole: prev?.assignedRole ?? null,
      assignedReason: prev?.assignedReason ?? null,
      suppressionAction:
        stat.cells_suppressed > 0 ? `Suppressed ${stat.cells_suppressed} cell(s)` : 'No cells suppressed',
      suppressionRate: null,
      movementHistory: prev?.movementHistory ?? [],
      status: mapBackendUnitStatus(stat.status),
      capacityPct: Math.round((Math.max(0, stat.remaining_capacity) / maxCap) * 100),
      maxCapacityL: stat.suppression_capacity,
      remainingCapacityUnits: stat.remaining_capacity,
      maxCapacityUnits: stat.suppression_capacity,
      cooldownRemaining: stat.cooldown_remaining,
      cellsSuppressed: stat.cells_suppressed,
      distanceTravelledKm: Number((stat.travel_distance_m / 1000).toFixed(2)),
      distanceTravelledCells: stat.travel_distance_cells,
      etaMinutes: null,
      sector: prev?.sector ?? 'Grid',
      notes: `Backend final unit state (${stat.status}) · ${stat.cells_suppressed} cell(s) suppressed · ${stat.travel_distance_m.toFixed(0)} m travelled.`,
    };
  });
  const elapsed = result.step_count_executed * dtMin;
  return {
    step: result.step_count_executed,
    timestep: result.step_count_executed,
    timeLabel: formatTimeLabel(elapsed),
    elapsedMinutes: elapsed,
    seed: result.metadata.seed,
    gridWidth: cols,
    gridHeight: rows,
    cellSizeMetres: cellSizeM,
    scenarioId: result.simulation_id,
    scenarioName: `${result.metadata.strategy_requested} · ${result.metadata.environment_ref}`,
    source: 'live',
    cells,
    counts: countStates(cells),
    units,
    events: [],
  };
}

interface ActiveWsSession {
  simulationId: string;
  closedByClient: boolean;
  socket: WebSocket | null;
  reconnectTimer: number | null;
  pollTimer: number | null;
  reconnectAttempts: number;
  lastSeq: number;
  isTerminal: boolean;
}

export class LiveSimulationController {
  private session: ActiveWsSession | null = null;
  private submitInFlight = false;

  // Mutable accumulator for the current job (copied cleanly into React state snapshots)
  private gridWidth = GRID_SIZE;
  private gridHeight = GRID_SIZE;
  private cellSizeM = CELL_SIZE_METRES;
  private workingCells = new Uint8Array(GRID_SIZE * GRID_SIZE);
  private workingUnits: FirefightingUnit[] = [];
  private unitCapacityMap = new Map<string, number>();
  private frames: SimulationFrame[] = [];
  private trajectory: LiveTrajectoryStep[] = [];
  private events: SimulationEvent[] = [];
  private latestFrontCells: WsFrontPredictionCell[] = [];
  private frontProbabilityMode: string | null = null;
  private frontIsSynthetic = true;
  private currentJobStatusSeenCompleted = false;
  private eventsReceived = 0;
  private eventsReplayedAfterCompletion = 0;
  private nonBurnableCount: number | null = null;

  constructor(
    private onState: (updater: (prev: LiveSimulationState) => LiveSimulationState) => void
  ) {}

  dispose() {
    this.stopSession();
  }

  private stopSession() {
    if (!this.session) return;
    this.session.closedByClient = true;
    if (this.session.reconnectTimer !== null) {
      window.clearTimeout(this.session.reconnectTimer);
      this.session.reconnectTimer = null;
    }
    if (this.session.pollTimer !== null) {
      window.clearInterval(this.session.pollTimer);
      this.session.pollTimer = null;
    }
    if (this.session.socket) {
      try {
        this.session.socket.close(1000, 'client_cleanup');
      } catch {
        // Ignore close errors
      }
      this.session.socket = null;
    }
    this.session = null;
  }

  reset() {
    this.stopSession();
    this.submitInFlight = false;
    this.frames = [];
    this.trajectory = [];
    this.events = [];
    this.latestFrontCells = [];
    this.frontProbabilityMode = null;
    this.currentJobStatusSeenCompleted = false;
    this.eventsReceived = 0;
    this.eventsReplayedAfterCompletion = 0;
    this.nonBurnableCount = null;
    this.onState(() => createEmptyLiveSimulationState());
  }

  private buildRequestPayload(params: LiveRunParams, strategyOverride?: string): ApiSimulationRequest {
    const strategy = strategyOverride ?? params.strategy;
    return {
      environment_ref: params.environmentRef.trim(),
      data_source: params.dataSource,
      ignition_points: params.ignitionPoints.map(([r, c]) => [Number(r), Number(c)]),
      initial_contained: [],
      units: strategy === 'no_intervention' ? [] : params.units.map((u) => ({ ...u })),
      strategy,
      num_steps: Number(params.numSteps),
      seed: Number(params.seed),
      timeout_seconds: 30.0,
    };
  }

  async start(params: LiveRunParams): Promise<void> {
    if (this.submitInFlight) return; // Duplicate-submission guard
    this.submitInFlight = true;
    this.stopSession();

    this.frames = [];
    this.trajectory = [];
    this.events = [];
    this.latestFrontCells = [];
    this.frontProbabilityMode = null;
    this.frontIsSynthetic = true;
    this.currentJobStatusSeenCompleted = false;
    this.eventsReceived = 0;
    this.eventsReplayedAfterCompletion = 0;
    this.nonBurnableCount = null;
    this.unitCapacityMap = new Map(params.units.map((u) => [u.unit_id, u.suppression_capacity]));

    const reqPayload = this.buildRequestPayload(params);

    this.onState((prev) => ({
      ...createEmptyLiveSimulationState(),
      comparisonRuns: prev.comparisonRuns,
      comparisonTrajectories: prev.comparisonTrajectories,
      jobStatus: 'submitting',
      isSubmitting: true,
      strategy: reqPayload.strategy,
      seed: reqPayload.seed,
      environmentRef: reqPayload.environment_ref,
      totalSteps: reqPayload.num_steps,
    }));

    const acceptedRes = await firelineApi.startSimulation(reqPayload);
    this.submitInFlight = false;

    if (acceptedRes.source !== 'live' || !acceptedRes.data) {
      this.onState((prev) => ({
        ...prev,
        isSubmitting: false,
        jobStatus: 'failed',
        wsStatus: 'idle',
        error:
          acceptedRes.error ??
          makeBackendError('SIMULATION_FAILED', 'Failed to start simulation on backend.', 'simulate'),
      }));
      return;
    }

    const accepted = acceptedRes.data;
    const sid = accepted.simulation_id;

    this.onState((prev) => ({
      ...prev,
      isSubmitting: false,
      simulationId: sid,
      jobStatus: accepted.status,
      strategy: accepted.strategy,
      seed: accepted.seed,
      environmentRef: accepted.environment_ref,
      currentStep: accepted.current_step,
      totalSteps: accepted.total_steps,
      progressPct: accepted.progress_pct,
      wsStatus: 'connecting',
      error: null,
    }));

    this.session = {
      simulationId: sid,
      closedByClient: false,
      socket: null,
      reconnectTimer: null,
      pollTimer: null,
      reconnectAttempts: 0,
      lastSeq: -1,
      isTerminal: false,
    };

    // Start lightweight status polling for authoritative backend job status & progress_pct
    this.startStatusPolling(sid);
    // Connect WebSocket for sparse grid_delta, front_prediction, unit_move, unit_status events
    this.connectWebSocket(sid, reqPayload.strategy, reqPayload.seed, reqPayload.environment_ref);
  }

  private startStatusPolling(simulationId: string) {
    const sess = this.session;
    if (!sess || sess.simulationId !== simulationId) return;

    const pollOnce = async () => {
      if (!this.session || this.session.simulationId !== simulationId || this.session.closedByClient) {
        return;
      }
      const stRes = await firelineApi.getSimulationStatus(simulationId);
      if (!this.session || this.session.simulationId !== simulationId || this.session.closedByClient) {
        return;
      }
      if (stRes.source !== 'live' || !stRes.data) {
        return;
      }
      const st = stRes.data;
      if (st.status === 'completed' || st.status === 'failed' || st.status === 'timed_out') {
        this.currentJobStatusSeenCompleted = st.status === 'completed';
        if (this.session.pollTimer !== null) {
          window.clearInterval(this.session.pollTimer);
          this.session.pollTimer = null;
        }
      }
      this.onState((prev) => ({
        ...prev,
        jobStatus: st.status,
        currentStep: Math.max(prev.currentStep, st.current_step),
        totalSteps: st.total_steps,
        progressPct: st.progress_pct,
        ...(st.error && (st.status === 'failed' || st.status === 'timed_out')
          ? {
              error: makeBackendError(
                st.status === 'timed_out' ? 'SIMULATION_TIMED_OUT' : 'SIMULATION_FAILED',
                st.error.message || `Simulation ended with status '${st.status}'.`,
                'simulationStatus'
              ),
            }
          : {}),
      }));
    };

    void pollOnce();
    sess.pollTimer = window.setInterval(() => void pollOnce(), 250);
  }

  private connectWebSocket(simulationId: string, strategy: string, seed: number, envRef: string) {
    const sess = this.session;
    if (!sess || sess.simulationId !== simulationId || sess.closedByClient) return;

    let wsUrl: string;
    try {
      wsUrl = firelineApi.getWebSocketUrl(simulationId);
    } catch (err) {
      this.onState((prev) => ({
        ...prev,
        wsStatus: 'error',
        error: makeBackendError(
          'WS_ERROR',
          err instanceof Error ? err.message : 'Invalid WebSocket URL.',
          'simulationWs'
        ),
      }));
      return;
    }

    const ws = new WebSocket(wsUrl);
    sess.socket = ws;

    ws.onopen = () => {
      if (!this.session || this.session.simulationId !== simulationId || this.session.closedByClient) {
        ws.close(1000, 'stale');
        return;
      }
      sess.reconnectAttempts = 0;
      this.onState((prev) => ({ ...prev, wsStatus: 'open' }));
    };

    ws.onmessage = (evt) => {
      if (!this.session || this.session.simulationId !== simulationId || this.session.closedByClient) {
        return;
      }
      try {
        const msg = JSON.parse(String(evt.data)) as WsSimulationEvent;
        if (typeof msg.seq !== 'number' || msg.seq <= sess.lastSeq) return; // Monotonic dedupe
        sess.lastSeq = msg.seq;
        this.eventsReceived += 1;
        if (this.currentJobStatusSeenCompleted) {
          this.eventsReplayedAfterCompletion += 1;
        }
        this.handleWsEvent(msg, simulationId, strategy, seed, envRef);
      } catch {
        // Ignore malformed envelope without crashing UI
      }
    };

    ws.onerror = () => {
      if (!this.session || this.session.simulationId !== simulationId || this.session.closedByClient) {
        return;
      }
      this.onState((prev) => ({
        ...prev,
        wsStatus: prev.wsStatus === 'open' ? 'open' : 'error',
      }));
    };

    ws.onclose = () => {
      if (!this.session || this.session.simulationId !== simulationId || this.session.closedByClient) {
        return;
      }
      sess.socket = null;
      if (sess.isTerminal) {
        this.onState((prev) => ({ ...prev, wsStatus: 'closed' }));
        return;
      }
      // Bounded reconnect only while job is non-terminal
      if (sess.reconnectAttempts < 3) {
        sess.reconnectAttempts += 1;
        const delayMs = 300 * sess.reconnectAttempts;
        this.onState((prev) => ({ ...prev, wsStatus: 'connecting' }));
        sess.reconnectTimer = window.setTimeout(() => {
          this.connectWebSocket(simulationId, strategy, seed, envRef);
        }, delayMs);
      } else {
        this.onState((prev) => ({
          ...prev,
          wsStatus: 'error',
          error:
            prev.error ??
            makeBackendError(
              'WS_ERROR',
              'WebSocket connection closed before simulation completed.',
              'simulationWs'
            ),
        }));
      }
    };
  }

  private pushOrUpdateFrame(step: number, timeMinutes: number, simulationId: string, strategy: string, seed: number, envRef: string) {
    const frame: SimulationFrame = {
      step,
      timestep: step,
      timeLabel: formatTimeLabel(timeMinutes),
      elapsedMinutes: timeMinutes,
      seed,
      gridWidth: this.gridWidth,
      gridHeight: this.gridHeight,
      cellSizeMetres: this.cellSizeM,
      scenarioId: simulationId,
      scenarioName: `${strategy} · ${envRef}`,
      source: 'live',
      cells: new Uint8Array(this.workingCells),
      counts: countStates(this.workingCells),
      units: cloneUnits(this.workingUnits),
      events: [],
    };
    const existingIdx = this.frames.findIndex((f) => f.timestep === step);
    if (existingIdx >= 0) {
      this.frames[existingIdx] = frame;
    } else {
      this.frames.push(frame);
      this.frames.sort((a, b) => a.timestep - b.timestep);
    }
  }

  private handleWsEvent(
    msg: WsSimulationEvent,
    simulationId: string,
    strategy: string,
    seed: number,
    envRef: string
  ) {
    const timeLabel = formatTimeLabel(msg.time_minutes);

    switch (msg.type) {
      case 'initial_state': {
        this.gridHeight = msg.payload.rows || GRID_SIZE;
        this.gridWidth = msg.payload.cols || GRID_SIZE;
        this.cellSizeM = msg.payload.cell_size_m || CELL_SIZE_METRES;
        this.workingCells = new Uint8Array(this.gridWidth * this.gridHeight);
        for (const [r, c] of msg.payload.burning_cells) {
          this.workingCells[r * this.gridWidth + c] = 1;
        }
        for (const [r, c] of msg.payload.contained_cells) {
          this.workingCells[r * this.gridWidth + c] = 3;
        }
        this.nonBurnableCount = msg.payload.non_burnable_cells_count;
        this.workingUnits = msg.payload.units.map((u) => {
          const maxCap = Math.max(1, this.unitCapacityMap.get(u.unit_id) ?? u.remaining_capacity ?? 1);
          const initHist: UnitMovementRecord[] = [
            { timestep: 0, timeLabel: 'T+00:00', row: u.row, col: u.col, action: 'Initial position' },
          ];
          return {
            id: u.unit_id,
            callsign: u.unit_id,
            type: 'Simulation Unit',
            position: { row: u.row, col: u.col },
            destination: null,
            assignedTarget: null,
            movementHistory: initHist,
            status: mapBackendUnitStatus(u.status),
            capacityPct: Math.round((Math.max(0, u.remaining_capacity) / maxCap) * 100),
            maxCapacityL: maxCap,
            remainingCapacityUnits: u.remaining_capacity,
            maxCapacityUnits: maxCap,
            cooldownRemaining: 0,
            distanceTravelledKm: 0,
            distanceTravelledCells: 0,
            etaMinutes: null,
            sector: 'Grid',
            notes: `Initial backend position [${u.row}, ${u.col}].`,
          };
        });
        const initCounts = countStates(this.workingCells);
        this.trajectory = [
          {
            step: 0,
            timeLabel: 'T+00:00',
            timeMinutes: 0,
            burning: initCounts.burning,
            burned: initCounts.burned,
            contained: initCounts.contained,
            affectedAreaHa: Number(
              (((initCounts.burning + initCounts.burned) * this.cellSizeM * this.cellSizeM) / 10000).toFixed(2)
            ),
          },
        ];
        this.events.unshift({
          id: `ws-${msg.seq}`,
          step: 0,
          timeLabel,
          severity: 'info',
          message: `Initial state received: ${msg.payload.burning_cells.length} burning cell(s), ${msg.payload.units.length} unit(s), ${msg.payload.non_burnable_cells_count} non-burnable cells.`,
        });
        this.pushOrUpdateFrame(0, 0, simulationId, strategy, seed, envRef);
        break;
      }

      case 'grid_delta': {
        for (const [r, c, _prev, nextState] of msg.payload.changes) {
          if (r >= 0 && r < this.gridHeight && c >= 0 && c < this.gridWidth) {
            this.workingCells[r * this.gridWidth + c] =
              nextState === 1 || nextState === 2 || nextState === 3 ? nextState : 0;
          }
        }
        const sum = msg.payload.summary;
        const pt: LiveTrajectoryStep = {
          step: msg.timestep,
          timeLabel,
          timeMinutes: msg.time_minutes,
          burning: sum.burning,
          burned: sum.burned,
          contained: sum.contained,
          affectedAreaHa: sum.affected_area_ha,
        };
        const tIdx = this.trajectory.findIndex((p) => p.step === msg.timestep);
        if (tIdx >= 0) this.trajectory[tIdx] = pt;
        else {
          this.trajectory.push(pt);
          this.trajectory.sort((a, b) => a.step - b.step);
        }
        this.pushOrUpdateFrame(msg.timestep, msg.time_minutes, simulationId, strategy, seed, envRef);
        break;
      }

      case 'front_prediction': {
        this.latestFrontCells = msg.payload.cells;
        this.frontProbabilityMode = msg.payload.probability_mode;
        this.frontIsSynthetic = Boolean(msg.payload.is_synthetic);
        break;
      }

      case 'unit_move': {
        for (const mv of msg.payload.moves) {
          const u = this.workingUnits.find((item) => item.id === mv.unit_id);
          if (!u) continue;
          u.position = { row: mv.to[0], col: mv.to[1] };
          u.assignedTarget = mv.assigned_target
            ? { row: mv.assigned_target[0], col: mv.assigned_target[1] }
            : null;
          u.destination = u.assignedTarget;
          u.assignedRole = mv.assigned_role;
          u.assignedReason = mv.assigned_reason;
          u.assignedTargetLabel = mv.assigned_role
            ? `${mv.assigned_role}${mv.assigned_reason ? ` · ${mv.assigned_reason}` : ''}`
            : mv.assigned_reason ?? null;
          u.distanceTravelledCells = Number(((u.distanceTravelledCells ?? 0) + mv.step_dist_cells).toFixed(4));
          u.distanceTravelledKm = Number(((u.distanceTravelledCells * this.cellSizeM) / 1000).toFixed(2));
          u.movementHistory = [
            ...(u.movementHistory ?? []),
            {
              timestep: msg.timestep,
              timeLabel,
              row: mv.to[0],
              col: mv.to[1],
              action: mv.assigned_role ?? 'Move',
            },
          ];
        }
        this.pushOrUpdateFrame(msg.timestep, msg.time_minutes, simulationId, strategy, seed, envRef);
        break;
      }

      case 'unit_status': {
        for (const ch of msg.payload.changes) {
          const u = this.workingUnits.find((item) => item.id === ch.unit_id);
          if (!u) continue;
          const mapped = mapBackendUnitStatus(ch.new_status);
          const maxCap = Math.max(1, u.maxCapacityUnits ?? u.maxCapacityL ?? 1);
          u.status = mapped;
          u.remainingCapacityUnits = ch.remaining_capacity;
          u.cooldownRemaining = ch.cooldown_remaining;
          u.capacityPct = Math.round((Math.max(0, ch.remaining_capacity) / maxCap) * 100);
          u.notes = `Status ${ch.prev_status} → ${ch.new_status} · Capacity ${ch.remaining_capacity}/${maxCap} · Cooldown ${ch.cooldown_remaining}.`;
          this.events.unshift({
            id: `ws-${msg.seq}-${ch.unit_id}`,
            step: msg.timestep,
            timeLabel,
            severity: mapped === 'Fighting' ? 'warning' : 'info',
            message: `${ch.unit_id}: ${ch.prev_status} → ${ch.new_status} (cap ${ch.remaining_capacity}, cd ${ch.cooldown_remaining}).`,
          });
        }
        this.pushOrUpdateFrame(msg.timestep, msg.time_minutes, simulationId, strategy, seed, envRef);
        break;
      }

      case 'simulation_completed': {
        if (this.session) this.session.isTerminal = true;
        this.events.unshift({
          id: `ws-${msg.seq}`,
          step: msg.timestep,
          timeLabel,
          severity: 'resolved',
          message: `Simulation completed · Final affected area ${msg.payload.final_affected_area_ha} ha${msg.payload.containment_time_step !== null ? ` · Contained at step ${msg.payload.containment_time_step}` : ' · Not contained'}.`,
        });
        void this.fetchAndAttachResult(simulationId);
        break;
      }

      case 'simulation_error': {
        if (this.session) this.session.isTerminal = true;
        const errInfo = makeBackendError(
          msg.payload.error_code === 'SIMULATION_TIMED_OUT' ? 'SIMULATION_TIMED_OUT' : 'SIMULATION_FAILED',
          msg.payload.message,
          'simulationWs'
        );
        this.events.unshift({
          id: `ws-${msg.seq}`,
          step: msg.timestep,
          timeLabel,
          severity: 'critical',
          message: `[${msg.payload.error_code}] ${msg.payload.message}`,
        });
        this.onState((prev) => ({
          ...prev,
          jobStatus: msg.payload.error_code === 'SIMULATION_TIMED_OUT' ? 'timed_out' : 'failed',
          error: errInfo,
          events: this.events.slice(0, 80),
        }));
        break;
      }
    }

    this.onState((prev) => ({
      ...prev,
      lastSeq: msg.seq,
      eventsReceived: this.eventsReceived,
      eventsReplayedAfterCompletion: this.eventsReplayedAfterCompletion,
      nonBurnableCount: this.nonBurnableCount,
      currentStep: Math.max(prev.currentStep, msg.timestep),
      frames: [...this.frames],
      trajectory: [...this.trajectory],
      latestFrontCells: [...this.latestFrontCells],
      frontProbabilityMode: this.frontProbabilityMode,
      frontIsSynthetic: this.frontIsSynthetic,
      events: this.events.slice(0, 80),
    }));
  }

  private async fetchAndAttachResult(simulationId: string) {
    const res = await firelineApi.getSimulationResult(simulationId);
    if (!this.session || this.session.simulationId !== simulationId) return;
    if (res.source !== 'live' || !res.data) {
      this.onState((prev) => ({
        ...prev,
        error:
          prev.error ??
          res.error ??
          makeBackendError('HTTP_ERROR', 'Failed to retrieve completed simulation result.', 'simulationResult'),
      }));
      return;
    }

    const result = res.data;
    const lastFrame = this.frames[this.frames.length - 1];
    const matches = verifyGridMatchesResult(lastFrame?.cells, result);

    // Sync authoritative final unit stats onto final frame while preserving WS movement history
    const syncedFinal = buildFrameFromResult(result, lastFrame?.units);
    const fIdx = this.frames.findIndex((f) => f.timestep === syncedFinal.timestep);
    if (fIdx >= 0) this.frames[fIdx] = syncedFinal;
    else this.frames.push(syncedFinal);

    this.onState((prev) => ({
      ...prev,
      jobStatus: 'completed',
      progressPct: 100,
      result,
      gridMatchesResult: matches,
      frames: [...this.frames],
      comparisonRuns: {
        ...prev.comparisonRuns,
        [result.metadata.strategy_requested]: result,
      },
      comparisonTrajectories: {
        ...prev.comparisonTrajectories,
        [result.metadata.strategy_requested]: [...this.trajectory],
      },
    }));
  }

  /**
   * Run real side-by-side baseline comparisons (no_intervention, conventional_nearest,
   * and target predictive strategy) using identical seed, ignition, units, and horizon.
   */
  async runComparison(params: LiveRunParams, strategies: string[]): Promise<BackendErrorInfo | null> {
    this.onState((prev) => ({ ...prev, isComparing: true, error: null }));
    const runs: Record<string, ApiSimulationResultResponse> = {};
    const trajs: Record<string, LiveTrajectoryStep[]> = {};

    for (const strat of strategies) {
      const req = this.buildRequestPayload(params, strat);
      const accepted = await firelineApi.startSimulation(req);
      if (accepted.source !== 'live' || !accepted.data) {
        this.onState((prev) => ({
          ...prev,
          isComparing: false,
          error: accepted.error,
        }));
        return accepted.error;
      }
      const sid = accepted.data.simulation_id;
      const deadline = Date.now() + 30000;
      let done = false;
      while (Date.now() < deadline && !done) {
        const stRes = await firelineApi.getSimulationStatus(sid);
        if (stRes.source !== 'live' || !stRes.data) break;
        if (stRes.data.status === 'completed') {
          done = true;
          break;
        }
        if (stRes.data.status === 'failed' || stRes.data.status === 'timed_out') {
          const err = makeBackendError(
            'SIMULATION_FAILED',
            stRes.data.error?.message ?? `Comparison run '${strat}' ended with ${stRes.data.status}.`,
            'simulationStatus'
          );
          this.onState((prev) => ({ ...prev, isComparing: false, error: err }));
          return err;
        }
        await new Promise((r) => window.setTimeout(r, 150));
      }
      if (!done) {
        const err = makeBackendError('TIMEOUT', `Comparison run '${strat}' timed out.`, 'simulationStatus');
        this.onState((prev) => ({ ...prev, isComparing: false, error: err }));
        return err;
      }
      const resultRes = await firelineApi.getSimulationResult(sid);
      if (resultRes.source !== 'live' || !resultRes.data) {
        this.onState((prev) => ({ ...prev, isComparing: false, error: resultRes.error }));
        return resultRes.error;
      }
      runs[strat] = resultRes.data;

      // Capture exact trajectory points from WS replay for the curve chart
      trajs[strat] = await this.collectWsTrajectory(sid);
    }

    this.onState((prev) => ({
      ...prev,
      isComparing: false,
      comparisonRuns: { ...prev.comparisonRuns, ...runs },
      comparisonTrajectories: { ...prev.comparisonTrajectories, ...trajs },
    }));
    return null;
  }

  private collectWsTrajectory(simulationId: string): Promise<LiveTrajectoryStep[]> {
    return new Promise((resolve) => {
      const points: LiveTrajectoryStep[] = [];
      let resolved = false;
      const finish = () => {
        if (resolved) return;
        resolved = true;
        resolve(points.sort((a, b) => a.step - b.step));
      };
      let ws: WebSocket;
      try {
        ws = new WebSocket(firelineApi.getWebSocketUrl(simulationId));
      } catch {
        finish();
        return;
      }
      const timer = window.setTimeout(() => {
        try {
          ws.close();
        } catch {
          // ignore
        }
        finish();
      }, 8000);
      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(String(evt.data)) as WsSimulationEvent;
          if (msg.type === 'initial_state') {
            const areaHa = Number(
              ((msg.payload.burning_cells.length * msg.payload.cell_size_m * msg.payload.cell_size_m) / 10000).toFixed(2)
            );
            points.push({
              step: 0,
              timeLabel: 'T+00:00',
              timeMinutes: 0,
              burning: msg.payload.burning_cells.length,
              burned: 0,
              contained: msg.payload.contained_cells.length,
              affectedAreaHa: areaHa,
            });
          } else if (msg.type === 'grid_delta') {
            points.push({
              step: msg.timestep,
              timeLabel: formatTimeLabel(msg.time_minutes),
              timeMinutes: msg.time_minutes,
              burning: msg.payload.summary.burning,
              burned: msg.payload.summary.burned,
              contained: msg.payload.summary.contained,
              affectedAreaHa: msg.payload.summary.affected_area_ha,
            });
          } else if (msg.type === 'simulation_completed' || msg.type === 'simulation_error') {
            window.clearTimeout(timer);
            try {
              ws.close();
            } catch {
              // ignore
            }
            finish();
          }
        } catch {
          // ignore
        }
      };
      ws.onerror = () => {
        window.clearTimeout(timer);
        finish();
      };
      ws.onclose = () => {
        window.clearTimeout(timer);
        finish();
      };
    });
  }
}
