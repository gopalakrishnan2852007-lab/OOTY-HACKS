import {
  CELL_SIZE_METRES,
  FirefightingUnit,
  GRID_SIZE,
  INTERVAL_MINUTES,
  SimulationEvent,
  SimulationFrame,
  SimulationScenario,
  TOTAL_CELLS,
} from '../types';
import { BASE_FIREFIGHTING_UNITS } from './mockUnits';

/**
 * Generates static pre-authored demo replay frames representing data
 * that the Python backend will eventually supply frame-by-frame.
 *
 * IMPORTANT: This module does NOT implement an interactive or independent
 * fire-spread physics model. It constructs deterministic playback snapshots
 * purely for offline demo mode before backend API integration.
 */

function formatTimeLabel(step: number): string {
  const mins = step * INTERVAL_MINUTES;
  const hrs = Math.floor(mins / 60);
  const rem = mins % 60;
  return `T+${String(hrs).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

function interpolatePos(
  start: { row: number; col: number },
  end: { row: number; col: number },
  t: number
) {
  const clamped = Math.max(0, Math.min(1, t));
  return {
    row: Math.round(start.row + (end.row - start.row) * clamped),
    col: Math.round(start.col + (end.col - start.col) * clamped),
  };
}

function buildScenarioFrames(params: {
  scenarioId: string;
  scenarioName: string;
  seed: number;
  origin: { row: number; col: number };
  secondary?: { row: number; col: number; startStep: number };
  spreadX: number;
  spreadY: number;
  totalSteps: number;
  containStartStep: number;
}): SimulationFrame[] {
  const frames: SimulationFrame[] = [];

  for (let step = 0; step < params.totalSteps; step++) {
    const cells = new Uint8Array(TOTAL_CELLS);
    const timeLabel = formatTimeLabel(step);

    const outerR = 1.6 + step * 0.72;
    const innerR = Math.max(0, outerR - (2.3 + step * 0.08));

    for (let r = 0; r < GRID_SIZE; r++) {
      for (let c = 0; c < GRID_SIZE; c++) {
        const idx = r * GRID_SIZE + c;
        const hash = Math.sin(r * 19.1 + c * 41.7 + params.seed * 0.01) * 43758.5453;
        const jitter = (hash - Math.floor(hash) - 0.5) * 1.45;

        const cx = params.origin.col + step * params.spreadX;
        const cy = params.origin.row + step * params.spreadY;
        const dx = (c - cx) / 1.18;
        const dy = (r - cy) / 0.92;
        const dist = Math.sqrt(dx * dx + dy * dy) + jitter * 0.65;

        let state = 0;
        if (dist <= innerR) state = 2;
        else if (dist <= outerR) state = 1;

        if (params.secondary && step >= params.secondary.startStep) {
          const sStep = step - params.secondary.startStep;
          const scx = params.secondary.col + sStep * (params.spreadX * 0.8);
          const scy = params.secondary.row + sStep * (params.spreadY * 0.85);
          const sDist = Math.sqrt((c - scx) ** 2 + (r - scy) ** 2) + jitter * 0.5;
          const sOuter = 1.3 + sStep * 0.62;
          const sInner = Math.max(0, sOuter - 2.0);
          if (sDist <= sInner) state = 2;
          else if (sDist <= sOuter && state !== 2) state = 1;
        }

        if (step >= params.containStartStep && state === 1) {
          const progress =
            (step - params.containStartStep) /
            Math.max(1, params.totalSteps - params.containStartStep);
          const angle = Math.atan2(r - params.origin.row, c - params.origin.col);
          const flankDiff = Math.abs(angle - (-Math.PI * 0.65));
          if (flankDiff < 0.75 + progress * 1.45) state = 3;
        }

        const ravineDist = Math.abs(r + c - 62);
        if (ravineDist <= 1 && step < 18 && state === 1) state = 3;

        cells[idx] = state;
      }
    }

    let unburned = 0;
    let burning = 0;
    let burned = 0;
    let contained = 0;
    for (let i = 0; i < TOTAL_CELLS; i++) {
      if (cells[i] === 0) unburned++;
      else if (cells[i] === 1) burning++;
      else if (cells[i] === 2) burned++;
      else if (cells[i] === 3) contained++;
    }

    const t = step / Math.max(1, params.totalSteps - 1);
    const units: FirefightingUnit[] = BASE_FIREFIGHTING_UNITS.map((base, uIdx) => {
      if (uIdx === 0) {
        const target = { row: params.origin.row - 3, col: params.origin.col + 2 };
        const pos = interpolatePos(base.position, target, Math.min(1, t * 1.6));
        const reached = step >= 10;
        return {
          ...base,
          position: pos,
          destination: target,
          assignedTarget: target,
          assignedTargetLabel: 'North Ridge Flank (Demo)',
          status: reached ? (step > 19 ? 'Cooldown' : 'Fighting') : 'Moving',
          suppressionAction: reached
            ? step > 19
              ? 'Cooldown after line cut (demo)'
              : 'Direct hand-line suppression (demo)'
            : 'Transit to north flank (demo)',
          capacityPct: Math.max(24, Math.round(96 - step * 3.1)),
          distanceTravelledKm: Number((1.0 + Math.min(step, 11) * 0.24).toFixed(1)),
          etaMinutes: reached ? 0 : Math.max(2, (10 - step) * 2),
        };
      }
      if (uIdx === 1) {
        const target =
          step < 16
            ? { row: params.origin.row + 1, col: params.origin.col - 3 }
            : { row: 56, col: 10 };
        const pos = interpolatePos(base.position, { row: params.origin.row + 1, col: params.origin.col - 3 }, Math.min(1, t * 1.9));
        return {
          ...base,
          position: pos,
          status: step < 16 ? 'Fighting' : 'Returning',
          destination: target,
          assignedTarget: target,
          assignedTargetLabel: step < 16 ? 'West Perimeter Edge (Demo)' : 'Base Hydrant (Demo)',
          suppressionAction: step < 16 ? 'Active perimeter wetting (demo)' : 'Returning for refill (demo)',
          capacityPct: Math.max(12, Math.round(82 - step * 3.4)),
          distanceTravelledKm: Number((2.6 + step * 0.18).toFixed(1)),
          etaMinutes: step < 16 ? 0 : Math.max(4, 24 - step),
        };
      }
      if (uIdx === 2) {
        const target = { row: params.origin.row - 4, col: params.origin.col + 9 };
        const pos = interpolatePos(base.position, target, Math.min(1, t * 1.4));
        const working = step >= 5;
        return {
          ...base,
          position: pos,
          destination: target,
          assignedTarget: target,
          assignedTargetLabel: 'NE Downwind Strip (Demo)',
          status: working ? 'Fighting' : 'Moving',
          suppressionAction: working ? 'Cutting containment strip (demo)' : 'Transit to NE corridor (demo)',
          capacityPct: Math.max(40, Math.round(90 - step * 1.8)),
          distanceTravelledKm: Number((1.8 + Math.min(step, 14) * 0.21).toFixed(1)),
          etaMinutes: working ? 0 : Math.max(2, (5 - step) * 3),
        };
      }
      if (uIdx === 3) {
        const launched = step >= 7;
        const dropTarget = { row: params.origin.row - 2, col: params.origin.col + 10 };
        const pos = launched
          ? interpolatePos({ row: 44, col: 48 }, dropTarget, Math.min(1, (step - 7) / 8))
          : base.position;
        return {
          ...base,
          position: pos,
          destination: launched ? dropTarget : base.destination,
          assignedTarget: dropTarget,
          assignedTargetLabel: 'Crest Drop Corridor (Demo)',
          status: !launched ? 'Available' : step < 16 ? 'Moving' : 'Returning',
          suppressionAction: !launched
            ? 'Standby at forward helipad (demo)'
            : step < 12
            ? 'En route to drop zone (demo)'
            : step < 16
            ? 'Retardant line drop (demo)'
            : 'Returning to helipad (demo)',
          suppressionRate: step >= 12 && step < 16 ? '4,500 L/pass (demo)' : 'Standby',
          capacityPct: step < 12 ? 100 : Math.max(22, Math.round(100 - (step - 11) * 14)),
          distanceTravelledKm: launched ? Number(((step - 6) * 0.7).toFixed(1)) : 0,
          etaMinutes: !launched ? 8 : step < 15 ? Math.max(2, (15 - step) * 2) : 10,
        };
      }
      if (uIdx === 4) {
        return {
          ...base,
          status: step < 12 ? 'Cooldown' : 'Available',
          suppressionAction: step < 12 ? 'Cooldown & inspection (demo)' : 'Ready for assignment (demo)',
          capacityPct: step < 12 ? Math.min(95, 42 + step * 4) : 100,
          distanceTravelledKm: base.distanceTravelledKm,
          etaMinutes: step < 12 ? null : 14,
        };
      }
      return {
        ...base,
        position: interpolatePos(base.position, { row: 56, col: 8 }, Math.min(1, t * 2)),
        status: step < 10 ? 'Returning' : 'Available',
        suppressionAction: step < 10 ? 'Transit to base hydrant (demo)' : 'Refilled & available (demo)',
        capacityPct: step < 10 ? 18 : 100,
        distanceTravelledKm: Number((6.3 + Math.min(step, 9) * 0.15).toFixed(1)),
        etaMinutes: step < 10 ? Math.max(1, 10 - step) : 12,
      };
    });

    const events: SimulationEvent[] = [];
    if (step === 0) {
      events.push({
        id: `${params.scenarioId}-ev-0`,
        step,
        timeLabel,
        severity: 'warning',
        message: `Demo replay initialized (seed ${params.seed}) at [${params.origin.row}, ${params.origin.col}].`,
        location: params.origin,
      });
    }
    if (step === 3) {
      events.push({
        id: `${params.scenarioId}-ev-3`,
        step,
        timeLabel,
        severity: 'info',
        message: 'Demo units Alpha Crew and Charlie Dozer assigned to North Ridge flank.',
      });
    }
    if (step === params.containStartStep) {
      events.push({
        id: `${params.scenarioId}-ev-c`,
        step,
        timeLabel,
        severity: 'resolved',
        message: 'Demo containment line segments marked along NW edge.',
      });
    }
    if (params.secondary && step === params.secondary.startStep) {
      events.push({
        id: `${params.scenarioId}-ev-s`,
        step,
        timeLabel,
        severity: 'critical',
        message: `Secondary demo spot ignition frame at [${params.secondary.row}, ${params.secondary.col}].`,
        location: { row: params.secondary.row, col: params.secondary.col },
      });
    }
    if (step === 12) {
      events.push({
        id: `${params.scenarioId}-ev-12`,
        step,
        timeLabel,
        severity: 'info',
        message: 'Demo Air Tanker Delta Air-1 scheduled drop corridor crossed over NE sector.',
      });
    }
    if (step === params.totalSteps - 1) {
      events.push({
        id: `${params.scenarioId}-ev-end`,
        step,
        timeLabel,
        severity: 'resolved',
        message: 'End of local demo frame sequence (T+04:00). Switch to Live Mode when backend is ready.',
      });
    }

    const prevUnits = frames.length > 0 ? frames[frames.length - 1].units : null;
    const unitsWithHistory: FirefightingUnit[] = units.map((u, idx) => {
      const prior = prevUnits?.[idx]?.movementHistory ?? [];
      const last = prior[prior.length - 1];
      const moved = !last || last.row !== u.position.row || last.col !== u.position.col;
      const entry = {
        timestep: step,
        timeLabel,
        row: u.position.row,
        col: u.position.col,
        action: u.suppressionAction ?? u.status,
      };
      return {
        ...u,
        movementHistory: moved ? [...prior.slice(-7), entry] : prior,
      };
    });

    frames.push({
      step,
      timestep: step,
      timeLabel,
      elapsedMinutes: step * INTERVAL_MINUTES,
      seed: params.seed,
      gridWidth: GRID_SIZE,
      gridHeight: GRID_SIZE,
      cellSizeMetres: CELL_SIZE_METRES,
      scenarioId: params.scenarioId,
      scenarioName: params.scenarioName,
      source: 'demo',
      cells,
      counts: { unburned, burning, burned, contained },
      units: unitsWithHistory,
      events,
    });
  }

  return frames;
}

export const DEMO_SCENARIOS: SimulationScenario[] = [
  {
    id: 'ridge-demo',
    name: 'North Ridge Ignition (Demo)',
    description: 'Single ignition expanding along the prevailing SW → NE eucalyptus slope with flank containment.',
    seed: 202601,
    gridWidth: GRID_SIZE,
    gridHeight: GRID_SIZE,
    cellSizeMetres: CELL_SIZE_METRES,
    intervalMinutes: INTERVAL_MINUTES,
    windSummary: '22 km/h SW → NE',
    ignitionOrigin: { row: 28, col: 24 },
    source: 'demo',
    totalSteps: 25,
    frames: buildScenarioFrames({
      scenarioId: 'ridge-demo',
      scenarioName: 'North Ridge Ignition (Demo)',
      seed: 202601,
      origin: { row: 28, col: 24 },
      spreadX: 0.34,
      spreadY: -0.22,
      totalSteps: 25,
      containStartStep: 6,
    }),
  },
  {
    id: 'multi-front-demo',
    name: 'Dual Spot-Front (Demo)',
    description: 'Primary hillside fire plus a secondary downwind spot ignition emerging at T+01:10.',
    seed: 202602,
    gridWidth: GRID_SIZE,
    gridHeight: GRID_SIZE,
    cellSizeMetres: CELL_SIZE_METRES,
    intervalMinutes: INTERVAL_MINUTES,
    windSummary: '28 km/h SW → NE',
    ignitionOrigin: { row: 32, col: 22 },
    source: 'demo',
    totalSteps: 25,
    frames: buildScenarioFrames({
      scenarioId: 'multi-front-demo',
      scenarioName: 'Dual Spot-Front (Demo)',
      seed: 202602,
      origin: { row: 32, col: 22 },
      secondary: { row: 20, col: 42, startStep: 7 },
      spreadX: 0.3,
      spreadY: -0.25,
      totalSteps: 25,
      containStartStep: 8,
    }),
  },
  {
    id: 'valley-demo',
    name: 'Valley Wind Run (Demo)',
    description: 'Moderate eastward drift inside the lower saddle corridor buffered by wetland cells.',
    seed: 202603,
    gridWidth: GRID_SIZE,
    gridHeight: GRID_SIZE,
    cellSizeMetres: CELL_SIZE_METRES,
    intervalMinutes: INTERVAL_MINUTES,
    windSummary: '16 km/h W → E',
    ignitionOrigin: { row: 40, col: 18 },
    source: 'demo',
    totalSteps: 25,
    frames: buildScenarioFrames({
      scenarioId: 'valley-demo',
      scenarioName: 'Valley Wind Run (Demo)',
      seed: 202603,
      origin: { row: 40, col: 18 },
      spreadX: 0.42,
      spreadY: -0.08,
      totalSteps: 25,
      containStartStep: 5,
    }),
  },
];
