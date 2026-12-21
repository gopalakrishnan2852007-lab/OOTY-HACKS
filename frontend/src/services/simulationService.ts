import {
  DEMO_AMBIENT_CONDITIONS,
  ENVIRONMENTAL_RISK_FACTORS,
  getDemoEnvironmentGrid,
} from '../data/mockEnvironment';
import { DEMO_PERFORMANCE_SERIES, DEMO_STRATEGY_SUMMARIES } from '../data/mockMetrics';
import { DEMO_SCENARIOS } from '../data/mockSimulation';
import {
  AmbientConditions,
  EnvironmentCell,
  GRID_SIZE,
  InterceptionLocation,
  PerformancePayload,
  PredictedFireFrontPoint,
  SimulationFrame,
  SimulationScenario,
} from '../types';

/**
 * Demo-mode fixtures and pure grid-analysis utilities.
 * Live mode uses `liveSimulationClient.ts` directly and NEVER calls demo helpers.
 */

function buildDemoInterceptionLocations(frame: SimulationFrame): InterceptionLocation[] {
  const sectors = simulationService.getActiveFrontSectors(frame);
  if (sectors.length === 0) return [];
  return sectors.slice(0, 3).map((s, idx) => ({
    id: `INT-${idx + 1}`,
    row: Math.max(2, s.centroidRow - (idx === 0 ? 3 : 2)),
    col: Math.min(frame.gridWidth - 3, s.centroidCol + (idx === 0 ? 4 : 3)),
    priority: idx === 0 ? 'High' : idx === 1 ? 'Medium' : 'Low',
    recommendedAction:
      idx === 0
        ? 'Mineral-soil flank break (demo placeholder)'
        : 'Retardant line staging (demo placeholder)',
    rationale: `Offset downwind of demo ${s.sector} centroid [${s.centroidRow}, ${s.centroidCol}].`,
    sourceLabel: 'Demo Heuristic',
  }));
}

function buildDemoPredictedFront(frame: SimulationFrame): PredictedFireFrontPoint[] {
  const sectors = simulationService.getActiveFrontSectors(frame);
  return sectors.flatMap((s, idx) => [
    {
      id: `PF-${idx}-20`,
      row: Math.max(1, s.centroidRow - 2),
      col: Math.min(frame.gridWidth - 2, s.centroidCol + 3),
      leadTimeMinutes: 20,
      sector: s.sector,
      intensityIndex: Math.min(0.95, 0.55 + s.burningCells / 120),
    },
    {
      id: `PF-${idx}-40`,
      row: Math.max(1, s.centroidRow - 4),
      col: Math.min(frame.gridWidth - 2, s.centroidCol + 6),
      leadTimeMinutes: 40,
      sector: s.sector,
      intensityIndex: Math.min(0.98, 0.62 + s.burningCells / 100),
    },
  ]);
}

export const simulationService = {
  getDemoScenarios(): SimulationScenario[] {
    return DEMO_SCENARIOS;
  },

  getDemoScenarioById(id: string): SimulationScenario {
    return DEMO_SCENARIOS.find((s) => s.id === id) ?? DEMO_SCENARIOS[0];
  },

  getDemoFrame(scenarioId: string, step: number): SimulationFrame {
    const scenario = this.getDemoScenarioById(scenarioId);
    const safeStep = Math.max(0, Math.min(scenario.frames.length - 1, step));
    return scenario.frames[safeStep];
  },

  getDemoEnvironmentGrid(): EnvironmentCell[] {
    return getDemoEnvironmentGrid();
  },

  getDemoAmbientConditions(): AmbientConditions {
    return { ...DEMO_AMBIENT_CONDITIONS, source: 'demo' };
  },

  getDemoRiskFactors() {
    return ENVIRONMENTAL_RISK_FACTORS;
  },

  getDemoInterceptionLocations(frame: SimulationFrame): InterceptionLocation[] {
    return buildDemoInterceptionLocations(frame);
  },

  getDemoPredictedFront(frame: SimulationFrame): PredictedFireFrontPoint[] {
    return buildDemoPredictedFront(frame);
  },

  getDemoPerformancePayload(scenarioId?: string): PerformancePayload {
    const scenario = this.getDemoScenarioById(scenarioId ?? DEMO_SCENARIOS[0].id);
    return {
      source: 'demo',
      scenarioId: scenario.id,
      seed: scenario.seed,
      note: 'Demonstration placeholder curves only — actual strategy results must come from the Python backend.',
      series: DEMO_PERFORMANCE_SERIES,
      summaries: DEMO_STRATEGY_SUMMARIES,
    };
  },

  getTopRiskCells(environmentGrid: EnvironmentCell[], minThreshold = 0.5, limit = 30): EnvironmentCell[] {
    return environmentGrid
      .filter((c) => c.heuristicRiskIndex >= minThreshold)
      .sort((a, b) => b.heuristicRiskIndex - a.heuristicRiskIndex)
      .slice(0, limit);
  },

  getActiveFrontSectors(frame: SimulationFrame) {
    const w = frame.gridWidth || GRID_SIZE;
    const h = frame.gridHeight || GRID_SIZE;
    const halfW = Math.floor(w / 2);
    const halfH = Math.floor(h / 2);

    const quadrants = [
      { label: 'NW Sector', count: 0, rSum: 0, cSum: 0 },
      { label: 'NE Sector', count: 0, rSum: 0, cSum: 0 },
      { label: 'SW Sector', count: 0, rSum: 0, cSum: 0 },
      { label: 'SE Sector', count: 0, rSum: 0, cSum: 0 },
    ];

    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        if (frame.cells[r * w + c] === 1) {
          const qIdx = (r >= halfH ? 2 : 0) + (c >= halfW ? 1 : 0);
          quadrants[qIdx].count++;
          quadrants[qIdx].rSum += r;
          quadrants[qIdx].cSum += c;
        }
      }
    }

    return quadrants
      .filter((q) => q.count > 0)
      .map((q) => ({
        sector: q.label,
        burningCells: q.count,
        centroidRow: Math.round(q.rSum / q.count),
        centroidCol: Math.round(q.cSum / q.count),
      }))
      .sort((a, b) => b.burningCells - a.burningCells);
  },
};
