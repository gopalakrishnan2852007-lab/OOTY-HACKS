import {
  AmbientConditions,
  EnvironmentCell,
  FuelType,
  GRID_SIZE,
  TOTAL_CELLS,
} from '../types';

/**
 * Deterministic pseudo-random helper strictly for static demo terrain fixtures.
 * This does NOT run any fire physics simulation.
 */
function seededNoise(row: number, col: number, seed = 1): number {
  const x = Math.sin(row * 12.9898 + col * 78.233 + seed * 37.719) * 43758.5453;
  return x - Math.floor(x);
}

function smoothTerrainHeight(row: number, col: number): number {
  const nx = col / GRID_SIZE;
  const ny = row / GRID_SIZE;

  const ridgeA = Math.exp(-((nx - 0.34) ** 2 / 0.065 + (ny - 0.38) ** 2 / 0.09)) * 280;
  const ridgeB = Math.exp(-((nx - 0.72) ** 2 / 0.08 + (ny - 0.62) ** 2 / 0.07)) * 210;
  const saddle = Math.sin(nx * Math.PI * 2.5) * Math.cos(ny * Math.PI * 2.2) * 55;
  const fine = (seededNoise(row, col, 4) - 0.5) * 18;
  return Math.round(1820 + ridgeA + ridgeB + saddle + fine);
}

function pickFuelType(row: number, col: number, elev: number, noise: number): FuelType {
  // Diagonal wet ravine running south-west to north-east
  const ravineDist = Math.abs(row + col - 62);
  if (ravineDist <= 2 && elev < 1940) return 'Wetland';
  if (elev > 2095) return 'Bare Rock';
  if (elev > 2025) return noise > 0.45 ? 'Pine Stand' : 'Shola Grass';
  if (elev > 1920) return noise > 0.52 ? 'Eucalyptus' : 'Pine Stand';
  if (noise > 0.68) return 'Scrubland';
  return 'Shola Grass';
}

const FUEL_BASE_DENSITY: Record<FuelType, number> = {
  'Shola Grass': 0.76,
  Eucalyptus: 0.92,
  'Pine Stand': 0.84,
  Scrubland: 0.62,
  Wetland: 0.18,
  'Bare Rock': 0.05,
};

const FUEL_BASE_MOISTURE: Record<FuelType, number> = {
  'Shola Grass': 22,
  Eucalyptus: 16,
  'Pine Stand': 24,
  Scrubland: 29,
  Wetland: 74,
  'Bare Rock': 10,
};

export const DEMO_AMBIENT_CONDITIONS: AmbientConditions = {
  temperatureC: 31.4,
  humidityPct: 24,
  windSpeedKmh: 22,
  windDirectionDeg: 235,
  windDirectionLabel: 'SW → NE',
  fuelMoistureIndex: 21,
  elevationRangeM: [1765, 2145],
  sectorName: 'Nilgiris North Ridge (Demo Sector)',
  statusLabel: 'Elevated Fire Weather',
  observedAt: 'Synthetic Snapshot · 14:20 IST',
  dataSourceNote: 'Demonstration environment values — awaiting Python backend feed',
};

let cachedGrid: EnvironmentCell[] | null = null;

export function getDemoEnvironmentGrid(): EnvironmentCell[] {
  if (cachedGrid) return cachedGrid;

  const elevations = new Int16Array(TOTAL_CELLS);
  for (let r = 0; r < GRID_SIZE; r++) {
    for (let c = 0; c < GRID_SIZE; c++) {
      elevations[r * GRID_SIZE + c] = smoothTerrainHeight(r, c);
    }
  }

  const grid: EnvironmentCell[] = new Array(TOTAL_CELLS);

  for (let r = 0; r < GRID_SIZE; r++) {
    for (let c = 0; c < GRID_SIZE; c++) {
      const idx = r * GRID_SIZE + c;
      const elev = elevations[idx];
      const east = elevations[r * GRID_SIZE + Math.min(GRID_SIZE - 1, c + 1)];
      const west = elevations[r * GRID_SIZE + Math.max(0, c - 1)];
      const south = elevations[Math.min(GRID_SIZE - 1, r + 1) * GRID_SIZE + c];
      const north = elevations[Math.max(0, r - 1) * GRID_SIZE + c];

      const dx = (east - west) / 200; // 2 cells * 100m
      const dy = (south - north) / 200;
      const slopeRad = Math.atan(Math.sqrt(dx * dx + dy * dy));
      const slopeDeg = Number(((slopeRad * 180) / Math.PI).toFixed(1));

      const n = seededNoise(r, c, 9);
      const fuelType = pickFuelType(r, c, elev, n);
      const fuelDensity = Number(
        Math.min(1, Math.max(0.05, FUEL_BASE_DENSITY[fuelType] + (n - 0.5) * 0.14)).toFixed(2)
      );
      const moisturePct = Math.round(
        Math.min(92, Math.max(8, FUEL_BASE_MOISTURE[fuelType] + (seededNoise(r, c, 15) - 0.5) * 10))
      );

      // SW -> NE prevailing wind exposure higher on ridges facing SW and exposed crests
      const crestBoost = Math.max(0, (elev - 1860) / 300);
      const aspectAlign = Math.max(0, (-dx * 0.8 + dy * 0.6) * 1.4);
      const windExposure = Number(
        Math.min(1, Math.max(0.15, 0.35 + crestBoost * 0.4 + aspectAlign * 0.35)).toFixed(2)
      );

      // Illustrative static risk score strictly for demo heatmap preview (NOT a trained ML prediction)
      const dryFactor = 1 - moisturePct / 100;
      const slopeFactor = Math.min(1, slopeDeg / 38);
      const hotspotA = Math.exp(-((r - 24) ** 2 + (c - 26) ** 2) / 145);
      const hotspotB = Math.exp(-((r - 36) ** 2 + (c - 44) ** 2) / 200) * 0.68;
      const rawRisk =
        dryFactor * 0.3 +
        fuelDensity * 0.25 +
        windExposure * 0.18 +
        slopeFactor * 0.1 +
        hotspotA * 0.35 +
        hotspotB * 0.22;

      const heuristicRiskIndex = Number(
        Math.min(0.98, Math.max(0.04, fuelType === 'Wetland' || fuelType === 'Bare Rock' ? rawRisk * 0.25 : rawRisk)).toFixed(2)
      );

      grid[idx] = {
        row: r,
        col: c,
        elevationM: elev,
        slopeDeg,
        fuelType,
        fuelDensity,
        moisturePct,
        windExposure,
        heuristicRiskIndex,
      };
    }
  }

  cachedGrid = grid;
  return grid;
}

export const ENVIRONMENTAL_RISK_FACTORS = [
  { factor: 'Fuel Dryness', weightPct: 30, summary: 'Low moisture in Eucalyptus & Shola stands' },
  { factor: 'Fuel Density', weightPct: 25, summary: 'Continuous canopy along mid-ridge elevations' },
  { factor: 'Wind Exposure', weightPct: 20, summary: 'SW → NE gusts accelerating upslope corridor' },
  { factor: 'Slope Steepness', weightPct: 14, summary: 'Up to 34° incline on North Ridge' },
  { factor: 'Ignition Proximity', weightPct: 11, summary: 'Distance to demo ignition origin cells' },
];
