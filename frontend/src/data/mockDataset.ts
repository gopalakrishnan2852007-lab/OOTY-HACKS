import { DatasetMetadata, DatasetRow } from '../types';

/**
 * Exact project facts supplied for the current FIRELINE synthetic dataset:
 * - 64 × 64 grid (4,096 cells)
 * - 12 synthetic scenarios
 * - 30,965 training records
 * - 4,266 positive ignition labels
 * - 26,699 negative labels
 *
 * Column schema & preview row values below are illustrative mocks for UI inspection.
 * Do not assume future organiser datasets will share this schema.
 */
export const DEMO_DATASET_METADATA: DatasetMetadata = {
  datasetName: 'fireline_synthetic_v1',
  totalRecords: 30965,
  featureCount: 14,
  scenarioCount: 12,
  positiveLabels: 4266,
  negativeLabels: 26699,
  missingValues: 0,
  duplicateRecords: 0,
  gridSize: '64 × 64',
  totalCells: 4096,
  modelStatus: 'Not yet trained',
  schemaNote:
    'Current preview schema represents the internal FIRELINE synthetic dataset structure. Future organiser evaluation datasets may use different columns, resolutions, or label definitions.',
  columns: [
    { name: 'record_id', dataType: 'string', missingCount: 0, uniqueNote: 'Primary key', role: 'Metadata', description: 'Unique synthetic sample identifier.' },
    { name: 'scenario_id', dataType: 'string', missingCount: 0, uniqueNote: '12 scenarios (S01–S12)', role: 'Metadata', description: 'Originating synthetic simulation run.' },
    { name: 'timestep', dataType: 'int32', missingCount: 0, uniqueNote: '0–24 (10-min steps)', role: 'Metadata', description: 'Discrete 10-minute interval index.' },
    { name: 'row', dataType: 'int32', missingCount: 0, uniqueNote: '0–63', role: 'Feature', description: 'Grid cell row coordinate.' },
    { name: 'col', dataType: 'int32', missingCount: 0, uniqueNote: '0–63', role: 'Feature', description: 'Grid cell column coordinate.' },
    { name: 'elevation_m', dataType: 'float32', missingCount: 0, uniqueNote: '1765–2145 m', role: 'Feature', description: 'Terrain elevation above sea level.' },
    { name: 'slope_deg', dataType: 'float32', missingCount: 0, uniqueNote: '0.0–36.4°', role: 'Feature', description: 'Local terrain slope magnitude.' },
    { name: 'wind_speed_kmh', dataType: 'float32', missingCount: 0, uniqueNote: '8.0–34.0 km/h', role: 'Feature', description: 'Ambient wind velocity at cell.' },
    { name: 'wind_dir_deg', dataType: 'float32', missingCount: 0, uniqueNote: '0–359°', role: 'Feature', description: 'Meteorological wind bearing.' },
    { name: 'humidity_pct', dataType: 'float32', missingCount: 0, uniqueNote: '14–72%', role: 'Feature', description: 'Relative air humidity percentage.' },
    { name: 'temp_c', dataType: 'float32', missingCount: 0, uniqueNote: '19.0–36.5°C', role: 'Feature', description: 'Surface air temperature.' },
    { name: 'fuel_moisture_pct', dataType: 'float32', missingCount: 0, uniqueNote: '8–80%', role: 'Feature', description: 'Estimated vegetation moisture content.' },
    { name: 'fuel_density', dataType: 'float32', missingCount: 0, uniqueNote: '0.05–1.00', role: 'Feature', description: 'Normalized combustible fuel density.' },
    { name: 'ignition_neighbors', dataType: 'int32', missingCount: 0, uniqueNote: '0–8 Moore neighbors', role: 'Feature', description: 'Adjacent burning cells at step t.' },
    { name: 'ignition_label', dataType: 'int8', missingCount: 0, uniqueNote: '4,266 pos · 26,699 neg', role: 'Target Label', description: 'Binary label indicating ignition at t+1.' },
  ],
  analysisReport: {
    identifiedTask: 'Binary ignition classification (demo context)',
    selectedMethod: 'Not selected — ML model training pending',
    reportStatus: 'Draft (demo context)',
    ambiguityWarnings: [
      {
        id: 'demo-warn-imbalance',
        severity: 'warning',
        column: 'ignition_label',
        message: 'Severe class imbalance (13.8% positive vs 86.2% negative). Requires class weighting or balanced sampling during training.',
      },
      {
        id: 'demo-warn-schema',
        severity: 'info',
        message: 'Internal synthetic schema only. Future organiser evaluation datasets may rename columns or omit spatial indices.',
      },
    ],
  },
};

function pseudo(seed: number): number {
  const x = Math.sin(seed * 91.345 + 17.13) * 43758.5453;
  return x - Math.floor(x);
}

export const DEMO_DATASET_PREVIEW: DatasetRow[] = Array.from({ length: 72 }, (_, idx) => {
  const scenarioNum = (idx % 12) + 1;
  const scenarioId = `S${String(scenarioNum).padStart(2, '0')}`;
  const isPositive = idx % 7 === 0 || idx % 11 === 0;
  const row = Math.floor(pseudo(idx * 3 + 1) * 56) + 4;
  const col = Math.floor(pseudo(idx * 3 + 2) * 56) + 4;
  const neighbors = isPositive ? Math.max(1, Math.floor(pseudo(idx * 5) * 4) + 1) : Math.floor(pseudo(idx * 7) * 2);

  return {
    record_id: `REC-${String(10001 + idx * 412).padStart(5, '0')}`,
    scenario_id: scenarioId,
    timestep: Math.floor(pseudo(idx * 2 + 5) * 24),
    row,
    col,
    elevation_m: Math.round(1790 + pseudo(idx * 4 + 3) * 320),
    slope_deg: Number((2 + pseudo(idx * 6 + 1) * 29).toFixed(1)),
    wind_speed_kmh: Number((10 + pseudo(idx * 8 + 2) * 22).toFixed(1)),
    wind_dir_deg: Math.round(205 + pseudo(idx * 9 + 4) * 55),
    humidity_pct: Number((isPositive ? 16 + pseudo(idx * 10) * 14 : 26 + pseudo(idx * 10) * 38).toFixed(1)),
    temp_c: Number((isPositive ? 29 + pseudo(idx * 11) * 6 : 21 + pseudo(idx * 11) * 10).toFixed(1)),
    fuel_moisture_pct: Number((isPositive ? 10 + pseudo(idx * 12) * 14 : 22 + pseudo(idx * 12) * 42).toFixed(1)),
    fuel_density: Number((isPositive ? 0.65 + pseudo(idx * 13) * 0.32 : 0.18 + pseudo(idx * 13) * 0.68).toFixed(2)),
    ignition_neighbors: neighbors,
    ignition_label: isPositive ? 1 : 0,
  };
});
