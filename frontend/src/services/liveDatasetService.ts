import {
  ApiAnalyzeResponse,
  DatasetColumnMeta,
  DatasetMetadata,
  ProviderResult,
  SchemaAmbiguityWarning,
} from '../types';
import { firelineApi } from './api';

/**
 * Zero-mock Live Dataset Analysis Service wrapping POST /analyze.
 * Dynamically adapts to whatever columns & mappings the backend infers
 * (never assumes a fixed 15-column schema).
 */
export function mapAnalyzeResponseToMetadata(res: ApiAnalyzeResponse): DatasetMetadata {
  const columns: DatasetColumnMeta[] = res.detected_mappings.map((m) => ({
    name: m.source_column || m.canonical_field,
    dataType: m.status || 'inferred',
    missingCount: 0,
    role: m.canonical_field.toLowerCase().includes('target') || m.canonical_field.toLowerCase().includes('ignit')
      ? 'Target Label'
      : m.canonical_field.toLowerCase().includes('scenario') || m.canonical_field.toLowerCase().includes('time')
      ? 'Metadata'
      : 'Feature',
    confidence: m.confidence,
    status: m.status,
    description: [
      `Canonical: ${m.canonical_field}`,
      m.confidence !== null && m.confidence !== undefined
        ? `Confidence: ${(m.confidence * 100).toFixed(0)}%`
        : null,
      m.unit_warning ? `Unit warning: ${m.unit_warning}` : null,
    ]
      .filter(Boolean)
      .join(' · '),
  }));

  const ambiguityWarnings: SchemaAmbiguityWarning[] = [];
  res.target_ambiguities.forEach((amb, idx) => {
    ambiguityWarnings.push({
      id: `target-amb-${idx}`,
      severity: 'warning',
      column: typeof amb.column === 'string' ? amb.column : undefined,
      message:
        typeof amb.message === 'string'
          ? amb.message
          : typeof amb.reason === 'string'
          ? amb.reason
          : JSON.stringify(amb),
    });
  });
  res.warnings.forEach((w, idx) => {
    ambiguityWarnings.push({
      id: `quality-warn-${idx}`,
      severity: 'warning',
      message: w,
    });
  });

  const evalSum = res.evaluation_summary;
  const posCount =
    evalSum && typeof evalSum.positive_count === 'number' ? evalSum.positive_count : null;
  const negCount =
    evalSum && typeof evalSum.negative_count === 'number' ? evalSum.negative_count : null;

  return {
    datasetName: res.dataset_ref,
    totalRecords: res.record_count,
    featureCount: res.column_count,
    scenarioCount: null,
    positiveLabels: posCount,
    negativeLabels: negCount,
    missingValues: Number(res.quality_summary.missing_cells_total ?? 0),
    duplicateRecords: Number(res.quality_summary.duplicate_rows ?? 0),
    gridSize: res.quality_summary.grid_simulation_ready ? '64 × 64 (ready)' : null,
    totalCells: res.quality_summary.grid_simulation_ready ? 4096 : null,
    modelStatus: res.ml_training_executed
      ? 'Trained inside analyze'
      : 'No ML training in /analyze',
    schemaNote: `${res.data_source.toUpperCase()} dataset · ${res.column_count} total columns detected (${res.detected_mappings.length} canonical mappings inferred). ${res.disclaimer}`,
    source: 'live',
    columns,
    analysisReport: {
      identifiedTask: res.primary_task
        ? `${res.primary_task}${res.task_confidence !== null ? ` (${Math.round(res.task_confidence * 100)}%)` : ''}`
        : 'Not determined',
      selectedMethod: res.selected_method ?? res.recommended_strategy ?? 'Not selected',
      reportStatus: 'Completed',
      ambiguityWarnings,
    },
    liveAnalysis: res,
  };
}

export async function runLiveDatasetAnalysis(params: {
  datasetRef: string;
  dataSource: 'synthetic' | 'official';
  availableTeams?: number | null;
}): Promise<ProviderResult<DatasetMetadata>> {
  const res = await firelineApi.analyzeDataset({
    dataset_ref: params.datasetRef,
    data_source: params.dataSource,
    available_teams: params.availableTeams ?? null,
  });
  if (res.source !== 'live' || !res.data) {
    return { source: 'unavailable', data: null, error: res.error };
  }
  return {
    source: 'live',
    data: mapAnalyzeResponseToMetadata(res.data),
    error: null,
  };
}
