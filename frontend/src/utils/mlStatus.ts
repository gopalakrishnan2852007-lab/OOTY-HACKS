import {
  ApiHealthResponse,
  DataMode,
  LiveSimulationState,
} from '../types';

export interface DerivedMlStatus {
  mode: DataMode;
  artifactPresent: boolean;
  runtimeLoadable: boolean;
  mlPredictionsProduced: boolean;
  mlScoredCellCount: number;
  totalFrontCells: number;
  probabilityMode: string;
  pCombinedAvailable: boolean;
  modelId: string | null;
  isSynthetic: boolean;
  validatedOnRealWildfires: boolean;
  summaryText: string;
  compactBadgeText: string;
  combinedNote: string;
  disclaimer: string;
}

const DEFAULT_DISCLAIMER =
  'Synthetic-data-trained model; NOT validated on real wildfires.';

export function deriveMlStatus(
  mode: DataMode,
  health: ApiHealthResponse | null,
  liveState: Pick<
    LiveSimulationState,
    'latestFrontCells' | 'frontProbabilityMode' | 'result'
  >
): DerivedMlStatus {
  if (mode === 'demo') {
    return {
      mode: 'demo',
      artifactPresent: false,
      runtimeLoadable: false,
      mlPredictionsProduced: false,
      mlScoredCellCount: 0,
      totalFrontCells: 0,
      probabilityMode: 'heuristic',
      pCombinedAvailable: false,
      modelId: null,
      isSynthetic: true,
      validatedOnRealWildfires: false,
      summaryText: 'Demo Mode: heuristic terrain index only (no trained ML inference).',
      compactBadgeText: 'Mode: heuristic · Demo Mode',
      combinedNote: 'Probabilities are not fused (p_combined = null).',
      disclaimer: DEFAULT_DISCLAIMER,
    };
  }

  const mlDetails = (health?.ml_model.details ?? {}) as Record<string, unknown>;
  const artifactPresent = Boolean(
    mlDetails.artifact_present ?? health?.ml_model.available ?? false
  );
  const runtimeLoadable = Boolean(
    mlDetails.runtime_loadable ?? health?.ml_model.available ?? false
  );

  const frontCells: LiveSimulationState['latestFrontCells'] = liveState.latestFrontCells ?? [];
  const totalFrontCells = frontCells.length;
  const mlScoredCellCount = frontCells.filter(
    (c) => typeof c.p_ml === 'number' && Number.isFinite(c.p_ml)
  ).length;
  const pCombinedCount = frontCells.filter(
    (c) => typeof c.p_combined === 'number' && Number.isFinite(c.p_combined)
  ).length;

  const resultMlUsed = Boolean(liveState.result?.metadata.ml_model_used);
  const resultMlStatus = liveState.result?.metadata.ml_status;
  const probabilityMode =
    liveState.frontProbabilityMode ??
    resultMlStatus?.probability_mode ??
    (runtimeLoadable ? 'hybrid_compare' : 'physics_only');

  const mlPredictionsProduced = mlScoredCellCount > 0 || resultMlUsed;
  const pCombinedAvailable = pCombinedCount > 0;

  const modelId =
    resultMlStatus?.model_id ??
    (typeof mlDetails.model_id === 'string' ? mlDetails.model_id : null);

  const isSynthetic =
    resultMlStatus?.is_synthetic ??
    (typeof mlDetails.is_synthetic === 'boolean' ? mlDetails.is_synthetic : true);

  const validatedOnRealWildfires =
    health?.validated_on_real_wildfires ??
    liveState.result?.metadata.validated_on_real_wildfires ??
    false;

  const combinedNote = pCombinedAvailable
    ? `p_combined available (${pCombinedCount} cells).`
    : 'p_combined = null (probabilities are NOT fused).';

  let compactBadgeText: string;
  let summaryText: string;

  if (mlScoredCellCount > 0) {
    compactBadgeText = `Mode: ${probabilityMode} · p_ml active (${mlScoredCellCount}/${totalFrontCells} cells) · p_combined=null`;
    summaryText = `ML predictions active (${modelId ?? 'gb_regularized'}): ${mlScoredCellCount}/${totalFrontCells} frontier cells scored. ${combinedNote}`;
  } else if (probabilityMode === 'physics_only' || !runtimeLoadable) {
    const reason = resultMlStatus?.reason ?? (mlDetails.reason as string | undefined) ?? 'unavailable';
    compactBadgeText = `Mode: ${probabilityMode} · p_ml=null (${reason})`;
    summaryText = `Physics-only mode: ML inference unavailable (${reason}). ${combinedNote}`;
  } else if (totalFrontCells === 0) {
    compactBadgeText = `Mode: ${probabilityMode} · awaiting frontier cells · p_combined=null`;
    summaryText = runtimeLoadable
      ? `Runtime loadable (${modelId ?? 'gb_regularized'}); no frontier cells scored yet. ${combinedNote}`
      : `ML runtime unavailable. ${combinedNote}`;
  } else {
    compactBadgeText = `Mode: ${probabilityMode} · p_ml=null (0/${totalFrontCells} scored)`;
    summaryText = `0/${totalFrontCells} frontier cells have finite p_ml values. ${combinedNote}`;
  }

  return {
    mode: 'live',
    artifactPresent,
    runtimeLoadable,
    mlPredictionsProduced,
    mlScoredCellCount,
    totalFrontCells,
    probabilityMode,
    pCombinedAvailable,
    modelId,
    isSynthetic,
    validatedOnRealWildfires,
    summaryText,
    compactBadgeText,
    combinedNote,
    disclaimer: DEFAULT_DISCLAIMER,
  };
}
