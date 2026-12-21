import assert from 'node:assert/strict';
import test from 'node:test';
import { deriveMlStatus } from './mlStatus.ts';
import type { ApiHealthResponse, LiveSimulationState } from '../types/index.ts';

function makeHealth(overrides: {
  available?: boolean;
  artifactPresent?: boolean;
  runtimeLoadable?: boolean;
  reason?: string | null;
} = {}): ApiHealthResponse {
  const avail = overrides.available ?? true;
  return {
    status: 'ok',
    service: 'fireline-ai-api',
    version: '0.4.0',
    simulator: { available: true, status: 'ready_offline', details: {} },
    ml_model: {
      available: avail,
      status: avail ? 'ready' : 'unavailable',
      details: {
        artifact_present: overrides.artifactPresent ?? avail,
        runtime_loadable: overrides.runtimeLoadable ?? avail,
        model_id: 'gb_regularized',
        is_synthetic: true,
        reason: overrides.reason ?? null,
      },
    },
    intelligence: { available: true, status: 'ready', details: {} },
    validated_on_real_wildfires: false,
  };
}

function makeLiveState(
  overrides: Partial<Pick<LiveSimulationState, 'latestFrontCells' | 'frontProbabilityMode' | 'result'>> = {}
): Pick<LiveSimulationState, 'latestFrontCells' | 'frontProbabilityMode' | 'result'> {
  return {
    latestFrontCells: [],
    frontProbabilityMode: null,
    result: null,
    ...overrides,
  };
}

test('1. ML available and p_ml populated', () => {
  const st = deriveMlStatus(
    'live',
    makeHealth({ available: true }),
    makeLiveState({
      frontProbabilityMode: 'hybrid_compare',
      latestFrontCells: [
        { row: 31, col: 34, p_physics: 0.5, p_ml: 0.4347, p_combined: null },
        { row: 32, col: 33, p_physics: 0.28, p_ml: 0.3083, p_combined: null },
      ],
    })
  );
  assert.equal(st.artifactPresent, true);
  assert.equal(st.runtimeLoadable, true);
  assert.equal(st.mlPredictionsProduced, true);
  assert.equal(st.mlScoredCellCount, 2);
  assert.equal(st.probabilityMode, 'hybrid_compare');
  assert.equal(st.pCombinedAvailable, false);
  assert.equal(st.validatedOnRealWildfires, false);
  assert.match(st.compactBadgeText, /p_ml active \(2\/2 cells\)/);
  assert.match(st.combinedNote, /NOT fused/);
});

test('2. ML unavailable in runtime', () => {
  const st = deriveMlStatus(
    'live',
    makeHealth({ available: false, artifactPresent: true, runtimeLoadable: false, reason: 'wdac_blocked' }),
    makeLiveState({
      frontProbabilityMode: 'physics_only',
      latestFrontCells: [{ row: 10, col: 10, p_physics: 0.3, p_ml: null, p_combined: null }],
    })
  );
  assert.equal(st.artifactPresent, true);
  assert.equal(st.runtimeLoadable, false);
  assert.equal(st.mlPredictionsProduced, false);
  assert.equal(st.mlScoredCellCount, 0);
  assert.match(st.compactBadgeText, /p_ml=null/);
});

test('3. No scored cells even when runtime loadable', () => {
  const st = deriveMlStatus('live', makeHealth({ available: true }), makeLiveState());
  assert.equal(st.runtimeLoadable, true);
  assert.equal(st.mlPredictionsProduced, false);
  assert.equal(st.mlScoredCellCount, 0);
  assert.match(st.summaryText, /no frontier cells scored yet/);
});

test('4. p_ml containing mixed null values counts only finite numbers', () => {
  const st = deriveMlStatus(
    'live',
    makeHealth({ available: true }),
    makeLiveState({
      frontProbabilityMode: 'hybrid_compare',
      latestFrontCells: [
        { row: 1, col: 1, p_physics: 0.4, p_ml: 0.25, p_combined: null },
        { row: 1, col: 2, p_physics: 0.2, p_ml: null, p_combined: null },
      ],
    })
  );
  assert.equal(st.mlScoredCellCount, 1);
  assert.equal(st.totalFrontCells, 2);
  assert.equal(st.pCombinedAvailable, false);
});

test('5. Physics-only mode', () => {
  const st = deriveMlStatus(
    'live',
    makeHealth({ available: false }),
    makeLiveState({ frontProbabilityMode: 'physics_only' })
  );
  assert.equal(st.probabilityMode, 'physics_only');
  assert.equal(st.mlPredictionsProduced, false);
});

test('6. Demo Mode remains heuristic-only', () => {
  const st = deriveMlStatus('demo', makeHealth({ available: true }), makeLiveState());
  assert.equal(st.mode, 'demo');
  assert.equal(st.probabilityMode, 'heuristic');
  assert.equal(st.mlPredictionsProduced, false);
  assert.match(st.summaryText, /heuristic/i);
});
