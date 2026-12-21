import React, { useMemo, useState } from 'react';
import { BackendUnavailableState } from '../components/BackendUnavailableState';
import { DemoNotice } from '../components/DemoNotice';
import { FireGrid, GridLayerMode } from '../components/FireGrid';
import { LoadingState } from '../components/LoadingState';
import { PredictionPanel } from '../components/PredictionPanel';
import { simulationService } from '../services/simulationService';
import {
  BackendErrorInfo,
  DataMode,
  EnvironmentCell,
  GridPosition,
  LiveSimulationState,
  PredictionPayload,
  SimulationFrame,
} from '../types';
import { DerivedMlStatus, deriveMlStatus } from '../utils/mlStatus';

interface PredictionRiskProps {
  mode: DataMode;
  frame: SimulationFrame | null;
  environmentGrid: EnvironmentCell[] | null;
  predictionPayload: PredictionPayload | null;
  backendError: BackendErrorInfo | null;
  isConnected: boolean;
  isRetrying: boolean;
  liveState: LiveSimulationState;
  mlStatus?: DerivedMlStatus;
  onRetryBackend: () => void;
  onOpenSettings: () => void;
  onSwitchToDemo: () => void;
}

const LAYER_OPTIONS: Array<{ id: GridLayerMode; label: string; rampLabel: string }> = [
  { id: 'risk', label: 'Heuristic Risk Index', rampLabel: 'Low (teal) → Moderate (amber) → High (orange/red)' },
  { id: 'moisture', label: 'Fuel Moisture', rampLabel: 'Dry (amber/brown) → Wet (blue)' },
  { id: 'wind', label: 'Wind Exposure', rampLabel: 'Sheltered (dark slate) → Exposed crest (sky blue)' },
  { id: 'elevation', label: 'Terrain Elevation', rampLabel: '1,765 m (dark green) → 2,145 m (light ridge)' },
];

function riskLevelLabel(score: number): { label: string; className: string } {
  if (score >= 0.8) return { label: 'Extreme', className: 'text-[#f87171]' };
  if (score >= 0.65) return { label: 'High', className: 'text-[#fb923c]' };
  if (score >= 0.45) return { label: 'Moderate', className: 'text-[#facc15]' };
  return { label: 'Low', className: 'text-[#34d399]' };
}

export const PredictionRisk: React.FC<PredictionRiskProps> = ({
  mode,
  frame,
  environmentGrid,
  predictionPayload,
  backendError,
  isConnected,
  isRetrying,
  liveState,
  mlStatus: mlStatusProp,
  onRetryBackend,
  onOpenSettings,
  onSwitchToDemo,
}) => {
  const [layer, setLayer] = useState<GridLayerMode>('risk');
  const [thresholdPct, setThresholdPct] = useState(65);
  const [selectedCell, setSelectedCell] = useState<GridPosition | null>(null);
  const [focusTarget, setFocusTarget] = useState<GridPosition | null>(null);

  const sectors = useMemo(
    () => (frame ? simulationService.getActiveFrontSectors(frame) : []),
    [frame]
  );

  const effectiveEnvGrid = useMemo(() => {
    if (!environmentGrid) return null;
    if (!predictionPayload?.scores || predictionPayload.scores.length !== environmentGrid.length) {
      return environmentGrid;
    }
    return environmentGrid.map((cell, idx) => ({
      ...cell,
      heuristicRiskIndex: Number(predictionPayload.scores![idx] ?? cell.heuristicRiskIndex),
    }));
  }, [environmentGrid, predictionPayload?.scores]);

  const highRiskCells = useMemo(
    () =>
      effectiveEnvGrid
        ? simulationService.getTopRiskCells(effectiveEnvGrid, thresholdPct / 100, 24)
        : [],
    [effectiveEnvGrid, thresholdPct]
  );

  if (mode === 'live' && isRetrying) {
    return (
      <LoadingState
        title="Connecting to prediction stream..."
        detail="Waiting for backend health verification."
      />
    );
  }

  if (mode === 'live' && !isConnected) {
    return (
      <BackendUnavailableState
        title="Live prediction data unavailable"
        error={backendError}
        onRetry={onRetryBackend}
        onOpenSettings={onOpenSettings}
        onSwitchToDemo={onSwitchToDemo}
        isRetrying={isRetrying}
      />
    );
  }

  // LIVE MODE — derives actual p_physics and optional p_ml from WebSocket front_prediction
  if (mode === 'live') {
    const cells = frame?.cells ?? new Uint8Array(64 * 64);
    const frontCells = liveState.latestFrontCells;
    const predictedPts = predictionPayload?.predictedFireFront ?? [];
    const effectiveMl = mlStatusProp ?? deriveMlStatus(mode, null, liveState);

    const handleFocus = (row: number, col: number) => {
      const pos = { row, col };
      setSelectedCell(pos);
      setFocusTarget({ ...pos });
    };

    return (
      <div className="space-y-5">
        <DemoNotice
          title={
            effectiveMl.mlPredictionsProduced
              ? `Hybrid Fire-Front Comparison (${effectiveMl.modelId ?? 'gb_regularized'}) — ${effectiveMl.mlScoredCellCount}/${effectiveMl.totalFrontCells} Cells Scored`
              : effectiveMl.runtimeLoadable
              ? `Runtime ML Ready (${effectiveMl.modelId ?? 'gb_regularized'}) — Awaiting Scored Frontier Cells`
              : 'Physics-Based Fire-Front Probabilities Only — ML Unavailable'
          }
          message={`${effectiveMl.summaryText} ${effectiveMl.disclaimer}`}
          tone={effectiveMl.mlPredictionsProduced ? 'blue' : 'amber'}
        />

        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
          <div className="xl:col-span-8 space-y-4">
            <div className="panel-surface p-3">
              <div className="h-[490px] w-full">
                <FireGrid
                  cells={cells}
                  environmentGrid={null}
                  gridWidth={64}
                  gridHeight={64}
                  layerMode="simulation"
                  showUnits={false}
                  showGridLines={false}
                  predictedFireFront={predictedPts}
                  selectedCell={selectedCell}
                  focusTarget={focusTarget}
                  onSelectCell={setSelectedCell}
                />
              </div>
              <div className="mt-2.5 px-1 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-[#94a3b8]">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full border border-dashed border-[#facc15] inline-block" aria-hidden="true" />
                  Physics-based next-step frontier cell (p_physics)
                </span>
                <span className="font-mono text-[#64748b] ml-auto">
                  Mode: {liveState.frontProbabilityMode ?? 'awaiting simulation'} · Synthetic: {String(liveState.frontIsSynthetic)}
                </span>
              </div>
            </div>

            <div className="panel-surface overflow-hidden">
              <div className="p-4 border-b border-[#232c3d] flex items-center justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold text-[#f1f5f9]">
                    Next-Step Ignition Frontier Cells ({frontCells.length})
                  </h3>
                  <p className="text-xs text-[#64748b] mt-0.5">
                    Click any row to focus on the grid. {effectiveMl.summaryText}
                  </p>
                </div>
              </div>
              <div className="overflow-x-auto max-h-[300px]">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="bg-[#0e131d] border-b border-[#232c3d] sticky top-0">
                    <tr>
                      <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8]">Cell [r, c]</th>
                      <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Physics Prob (p_physics)</th>
                      <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">ML Prob (p_ml)</th>
                      <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Level</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1a2232] font-mono tabular-nums">
                    {frontCells.length === 0 ? (
                      <tr>
                        <td colSpan={4} className="px-4 py-8 text-center font-sans text-[#64748b]">
                          {liveState.simulationId
                            ? 'No unburned burnable frontier cells with positive spread probability at the latest timestep.'
                            : 'Start a live simulation on the Live Simulation page to populate physics-based fire-front predictions.'}
                        </td>
                      </tr>
                    ) : (
                      frontCells.map((cell) => {
                        const lvl = riskLevelLabel(cell.p_physics);
                        return (
                          <tr
                            key={`${cell.row}-${cell.col}`}
                            onClick={() => handleFocus(cell.row, cell.col)}
                            className="cursor-pointer hover:bg-[#161d2b] transition-colors h-10"
                          >
                            <td className="px-4 py-2 text-[#f1f5f9]">[{cell.row}, {cell.col}]</td>
                            <td className="px-4 py-2 text-right text-[#facc15]">{(cell.p_physics * 100).toFixed(1)}%</td>
                            <td className="px-4 py-2 text-right text-[#64748b]">
                              {cell.p_ml !== null ? `${(cell.p_ml * 100).toFixed(1)}%` : 'Unavailable'}
                            </td>
                            <td className={`px-4 py-2 text-right font-sans font-semibold ${lvl.className}`}>{lvl.label}</td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="xl:col-span-4">
            <PredictionPanel
              factors={[]}
              sectors={sectors}
              interceptionLocations={[]}
              predictedFireFront={predictedPts}
              modelType={effectiveMl.mlPredictionsProduced ? 'trained_ml' : 'physics_only'}
              modelName={
                effectiveMl.mlPredictionsProduced
                  ? `FireSimulator + ${effectiveMl.modelId ?? 'gb_regularized'} (${effectiveMl.probabilityMode})`
                  : `FireSimulator physics approximation (${effectiveMl.probabilityMode})`
              }
              note={`${effectiveMl.combinedNote} ${effectiveMl.disclaimer}`}
              sourceLabel="Live Physics"
              onFocusSector={handleFocus}
            />
          </div>
        </div>
      </div>
    );
  }

  // Demo mode (unchanged)
  if (!frame || !effectiveEnvGrid || !predictionPayload) {
    return null;
  }

  const isTrainedMl = predictionPayload.modelType === 'trained_ml';
  const activeLayerMeta = LAYER_OPTIONS.find((l) => l.id === layer) ?? LAYER_OPTIONS[0];
  const inspectedEnv =
    selectedCell && selectedCell.row < frame.gridHeight && selectedCell.col < frame.gridWidth
      ? effectiveEnvGrid[selectedCell.row * frame.gridWidth + selectedCell.col] ?? null
      : null;

  const handleFocus = (row: number, col: number) => {
    const pos = { row, col };
    setSelectedCell(pos);
    setFocusTarget({ ...pos });
  };

  return (
    <div className="space-y-5">
      <DemoNotice
        title="Heuristic Risk Index Only — NOT Trained ML Predictions"
        message={predictionPayload.note}
        tone="amber"
      />

      <div className="panel-surface p-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {LAYER_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => setLayer(opt.id)}
              className={`px-3 py-1.5 rounded text-xs font-medium transition-colors whitespace-nowrap ${
                layer === opt.id
                  ? 'bg-[#1e293b] text-[#f8fafc] border border-[#3a4a66]'
                  : 'bg-[#0b0e14] text-[#94a3b8] border border-[#232c3d] hover:text-[#e2e8f0]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
        <span className="text-[11px] text-[#64748b]">{activeLayerMeta.rampLabel}</span>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-8 space-y-4">
          <div className="panel-surface p-3">
            <div className="h-[490px] w-full">
              <FireGrid
                cells={frame.cells}
                environmentGrid={effectiveEnvGrid}
                gridWidth={frame.gridWidth}
                gridHeight={frame.gridHeight}
                layerMode={layer}
                showUnits={false}
                showGridLines={false}
                interceptionLocations={predictionPayload.interceptionLocations}
                predictedFireFront={predictionPayload.predictedFireFront}
                isTrainedMl={isTrainedMl}
                selectedCell={selectedCell}
                focusTarget={focusTarget}
                onSelectCell={setSelectedCell}
              />
            </div>

            {inspectedEnv && (
              <div className="mt-3 pt-3 border-t border-[#1e2636] flex flex-wrap items-center justify-between gap-3 text-xs font-mono tabular-nums px-1">
                <span className="text-[#f1f5f9] font-semibold">
                  Selected [{inspectedEnv.row}, {inspectedEnv.col}] · {inspectedEnv.fuelType}
                </span>
                <div className="flex flex-wrap items-center gap-4 text-[#94a3b8]">
                  <span>Elev {inspectedEnv.elevationM}m</span>
                  <span>Slope {inspectedEnv.slopeDeg}°</span>
                  <span>Moisture {inspectedEnv.moisturePct}%</span>
                  <span className={riskLevelLabel(inspectedEnv.heuristicRiskIndex).className}>
                    Heuristic Risk Index {Math.round(inspectedEnv.heuristicRiskIndex * 100)}% ({riskLevelLabel(inspectedEnv.heuristicRiskIndex).label})
                  </span>
                </div>
              </div>
            )}
          </div>

          <div className="panel-surface overflow-hidden">
            <div className="p-4 border-b border-[#232c3d] flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-[#f1f5f9]">
                  High Heuristic Risk Index Cells (&ge;{thresholdPct}%)
                </h3>
                <p className="text-xs text-[#64748b] mt-0.5">
                  Click any row to highlight and centre it on the heatmap above.
                </p>
              </div>
              <div className="flex items-center gap-3 text-xs">
                <label htmlFor="risk-threshold" className="text-[#94a3b8] whitespace-nowrap">
                  Min index
                </label>
                <input
                  id="risk-threshold"
                  type="range"
                  min={40}
                  max={90}
                  step={5}
                  value={thresholdPct}
                  onChange={(e) => setThresholdPct(Number(e.target.value))}
                  className="w-28 accent-[#ea580c]"
                />
                <span className="font-mono text-[#f1f5f9] tabular-nums w-9">{thresholdPct}%</span>
              </div>
            </div>

            <div className="overflow-x-auto max-h-[300px]">
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-[#0e131d] border-b border-[#232c3d] sticky top-0">
                  <tr>
                    <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8]">Cell [r, c]</th>
                    <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8]">Fuel Type</th>
                    <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Moisture</th>
                    <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Slope</th>
                    <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Risk Index</th>
                    <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Level</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1a2232] font-mono tabular-nums">
                  {highRiskCells.map((cell) => {
                    const level = riskLevelLabel(cell.heuristicRiskIndex);
                    return (
                      <tr
                        key={`${cell.row}-${cell.col}`}
                        onClick={() => handleFocus(cell.row, cell.col)}
                        className="cursor-pointer hover:bg-[#161d2b] transition-colors h-10"
                      >
                        <td className="px-4 py-2 text-[#f1f5f9]">[{cell.row}, {cell.col}]</td>
                        <td className="px-4 py-2 font-sans text-[#cbd5e1]">{cell.fuelType}</td>
                        <td className="px-4 py-2 text-right text-[#38bdf8]">{cell.moisturePct}%</td>
                        <td className="px-4 py-2 text-right text-[#cbd5e1]">{cell.slopeDeg}°</td>
                        <td className="px-4 py-2 text-right text-[#f1f5f9]">{Math.round(cell.heuristicRiskIndex * 100)}%</td>
                        <td className={`px-4 py-2 text-right font-sans font-semibold ${level.className}`}>{level.label}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <div className="xl:col-span-4">
          <PredictionPanel
            factors={predictionPayload.factors}
            sectors={sectors}
            interceptionLocations={predictionPayload.interceptionLocations}
            predictedFireFront={predictionPayload.predictedFireFront}
            modelType={predictionPayload.modelType}
            modelName={predictionPayload.modelName}
            note={predictionPayload.note}
            sourceLabel="Demo"
            onFocusSector={handleFocus}
          />
        </div>
      </div>
    </div>
  );
};
