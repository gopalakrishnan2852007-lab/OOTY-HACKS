import React, { useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Crosshair,
  Grid3X3,
  Layers,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
  Truck,
} from 'lucide-react';
import { BackendUnavailableState } from '../components/BackendUnavailableState';
import { DemoNotice } from '../components/DemoNotice';
import { EnvironmentPanel } from '../components/EnvironmentPanel';
import { FireGrid } from '../components/FireGrid';
import { LoadingState } from '../components/LoadingState';
import { SimulationControls } from '../components/SimulationControls';
import {
  AmbientConditions,
  ApiDatasetListEntry,
  BackendErrorInfo,
  CellState,
  DataMode,
  EnvironmentCell,
  GridPosition,
  InterceptionLocation,
  LiveRunParams,
  LiveSimulationState,
  PredictedFireFrontPoint,
  SimulationFrame,
  SimulationScenario,
  SimulationStatus,
} from '../types';
import { DerivedMlStatus, deriveMlStatus } from '../utils/mlStatus';

interface LiveSimulationProps {
  mode: DataMode;
  scenarios: SimulationScenario[];
  activeScenario: SimulationScenario | null;
  onChangeScenario: (id: string) => void;
  frame: SimulationFrame | null;
  environmentGrid: EnvironmentCell[] | null;
  ambient: AmbientConditions | null;
  interceptionLocations: InterceptionLocation[];
  predictedFireFront: PredictedFireFrontPoint[];
  status: SimulationStatus;
  speed: number;
  backendError: BackendErrorInfo | null;
  isConnected: boolean;
  isRetrying: boolean;
  availableStrategies: string[];
  availableEnvironments?: ApiDatasetListEntry[];
  liveParams: LiveRunParams;
  liveState: LiveSimulationState;
  mlStatus?: DerivedMlStatus;
  liveFrameIndex: number;
  onChangeLiveParams: (patch: Partial<LiveRunParams>) => void;
  onStartLiveRun: () => void;
  onResetLiveRun: () => void;
  onScrubLiveFrame: (idx: number) => void;
  onRetryBackend: () => void;
  onOpenSettings: () => void;
  onSwitchToDemo: () => void;
  onChangeSpeed: (speed: number) => void;
  onStartOrResume: () => void;
  onPause: () => void;
  onReset: () => void;
  onStepBack: () => void;
  onStepForward: () => void;
  onScrub: (step: number) => void;
}

export const LiveSimulation: React.FC<LiveSimulationProps> = ({
  mode,
  scenarios,
  activeScenario,
  onChangeScenario,
  frame,
  environmentGrid,
  ambient,
  interceptionLocations,
  predictedFireFront,
  status,
  speed,
  backendError,
  isConnected,
  isRetrying,
  availableStrategies,
  availableEnvironments = [],
  liveParams,
  liveState,
  mlStatus: mlStatusProp,
  liveFrameIndex,
  onChangeLiveParams,
  onStartLiveRun,
  onResetLiveRun,
  onScrubLiveFrame,
  onRetryBackend,
  onOpenSettings,
  onSwitchToDemo,
  onChangeSpeed,
  onStartOrResume,
  onPause,
  onReset,
  onStepBack,
  onStepForward,
  onScrub,
}) => {
  const [selectedPos, setSelectedPos] = useState<GridPosition | null>(
    activeScenario?.ignitionOrigin ?? { row: liveParams.ignitionPoints[0]?.[0] ?? 26, col: liveParams.ignitionPoints[0]?.[1] ?? 24 }
  );
  const [showGridLines, setShowGridLines] = useState(true);
  const [showUnits, setShowUnits] = useState(true);
  const [showRiskOverlay, setShowRiskOverlay] = useState(false);
  const [showOverlays, setShowOverlays] = useState(true);

  if (mode === 'live' && isRetrying) {
    return (
      <LoadingState
        title="Connecting to FIRELINE simulation service..."
        detail="Checking GET /health and GET /capabilities."
      />
    );
  }

  if (mode === 'live' && !isConnected) {
    return (
      <BackendUnavailableState
        title="Live simulation stream unavailable"
        error={backendError}
        onRetry={onRetryBackend}
        onOpenSettings={onOpenSettings}
        onSwitchToDemo={onSwitchToDemo}
        isRetrying={isRetrying}
      />
    );
  }

  // LIVE MODE — wired to POST /simulate + WS /ws/simulation/{id} + GET /result
  if (mode === 'live') {
    const emptyGrid = new Uint8Array(64 * 64);
    const activeFrame =
      liveState.frames[liveFrameIndex] ??
      liveState.frames[liveState.frames.length - 1] ??
      null;
    const displayCells = activeFrame ? activeFrame.cells : emptyGrid;
    const displayCounts = activeFrame
      ? activeFrame.counts
      : { unburned: 4096, burning: 0, burned: 0, contained: 0 };
    const isBusy =
      liveState.isSubmitting ||
      liveState.jobStatus === 'submitting' ||
      liveState.jobStatus === 'queued' ||
      liveState.jobStatus === 'running';
    const totalFrames = liveState.frames.length;
    const safeFrameIdx = totalFrames > 0 ? Math.min(liveFrameIndex, totalFrames - 1) : 0;
    const selectedState =
      selectedPos && selectedPos.row < 64 && selectedPos.col < 64
        ? ((displayCells[selectedPos.row * 64 + selectedPos.col] ?? 0) as CellState)
        : null;

    const handleGridClick = (pos: GridPosition) => {
      setSelectedPos(pos);
      if (!isBusy) {
        onChangeLiveParams({ ignitionPoints: [[pos.row, pos.col]] });
      }
    };

    const stratList =
      availableStrategies.length > 0
        ? availableStrategies
        : [
            'no_intervention',
            'conventional_nearest',
            'predictive_interception_v2_3',
            'predictive_interception_v2_4',
          ];

    const effectiveMl = mlStatusProp ?? deriveMlStatus(mode, null, liveState);
    const inspectedFrontCell = selectedPos
      ? liveState.latestFrontCells.find(
          (c) => c.row === selectedPos.row && c.col === selectedPos.col
        ) ?? null
      : null;

    return (
      <div className="space-y-4">
        <DemoNotice
          title="Live Backend Simulation · POST /simulate + WS /ws/simulation/{id}"
          message={`Events arrive via the backend's bounded trajectory replay stream. ${effectiveMl.summaryText} ${effectiveMl.disclaimer} Click any grid cell while idle to set ignition coordinates.`}
          tone="blue"
        />

        {/* Real backend run controls */}
        <div className="panel-surface p-4 space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-3 pb-3 border-b border-[#1e2636]">
            <div className="space-y-1 flex-1 min-w-[260px]">
              <label htmlFor="live-environment-ref" className="block text-[11px] text-[#94a3b8]">
                Active 64×64 Environment Grid (sent to POST /simulate)
              </label>
              <select
                id="live-environment-ref"
                value={liveParams.environmentRef}
                disabled={isBusy}
                onChange={(e) => {
                  const chosen = e.target.value;
                  const match = availableEnvironments.find(
                    (entry) => entry.environment_ref === chosen
                  );
                  onChangeLiveParams({
                    environmentRef: chosen,
                    dataSource: match ? match.data_source : liveParams.dataSource,
                  });
                }}
                className="w-full max-w-[520px] bg-[#0b0e14] border border-[#2a3448] rounded-md px-3 py-2 text-xs font-mono text-[#f1f5f9] min-h-[38px] disabled:opacity-50"
              >
                {!availableEnvironments.some(
                  (e) => e.environment_ref === liveParams.environmentRef
                ) && (
                  <option value={liveParams.environmentRef}>
                    {liveParams.environmentRef} ({liveParams.dataSource})
                  </option>
                )}
                {availableEnvironments
                  .filter((e) => e.grid_simulation_ready && e.environment_ref)
                  .map((entry) => (
                    <option key={entry.environment_ref!} value={entry.environment_ref!}>
                      {entry.origin === 'uploaded'
                        ? `[UPLOADED] ${entry.original_filename ?? entry.upload_id} → ${entry.environment_ref}`
                        : `[BUILTIN] ${entry.environment_ref}`}
                    </option>
                  ))}
              </select>
            </div>
            <div className="text-[11px] font-mono text-[#94a3b8]">
              Provenance:{' '}
              <strong className={liveParams.dataSource === 'official' ? 'text-[#34d399]' : 'text-[#38bdf8]'}>
                {liveParams.dataSource}
              </strong>
              {liveState.result?.metadata.ml_status && (
                <>
                  {' · '}ML:{' '}
                  <strong className={liveState.result.metadata.ml_model_used ? 'text-[#34d399]' : 'text-[#fbbf24]'}>
                    {liveState.result.metadata.ml_model_used
                      ? `${liveState.result.metadata.ml_status.model_id ?? 'active'}`
                      : `physics_only (${liveState.result.metadata.ml_status.reason ?? 'unavailable'})`}
                  </strong>
                </>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-end justify-between gap-3">
            <div className="flex flex-wrap items-end gap-3">
              <div className="space-y-1">
                <label htmlFor="live-strategy" className="block text-[11px] text-[#94a3b8]">
                  Strategy
                </label>
                <select
                  id="live-strategy"
                  value={liveParams.strategy}
                  disabled={isBusy}
                  onChange={(e) => onChangeLiveParams({ strategy: e.target.value })}
                  className="bg-[#161d2b] border border-[#2a3448] rounded-md px-3 py-2 text-xs text-[#f1f5f9] min-h-[38px] disabled:opacity-50"
                >
                  {stratList.map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-1">
                <label htmlFor="live-ign-row" className="block text-[11px] text-[#94a3b8]">
                  Ignition Row
                </label>
                <input
                  id="live-ign-row"
                  type="number"
                  min={0}
                  max={63}
                  disabled={isBusy}
                  value={liveParams.ignitionPoints[0]?.[0] ?? 26}
                  onChange={(e) => {
                    const r = Math.max(0, Math.min(63, Number(e.target.value) || 0));
                    const c = liveParams.ignitionPoints[0]?.[1] ?? 24;
                    onChangeLiveParams({ ignitionPoints: [[r, c]] });
                  }}
                  className="w-20 bg-[#0b0e14] border border-[#2a3448] rounded-md px-2.5 py-2 text-xs font-mono text-[#f1f5f9] min-h-[38px] disabled:opacity-50"
                />
              </div>

              <div className="space-y-1">
                <label htmlFor="live-ign-col" className="block text-[11px] text-[#94a3b8]">
                  Ignition Col
                </label>
                <input
                  id="live-ign-col"
                  type="number"
                  min={0}
                  max={63}
                  disabled={isBusy}
                  value={liveParams.ignitionPoints[0]?.[1] ?? 24}
                  onChange={(e) => {
                    const r = liveParams.ignitionPoints[0]?.[0] ?? 26;
                    const c = Math.max(0, Math.min(63, Number(e.target.value) || 0));
                    onChangeLiveParams({ ignitionPoints: [[r, c]] });
                  }}
                  className="w-20 bg-[#0b0e14] border border-[#2a3448] rounded-md px-2.5 py-2 text-xs font-mono text-[#f1f5f9] min-h-[38px] disabled:opacity-50"
                />
              </div>

              <div className="space-y-1">
                <label htmlFor="live-steps" className="block text-[11px] text-[#94a3b8]">
                  Steps
                </label>
                <input
                  id="live-steps"
                  type="number"
                  min={1}
                  max={120}
                  disabled={isBusy}
                  value={liveParams.numSteps}
                  onChange={(e) =>
                    onChangeLiveParams({ numSteps: Math.max(1, Math.min(120, Number(e.target.value) || 1)) })
                  }
                  className="w-20 bg-[#0b0e14] border border-[#2a3448] rounded-md px-2.5 py-2 text-xs font-mono text-[#f1f5f9] min-h-[38px] disabled:opacity-50"
                />
              </div>

              <div className="space-y-1">
                <label htmlFor="live-seed" className="block text-[11px] text-[#94a3b8]">
                  Seed
                </label>
                <input
                  id="live-seed"
                  type="number"
                  min={0}
                  disabled={isBusy}
                  value={liveParams.seed}
                  onChange={(e) =>
                    onChangeLiveParams({ seed: Math.max(0, Number(e.target.value) || 0) })
                  }
                  className="w-24 bg-[#0b0e14] border border-[#2a3448] rounded-md px-2.5 py-2 text-xs font-mono text-[#f1f5f9] min-h-[38px] disabled:opacity-50"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={onStartLiveRun}
                disabled={isBusy}
                className="flex items-center gap-2 px-4 py-2 rounded-md bg-[#ea580c] hover:bg-[#dc4c05] disabled:opacity-50 disabled:cursor-not-allowed text-white text-xs font-semibold transition-colors whitespace-nowrap min-h-[38px]"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                {isBusy ? 'Running...' : 'Start Simulation'}
              </button>

              <button
                type="button"
                onClick={onResetLiveRun}
                disabled={isBusy}
                className="flex items-center gap-1.5 px-3 py-2 rounded-md bg-[#161d2b] hover:bg-[#1f293c] border border-[#232c3d] text-[#cbd5e1] text-xs font-medium disabled:opacity-40 whitespace-nowrap min-h-[38px]"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Clear
              </button>
            </div>
          </div>

          {/* Trajectory frame scrubber (only shows actual received frames) */}
          <div className="flex items-center gap-3 pt-2 border-t border-[#1e2636]">
            <button
              type="button"
              disabled={safeFrameIdx <= 0}
              onClick={() => onScrubLiveFrame(Math.max(0, safeFrameIdx - 1))}
              className="p-1.5 rounded border border-[#232c3d] bg-[#0b0e14] text-[#cbd5e1] disabled:opacity-40"
              aria-label="Previous received frame"
            >
              <SkipBack className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              disabled={safeFrameIdx >= totalFrames - 1}
              onClick={() => onScrubLiveFrame(Math.min(totalFrames - 1, safeFrameIdx + 1))}
              className="p-1.5 rounded border border-[#232c3d] bg-[#0b0e14] text-[#cbd5e1] disabled:opacity-40"
              aria-label="Next received frame"
            >
              <SkipForward className="w-3.5 h-3.5" />
            </button>
            <span className="font-mono text-xs text-[#cbd5e1] tabular-nums w-16 shrink-0">
              {activeFrame ? activeFrame.timeLabel : 'T+00:00'}
            </span>
            <input
              type="range"
              min={0}
              max={Math.max(0, totalFrames - 1)}
              value={safeFrameIdx}
              disabled={totalFrames <= 1}
              onChange={(e) => onScrubLiveFrame(Number(e.target.value))}
              aria-label="Live trajectory frame scrubber"
              className="flex-1 accent-[#ea580c] h-1.5 bg-[#232c3d] rounded-lg cursor-pointer disabled:opacity-40"
            />
            <span className="font-mono text-xs text-[#64748b] tabular-nums shrink-0">
              {totalFrames > 0
                ? `Step ${activeFrame?.timestep ?? 0} / ${liveState.totalSteps}`
                : 'No frames yet'}
              {liveState.progressPct !== null ? ` · ${liveState.progressPct.toFixed(0)}%` : ''}
            </span>
          </div>
        </div>

        {/* Visible Error Banner for failed/timed-out simulations */}
        {liveState.error && (
          <div className="p-3.5 rounded-md bg-[#dc2626]/10 border border-[#dc2626]/35 flex items-start gap-2.5 text-xs">
            <AlertCircle className="w-4 h-4 text-[#f87171] shrink-0 mt-0.5" />
            <div className="space-y-0.5">
              <div className="font-semibold text-[#fca5a5]">
                Simulation Error [{liveState.error.code}]
              </div>
              <div className="text-[#fecaca] font-mono text-[11px]">
                {liveState.error.message}
              </div>
            </div>
          </div>
        )}

        {/* Completion Verification Banner */}
        {liveState.result && (
          <div className="p-3.5 rounded-md bg-[#10b981]/10 border border-[#10b981]/35 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2 text-[#6ee7b7]">
              <CheckCircle2 className="w-4 h-4 shrink-0" />
              <span>
                Completed <strong className="font-mono">{liveState.simulationId}</strong> · Affected:{' '}
                <strong className="font-mono">{liveState.result.affected_area_ha} ha</strong> · Contained cells:{' '}
                <strong className="font-mono">{liveState.result.containment_info.contained_cells}</strong> · Suppressed:{' '}
                <strong className="font-mono">{liveState.result.containment_info.total_cells_suppressed}</strong>
              </span>
            </div>
            <span className="font-mono text-[11px] text-[#34d399]">
              WS == /result grid match: {String(liveState.gridMatchesResult)} · Replayed after done: {liveState.eventsReplayedAfterCompletion}/{liveState.eventsReceived}
            </span>
          </div>
        )}

        {/* Live Telemetry Strip */}
        <div className="panel-surface px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs font-mono tabular-nums">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[#cbd5e1]">
            <span className="text-[#34d399] font-semibold">
              LIVE · {liveState.jobStatus.toUpperCase()}
            </span>
            <span className="text-[#475569]">·</span>
            <span>WS: <strong className="text-[#38bdf8]">{liveState.wsStatus}</strong></span>
            <span className="text-[#475569]">·</span>
            <span>Events: <strong className="text-[#f1f5f9]">{liveState.eventsReceived}</strong></span>
            <span className="text-[#475569]">·</span>
            <span>Seed: <strong className="text-[#f1f5f9]">{liveState.seed ?? liveParams.seed}</strong></span>
            <span className="text-[#475569]">·</span>
            <span>Grid: <strong className="text-[#f1f5f9]">64×64</strong> (100m)</span>
          </div>
          <span className="text-[11px] font-sans text-[#64748b]">
            {effectiveMl.compactBadgeText}
          </span>
        </div>

        {/* Counts + layer toggles */}
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 panel-surface text-xs">
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 tabular-nums">
            <span className="inline-flex items-center gap-1.5 text-[#cbd5e1]">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#1f4232]" aria-hidden="true" />
              Unburned: <strong className="font-mono text-[#f1f5f9]">{displayCounts.unburned}</strong>
            </span>
            <span className="inline-flex items-center gap-1.5 text-[#cbd5e1]">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#ea580c]" aria-hidden="true" />
              Burning: <strong className="font-mono text-[#fb923c]">{displayCounts.burning}</strong>
            </span>
            <span className="inline-flex items-center gap-1.5 text-[#cbd5e1]">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#232830] border border-[#3a4352]" aria-hidden="true" />
              Burned: <strong className="font-mono text-[#e2e8f0]">{displayCounts.burned}</strong>
            </span>
            <span className="inline-flex items-center gap-1.5 text-[#cbd5e1]">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#0f766e]" aria-hidden="true" />
              Contained: <strong className="font-mono text-[#2dd4bf]">{displayCounts.contained}</strong>
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setShowGridLines((p) => !p)}
              className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border text-xs font-medium transition-colors ${
                showGridLines ? 'bg-[#1e293b] border-[#3a4a66] text-[#f8fafc]' : 'bg-[#0b0e14] border-[#232c3d] text-[#94a3b8]'
              }`}
            >
              <Grid3X3 className="w-3.5 h-3.5" />
              Grid lines
            </button>
            <button
              type="button"
              onClick={() => setShowUnits((p) => !p)}
              className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border text-xs font-medium transition-colors ${
                showUnits ? 'bg-[#1e293b] border-[#3a4a66] text-[#f8fafc]' : 'bg-[#0b0e14] border-[#232c3d] text-[#94a3b8]'
              }`}
            >
              <Truck className="w-3.5 h-3.5" />
              Units
            </button>
            <button
              type="button"
              onClick={() => setShowOverlays((p) => !p)}
              className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border text-xs font-medium transition-colors ${
                showOverlays ? 'bg-[#14b8a6]/15 border-[#14b8a6]/40 text-[#5eead4]' : 'bg-[#0b0e14] border-[#232c3d] text-[#94a3b8]'
              }`}
            >
              <Crosshair className="w-3.5 h-3.5" />
              Physics Front
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-stretch">
          <div className="xl:col-span-8 panel-surface p-3 flex flex-col">
            <div className="h-[540px] sm:h-[600px] w-full">
              <FireGrid
                cells={displayCells}
                environmentGrid={null}
                gridWidth={64}
                gridHeight={64}
                layerMode="simulation"
                showUnits={showUnits}
                showUnitPaths={showUnits}
                showGridLines={showGridLines}
                units={activeFrame?.units ?? []}
                predictedFireFront={showOverlays ? predictedFireFront : []}
                selectedCell={selectedPos}
                onSelectCell={handleGridClick}
              />
            </div>
            <p className="mt-2.5 text-[11px] text-[#64748b] px-1">
              Click any cell while idle to update ignition coordinates · Scroll to zoom · Drag to pan · Zero frontend fire physics.
            </p>
          </div>

          <div className="xl:col-span-4 space-y-4">
            <EnvironmentPanel
              ambient={null}
              selectedCell={null}
              selectedPos={selectedPos}
              selectedState={selectedState}
              environmentRef={liveParams.environmentRef}
              nonBurnableCount={liveState.nonBurnableCount}
            />

            <div className="panel-surface p-4 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-[#f1f5f9]">
                  Cell Probability Inspector
                </h3>
                <span className="font-mono text-[11px] text-[#38bdf8]">
                  {effectiveMl.probabilityMode}
                </span>
              </div>
              {inspectedFrontCell ? (
                <div className="grid grid-cols-2 gap-y-1 font-mono text-[#e2e8f0]">
                  <span className="text-[#94a3b8]">Cell:</span>
                  <span>[{inspectedFrontCell.row}, {inspectedFrontCell.col}]</span>
                  <span className="text-[#94a3b8]">p_physics:</span>
                  <span className="text-[#facc15]">{(inspectedFrontCell.p_physics * 100).toFixed(2)}%</span>
                  <span className="text-[#94a3b8]">p_ml:</span>
                  <span className={inspectedFrontCell.p_ml !== null ? 'text-[#34d399]' : 'text-[#64748b]'}>
                    {inspectedFrontCell.p_ml !== null
                      ? `${(inspectedFrontCell.p_ml * 100).toFixed(2)}%`
                      : 'Unavailable (null)'}
                  </span>
                  <span className="text-[#94a3b8]">p_combined:</span>
                  <span className="text-[#64748b]">
                    {inspectedFrontCell.p_combined !== null
                      ? `${(inspectedFrontCell.p_combined * 100).toFixed(2)}%`
                      : 'null (not fused)'}
                  </span>
                </div>
              ) : (
                <p className="text-[#64748b]">
                  {effectiveMl.mlPredictionsProduced
                    ? `ML scored ${effectiveMl.mlScoredCellCount}/${effectiveMl.totalFrontCells} frontier cells. Click a yellow frontier cell on the grid to inspect p_physics vs p_ml.`
                    : effectiveMl.summaryText}
                </p>
              )}
              <p className="text-[11px] text-[#64748b] border-t border-[#1e2636] pt-2">
                {effectiveMl.combinedNote} {effectiveMl.disclaimer}
              </p>
            </div>

            <div className="panel-surface p-4 space-y-2.5">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-[#f1f5f9]">
                  WebSocket Event Log
                </h3>
                <span className="font-mono text-[11px] text-[#64748b]">
                  {liveState.events.length} events
                </span>
              </div>
              <div className="max-h-[260px] overflow-y-auto divide-y divide-[#1e2636] text-xs">
                {liveState.events.length === 0 ? (
                  <p className="py-4 text-[#64748b] text-center">
                    No WebSocket events received yet.
                  </p>
                ) : (
                  liveState.events.slice(0, 15).map((ev) => (
                    <div key={ev.id} className="py-2 space-y-0.5">
                      <div className="flex items-center justify-between font-mono text-[10px] text-[#64748b]">
                        <span>Step {ev.step}</span>
                        <span>{ev.timeLabel}</span>
                      </div>
                      <p className={ev.severity === 'critical' ? 'text-[#fca5a5]' : ev.severity === 'resolved' ? 'text-[#6ee7b7]' : 'text-[#cbd5e1]'}>
                        {ev.message}
                      </p>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // Demo mode (preserved completely)
  if (!frame || !activeScenario || !environmentGrid || !ambient) {
    return null;
  }

  const gridWidth = frame.gridWidth;
  const selectedEnv =
    selectedPos && selectedPos.row < frame.gridHeight && selectedPos.col < gridWidth
      ? environmentGrid[selectedPos.row * gridWidth + selectedPos.col] ?? null
      : null;
  const selectedState =
    selectedPos && selectedPos.row < frame.gridHeight && selectedPos.col < gridWidth
      ? ((frame.cells[selectedPos.row * gridWidth + selectedPos.col] ?? 0) as CellState)
      : null;

  return (
    <div className="space-y-4">
      <SimulationControls
        scenarios={scenarios}
        activeScenarioId={activeScenario.id}
        onChangeScenario={onChangeScenario}
        status={status}
        step={frame.step}
        totalSteps={activeScenario.frames.length || activeScenario.totalSteps}
        timeLabel={frame.timeLabel}
        speed={speed}
        onChangeSpeed={onChangeSpeed}
        onStartOrResume={onStartOrResume}
        onPause={onPause}
        onReset={onReset}
        onStepBack={onStepBack}
        onStepForward={onStepForward}
        onScrub={onScrub}
      />

      <div className="panel-surface px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs font-mono tabular-nums">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[#cbd5e1]">
          <span className="text-[#fde047] font-semibold">DEMO REPLAY FRAME</span>
          <span className="text-[#475569]" aria-hidden="true">·</span>
          <span>Scenario: <strong className="text-[#f1f5f9]">{activeScenario.id}</strong></span>
          <span className="text-[#475569]" aria-hidden="true">·</span>
          <span>Seed: <strong className="text-[#f1f5f9]">{frame.seed}</strong></span>
          <span className="text-[#475569]" aria-hidden="true">·</span>
          <span>Timestep: <strong className="text-[#38bdf8]">{frame.timestep}</strong> ({frame.timeLabel})</span>
          <span className="text-[#475569]" aria-hidden="true">·</span>
          <span>Grid: <strong className="text-[#f1f5f9]">{frame.gridWidth}×{frame.gridHeight}</strong> ({frame.cellSizeMetres}m)</span>
        </div>
        <span className="text-[11px] font-sans text-[#64748b]">{activeScenario.windSummary}</span>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 panel-surface text-xs">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 tabular-nums">
          <span className="inline-flex items-center gap-1.5 text-[#cbd5e1]">
            <span className="w-2.5 h-2.5 rounded-sm bg-[#1f4232]" aria-hidden="true" />
            Unburned: <strong className="font-mono text-[#f1f5f9]">{frame.counts.unburned}</strong>
          </span>
          <span className="inline-flex items-center gap-1.5 text-[#cbd5e1]">
            <span className="w-2.5 h-2.5 rounded-sm bg-[#ea580c]" aria-hidden="true" />
            Burning: <strong className="font-mono text-[#fb923c]">{frame.counts.burning}</strong>
          </span>
          <span className="inline-flex items-center gap-1.5 text-[#cbd5e1]">
            <span className="w-2.5 h-2.5 rounded-sm bg-[#232830] border border-[#3a4352]" aria-hidden="true" />
            Burned: <strong className="font-mono text-[#e2e8f0]">{frame.counts.burned}</strong>
          </span>
          <span className="inline-flex items-center gap-1.5 text-[#cbd5e1]">
            <span className="w-2.5 h-2.5 rounded-sm bg-[#0f766e]" aria-hidden="true" />
            Contained: <strong className="font-mono text-[#2dd4bf]">{frame.counts.contained}</strong>
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setShowGridLines((p) => !p)}
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border text-xs font-medium transition-colors ${
              showGridLines ? 'bg-[#1e293b] border-[#3a4a66] text-[#f8fafc]' : 'bg-[#0b0e14] border-[#232c3d] text-[#94a3b8]'
            }`}
          >
            <Grid3X3 className="w-3.5 h-3.5" />
            Grid lines
          </button>
          <button
            type="button"
            onClick={() => setShowUnits((p) => !p)}
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border text-xs font-medium transition-colors ${
              showUnits ? 'bg-[#1e293b] border-[#3a4a66] text-[#f8fafc]' : 'bg-[#0b0e14] border-[#232c3d] text-[#94a3b8]'
            }`}
          >
            <Truck className="w-3.5 h-3.5" />
            Units
          </button>
          <button
            type="button"
            onClick={() => setShowOverlays((p) => !p)}
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border text-xs font-medium transition-colors ${
              showOverlays ? 'bg-[#14b8a6]/15 border-[#14b8a6]/40 text-[#5eead4]' : 'bg-[#0b0e14] border-[#232c3d] text-[#94a3b8]'
            }`}
          >
            <Crosshair className="w-3.5 h-3.5" />
            Intercept &amp; front
          </button>
          <button
            type="button"
            onClick={() => setShowRiskOverlay((p) => !p)}
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded border text-xs font-medium transition-colors ${
              showRiskOverlay ? 'bg-[#eab308]/15 border-[#eab308]/40 text-[#fde047]' : 'bg-[#0b0e14] border-[#232c3d] text-[#94a3b8]'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            Heuristic Risk Index
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-stretch">
        <div className="xl:col-span-8 panel-surface p-3 flex flex-col">
          <div className="h-[540px] sm:h-[600px] w-full">
            <FireGrid
              cells={frame.cells}
              environmentGrid={environmentGrid}
              gridWidth={frame.gridWidth}
              gridHeight={frame.gridHeight}
              layerMode="simulation"
              showUnits={showUnits}
              showUnitPaths={showUnits}
              showGridLines={showGridLines}
              showRiskOverlay={showRiskOverlay}
              units={frame.units}
              interceptionLocations={showOverlays ? interceptionLocations : []}
              predictedFireFront={showOverlays ? predictedFireFront : []}
              selectedCell={selectedPos}
              onSelectCell={setSelectedPos}
            />
          </div>
          <p className="mt-2.5 text-[11px] text-[#64748b] px-1">
            Scroll to zoom · Drag to pan · Cached canvas base layer for smooth hover · Demo offline fixtures.
          </p>
        </div>

        <div className="xl:col-span-4 space-y-4">
          <EnvironmentPanel
            ambient={ambient}
            selectedCell={selectedEnv}
            selectedState={selectedState}
          />
        </div>
      </div>
    </div>
  );
};
