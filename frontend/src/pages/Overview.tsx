import React from 'react';
import { ArrowRight } from 'lucide-react';
import {
  Area,
  AreaChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { BackendUnavailableState } from '../components/BackendUnavailableState';
import { DemoNotice } from '../components/DemoNotice';
import { EnvironmentPanel } from '../components/EnvironmentPanel';
import { FireGrid } from '../components/FireGrid';
import { LoadingState } from '../components/LoadingState';
import { MetricCard } from '../components/MetricCard';
import {
  AmbientConditions,
  ApiHealthResponse,
  BackendErrorInfo,
  DataMode,
  EnvironmentCell,
  LiveSimulationState,
  PageId,
  SimulationEvent,
  SimulationFrame,
  SimulationScenario,
} from '../types';
import { DerivedMlStatus, deriveMlStatus } from '../utils/mlStatus';

interface OverviewProps {
  mode: DataMode;
  scenario: SimulationScenario | null;
  frame: SimulationFrame | null;
  environmentGrid: EnvironmentCell[] | null;
  ambient: AmbientConditions | null;
  datasetRecordCount: number | null;
  recentEvents: SimulationEvent[];
  backendError: BackendErrorInfo | null;
  isConnected: boolean;
  isRetrying: boolean;
  health: ApiHealthResponse | null;
  liveState: LiveSimulationState;
  mlStatus?: DerivedMlStatus;
  onRetryBackend: () => void;
  onOpenSettings: () => void;
  onSwitchToDemo: () => void;
  onNavigate: (page: PageId) => void;
}

const SEVERITY_LABEL: Record<SimulationEvent['severity'], { label: string; className: string }> = {
  info: { label: 'Info', className: 'text-[#38bdf8]' },
  warning: { label: 'Warning', className: 'text-[#facc15]' },
  critical: { label: 'Alert', className: 'text-[#f87171]' },
  resolved: { label: 'Contained', className: 'text-[#34d399]' },
};

export const Overview: React.FC<OverviewProps> = ({
  mode,
  scenario,
  frame,
  environmentGrid,
  ambient,
  datasetRecordCount,
  recentEvents,
  backendError,
  isConnected,
  isRetrying,
  health,
  liveState,
  mlStatus: mlStatusProp,
  onRetryBackend,
  onOpenSettings,
  onSwitchToDemo,
  onNavigate,
}) => {
  if (mode === 'live' && isRetrying) {
    return (
      <LoadingState
        title="Connecting to FIRELINE backend..."
        detail="Checking GET /health and GET /capabilities."
      />
    );
  }

  if (mode === 'live' && !isConnected) {
    return (
      <BackendUnavailableState
        title="Live backend disconnected"
        error={backendError}
        onRetry={onRetryBackend}
        onOpenSettings={onOpenSettings}
        onSwitchToDemo={onSwitchToDemo}
        isRetrying={isRetrying}
      />
    );
  }

  // Live connected state (works before AND after starting a simulation!)
  if (mode === 'live') {
    const activeFrame = frame;
    const activeUnits = activeFrame
      ? activeFrame.units.filter((u) => u.status === 'Moving' || u.status === 'Fighting').length
      : 0;
    const availableUnits = activeFrame
      ? activeFrame.units.filter((u) => u.status === 'Available').length
      : 0;
    const totalUnits = activeFrame ? activeFrame.units.length : 0;

    const affectedHa =
      liveState.result?.affected_area_ha ??
      (activeFrame
        ? Number(
            (((activeFrame.counts.burning + activeFrame.counts.burned) *
              activeFrame.cellSizeMetres *
              activeFrame.cellSizeMetres) /
              10000).toFixed(2)
          )
        : 0);

    const chartData =
      liveState.trajectory.length > 0
        ? liveState.trajectory.map((t) => ({
            time: t.timeLabel,
            burning: t.burning,
            burned: t.burned,
            contained: t.contained,
          }))
        : [];

    const effectiveMl = mlStatusProp ?? deriveMlStatus(mode, health, liveState);
    const mlStatusLabel = health?.ml_model.status ?? 'unknown';
    const emptyCells = new Uint8Array(64 * 64);

    return (
      <div className="space-y-6">
        <DemoNotice
          title={`Status: Connected · FastAPI Backend (${liveState.jobStatus.toUpperCase()})`}
          message={
            liveState.simulationId
              ? `Simulation ${liveState.simulationId} · Strategy: ${liveState.strategy ?? '—'} · Seed: ${liveState.seed ?? '—'} · Step ${liveState.currentStep}/${liveState.totalSteps} · WS events: ${liveState.eventsReceived} (${effectiveMl.compactBadgeText}).`
              : `Backend reachable via GET /health & GET /capabilities. ${effectiveMl.summaryText}`
          }
          tone="blue"
        />

        {liveState.error && (
          <div className="p-3 rounded-md bg-[#dc2626]/10 border border-[#dc2626]/30 text-[#fca5a5] text-xs font-mono">
            [{liveState.error.code}] {liveState.error.message}
          </div>
        )}

        <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-8 gap-3">
          <MetricCard
            label="Backend Status"
            value={health?.status === 'ok' ? 'OK' : 'Degraded'}
            subtext={`Sim: ${health?.simulator.status ?? '—'}`}
            accent="safe"
          />
          <MetricCard
            label="Sim Status"
            value={liveState.jobStatus}
            subtext={liveState.simulationId ? liveState.simulationId.slice(0, 10) : 'Idle'}
            accent={liveState.jobStatus === 'failed' ? 'fire' : liveState.jobStatus === 'completed' ? 'safe' : 'env'}
            monoValue={false}
          />
          <MetricCard
            label="Timestep"
            value={`${liveState.currentStep} / ${liveState.totalSteps || 0}`}
            subtext={activeFrame ? activeFrame.timeLabel : 'Not started'}
            accent="env"
          />
          <MetricCard
            label="Affected Area"
            value={`${affectedHa} ha`}
            subtext={activeFrame ? `${activeFrame.counts.burning} burning` : 'Pending run'}
            accent="fire"
          />
          <MetricCard
            label="Burned Cells"
            value={activeFrame ? activeFrame.counts.burned : 0}
            subtext="State 2"
          />
          <MetricCard
            label="Contained Cells"
            value={activeFrame ? activeFrame.counts.contained : 0}
            subtext="State 3"
            accent="safe"
          />
          <MetricCard
            label="Available Units"
            value={`${availableUnits} / ${totalUnits}`}
            subtext="Live status"
            accent="safe"
          />
          <MetricCard
            label="Active Units"
            value={`${activeUnits} / ${totalUnits}`}
            subtext="Moving or fighting"
            accent="warn"
          />
        </div>

        <div className="grid grid-cols-1 xl:grid-cols-3 gap-6 items-stretch">
          <div className="xl:col-span-2 panel-surface p-4 flex flex-col">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div>
                <h2 className="text-base font-semibold text-[#f1f5f9]">
                  Live Simulation Snapshot
                </h2>
                <p className="text-xs text-[#64748b] mt-0.5 font-mono tabular-nums">
                  {activeFrame
                    ? `${liveState.strategy ?? ''} · Seed ${liveState.seed ?? '—'} · Step ${activeFrame.timestep} (${activeFrame.timeLabel}) · ${activeFrame.gridWidth}×${activeFrame.gridHeight}`
                    : 'No active simulation grid yet — click Open Live Simulation to execute POST /simulate'}
                </p>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('simulation')}
                className="flex items-center gap-1.5 px-3 py-2 rounded-md bg-[#ea580c] hover:bg-[#dc4c05] text-white text-xs font-semibold transition-colors whitespace-nowrap"
              >
                Open Live Simulation
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="flex-1 min-h-[340px]">
              <FireGrid
                cells={activeFrame ? activeFrame.cells : emptyCells}
                environmentGrid={null}
                gridWidth={activeFrame?.gridWidth ?? 64}
                gridHeight={activeFrame?.gridHeight ?? 64}
                units={activeFrame?.units ?? []}
                showUnits={Boolean(activeFrame)}
                showGridLines={false}
                interactive={false}
                compact
              />
            </div>

            <div className="mt-3 pt-3 border-t border-[#1e2636] flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-[#94a3b8]">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-[#1f4232]" aria-hidden="true" />
                0 Unburned ({activeFrame ? activeFrame.counts.unburned : 4096})
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-[#ea580c]" aria-hidden="true" />
                1 Burning ({activeFrame ? activeFrame.counts.burning : 0})
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-[#232830] border border-[#3a4352]" aria-hidden="true" />
                2 Burned ({activeFrame ? activeFrame.counts.burned : 0})
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-[#0f766e]" aria-hidden="true" />
                3 Contained ({activeFrame ? activeFrame.counts.contained : 0})
              </span>
            </div>
          </div>

          <EnvironmentPanel
            ambient={null}
            environmentRef={liveState.environmentRef}
            nonBurnableCount={liveState.nonBurnableCount}
          />
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="panel-surface p-4 flex flex-col justify-between gap-4">
            <div>
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-[#f1f5f9]">
                  Model &amp; Validation Status (Live)
                </h3>
                <button
                  type="button"
                  onClick={() => onNavigate('prediction')}
                  className="text-xs text-[#38bdf8] hover:text-[#7dd3fc] whitespace-nowrap"
                >
                  Inspect front
                </button>
              </div>
              <p className="mt-1 text-xs text-[#64748b]">
                {effectiveMl.summaryText} {effectiveMl.disclaimer}
              </p>

              <div className="mt-4 space-y-2.5">
                <div className="flex items-center justify-between text-xs pb-2 border-b border-[#1e2636]">
                  <span className="text-[#94a3b8]">Model artifact present</span>
                  <span className={`font-mono font-semibold ${effectiveMl.artifactPresent ? 'text-[#34d399]' : 'text-[#f87171]'}`}>
                    {effectiveMl.artifactPresent ? `Yes (${mlStatusLabel})` : 'No'}
                  </span>
                </div>
                <div className="flex items-center justify-between text-xs pb-2 border-b border-[#1e2636]">
                  <span className="text-[#94a3b8]">Runtime loadable</span>
                  <span className={`font-mono font-semibold ${effectiveMl.runtimeLoadable ? 'text-[#34d399]' : 'text-[#f87171]'}`}>
                    {effectiveMl.runtimeLoadable ? `Yes (${effectiveMl.modelId ?? 'ready'})` : 'No'}
                  </span>
                </div>
                <div className="flex items-center justify-between text-xs pb-2 border-b border-[#1e2636]">
                  <span className="text-[#94a3b8]">ML predictions in latest run</span>
                  <span className={`font-mono font-semibold ${effectiveMl.mlPredictionsProduced ? 'text-[#34d399]' : 'text-[#facc15]'}`}>
                    {effectiveMl.mlPredictionsProduced
                      ? `Yes (${effectiveMl.mlScoredCellCount} cells)`
                      : 'None yet'}
                  </span>
                </div>
                <div className="flex items-center justify-between text-xs pb-2 border-b border-[#1e2636]">
                  <span className="text-[#94a3b8]">Probability mode / Combined</span>
                  <span className="font-mono font-semibold text-[#38bdf8]">
                    {effectiveMl.probabilityMode} · {effectiveMl.pCombinedAvailable ? 'fused' : 'p_combined=null'}
                  </span>
                </div>
                <div className="flex items-center justify-between text-xs pb-2 border-b border-[#1e2636]">
                  <span className="text-[#94a3b8]">Real-world validated</span>
                  <span className="font-mono font-semibold text-[#f87171]">
                    {String(effectiveMl.validatedOnRealWildfires)}
                  </span>
                </div>
                <div className="flex items-center justify-between text-xs">
                  <span className="text-[#94a3b8]">Analyzed dataset rows</span>
                  <span className="font-mono font-semibold text-[#e2e8f0] tabular-nums">
                    {datasetRecordCount !== null ? datasetRecordCount.toLocaleString() : 'Run /analyze'}
                  </span>
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={() => onNavigate('dataset')}
              className="w-full py-2 px-3 rounded-md bg-[#161d2b] hover:bg-[#1f293c] border border-[#232c3d] text-xs font-medium text-[#e2e8f0] transition-colors"
            >
              Open Dataset Explorer
            </button>
          </div>

          <div className="panel-surface p-4 flex flex-col">
            <div className="flex items-center justify-between gap-2 mb-3">
              <h3 className="text-sm font-semibold text-[#f1f5f9]">
                Cell Progression (Live WS)
              </h3>
              <span className="font-mono text-[11px] text-[#64748b] tabular-nums">
                {chartData.length} step(s)
              </span>
            </div>
            <div className="flex-1 min-h-[190px] w-full flex items-center justify-center">
              {chartData.length === 0 ? (
                <p className="text-xs text-[#64748b] text-center px-4">
                  Start a live simulation to plot real grid_delta cell counts over time.
                </p>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={chartData} margin={{ top: 6, right: 8, left: -12, bottom: 0 }}>
                    <XAxis dataKey="time" tick={{ fill: '#64748b', fontSize: 10, fontFamily: 'IBM Plex Mono' }} axisLine={{ stroke: '#232c3d' }} tickLine={false} />
                    <YAxis tick={{ fill: '#64748b', fontSize: 10, fontFamily: 'IBM Plex Mono' }} axisLine={false} tickLine={false} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0e131d',
                        borderColor: '#323f56',
                        borderRadius: '6px',
                        fontSize: '12px',
                        color: '#f1f5f9',
                      }}
                    />
                    <Area type="monotone" dataKey="burned" name="Burned" stackId="1" stroke="#64748b" fill="#334155" fillOpacity={0.5} />
                    <Area type="monotone" dataKey="burning" name="Burning" stackId="1" stroke="#ea580c" fill="#ea580c" fillOpacity={0.45} />
                    <Area type="monotone" dataKey="contained" name="Contained" stackId="1" stroke="#14b8a6" fill="#14b8a6" fillOpacity={0.4} />
                  </AreaChart>
                </ResponsiveContainer>
              )}
            </div>
          </div>

          <div className="panel-surface p-4 flex flex-col">
            <div className="flex items-center justify-between gap-2 mb-3">
              <h3 className="text-sm font-semibold text-[#f1f5f9]">
                Live WebSocket Events
              </h3>
              <span className="font-mono text-[11px] text-[#64748b] tabular-nums">
                {recentEvents.length} logged
              </span>
            </div>
            <div className="divide-y divide-[#1e2636] max-h-[210px] overflow-y-auto flex-1">
              {recentEvents.length === 0 ? (
                <p className="py-6 text-xs text-[#64748b] text-center">
                  Start a live simulation to inspect WebSocket unit and completion events.
                </p>
              ) : (
                recentEvents.slice(0, 8).map((ev) => (
                  <div key={ev.id} className="py-2.5 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className={`font-semibold ${SEVERITY_LABEL[ev.severity].className}`}>
                        {SEVERITY_LABEL[ev.severity].label}
                      </span>
                      <span className="font-mono text-[11px] text-[#64748b] tabular-nums">{ev.timeLabel}</span>
                    </div>
                    <p className="mt-1 text-[#cbd5e1] leading-snug">{ev.message}</p>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    );
  }

  // Demo mode (unchanged visual layout & fixtures)
  if (!frame || !scenario || !environmentGrid || !ambient) {
    return null;
  }

  const activeUnits = frame.units.filter(
    (u) => u.status === 'Moving' || u.status === 'Fighting'
  ).length;
  const availableUnits = frame.units.filter((u) => u.status === 'Available').length;

  const progressionChart =
    scenario.frames.length > 0
      ? scenario.frames
          .slice(0, Math.max(frame.step + 1, 2))
          .map((f) => ({
            time: f.timeLabel,
            burning: f.counts.burning,
            burned: f.counts.burned,
            contained: f.counts.contained,
          }))
      : [
          {
            time: frame.timeLabel,
            burning: frame.counts.burning,
            burned: frame.counts.burned,
            contained: frame.counts.contained,
          },
        ];

  const highRiskCount = environmentGrid.filter((c) => c.heuristicRiskIndex >= 0.72).length;
  const moderateRiskCount = environmentGrid.filter(
    (c) => c.heuristicRiskIndex >= 0.48 && c.heuristicRiskIndex < 0.72
  ).length;

  return (
    <div className="space-y-6">
      <DemoNotice
        title="Status: Demo · Offline Local Fixtures"
        message="Values below come from local pre-authored replay frames (not live backend telemetry or trained ML predictions). Use Connection Settings in the top bar to switch to Live Mode."
        tone="amber"
      />

      <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-8 gap-3">
        <MetricCard
          label="Grid Size"
          value={`${frame.gridWidth} × ${frame.gridHeight}`}
          subtext={`${(frame.gridWidth * frame.gridHeight).toLocaleString()} cells`}
        />
        <MetricCard label="Seed" value={frame.seed} subtext="Demo seed" />
        <MetricCard
          label="Timestep"
          value={frame.timestep}
          subtext={`${frame.timeLabel} · ${scenario.intervalMinutes}m step`}
          accent="env"
        />
        <MetricCard
          label="Burning Cells"
          value={frame.counts.burning}
          subtext={`${frame.counts.burning} active`}
          accent="fire"
        />
        <MetricCard label="Burned Cells" value={frame.counts.burned} subtext="Scarred area" />
        <MetricCard
          label="Contained Cells"
          value={frame.counts.contained}
          subtext="Held perimeter"
          accent="safe"
        />
        <MetricCard
          label="Available Units"
          value={`${availableUnits} / ${frame.units.length}`}
          subtext="Ready for dispatch"
          accent="safe"
        />
        <MetricCard
          label="Active Units"
          value={`${activeUnits} / ${frame.units.length}`}
          subtext="Moving or fighting"
          accent="warn"
        />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6 items-stretch">
        <div className="xl:col-span-2 panel-surface p-4 flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h2 className="text-base font-semibold text-[#f1f5f9]">
                Wildfire Overview — {scenario.name}
              </h2>
              <p className="text-xs text-[#64748b] mt-0.5 font-mono tabular-nums">
                {scenario.id} · Seed {frame.seed} · Timestep {frame.timestep} ({frame.timeLabel}) · {frame.gridWidth}×{frame.gridHeight} ({frame.cellSizeMetres}m) · Demo
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('simulation')}
              className="flex items-center gap-1.5 px-3 py-2 rounded-md bg-[#ea580c] hover:bg-[#dc4c05] text-white text-xs font-semibold transition-colors whitespace-nowrap"
            >
              Open Live Simulation
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="flex-1 min-h-[340px]">
            <FireGrid
              cells={frame.cells}
              environmentGrid={environmentGrid}
              gridWidth={frame.gridWidth}
              gridHeight={frame.gridHeight}
              units={frame.units}
              showUnits
              showGridLines={false}
              interactive={false}
              compact
            />
          </div>

          <div className="mt-3 pt-3 border-t border-[#1e2636] flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-[#94a3b8]">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#1f4232]" aria-hidden="true" />
              0 Unburned ({frame.counts.unburned})
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#ea580c]" aria-hidden="true" />
              1 Burning ({frame.counts.burning})
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#232830] border border-[#3a4352]" aria-hidden="true" />
              2 Burned ({frame.counts.burned})
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#0f766e]" aria-hidden="true" />
              3 Contained ({frame.counts.contained})
            </span>
          </div>
        </div>

        <EnvironmentPanel ambient={ambient} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="panel-surface p-4 flex flex-col justify-between gap-4">
          <div>
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-[#f1f5f9]">
                Heuristic Risk Index (Demo)
              </h3>
              <button
                type="button"
                onClick={() => onNavigate('prediction')}
                className="text-xs text-[#38bdf8] hover:text-[#7dd3fc] whitespace-nowrap"
              >
                Inspect heatmap
              </button>
            </div>
            <p className="mt-1 text-xs text-[#64748b]">
              Terrain Heuristic Risk Index only — NOT trained ML ignition predictions.
            </p>

            <div className="mt-4 space-y-3">
              <div className="flex items-center justify-between text-xs pb-2 border-b border-[#1e2636]">
                <span className="text-[#94a3b8]">High index cells (&ge;72%)</span>
                <span className="font-mono font-semibold text-[#fb923c] tabular-nums">{highRiskCount}</span>
              </div>
              <div className="flex items-center justify-between text-xs pb-2 border-b border-[#1e2636]">
                <span className="text-[#94a3b8]">Moderate index cells (48–71%)</span>
                <span className="font-mono font-semibold text-[#facc15] tabular-nums">{moderateRiskCount}</span>
              </div>
              <div className="flex items-center justify-between text-xs pb-2 border-b border-[#1e2636]">
                <span className="text-[#94a3b8]">Indexed dataset records</span>
                <span className="font-mono font-semibold text-[#e2e8f0] tabular-nums">
                  {datasetRecordCount !== null ? datasetRecordCount.toLocaleString() : 'Not supplied'}
                </span>
              </div>
              <div className="flex items-center justify-between text-xs">
                <span className="text-[#94a3b8]">ML model training status</span>
                <span className="font-mono font-semibold text-[#facc15]">Demo mode</span>
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={() => onNavigate('dataset')}
            className="w-full py-2 px-3 rounded-md bg-[#161d2b] hover:bg-[#1f293c] border border-[#232c3d] text-xs font-medium text-[#e2e8f0] transition-colors"
          >
            Open Dataset Explorer
          </button>
        </div>

        <div className="panel-surface p-4 flex flex-col">
          <div className="flex items-center justify-between gap-2 mb-3">
            <h3 className="text-sm font-semibold text-[#f1f5f9]">
              Cell Progression (Demo)
            </h3>
            <span className="font-mono text-[11px] text-[#64748b] tabular-nums">
              Step {frame.timestep} · {frame.timeLabel}
            </span>
          </div>
          <div className="flex-1 min-h-[190px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={progressionChart} margin={{ top: 6, right: 8, left: -12, bottom: 0 }}>
                <XAxis dataKey="time" tick={{ fill: '#64748b', fontSize: 10, fontFamily: 'IBM Plex Mono' }} axisLine={{ stroke: '#232c3d' }} tickLine={false} />
                <YAxis tick={{ fill: '#64748b', fontSize: 10, fontFamily: 'IBM Plex Mono' }} axisLine={false} tickLine={false} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0e131d',
                    borderColor: '#323f56',
                    borderRadius: '6px',
                    fontSize: '12px',
                    color: '#f1f5f9',
                  }}
                />
                <Area type="monotone" dataKey="burned" name="Burned" stackId="1" stroke="#64748b" fill="#334155" fillOpacity={0.5} />
                <Area type="monotone" dataKey="burning" name="Burning" stackId="1" stroke="#ea580c" fill="#ea580c" fillOpacity={0.45} />
                <Area type="monotone" dataKey="contained" name="Contained" stackId="1" stroke="#14b8a6" fill="#14b8a6" fillOpacity={0.4} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-surface p-4 flex flex-col">
          <div className="flex items-center justify-between gap-2 mb-3">
            <h3 className="text-sm font-semibold text-[#f1f5f9]">
              Simulation Events (Demo)
            </h3>
            <span className="font-mono text-[11px] text-[#64748b] tabular-nums">
              {recentEvents.length} logged
            </span>
          </div>
          <div className="divide-y divide-[#1e2636] max-h-[210px] overflow-y-auto flex-1">
            {recentEvents.length === 0 ? (
              <p className="py-6 text-xs text-[#64748b] text-center">
                Start or step the simulation to inspect frame events.
              </p>
            ) : (
              recentEvents.slice(0, 8).map((ev) => (
                <div key={ev.id} className="py-2.5 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className={`font-semibold ${SEVERITY_LABEL[ev.severity].className}`}>
                      {SEVERITY_LABEL[ev.severity].label}
                    </span>
                    <span className="font-mono text-[11px] text-[#64748b] tabular-nums">{ev.timeLabel}</span>
                  </div>
                  <p className="mt-1 text-[#cbd5e1] leading-snug">{ev.message}</p>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
