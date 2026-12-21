import React, { useMemo, useState } from 'react';
import { Play } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { BackendUnavailableState } from '../components/BackendUnavailableState';
import { ComparisonChart, StrategyVisibility } from '../components/ComparisonChart';
import { DemoNotice } from '../components/DemoNotice';
import { LoadingState } from '../components/LoadingState';
import { MetricCard } from '../components/MetricCard';
import {
  BackendErrorInfo,
  DataMode,
  LiveRunParams,
  LiveSimulationState,
  PerformancePayload,
} from '../types';

interface PerformanceAnalysisProps {
  mode: DataMode;
  payload: PerformancePayload | null;
  backendError: BackendErrorInfo | null;
  isConnected: boolean;
  isRetrying: boolean;
  liveParams: LiveRunParams;
  liveState: LiveSimulationState;
  onRunLiveComparison: (strategies: string[]) => void;
  onRetryBackend: () => void;
  onOpenSettings: () => void;
  onSwitchToDemo: () => void;
}

const COMPARE_COLORS: Record<string, string> = {
  no_intervention: '#ef4444',
  conventional_nearest: '#eab308',
  predictive_interception_v2_3: '#10b981',
  predictive_interception_v2_4: '#38bdf8',
  predictive_interception_v2_2: '#a78bfa',
  predictive_interception_v2_1: '#fb923c',
  predictive_interception_v2: '#2dd4bf',
  predictive_interception: '#f472b6',
};

export const PerformanceAnalysis: React.FC<PerformanceAnalysisProps> = ({
  mode,
  payload,
  backendError,
  isConnected,
  isRetrying,
  liveParams,
  liveState,
  onRunLiveComparison,
  onRetryBackend,
  onOpenSettings,
  onSwitchToDemo,
}) => {
  const [visible, setVisible] = useState<StrategyVisibility>({
    uncontrolled: true,
    conventional: true,
    fireline: true,
  });

  const liveRuns = useMemo(
    () => Object.entries(liveState.comparisonRuns),
    [liveState.comparisonRuns]
  );

  const liveChartSeries = useMemo(() => {
    const trajs = liveState.comparisonTrajectories;
    const keys = Object.keys(trajs);
    if (keys.length === 0) return [];
    const maxStep = Math.max(
      0,
      ...keys.flatMap((k) => trajs[k].map((pt) => pt.step))
    );
    const rows: Array<Record<string, number | string>> = [];
    for (let s = 0; s <= maxStep; s++) {
      const row: Record<string, number | string> = { step: s, timeLabel: `T+${String(Math.floor((s * 10) / 60)).padStart(2, '0')}:${String((s * 10) % 60).padStart(2, '0')}` };
      for (const k of keys) {
        const pt = trajs[k].find((p) => p.step === s);
        if (pt) row[k] = pt.affectedAreaHa;
      }
      rows.push(row);
    }
    return rows;
  }, [liveState.comparisonTrajectories]);

  if (mode === 'live' && isRetrying) {
    return (
      <LoadingState
        title="Connecting to backend..."
        detail="Checking backend availability for live strategy benchmarks."
      />
    );
  }

  if (mode === 'live' && !isConnected) {
    return (
      <BackendUnavailableState
        title="Live performance benchmark results unavailable"
        error={backendError}
        onRetry={onRetryBackend}
        onOpenSettings={onOpenSettings}
        onSwitchToDemo={onSwitchToDemo}
        isRetrying={isRetrying}
      />
    );
  }

  // LIVE MODE — actual backend results + real side-by-side comparison via POST /simulate
  if (mode === 'live') {
    const targetStrat =
      liveParams.strategy !== 'no_intervention' && liveParams.strategy !== 'conventional_nearest'
        ? liveParams.strategy
        : 'predictive_interception_v2_3';
    const comparisonSet = ['no_intervention', 'conventional_nearest', targetStrat];
    const activeRes = liveState.result;

    return (
      <div className="space-y-5">
        <DemoNotice
          title="Connected · Actual Backend Simulation Metrics"
          message="All numbers below come strictly from GET /simulation/{id}/result and WS grid_delta trajectories. Underlying fire spread physics are synthetic approximations (not validated on real wildfires)."
          tone="blue"
        />

        <div className="panel-surface p-4 flex flex-wrap items-center justify-between gap-3">
          <div className="text-xs text-[#cbd5e1] space-y-0.5">
            <div className="font-semibold text-[#f1f5f9]">
              Run Real Baseline vs Predictive Comparison
            </div>
            <div className="text-[#64748b] font-mono text-[11px]">
              Seed {liveParams.seed} · Ignition [{liveParams.ignitionPoints[0]?.[0] ?? 26}, {liveParams.ignitionPoints[0]?.[1] ?? 24}] · {liveParams.numSteps} steps · Strategies: {comparisonSet.join(', ')}
            </div>
          </div>
          <button
            type="button"
            disabled={liveState.isComparing}
            onClick={() => onRunLiveComparison(comparisonSet)}
            className="flex items-center gap-2 px-4 py-2 rounded-md bg-[#ea580c] hover:bg-[#dc4c05] disabled:opacity-50 text-white text-xs font-semibold transition-colors whitespace-nowrap"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            {liveState.isComparing ? 'Running comparisons...' : 'Run 3-Strategy Comparison'}
          </button>
        </div>

        {liveState.error && (
          <div className="p-3 rounded-md bg-[#dc2626]/10 border border-[#dc2626]/30 text-[#fca5a5] text-xs font-mono">
            [{liveState.error.code}] {liveState.error.message}
          </div>
        )}

        {activeRes && (
          <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-3">
            <MetricCard label="Strategy" value={activeRes.metadata.strategy_requested} monoValue={false} />
            <MetricCard label="Affected Area" value={`${activeRes.affected_area_ha} ha`} accent="fire" />
            <MetricCard label="Contained Cells" value={activeRes.containment_info.contained_cells} accent="safe" />
            <MetricCard label="Cells Suppressed" value={activeRes.containment_info.total_cells_suppressed} accent="env" />
            <MetricCard
              label="Containment Time"
              value={
                activeRes.containment_info.containment_time_minutes !== null
                  ? `${activeRes.containment_info.containment_time_minutes} min`
                  : 'Not contained'
              }
              accent="warn"
              monoValue={activeRes.containment_info.containment_time_minutes !== null}
            />
            <MetricCard
              label="Total Travel"
              value={`${(activeRes.simulation_metrics.total_travel_distance_m / 1000).toFixed(2)} km`}
            />
          </div>
        )}

        {liveChartSeries.length > 0 && (
          <div className="panel-surface p-4 flex flex-col">
            <div className="mb-3 flex items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-[#f1f5f9]">
                  Affected Area Over Time (Live WS Trajectories)
                </h3>
                <p className="text-xs text-[#64748b] mt-0.5">
                  Computed directly from backend grid_delta summaries across executed strategies.
                </p>
              </div>
              <span className="text-[10px] font-mono text-[#34d399]">CONNECTED · LIVE</span>
            </div>
            <div className="h-[260px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={liveChartSeries} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                  <CartesianGrid stroke="#1e2636" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="timeLabel" tick={{ fill: '#64748b', fontSize: 11, fontFamily: 'IBM Plex Mono' }} axisLine={{ stroke: '#232c3d' }} tickLine={false} />
                  <YAxis tick={{ fill: '#64748b', fontSize: 11, fontFamily: 'IBM Plex Mono' }} axisLine={false} tickLine={false} unit=" ha" width={58} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0e131d',
                      borderColor: '#323f56',
                      borderRadius: '6px',
                      fontSize: '12px',
                      color: '#f1f5f9',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '8px' }} />
                  {Object.keys(liveState.comparisonTrajectories).map((strat) => (
                    <Line
                      key={strat}
                      type="monotone"
                      dataKey={strat}
                      name={strat}
                      stroke={COMPARE_COLORS[strat] ?? '#38bdf8'}
                      strokeWidth={2}
                      dot={false}
                      isAnimationActive={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        <div className="panel-surface overflow-hidden">
          <div className="p-4 border-b border-[#232c3d] flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-[#f1f5f9]">
              Completed Strategy Results ({liveRuns.length})
            </h3>
            <span className="font-mono text-[11px] text-[#64748b]">
              Zero placeholder data
            </span>
          </div>
          {liveRuns.length === 0 ? (
            <p className="p-8 text-center text-xs text-[#64748b]">
              No completed live runs yet. Click &ldquo;Run 3-Strategy Comparison&rdquo; above or start a simulation on Live Simulation.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-[#0e131d] border-b border-[#232c3d]">
                  <tr>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8]">Strategy</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Affected (ha)</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Burning</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Burned</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Contained</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Suppressed</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Cont. Time</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Travel (m)</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Reassign.</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Zero-Act</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1a2232] font-mono tabular-nums">
                  {liveRuns.map(([strat, r]) => (
                    <tr key={strat} className="hover:bg-[#161d2b]">
                      <td className="px-3 py-3 text-[#f1f5f9] font-semibold">{strat}</td>
                      <td className="px-3 py-3 text-right text-[#e2e8f0]">{r.affected_area_ha.toFixed(2)}</td>
                      <td className="px-3 py-3 text-right text-[#fb923c]">{r.simulation_metrics.final_burning_cells}</td>
                      <td className="px-3 py-3 text-right text-[#cbd5e1]">{r.simulation_metrics.final_burned_cells}</td>
                      <td className="px-3 py-3 text-right text-[#2dd4bf]">{r.simulation_metrics.final_contained_cells}</td>
                      <td className="px-3 py-3 text-right text-[#34d399]">{r.containment_info.total_cells_suppressed}</td>
                      <td className="px-3 py-3 text-right">
                        {r.containment_info.containment_time_minutes !== null ? (
                          <span className="text-[#e2e8f0]">{r.containment_info.containment_time_minutes} min</span>
                        ) : (
                          <span className="text-[#f87171] font-sans">Not contained</span>
                        )}
                      </td>
                      <td className="px-3 py-3 text-right text-[#e2e8f0]">{r.simulation_metrics.total_travel_distance_m.toFixed(0)}</td>
                      <td className="px-3 py-3 text-right text-[#cbd5e1]">{r.simulation_metrics.target_reassignments}</td>
                      <td className="px-3 py-3 text-right text-[#cbd5e1]">{r.simulation_metrics.zero_action_steps}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {activeRes && activeRes.unit_statistics.length > 0 && (
          <div className="panel-surface overflow-hidden">
            <div className="p-4 border-b border-[#232c3d]">
              <h3 className="text-sm font-semibold text-[#f1f5f9]">
                Per-Unit Statistics — {activeRes.metadata.strategy_requested}
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                <thead className="bg-[#0e131d] border-b border-[#232c3d]">
                  <tr>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8]">Unit</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8]">Final Pos</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8]">Status</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Suppressed</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Cap. Remaining</th>
                    <th className="px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Travel (m)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1a2232]">
                  {activeRes.unit_statistics.map((u) => (
                    <tr key={u.unit_id} className="hover:bg-[#161d2b]">
                      <td className="px-3 py-2.5 text-[#f1f5f9]">{u.unit_id}</td>
                      <td className="px-3 py-2.5 text-[#cbd5e1]">[{u.final_row}, {u.final_col}]</td>
                      <td className="px-3 py-2.5 text-[#38bdf8]">{u.status}</td>
                      <td className="px-3 py-2.5 text-right text-[#34d399]">{u.cells_suppressed}</td>
                      <td className="px-3 py-2.5 text-right text-[#cbd5e1]">{u.remaining_capacity} / {u.suppression_capacity}</td>
                      <td className="px-3 py-2.5 text-right text-[#e2e8f0]">{u.travel_distance_m.toFixed(0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    );
  }

  // Demo mode (unchanged)
  if (!payload) return null;

  const toggleStrategy = (key: keyof StrategyVisibility) => {
    setVisible((prev) => {
      const next = { ...prev, [key]: !prev[key] };
      if (!next.uncontrolled && !next.conventional && !next.fireline) return prev;
      return next;
    });
  };

  return (
    <div className="space-y-5">
      <DemoNotice
        title="Demo · Illustrative Comparison Data Only (Not Actual Benchmark Results)"
        message={payload.note}
        tone="amber"
      />

      <div className="panel-surface p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="text-xs text-[#cbd5e1]">
          <span className="font-medium">Compare strategies:</span>
          {payload.scenarioId && (
            <span className="ml-2 font-mono text-[11px] text-[#64748b]">
              Scenario {payload.scenarioId} · Seed {payload.seed ?? '—'}
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => toggleStrategy('uncontrolled')}
            className={`flex items-center gap-2 px-3 py-1.5 rounded border text-xs font-medium transition-colors ${
              visible.uncontrolled
                ? 'bg-[#ef4444]/12 border-[#ef4444]/40 text-[#fca5a5]'
                : 'bg-[#0b0e14] border-[#232c3d] text-[#64748b]'
            }`}
          >
            <span className="w-2 h-2 rounded-full bg-[#ef4444]" aria-hidden="true" />
            1. No intervention
          </button>
          <button
            type="button"
            onClick={() => toggleStrategy('conventional')}
            className={`flex items-center gap-2 px-3 py-1.5 rounded border text-xs font-medium transition-colors ${
              visible.conventional
                ? 'bg-[#eab308]/12 border-[#eab308]/40 text-[#fde047]'
                : 'bg-[#0b0e14] border-[#232c3d] text-[#64748b]'
            }`}
          >
            <span className="w-2 h-2 rounded-full bg-[#eab308]" aria-hidden="true" />
            2. Conventional nearest-fire
          </button>
          <button
            type="button"
            onClick={() => toggleStrategy('fireline')}
            className={`flex items-center gap-2 px-3 py-1.5 rounded border text-xs font-medium transition-colors ${
              visible.fireline
                ? 'bg-[#10b981]/12 border-[#10b981]/40 text-[#6ee7b7]'
                : 'bg-[#0b0e14] border-[#232c3d] text-[#64748b]'
            }`}
          >
            <span className="w-2 h-2 rounded-full bg-[#10b981]" aria-hidden="true" />
            3. Predictive interception
          </button>
        </div>
      </div>

      <ComparisonChart
        mode="progression"
        series={payload.series}
        title="Fire Progression Over Time"
        subtitle="Cumulative burned area in hectares across simulation timesteps"
        unit="ha"
        sourceTag="demo"
        visible={visible}
      />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <ComparisonChart mode="metric" summaries={payload.summaries} metricKey="burnedAreaHa" title="Burned Area" subtitle="Total scarred area at simulation horizon (ha)" unit="ha" sourceTag="demo" visible={visible} />
        <ComparisonChart mode="metric" summaries={payload.summaries} metricKey="containmentTimeMin" title="Containment Time" subtitle="Minutes until active burning cells drop to threshold (null = not contained)" unit="min" sourceTag="demo" visible={visible} />
        <ComparisonChart mode="metric" summaries={payload.summaries} metricKey="containmentRatePct" title="Containment Rate" subtitle="Percentage of affected perimeter contained" unit="%" sourceTag="demo" visible={visible} />
        <ComparisonChart mode="metric" summaries={payload.summaries} metricKey="meanResponseTimeMin" title="Mean Response Time" subtitle="Average dispatch arrival time across units (null = no dispatch)" unit="min" sourceTag="demo" visible={visible} />
        <ComparisonChart mode="metric" summaries={payload.summaries} metricKey="resourceConsumptionKL" title="Resource Consumption" subtitle="Total water & retardant deployed (kilolitres)" unit="kL" sourceTag="demo" visible={visible} />
        <ComparisonChart mode="metric" summaries={payload.summaries} metricKey="unitTravelDistanceKm" title="Unit Travel Distance" subtitle="Combined fleet dispatch distance travelled (km)" unit="km" sourceTag="demo" visible={visible} />
      </div>
    </div>
  );
};
