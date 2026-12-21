import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { PerformanceStrategyPoint, StrategySummary } from '../types';

export type StrategyVisibility = {
  uncontrolled: boolean;
  conventional: boolean;
  fireline: boolean;
};

interface ComparisonChartProps {
  mode: 'progression' | 'metric';
  series?: PerformanceStrategyPoint[];
  summaries?: StrategySummary[];
  metricKey?:
    | 'burnedAreaHa'
    | 'burnedFractionPct'
    | 'containmentTimeMin'
    | 'containmentRatePct'
    | 'resourceConsumptionKL'
    | 'unitTravelDistanceKm'
    | 'meanResponseTimeMin'
    | 'suppressionEvents';
  title: string;
  subtitle: string;
  unit: string;
  sourceTag?: 'demo' | 'live';
  visible: StrategyVisibility;
}

const COLOR_MAP = {
  uncontrolled: '#ef4444',
  conventional: '#eab308',
  fireline: '#10b981',
};

export const ComparisonChart: React.FC<ComparisonChartProps> = ({
  mode,
  series = [],
  summaries = [],
  metricKey = 'burnedAreaHa',
  title,
  subtitle,
  unit,
  sourceTag = 'demo',
  visible,
}) => {
  const activeSummaries = summaries.filter((s) => visible[s.id]);

  // Properly separate null values (e.g. uncontained strategies) so they NEVER render as misleading 0 bars!
  const numericBarData = activeSummaries
    .filter((s) => s[metricKey] !== null && s[metricKey] !== undefined)
    .map((s) => ({
      name: s.shortLabel,
      value: s[metricKey] as number,
      fill: COLOR_MAP[s.id],
    }));

  const nullStrategies = activeSummaries.filter(
    (s) => s[metricKey] === null || s[metricKey] === undefined
  );

  const tagSuffix = sourceTag === 'live' ? 'live' : 'demo';

  return (
    <div className="panel-surface p-4 flex flex-col">
      <div className="mb-4 flex items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-[#f1f5f9]">{title}</h3>
          <p className="mt-0.5 text-xs text-[#64748b]">{subtitle}</p>
        </div>
        <span
          className={`text-[10px] font-mono shrink-0 ${
            sourceTag === 'live' ? 'text-[#34d399]' : 'text-[#fde047]'
          }`}
        >
          {sourceTag === 'live' ? 'CONNECTED · LIVE' : 'DEMO DATA'}
        </span>
      </div>

      <div className="h-[240px] w-full">
        {mode === 'metric' && numericBarData.length === 0 ? (
          <div className="h-full flex items-center justify-center text-xs text-[#64748b] text-center px-4">
            No numeric value recorded for the selected strategies ({metricKey === 'containmentTimeMin' ? 'not contained within simulation window' : 'not available'}).
          </div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            {mode === 'progression' ? (
              <LineChart data={series} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                <CartesianGrid stroke="#1e2636" strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="timeLabel"
                  tick={{ fill: '#64748b', fontSize: 11, fontFamily: 'IBM Plex Mono' }}
                  axisLine={{ stroke: '#232c3d' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: '#64748b', fontSize: 11, fontFamily: 'IBM Plex Mono' }}
                  axisLine={false}
                  tickLine={false}
                  unit={` ${unit}`}
                  width={58}
                />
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
                {visible.uncontrolled && (
                  <Line
                    type="monotone"
                    dataKey="uncontrolledBurnedHa"
                    name={`No intervention (${tagSuffix})`}
                    stroke={COLOR_MAP.uncontrolled}
                    strokeWidth={2}
                    dot={false}
                  />
                )}
                {visible.conventional && (
                  <Line
                    type="monotone"
                    dataKey="conventionalBurnedHa"
                    name={`Conventional nearest-fire (${tagSuffix})`}
                    stroke={COLOR_MAP.conventional}
                    strokeWidth={2}
                    dot={false}
                  />
                )}
                {visible.fireline && (
                  <Line
                    type="monotone"
                    dataKey="firelineBurnedHa"
                    name={`Predictive interception (${tagSuffix})`}
                    stroke={COLOR_MAP.fireline}
                    strokeWidth={2}
                    dot={false}
                  />
                )}
              </LineChart>
            ) : (
              <BarChart data={numericBarData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                <CartesianGrid stroke="#1e2636" strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fill: '#cbd5e1', fontSize: 11 }}
                  axisLine={{ stroke: '#232c3d' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: '#64748b', fontSize: 11, fontFamily: 'IBM Plex Mono' }}
                  axisLine={false}
                  tickLine={false}
                  width={48}
                />
                <Tooltip
                  cursor={{ fill: 'rgba(255,255,255,0.04)' }}
                  contentStyle={{
                    backgroundColor: '#0e131d',
                    borderColor: '#323f56',
                    borderRadius: '6px',
                    fontSize: '12px',
                    color: '#f1f5f9',
                  }}
                  formatter={(val) => [`${val} ${unit} (${tagSuffix})`, title]}
                />
                <Bar dataKey="value" radius={[4, 4, 0, 0]} maxBarSize={54} />
              </BarChart>
            )}
          </ResponsiveContainer>
        )}
      </div>

      {mode === 'metric' && nullStrategies.length > 0 && (
        <div className="mt-2 pt-2 border-t border-[#1e2636] text-[11px] text-[#94a3b8]">
          {metricKey === 'containmentTimeMin' ? 'Not contained within window: ' : 'Not available: '}
          <span className="font-mono text-[#f87171]">
            {nullStrategies.map((s) => s.shortLabel).join(', ')}
          </span>
        </div>
      )}
    </div>
  );
};
