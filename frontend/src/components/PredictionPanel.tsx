import React from 'react';
import {
  Bar,
  BarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Crosshair, Flame } from 'lucide-react';
import { InterceptionLocation, PredictedFireFrontPoint, RiskFactorItem } from '../types';

interface FrontSector {
  sector: string;
  burningCells: number;
  centroidRow: number;
  centroidCol: number;
}

interface PredictionPanelProps {
  factors: RiskFactorItem[];
  sectors: FrontSector[];
  interceptionLocations?: InterceptionLocation[];
  predictedFireFront?: PredictedFireFrontPoint[];
  modelType?: 'heuristic' | 'physics_only' | 'trained_ml' | 'unavailable';
  modelName?: string;
  note?: string;
  sourceLabel?: string;
  onFocusSector: (row: number, col: number) => void;
}

const PRIORITY_CLASS: Record<InterceptionLocation['priority'], string> = {
  High: 'text-[#f87171]',
  Medium: 'text-[#facc15]',
  Low: 'text-[#34d399]',
};

export const PredictionPanel: React.FC<PredictionPanelProps> = ({
  factors,
  sectors,
  interceptionLocations = [],
  predictedFireFront = [],
  modelType = 'heuristic',
  modelName = 'Static terrain Heuristic Risk Index (not trained ML)',
  note = 'Illustrative environmental weighting used for heuristic preview only.',
  sourceLabel = 'Demo',
  onFocusSector,
}) => {
  return (
    <div className="space-y-4">
      {/* Interception locations */}
      <div className="panel-surface p-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Crosshair className="w-4 h-4 text-[#2dd4bf]" aria-hidden="true" />
            <h3 className="text-sm font-semibold text-[#f1f5f9]">
              Interception Locations ({sourceLabel})
            </h3>
          </div>
          <span className="text-[11px] text-[#64748b]">{interceptionLocations.length} suggested</span>
        </div>

        {interceptionLocations.length === 0 ? (
          <p className="mt-2.5 text-xs text-[#64748b]">
            No interception targets supplied for this frame.
          </p>
        ) : (
          <div className="mt-3 divide-y divide-[#1e2636]">
            {interceptionLocations.map((loc) => (
              <button
                key={loc.id}
                type="button"
                onClick={() => onFocusSector(loc.row, loc.col)}
                className="w-full py-2.5 text-left hover:bg-[#161d2b] px-2 -mx-2 rounded transition-colors"
              >
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-mono font-semibold text-[#2dd4bf] tabular-nums">
                    {loc.id} · [{loc.row}, {loc.col}]
                  </span>
                  <span className={`font-semibold ${PRIORITY_CLASS[loc.priority]}`}>
                    {loc.priority} priority
                  </span>
                </div>
                <div className="mt-1 text-xs text-[#e6ebf5]">{loc.recommendedAction}</div>
                <div className="mt-0.5 text-[11px] text-[#64748b]">{loc.rationale}</div>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Predicted fire-front locations */}
      <div className="panel-surface p-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Flame className="w-4 h-4 text-[#facc15]" aria-hidden="true" />
            <h3 className="text-sm font-semibold text-[#f1f5f9]">
              Predicted Fire-Front ({sourceLabel})
            </h3>
          </div>
          <span className="text-[11px] text-[#64748b]">{predictedFireFront.length} points</span>
        </div>

        {predictedFireFront.length === 0 ? (
          <p className="mt-2.5 text-xs text-[#64748b]">
            No forward fire-front projection supplied for this timestep.
          </p>
        ) : (
          <div className="mt-3 divide-y divide-[#1e2636] max-h-[190px] overflow-y-auto">
            {predictedFireFront.map((pt) => (
              <button
                key={pt.id}
                type="button"
                onClick={() => onFocusSector(pt.row, pt.col)}
                className="w-full py-2 flex items-center justify-between text-xs hover:bg-[#161d2b] px-2 -mx-2 rounded transition-colors"
              >
                <div className="text-left">
                  <div className="font-mono text-[#e6ebf5] tabular-nums">
                    [{pt.row}, {pt.col}] · {pt.sector}
                  </div>
                  <div className="text-[11px] text-[#64748b]">
                    Lead +{pt.leadTimeMinutes} min
                  </div>
                </div>
                {pt.intensityIndex !== undefined && (
                  <span className="font-mono text-[#facc15] tabular-nums">
                    Idx {Math.round(pt.intensityIndex * 100)}%
                  </span>
                )}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Active front sectors */}
      <div className="panel-surface p-4">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-[#f1f5f9]">Active Burning Sectors ({sourceLabel})</h3>
          <span className="text-[11px] text-[#64748b]">Click to focus</span>
        </div>

        {sectors.length === 0 ? (
          <p className="mt-3 text-xs text-[#64748b]">
            No active burning cells present in the current frame.
          </p>
        ) : (
          <div className="mt-3 divide-y divide-[#1e2636]">
            {sectors.map((s) => (
              <button
                key={s.sector}
                type="button"
                onClick={() => onFocusSector(s.centroidRow, s.centroidCol)}
                className="w-full py-2.5 flex items-center justify-between text-xs hover:bg-[#161d2b] px-2 -mx-2 rounded transition-colors"
              >
                <div className="text-left">
                  <div className="font-medium text-[#e6ebf5]">{s.sector}</div>
                  <div className="font-mono text-[11px] text-[#64748b] tabular-nums">
                    Centroid [{s.centroidRow}, {s.centroidCol}]
                  </div>
                </div>
                <span className="font-mono font-semibold text-[#fb923c] tabular-nums">
                  {s.burningCells} cells
                </span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Environmental factor contribution */}
      <div className="panel-surface p-4">
        <h3 className="text-sm font-semibold text-[#f1f5f9]">
          {modelType === 'trained_ml'
            ? 'Model Factor Attribution'
            : modelType === 'physics_only'
            ? 'Probability Mode'
            : 'Heuristic Risk Index Weights'}
        </h3>
        <p className="mt-1 text-xs text-[#64748b]">
          {modelName} · {note}
        </p>

        {factors.length === 0 ? (
          <p className="mt-3 text-xs text-[#64748b]">
            No static factor breakdown supplied for this physics-only live simulation frame.
          </p>
        ) : (
        <div className="mt-4 h-[200px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={factors}
              layout="vertical"
              margin={{ top: 0, right: 16, left: 0, bottom: 0 }}
            >
              <XAxis
                type="number"
                domain={[0, 35]}
                tick={{ fill: '#64748b', fontSize: 11, fontFamily: 'IBM Plex Mono' }}
                axisLine={{ stroke: '#232c3d' }}
                tickLine={false}
                unit="%"
              />
              <YAxis
                type="category"
                dataKey="factor"
                width={108}
                tick={{ fill: '#cbd5e1', fontSize: 11 }}
                axisLine={false}
                tickLine={false}
              />
              <Tooltip
                cursor={{ fill: 'rgba(56, 189, 248, 0.08)' }}
                contentStyle={{
                  backgroundColor: '#0e131d',
                  borderColor: '#323f56',
                  borderRadius: '6px',
                  fontSize: '12px',
                  color: '#f1f5f9',
                }}
                formatter={(value) => [
                  `${value}% (${modelType === 'trained_ml' ? 'model' : 'Heuristic Risk Index'})`,
                  'Weight',
                ]}
              />
              <Bar dataKey="weightPct" fill="#38bdf8" radius={[0, 4, 4, 0]} barSize={16} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        )}
      </div>
    </div>
  );
};
