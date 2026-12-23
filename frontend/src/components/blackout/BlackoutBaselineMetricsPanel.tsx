import React from 'react';
import { BlackoutSummaryResponse } from '../../types';

interface BlackoutBaselineMetricsPanelProps {
  comparison: BlackoutSummaryResponse['cal01_baseline_comparison'];
}

const BASELINE_ORDER = [
  'persistence',
  'physics_spread',
  'historical_spread',
  'hybrid_probabilistic',
] as const;

export const BlackoutBaselineMetricsPanel: React.FC<BlackoutBaselineMetricsPanelProps> = ({
  comparison,
}) => {
  if (!comparison) {
    return (
      <div className="bg-[#111827] border border-[#232c3d] rounded-xl p-4 text-xs text-[#94a3b8]">
        CAL01 Rolling-Origin Baseline Comparison: Unavailable (no evaluation artifact found).
      </div>
    );
  }

  const summary = comparison.rolling_origin_summary ?? {};
  const ckpts = comparison.rolling_origin_checkpoints?.join(', ') || '30, 42, 54, 66';

  return (
    <div className="bg-[#111827] border border-[#232c3d] rounded-xl p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-[#f1f5f9]">
            CAL01 Rolling-Origin Forecast Baseline Comparison
          </h3>
          <p className="text-xs text-[#94a3b8]">
            Evaluated on CAL01 checkpoints T ∈ &#123;{ckpts}&#125; (cold-start T=
            {comparison.cold_start_checkpoint} excluded from rolling fit; BLIND01/BLIND02 truth
            unavailable).
          </p>
        </div>
        <div className="flex flex-wrap gap-2 text-[11px] font-mono">
          <span className="px-2 py-0.5 rounded bg-[#0b1120] border border-[#1f2937] text-[#34d399]">
            Best 30m: {comparison.selected_baseline_30m}
          </span>
          <span className="px-2 py-0.5 rounded bg-[#0b1120] border border-[#1f2937] text-[#38bdf8]">
            Best 60m: {comparison.selected_baseline_60m}
          </span>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs border-collapse">
          <thead>
            <tr className="border-b border-[#232c3d] text-[#94a3b8]">
              <th className="py-2 pr-3">Baseline</th>
              <th className="py-2 pr-3 text-right">30m Brier ↓</th>
              <th className="py-2 pr-3 text-right">30m PR-AUC ↑</th>
              <th className="py-2 pr-3 text-right">30m ECE ↓</th>
              <th className="py-2 pr-3 text-right">60m Brier ↓</th>
              <th className="py-2 pr-3 text-right">60m PR-AUC ↑</th>
              <th className="py-2 text-right">60m ECE ↓</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#1f2937] font-mono text-[#e2e8f0]">
            {BASELINE_ORDER.map((id) => {
              const row = summary[id];
              const m30 = row?.['30m'];
              const m60 = row?.['60m'];
              const isSelected =
                id === comparison.selected_baseline_30m ||
                id === comparison.selected_baseline_60m;
              return (
                <tr key={id} className={isSelected ? 'bg-[#0f172a]' : undefined}>
                  <td className="py-2 pr-3 font-semibold text-[#f1f5f9]">
                    {id}
                    {isSelected && (
                      <span className="ml-2 text-[10px] px-1.5 py-0.5 rounded bg-[#064e3b] text-[#6ee7b7]">
                        SELECTED
                      </span>
                    )}
                  </td>
                  <td className="py-2 pr-3 text-right">{m30 ? m30.brier_score.toFixed(5) : '—'}</td>
                  <td className="py-2 pr-3 text-right">
                    {m30 ? m30.pr_auc_average_precision.toFixed(5) : '—'}
                  </td>
                  <td className="py-2 pr-3 text-right">{m30 ? m30.ece_10bin.toFixed(5) : '—'}</td>
                  <td className="py-2 pr-3 text-right">{m60 ? m60.brier_score.toFixed(5) : '—'}</td>
                  <td className="py-2 pr-3 text-right">
                    {m60 ? m60.pr_auc_average_precision.toFixed(5) : '—'}
                  </td>
                  <td className="py-2 text-right">{m60 ? m60.ece_10bin.toFixed(5) : '—'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
