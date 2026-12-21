import React from 'react';
import {
  BlackoutScenarioCheckpointResponse,
  BlackoutStrategyId,
} from '../../types';

interface BlackoutContainmentPanelProps {
  data: BlackoutScenarioCheckpointResponse;
  strategy: BlackoutStrategyId;
}

export const BlackoutContainmentPanel: React.FC<BlackoutContainmentPanelProps> = ({
  data,
  strategy,
}) => {
  const stratOut = data.containment.strategies[strategy];
  const unitSpecMap = new Map(data.units.map((u) => [u.unit_id, u]));

  return (
    <div className="bg-[#111827] border border-[#232c3d] rounded-xl p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-[#f1f5f9]">
            Autonomous Containment ({data.containment.units_count} Units)
          </h3>
          <p className="text-xs text-[#94a3b8]">
            Strategy: <span className="font-mono text-[#34d399]">{strategy}</span> ·{' '}
            {data.blind_truth_isolated
              ? 'Blind evaluation: actual outcome withheld'
              : 'CAL01 calibration scenario'}
          </p>
        </div>
        {stratOut && (
          <div className="flex flex-wrap gap-2 text-xs font-mono">
            <span className="px-2 py-1 rounded bg-[#0b1120] border border-[#1f2937] text-[#34d399]">
              Exp. Prev: {stratOut.expected_prevented_spread_total.toFixed(2)}
            </span>
            <span className="px-2 py-1 rounded bg-[#0b1120] border border-[#1f2937] text-[#38bdf8]">
              Stability: {stratOut.decision_stability.toFixed(3)}
            </span>
            <span className="px-2 py-1 rounded bg-[#0b1120] border border-[#1f2937] text-[#cbd5e1]">
              Violations: {stratOut.cooldown_violations + stratOut.allocation_conflicts}
            </span>
          </div>
        )}
      </div>

      {!stratOut ? (
        <div className="text-xs text-[#f87171]">Strategy output unavailable for {strategy}.</div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-[#232c3d] text-[#94a3b8]">
                <th className="py-2 pr-3">Unit</th>
                <th className="py-2 pr-3">Start</th>
                <th className="py-2 pr-3">Cap / CD</th>
                <th className="py-2 pr-3">Target</th>
                <th className="py-2 pr-3">Utility</th>
                <th className="py-2 pr-3">Exp. Prev</th>
                <th className="py-2 pr-3">Travel (steps)</th>
                <th className="py-2">Reason</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1f2937] font-mono text-[#e2e8f0]">
              {stratOut.allocations.map((a) => {
                const spec = unitSpecMap.get(a.unit_id);
                return (
                  <tr key={a.unit_id}>
                    <td className="py-2 pr-3 font-bold text-[#f1f5f9]">{a.unit_id}</td>
                    <td className="py-2 pr-3 text-[#94a3b8]">
                      {spec ? `(${spec.start_row},${spec.start_col})` : 'Unavailable'}
                    </td>
                    <td className="py-2 pr-3 text-[#94a3b8]">
                      {spec ? `${spec.suppression_capacity} / ${spec.cooldown_steps}s` : 'Unavailable'}
                    </td>
                    <td className="py-2 pr-3 text-[#34d399]">
                      {a.target_row !== null && a.target_col !== null
                        ? `(${a.target_row}, ${a.target_col})`
                        : 'Idle / None'}
                    </td>
                    <td className="py-2 pr-3">{a.utility.toFixed(3)}</td>
                    <td className="py-2 pr-3">{a.expected_prevented_spread.toFixed(3)}</td>
                    <td className="py-2 pr-3">{a.travel_steps.toFixed(2)}</td>
                    <td className="py-2 text-[#94a3b8] font-sans">{a.reason}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
