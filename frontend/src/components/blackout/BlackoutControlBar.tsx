import React from 'react';
import {
  BlackoutCheckpoint,
  BlackoutLayerMode,
  BlackoutScenarioId,
  BlackoutStrategyId,
} from '../../types';

interface BlackoutControlBarProps {
  scenarioId: BlackoutScenarioId;
  onChangeScenario: (s: BlackoutScenarioId) => void;
  checkpoint: BlackoutCheckpoint;
  onChangeCheckpoint: (c: BlackoutCheckpoint) => void;
  layerMode: BlackoutLayerMode;
  onChangeLayerMode: (m: BlackoutLayerMode) => void;
  strategy: BlackoutStrategyId;
  onChangeStrategy: (s: BlackoutStrategyId) => void;
  availableScenarios: BlackoutScenarioId[];
  availableCheckpoints: BlackoutCheckpoint[];
}

const LAYER_OPTIONS: Array<{ id: BlackoutLayerMode; label: string }> = [
  { id: 'p_burning_now', label: 'Burning Prob (Now)' },
  { id: 'p_affected_now', label: 'Affected Prob (Now)' },
  { id: 'p_new_affected_30m', label: 'New Spread (30m)' },
  { id: 'p_new_affected_60m', label: 'New Spread (60m)' },
  { id: 'uncertainty_30m', label: 'Uncertainty (30m)' },
  { id: 'uncertainty_60m', label: 'Uncertainty (60m)' },
];

const STRATEGY_OPTIONS: Array<{ id: BlackoutStrategyId; label: string }> = [
  { id: 'no_intervention', label: 'No Intervention' },
  { id: 'conventional_nearest', label: 'Conventional Nearest' },
  { id: 'probability_greedy', label: 'Probability Greedy' },
  { id: 'uncertainty_aware', label: 'Uncertainty-Aware' },
  { id: 'robust_ensemble', label: 'Robust Ensemble' },
];

export const BlackoutControlBar: React.FC<BlackoutControlBarProps> = ({
  scenarioId,
  onChangeScenario,
  checkpoint,
  onChangeCheckpoint,
  layerMode,
  onChangeLayerMode,
  strategy,
  onChangeStrategy,
  availableScenarios,
  availableCheckpoints,
}) => {
  return (
    <div className="bg-[#111827] border border-[#232c3d] rounded-xl p-4 grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
      <div>
        <div className="text-[11px] uppercase tracking-wider text-[#94a3b8] font-semibold mb-2">
          Scenario
        </div>
        <div className="flex flex-wrap gap-1.5">
          {availableScenarios.map((sc) => (
            <button
              key={sc}
              type="button"
              onClick={() => onChangeScenario(sc)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
                scenarioId === sc
                  ? 'bg-[#ea580c] text-white'
                  : 'bg-[#1a2232] text-[#cbd5e1] hover:bg-[#232c3d]'
              }`}
            >
              {sc}
            </button>
          ))}
        </div>
      </div>

      <div>
        <div className="text-[11px] uppercase tracking-wider text-[#94a3b8] font-semibold mb-2">
          Checkpoint (Step / Min)
        </div>
        <div className="flex flex-wrap gap-1.5">
          {availableCheckpoints.map((ckpt) => (
            <button
              key={ckpt}
              type="button"
              onClick={() => onChangeCheckpoint(ckpt)}
              className={`px-2.5 py-1.5 rounded-lg text-xs font-mono font-semibold transition-colors ${
                checkpoint === ckpt
                  ? 'bg-[#38bdf8] text-[#0b1120]'
                  : 'bg-[#1a2232] text-[#cbd5e1] hover:bg-[#232c3d]'
              }`}
            >
              T={ckpt}
            </button>
          ))}
        </div>
      </div>

      <div>
        <label
          htmlFor="blackout-layer-select"
          className="block text-[11px] uppercase tracking-wider text-[#94a3b8] font-semibold mb-2"
        >
          Forecast / State Layer
        </label>
        <select
          id="blackout-layer-select"
          value={layerMode}
          onChange={(e) => onChangeLayerMode(e.target.value as BlackoutLayerMode)}
          className="w-full bg-[#1a2232] border border-[#2d3748] text-[#f1f5f9] text-xs rounded-lg px-3 py-2 focus:outline-none focus:border-[#38bdf8]"
        >
          {LAYER_OPTIONS.map((opt) => (
            <option key={opt.id} value={opt.id}>
              {opt.label}
            </option>
          ))}
        </select>
      </div>

      <div>
        <label
          htmlFor="blackout-strategy-select"
          className="block text-[11px] uppercase tracking-wider text-[#94a3b8] font-semibold mb-2"
        >
          Containment Strategy
        </label>
        <select
          id="blackout-strategy-select"
          value={strategy}
          onChange={(e) => onChangeStrategy(e.target.value as BlackoutStrategyId)}
          className="w-full bg-[#1a2232] border border-[#2d3748] text-[#f1f5f9] text-xs rounded-lg px-3 py-2 focus:outline-none focus:border-[#38bdf8]"
        >
          {STRATEGY_OPTIONS.map((opt) => (
            <option key={opt.id} value={opt.id}>
              {opt.label}
            </option>
          ))}
        </select>
      </div>
    </div>
  );
};
