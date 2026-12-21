import React from 'react';
import {
  Pause,
  Play,
  RotateCcw,
  SkipBack,
  SkipForward,
} from 'lucide-react';
import { SimulationScenario, SimulationStatus } from '../types';

interface SimulationControlsProps {
  scenarios: SimulationScenario[];
  activeScenarioId: string;
  onChangeScenario: (id: string) => void;
  status: SimulationStatus;
  step: number;
  totalSteps: number;
  timeLabel: string;
  speed: number;
  onChangeSpeed: (speed: number) => void;
  onStartOrResume: () => void;
  onPause: () => void;
  onReset: () => void;
  onStepBack: () => void;
  onStepForward: () => void;
  onScrub: (step: number) => void;
}

const SPEED_OPTIONS = [0.5, 1, 2, 4];

export const SimulationControls: React.FC<SimulationControlsProps> = ({
  scenarios,
  activeScenarioId,
  onChangeScenario,
  status,
  step,
  totalSteps,
  timeLabel,
  speed,
  onChangeSpeed,
  onStartOrResume,
  onPause,
  onReset,
  onStepBack,
  onStepForward,
  onScrub,
}) => {
  const isRunning = status === 'running';
  const primaryLabel = status === 'paused' ? 'Resume' : status === 'completed' ? 'Replay' : 'Start';

  return (
    <div className="panel-surface p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        {/* Playback action buttons */}
        <div className="flex flex-wrap items-center gap-2">
          {!isRunning ? (
            <button
              type="button"
              onClick={onStartOrResume}
              className="flex items-center gap-2 px-4 py-2 rounded-md bg-[#ea580c] hover:bg-[#dc4c05] text-white text-xs font-semibold transition-colors whitespace-nowrap min-h-[38px]"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              {primaryLabel}
            </button>
          ) : (
            <button
              type="button"
              onClick={onPause}
              className="flex items-center gap-2 px-4 py-2 rounded-md bg-[#eab308] hover:bg-[#ca9a06] text-[#0b0e14] text-xs font-semibold transition-colors whitespace-nowrap min-h-[38px]"
            >
              <Pause className="w-3.5 h-3.5 fill-current" />
              Pause
            </button>
          )}

          <button
            type="button"
            onClick={onStepBack}
            disabled={step <= 0}
            className="flex items-center gap-1.5 px-3 py-2 rounded-md bg-[#161d2b] hover:bg-[#1f293c] border border-[#232c3d] text-[#e2e8f0] text-xs font-medium disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap min-h-[38px]"
            aria-label="Step backward 10 minutes"
          >
            <SkipBack className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Step back</span>
          </button>

          <button
            type="button"
            onClick={onStepForward}
            disabled={step >= totalSteps - 1}
            className="flex items-center gap-1.5 px-3 py-2 rounded-md bg-[#161d2b] hover:bg-[#1f293c] border border-[#232c3d] text-[#e2e8f0] text-xs font-medium disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap min-h-[38px]"
            aria-label="Step forward 10 minutes"
          >
            <SkipForward className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Step forward</span>
          </button>

          <button
            type="button"
            onClick={onReset}
            className="flex items-center gap-1.5 px-3 py-2 rounded-md bg-[#161d2b] hover:bg-[#1f293c] border border-[#232c3d] text-[#cbd5e1] text-xs font-medium transition-colors whitespace-nowrap min-h-[38px]"
            aria-label="Reset simulation"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Reset</span>
          </button>
        </div>

        {/* Scenario selector + speed selector */}
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <label htmlFor="scenario-select" className="text-xs text-[#94a3b8] whitespace-nowrap">
              Scenario
            </label>
            <select
              id="scenario-select"
              value={activeScenarioId}
              onChange={(e) => onChangeScenario(e.target.value)}
              className="bg-[#161d2b] border border-[#2a3448] rounded-md px-3 py-2 text-xs text-[#f1f5f9] focus:border-[#38bdf8] min-h-[38px]"
            >
              {scenarios.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-1 p-1 rounded-md bg-[#0b0e14] border border-[#232c3d]">
            {SPEED_OPTIONS.map((opt) => (
              <button
                key={opt}
                type="button"
                onClick={() => onChangeSpeed(opt)}
                className={`px-2.5 py-1 rounded text-xs font-mono tabular-nums transition-colors ${
                  speed === opt
                    ? 'bg-[#1e293b] text-[#f8fafc] font-semibold'
                    : 'text-[#64748b] hover:text-[#cbd5e1]'
                }`}
              >
                {opt}×
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Frame timeline scrubber */}
      <div className="flex items-center gap-4">
        <span className="font-mono text-xs text-[#cbd5e1] tabular-nums w-16 shrink-0">
          {timeLabel}
        </span>
        <input
          type="range"
          min={0}
          max={totalSteps - 1}
          value={step}
          onChange={(e) => onScrub(Number(e.target.value))}
          aria-label="Simulation timeline scrubber"
          className="flex-1 accent-[#ea580c] h-1.5 bg-[#232c3d] rounded-lg cursor-pointer"
        />
        <span className="font-mono text-xs text-[#64748b] tabular-nums shrink-0">
          Frame {step + 1} / {totalSteps}
        </span>
      </div>
    </div>
  );
};
