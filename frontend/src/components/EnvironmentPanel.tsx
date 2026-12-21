import React from 'react';
import { Compass, Droplets, Thermometer, Wind } from 'lucide-react';
import { AmbientConditions, CELL_SIZE_METRES, CellState, EnvironmentCell } from '../types';
import { CELL_STATE_LABEL } from './FireGrid';

interface EnvironmentPanelProps {
  ambient: AmbientConditions | null;
  selectedCell?: EnvironmentCell | null;
  selectedPos?: { row: number; col: number } | null;
  selectedState?: CellState | null;
  nonBurnableCount?: number | null;
  environmentRef?: string | null;
}

const STATE_TEXT_COLOR: Record<CellState, string> = {
  0: 'text-[#34d399]',
  1: 'text-[#fb923c]',
  2: 'text-[#94a3b8]',
  3: 'text-[#2dd4bf]',
};

export const EnvironmentPanel: React.FC<EnvironmentPanelProps> = ({
  ambient,
  selectedCell,
  selectedPos,
  selectedState,
  nonBurnableCount,
  environmentRef,
}) => {
  return (
    <div className="panel-surface p-4 space-y-5">
      <div>
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-[#f1f5f9]">Environmental Conditions</h3>
          <span className="text-[11px] text-[#38bdf8] font-medium whitespace-nowrap">
            {ambient ? ambient.statusLabel : 'Live Backend'}
          </span>
        </div>
        {ambient ? (
          <>
            <p className="mt-1 text-xs text-[#64748b]">
              {ambient.sectorName} · {ambient.observedAt}
            </p>

            <div className="mt-4 grid grid-cols-2 gap-3">
              <div className="panel-surface-subtle p-3">
                <div className="flex items-center gap-1.5 text-[11px] text-[#94a3b8]">
                  <Thermometer className="w-3.5 h-3.5 text-[#fb923c]" aria-hidden="true" />
                  <span>Temperature</span>
                </div>
                <div className="mt-1 font-mono text-lg font-semibold text-[#f1f5f9] tabular-nums">
                  {ambient.temperatureC.toFixed(1)}°C
                </div>
              </div>

              <div className="panel-surface-subtle p-3">
                <div className="flex items-center gap-1.5 text-[11px] text-[#94a3b8]">
                  <Droplets className="w-3.5 h-3.5 text-[#38bdf8]" aria-hidden="true" />
                  <span>Humidity</span>
                </div>
                <div className="mt-1 font-mono text-lg font-semibold text-[#f1f5f9] tabular-nums">
                  {ambient.humidityPct}%
                </div>
              </div>

              <div className="panel-surface-subtle p-3">
                <div className="flex items-center gap-1.5 text-[11px] text-[#94a3b8]">
                  <Wind className="w-3.5 h-3.5 text-[#38bdf8]" aria-hidden="true" />
                  <span>Wind Speed</span>
                </div>
                <div className="mt-1 font-mono text-lg font-semibold text-[#f1f5f9] tabular-nums">
                  {ambient.windSpeedKmh} <span className="text-xs font-normal text-[#94a3b8]">km/h</span>
                </div>
              </div>

              <div className="panel-surface-subtle p-3">
                <div className="flex items-center gap-1.5 text-[11px] text-[#94a3b8]">
                  <Compass className="w-3.5 h-3.5 text-[#facc15]" aria-hidden="true" />
                  <span>Direction</span>
                </div>
                <div className="mt-1 font-mono text-sm font-semibold text-[#f1f5f9] tabular-nums leading-7">
                  {ambient.windDirectionLabel} ({ambient.windDirectionDeg}°)
                </div>
              </div>
            </div>

            <div className="mt-3 flex items-center justify-between text-xs text-[#94a3b8] pt-3 border-t border-[#1e2636] tabular-nums">
              <span>Fuel moisture index: <strong className="font-mono text-[#facc15]">{ambient.fuelMoistureIndex}%</strong></span>
              <span>Elev: <strong className="font-mono text-[#cbd5e1]">{ambient.elevationRangeM[0]}–{ambient.elevationRangeM[1]}m</strong></span>
            </div>
          </>
        ) : (
          <div className="mt-3 panel-surface-subtle p-3 text-xs space-y-2 text-[#94a3b8]">
            <p className="leading-relaxed">
              Per-cell terrain and ambient weather scalars are loaded server-side by <span className="font-mono text-[#cbd5e1]">FireSimulator</span> from{' '}
              <span className="font-mono text-[#38bdf8]">{environmentRef ?? 'synthetic/environment.csv'}</span>.
              They are not fabricated in the browser.
            </p>
            {nonBurnableCount !== null && nonBurnableCount !== undefined && (
              <div className="pt-2 border-t border-[#1e2636] flex items-center justify-between font-mono tabular-nums">
                <span>Non-burnable cells (fuel=0)</span>
                <strong className="text-[#f1f5f9]">{nonBurnableCount}</strong>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Selected cell inspector */}
      {(selectedCell !== undefined || selectedPos !== undefined) && (
        <div className="pt-4 border-t border-[#232c3d]">
          <h3 className="text-sm font-semibold text-[#f1f5f9]">Cell Inspector</h3>
          {!selectedCell && !selectedPos ? (
            <p className="mt-2 text-xs text-[#64748b] leading-relaxed">
              Click any cell on the 64×64 grid to inspect its coordinates and fire state.
            </p>
          ) : selectedCell ? (
            <div className="mt-3 space-y-2.5 text-xs">
              <div className="flex items-center justify-between pb-2 border-b border-[#1e2636]">
                <span className="text-[#94a3b8]">Grid Position</span>
                <span className="font-mono font-semibold text-[#f1f5f9] tabular-nums">
                  Row {selectedCell.row} · Col {selectedCell.col}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#94a3b8]">Metric Offset</span>
                <span className="font-mono text-[#cbd5e1] tabular-nums">
                  {selectedCell.col * CELL_SIZE_METRES}m E, {selectedCell.row * CELL_SIZE_METRES}m S
                </span>
              </div>
              {selectedState !== null && selectedState !== undefined && (
                <div className="flex items-center justify-between">
                  <span className="text-[#94a3b8]">Current State</span>
                  <span className={`font-mono font-semibold ${STATE_TEXT_COLOR[selectedState]}`}>
                    {selectedState} · {CELL_STATE_LABEL[selectedState]}
                  </span>
                </div>
              )}
              <div className="flex items-center justify-between">
                <span className="text-[#94a3b8]">Elevation</span>
                <span className="font-mono text-[#e2e8f0] tabular-nums">{selectedCell.elevationM} m</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#94a3b8]">Slope</span>
                <span className="font-mono text-[#e2e8f0] tabular-nums">{selectedCell.slopeDeg}°</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#94a3b8]">Fuel Class</span>
                <span className="text-[#e2e8f0]">{selectedCell.fuelType}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#94a3b8]">Fuel Density</span>
                <span className="font-mono text-[#e2e8f0] tabular-nums">{selectedCell.fuelDensity.toFixed(2)}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#94a3b8]">Fuel Moisture</span>
                <span className="font-mono text-[#38bdf8] tabular-nums">{selectedCell.moisturePct}%</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#94a3b8]">Wind Exposure</span>
                <span className="font-mono text-[#e2e8f0] tabular-nums">{Math.round(selectedCell.windExposure * 100)}%</span>
              </div>
              <div className="flex items-center justify-between pt-2 border-t border-[#1e2636]">
                <span className="text-[#94a3b8]">Heuristic Risk Index*</span>
                <span className="font-mono font-semibold text-[#facc15] tabular-nums">
                  {Math.round(selectedCell.heuristicRiskIndex * 100)}%
                </span>
              </div>
              <p className="text-[11px] text-[#64748b]">
                *Terrain Heuristic Risk Index only — not a trained ML prediction.
              </p>
            </div>
          ) : selectedPos ? (
            <div className="mt-3 space-y-2.5 text-xs">
              <div className="flex items-center justify-between pb-2 border-b border-[#1e2636]">
                <span className="text-[#94a3b8]">Grid Position</span>
                <span className="font-mono font-semibold text-[#f1f5f9] tabular-nums">
                  Row {selectedPos.row} · Col {selectedPos.col}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#94a3b8]">Metric Offset</span>
                <span className="font-mono text-[#cbd5e1] tabular-nums">
                  {selectedPos.col * CELL_SIZE_METRES}m E, {selectedPos.row * CELL_SIZE_METRES}m S
                </span>
              </div>
              {selectedState !== null && selectedState !== undefined && (
                <div className="flex items-center justify-between">
                  <span className="text-[#94a3b8]">Current State</span>
                  <span className={`font-mono font-semibold ${STATE_TEXT_COLOR[selectedState]}`}>
                    {selectedState} · {CELL_STATE_LABEL[selectedState]}
                  </span>
                </div>
              )}
              <p className="text-[11px] text-[#64748b] pt-1">
                Live WebSocket stream transmits fire-state deltas and front probabilities only; click cells to pick ignition coordinates.
              </p>
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
};
