import React, { useState } from 'react';
import { History } from 'lucide-react';
import { BackendUnavailableState } from '../components/BackendUnavailableState';
import { DemoNotice } from '../components/DemoNotice';
import { FireGrid } from '../components/FireGrid';
import { LoadingState } from '../components/LoadingState';
import { MetricCard } from '../components/MetricCard';
import { UnitPanel } from '../components/UnitPanel';
import {
  BackendErrorInfo,
  DataMode,
  EnvironmentCell,
  FirefightingUnit,
  GridPosition,
  SimulationFrame,
  UnitStatus,
} from '../types';

interface FirefightingUnitsProps {
  mode: DataMode;
  frame: SimulationFrame | null;
  environmentGrid: EnvironmentCell[] | null;
  backendError: BackendErrorInfo | null;
  isConnected: boolean;
  isRetrying: boolean;
  onRetryBackend: () => void;
  onOpenSettings: () => void;
  onSwitchToDemo: () => void;
}

export const FirefightingUnits: React.FC<FirefightingUnitsProps> = ({
  mode,
  frame,
  environmentGrid,
  backendError,
  isConnected,
  isRetrying,
  onRetryBackend,
  onOpenSettings,
  onSwitchToDemo,
}) => {
  const [selectedUnitId, setSelectedUnitId] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState<UnitStatus | 'All'>('All');
  const [focusTarget, setFocusTarget] = useState<GridPosition | null>(null);

  if (mode === 'live' && isRetrying) {
    return (
      <LoadingState
        title="Connecting to multi-agent telemetry..."
        detail="Checking backend health and WebSocket state."
      />
    );
  }

  if (mode === 'live' && !isConnected) {
    return (
      <BackendUnavailableState
        title="Live multi-agent unit telemetry unavailable"
        error={backendError}
        onRetry={onRetryBackend}
        onOpenSettings={onOpenSettings}
        onSwitchToDemo={onSwitchToDemo}
        isRetrying={isRetrying}
      />
    );
  }

  if (mode === 'live' && !frame) {
    return (
      <div className="space-y-5">
        <DemoNotice
          title="Connected · Waiting for Live Simulation Run"
          message="No live simulation has been started yet. Open Live Simulation and run POST /simulate to stream real MultiAgentCoordinator unit positions, statuses, targets, and movement trails."
          tone="blue"
        />
        <div className="panel-surface p-8 text-center text-xs text-[#94a3b8]">
          No live units loaded yet. Zero mock units are shown in Live Mode.
        </div>
      </div>
    );
  }

  if (!frame) {
    return null;
  }

  const isLive = frame.source === 'live';
  const selectedUnit =
    frame.units.find((u) => u.id === selectedUnitId) ?? frame.units[0] ?? null;

  const handleSelectUnit = (unit: FirefightingUnit) => {
    setSelectedUnitId(unit.id);
    setFocusTarget({ ...unit.position });
  };

  const countsByStatus = frame.units.reduce(
    (acc, u) => {
      acc[u.status] = (acc[u.status] ?? 0) + 1;
      return acc;
    },
    {} as Record<UnitStatus, number>
  );

  const assignedTarget = selectedUnit
    ? selectedUnit.assignedTarget ?? selectedUnit.destination
    : null;

  return (
    <div className="space-y-5">
      <DemoNotice
        title={isLive ? 'Connected · Live Multi-Agent Unit Feed' : 'Demo · Mock Unit Telemetry'}
        message={
          isLive
            ? `Real unit positions, targets, capacities, and movement trails from WebSocket /ws/simulation/${frame.scenarioId} · Seed ${frame.seed} · Step ${frame.timestep}.`
            : 'Unit positions, assigned targets, suppression actions, and movement histories reflect local demo replay frames. Switch to Live Mode for real backend agents.'
        }
        tone={isLive ? 'blue' : 'amber'}
      />

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
        <MetricCard label="Available" value={countsByStatus.Available ?? 0} accent="safe" />
        <MetricCard label="Moving" value={countsByStatus.Moving ?? 0} accent="env" />
        <MetricCard label="Fighting" value={countsByStatus.Fighting ?? 0} accent="fire" />
        <MetricCard label="Cooldown" value={countsByStatus.Cooldown ?? 0} accent="warn" />
        <MetricCard label="Returning" value={countsByStatus.Returning ?? 0} />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-8 space-y-4">
          <div className="panel-surface p-3">
            <div className="h-[490px] w-full">
              <FireGrid
                cells={frame.cells}
                environmentGrid={isLive ? null : environmentGrid}
                gridWidth={frame.gridWidth}
                gridHeight={frame.gridHeight}
                layerMode="simulation"
                showUnits
                showUnitPaths
                showGridLines={false}
                units={frame.units}
                selectedUnitId={selectedUnit?.id ?? null}
                focusTarget={focusTarget}
                onSelectUnit={handleSelectUnit}
              />
            </div>
            <div className="mt-2.5 px-1 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-[#94a3b8]">
              <span className="inline-flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-[#34d399]" />Available</span>
              <span className="inline-flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-[#38bdf8]" />Moving</span>
              <span className="inline-flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-[#fb923c]" />Fighting</span>
              <span className="inline-flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-[#facc15]" />Cooldown</span>
              <span className="inline-flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-[#a78bfa]" />Returning</span>
              <span className="text-[#64748b] ml-auto">Solid trail = movement history · Dashed = assigned target</span>
            </div>
          </div>

          {selectedUnit && (
            <div className="panel-surface p-4 space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-3 pb-3 border-b border-[#1e2636]">
                <div>
                  <h3 className="text-base font-semibold text-[#f1f5f9]">
                    {selectedUnit.id} · {selectedUnit.callsign}
                  </h3>
                  <p className="text-xs text-[#64748b] mt-0.5">
                    {selectedUnit.type} · Role: {selectedUnit.assignedRole ?? selectedUnit.sector}
                  </p>
                </div>
                <span className="text-xs font-semibold text-[#e2e8f0]">
                  Status: <span className="text-[#38bdf8]">{selectedUnit.status}</span>
                </span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 text-xs">
                <div>
                  <div className="text-[#64748b]">Current Position</div>
                  <div className="mt-1 font-mono font-semibold text-[#f1f5f9] tabular-nums">
                    Row {selectedUnit.position.row}, Col {selectedUnit.position.col}
                  </div>
                </div>
                <div>
                  <div className="text-[#64748b]">Assigned Target</div>
                  <div className="mt-1 font-mono font-semibold text-[#f1f5f9] tabular-nums">
                    {assignedTarget
                      ? `Row ${assignedTarget.row}, Col ${assignedTarget.col}`
                      : 'None assigned'}
                  </div>
                  {selectedUnit.assignedTargetLabel && (
                    <div className="text-[11px] text-[#94a3b8] mt-0.5">
                      {selectedUnit.assignedTargetLabel}
                    </div>
                  )}
                </div>
                <div>
                  <div className="text-[#64748b]">Suppression / Cooldown</div>
                  <div className="mt-1 font-medium text-[#fb923c]">
                    {isLive
                      ? `Suppressed: ${selectedUnit.cellsSuppressed ?? '—'} · CD: ${selectedUnit.cooldownRemaining ?? 0}`
                      : selectedUnit.suppressionAction ?? 'None supplied'}
                  </div>
                </div>
                <div>
                  <div className="text-[#64748b]">Capacity Remaining</div>
                  <div className="mt-1 font-mono font-semibold text-[#34d399] tabular-nums">
                    {isLive
                      ? `${selectedUnit.remainingCapacityUnits ?? 0} / ${selectedUnit.maxCapacityUnits ?? selectedUnit.maxCapacityL} (${selectedUnit.capacityPct}%)`
                      : `${selectedUnit.capacityPct}% (${Math.round((selectedUnit.maxCapacityL * selectedUnit.capacityPct) / 100).toLocaleString()} L)`}
                  </div>
                </div>
                <div>
                  <div className="text-[#64748b]">Distance Travelled</div>
                  <div className="mt-1 font-mono font-semibold text-[#f1f5f9] tabular-nums">
                    {selectedUnit.distanceTravelledKm.toFixed(2)} km
                    {selectedUnit.distanceTravelledCells !== undefined
                      ? ` (${selectedUnit.distanceTravelledCells.toFixed(2)} cells)`
                      : ''}
                  </div>
                </div>
                <div>
                  <div className="text-[#64748b]">Estimated Arrival</div>
                  <div className="mt-1 font-mono font-semibold text-[#f1f5f9] tabular-nums">
                    {selectedUnit.etaMinutes !== null
                      ? selectedUnit.etaMinutes === 0
                        ? 'On scene'
                        : `${selectedUnit.etaMinutes} min`
                      : 'Not supplied'}
                  </div>
                </div>
              </div>

              <div className="pt-3 border-t border-[#1e2636]">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-[#cbd5e1] mb-2">
                  <History className="w-3.5 h-3.5 text-[#38bdf8]" aria-hidden="true" />
                  <span>Movement History ({isLive ? 'Live WS' : 'Demo'})</span>
                </div>
                {!selectedUnit.movementHistory || selectedUnit.movementHistory.length === 0 ? (
                  <p className="text-xs text-[#64748b]">No movement history supplied for this unit.</p>
                ) : (
                  <div className="flex flex-wrap gap-2">
                    {selectedUnit.movementHistory.map((h, i) => (
                      <div
                        key={`${selectedUnit.id}-h-${h.timestep}-${i}`}
                        className="px-2.5 py-1.5 rounded bg-[#0b0e14] border border-[#232c3d] text-[11px] font-mono tabular-nums"
                      >
                        <span className="text-[#38bdf8]">{h.timeLabel ?? `Step ${h.timestep}`}</span>
                        <span className="mx-1.5 text-[#475569]">·</span>
                        <span className="text-[#e2e8f0]">[{h.row}, {h.col}]</span>
                        {h.action && (
                          <div className="text-[10px] font-sans text-[#64748b] truncate max-w-[160px]">
                            {h.action}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <p className="pt-3 border-t border-[#1e2636] text-xs text-[#94a3b8]">
                {selectedUnit.notes}
              </p>
            </div>
          )}
        </div>

        <div className="xl:col-span-4">
          <UnitPanel
            units={frame.units}
            selectedUnitId={selectedUnit?.id ?? null}
            onSelectUnit={handleSelectUnit}
            statusFilter={statusFilter}
            onChangeFilter={setStatusFilter}
          />
        </div>
      </div>
    </div>
  );
};
