import React from 'react';
import { MapPin, Navigation } from 'lucide-react';
import { FirefightingUnit, UnitStatus } from '../types';

interface UnitPanelProps {
  units: FirefightingUnit[];
  selectedUnitId: string | null;
  onSelectUnit: (unit: FirefightingUnit) => void;
  statusFilter: UnitStatus | 'All';
  onChangeFilter: (status: UnitStatus | 'All') => void;
}

const STATUS_STYLE: Record<UnitStatus, string> = {
  Available: 'text-[#34d399]',
  Moving: 'text-[#38bdf8]',
  Fighting: 'text-[#fb923c]',
  Cooldown: 'text-[#facc15]',
  Returning: 'text-[#c4b5fd]',
};

const FILTER_OPTIONS: Array<UnitStatus | 'All'> = [
  'All',
  'Available',
  'Moving',
  'Fighting',
  'Cooldown',
  'Returning',
];

export const UnitPanel: React.FC<UnitPanelProps> = ({
  units,
  selectedUnitId,
  onSelectUnit,
  statusFilter,
  onChangeFilter,
}) => {
  const filtered = statusFilter === 'All' ? units : units.filter((u) => u.status === statusFilter);

  return (
    <div className="panel-surface flex flex-col overflow-hidden">
      <div className="p-4 border-b border-[#232c3d] space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-[#f1f5f9]">Unit Roster</h3>
          <span className="font-mono text-xs text-[#64748b] tabular-nums">
            {filtered.length} / {units.length} shown
          </span>
        </div>

        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Filter units by status">
          {FILTER_OPTIONS.map((opt) => {
            const active = statusFilter === opt;
            return (
              <button
                key={opt}
                type="button"
                onClick={() => onChangeFilter(opt)}
                className={`px-2.5 py-1 rounded text-xs font-medium transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-[#1e293b] text-[#f8fafc] border border-[#3a4a66]'
                    : 'bg-[#0b0e14] text-[#94a3b8] border border-[#232c3d] hover:text-[#e2e8f0]'
                }`}
              >
                {opt}
              </button>
            );
          })}
        </div>
      </div>

      <div className="divide-y divide-[#1e2636] max-h-[540px] overflow-y-auto">
        {filtered.length === 0 ? (
          <div className="px-4 py-8 text-center text-xs text-[#64748b]">
            No units currently in &ldquo;{statusFilter}&rdquo; status at this simulation frame.
          </div>
        ) : (
          filtered.map((unit) => {
            const isSelected = unit.id === selectedUnitId;
            return (
              <button
                key={unit.id}
                type="button"
                onClick={() => onSelectUnit(unit)}
                className={`w-full text-left px-4 py-3.5 transition-colors hover:bg-[#161e2e] ${
                  isSelected ? 'bg-[#182235]' : ''
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <span className="font-mono text-xs font-semibold text-[#f1f5f9]">{unit.id}</span>
                    <span className="mx-1.5 text-[#475569]" aria-hidden="true">·</span>
                    <span className="text-xs text-[#cbd5e1]">{unit.callsign}</span>
                  </div>
                  <span className={`text-xs font-semibold shrink-0 ${STATUS_STYLE[unit.status]}`}>
                    {unit.status}
                  </span>
                </div>

                <div className="mt-1.5 flex items-center justify-between text-[11px] text-[#94a3b8] font-mono tabular-nums">
                  <span className="flex items-center gap-1">
                    <MapPin className="w-3 h-3 text-[#64748b]" aria-hidden="true" />
                    [{unit.position.row}, {unit.position.col}]
                  </span>
                  <span className="flex items-center gap-1">
                    <Navigation className="w-3 h-3 text-[#64748b]" aria-hidden="true" />
                    {(unit.assignedTarget ?? unit.destination)
                      ? `[${(unit.assignedTarget ?? unit.destination)!.row}, ${(unit.assignedTarget ?? unit.destination)!.col}]`
                      : 'No target'}
                  </span>
                </div>

                {unit.suppressionAction && (
                  <div className="mt-1 text-[11px] text-[#cbd5e1] truncate">
                    Action: <span className="text-[#94a3b8]">{unit.suppressionAction}</span>
                  </div>
                )}

                {/* Water / retardant capacity bar */}
                <div className="mt-2.5 flex items-center gap-3">
                  <div className="flex-1 h-1.5 rounded-full bg-[#0b0e14] overflow-hidden border border-[#1e2636]">
                    <div
                      className="h-full rounded-full transition-all duration-200"
                      style={{
                        width: `${unit.capacityPct}%`,
                        backgroundColor:
                          unit.capacityPct > 55
                            ? '#10b981'
                            : unit.capacityPct > 25
                            ? '#eab308'
                            : '#ea580c',
                      }}
                    />
                  </div>
                  <span className="font-mono text-[11px] text-[#cbd5e1] tabular-nums w-9 text-right">
                    {unit.capacityPct}%
                  </span>
                </div>

                <div className="mt-1.5 flex items-center justify-between text-[11px] text-[#64748b] tabular-nums">
                  <span>{unit.distanceTravelledKm.toFixed(1)} km travelled</span>
                  <span>{unit.etaMinutes !== null ? (unit.etaMinutes === 0 ? 'On scene' : `ETA ${unit.etaMinutes}m`) : 'ETA —'}</span>
                </div>
              </button>
            );
          })
        )}
      </div>
    </div>
  );
};
