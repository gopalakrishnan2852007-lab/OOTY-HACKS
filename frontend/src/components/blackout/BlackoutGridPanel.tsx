import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  BlackoutCellForecast,
  BlackoutLayerMode,
  BlackoutUnitAllocation,
  BlackoutUnitSpec,
} from '../../types';

interface BlackoutGridPanelProps {
  cells: BlackoutCellForecast[];
  layerMode: BlackoutLayerMode;
  allocations: BlackoutUnitAllocation[];
  units?: BlackoutUnitSpec[];
  scenarioId: string;
  checkpointStep: number;
}

const GRID_DIM = 64;
const CELL_PX = 7;
const CANVAS_PX = GRID_DIM * CELL_PX; // 448x448 crisp integer grid

function lerp(a: number, b: number, t: number): number {
  return Math.round(a + (b - a) * t);
}

function colorForValue(val: number, isUncertainty: boolean, burnable: boolean): string {
  if (!burnable && !isUncertainty) {
    return '#1e293b'; // Non-burnable rock
  }
  const v = Math.max(0, Math.min(1, val));
  if (isUncertainty) {
    // Cool slate -> amber -> bright cyan/violet for epistemic uncertainty
    if (v < 0.5) {
      const t = v / 0.5;
      return `rgb(${lerp(15, 56, t)}, ${lerp(23, 189, t)}, ${lerp(42, 248, t)})`;
    }
    const t = (v - 0.5) / 0.5;
    return `rgb(${lerp(56, 250, t)}, ${lerp(189, 204, t)}, ${lerp(248, 21, t)})`;
  }
  // Fire probability ramp: dark slate -> teal -> amber -> bright orange-red
  if (v < 0.25) {
    const t = v / 0.25;
    return `rgb(${lerp(15, 30, t)}, ${lerp(23, 58, t)}, ${lerp(42, 95, t)})`;
  }
  if (v < 0.55) {
    const t = (v - 0.25) / 0.3;
    return `rgb(${lerp(30, 234, t)}, ${lerp(58, 179, t)}, ${lerp(95, 8, t)})`;
  }
  const t = (v - 0.55) / 0.45;
  return `rgb(${lerp(234, 239, t)}, ${lerp(179, 68, t)}, ${lerp(8, 68, t)})`;
}

export const BlackoutGridPanel: React.FC<BlackoutGridPanelProps> = ({
  cells,
  layerMode,
  allocations,
  units = [],
  scenarioId,
  checkpointStep,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hovered, setHovered] = useState<BlackoutCellForecast | null>(null);

  const cellGrid = useMemo(() => {
    const map = new Map<string, BlackoutCellForecast>();
    for (const c of cells) {
      map.set(`${c.row},${c.col}`, c);
    }
    return map;
  }, [cells]);

  const isUncertainty = layerMode === 'uncertainty_30m' || layerMode === 'uncertainty_60m';

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, CANVAS_PX, CANVAS_PX);
    for (const cell of cells) {
      const val = cell[layerMode];
      ctx.fillStyle = colorForValue(val, isUncertainty, cell.burnable);
      ctx.fillRect(cell.col * CELL_PX, cell.row * CELL_PX, CELL_PX, CELL_PX);
    }

    // Draw unit starting positions and dashed dispatch paths when both start and target exist
    const unitById = new Map(units.map((u) => [u.unit_id, u]));
    for (const u of units) {
      const sx = u.start_col * CELL_PX + CELL_PX / 2;
      const sy = u.start_row * CELL_PX + CELL_PX / 2;
      ctx.fillStyle = '#38bdf8';
      ctx.fillRect(sx - 3, sy - 3, 6, 6);
      ctx.fillStyle = '#bae6fd';
      ctx.font = 'bold 8px monospace';
      ctx.fillText(u.unit_id, Math.min(CANVAS_PX - 16, sx + 4), Math.max(8, sy - 3));
    }

    for (const alloc of allocations) {
      if (alloc.target_row === null || alloc.target_col === null) continue;
      const cx = alloc.target_col * CELL_PX + CELL_PX / 2;
      const cy = alloc.target_row * CELL_PX + CELL_PX / 2;
      const startUnit = unitById.get(alloc.unit_id);
      if (startUnit) {
        const sx = startUnit.start_col * CELL_PX + CELL_PX / 2;
        const sy = startUnit.start_row * CELL_PX + CELL_PX / 2;
        ctx.save();
        ctx.strokeStyle = 'rgba(52, 211, 153, 0.55)';
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(cx, cy);
        ctx.stroke();
        ctx.restore();
      }
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, CELL_PX * 0.75, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = '#ecfdf5';
      ctx.font = 'bold 8px monospace';
      ctx.fillText(alloc.unit_id, Math.min(CANVAS_PX - 16, cx + 4), Math.max(8, cy - 3));
    }
  }, [cells, layerMode, allocations, units, isUncertainty]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const scaleX = CANVAS_PX / rect.width;
    const scaleY = CANVAS_PX / rect.height;
    const col = Math.floor(((e.clientX - rect.left) * scaleX) / CELL_PX);
    const row = Math.floor(((e.clientY - rect.top) * scaleY) / CELL_PX);
    if (row >= 0 && row < GRID_DIM && col >= 0 && col < GRID_DIM) {
      setHovered(cellGrid.get(`${row},${col}`) ?? null);
    } else {
      setHovered(null);
    }
  };

  return (
    <div className="bg-[#111827] border border-[#232c3d] rounded-xl p-4 flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-[#f1f5f9]">
            64×64 Probabilistic Grid — {scenarioId} @ T={checkpointStep}
          </h3>
          <p className="text-xs text-[#94a3b8]">
            Layer: <span className="font-mono text-[#38bdf8]">{layerMode}</span> · Blue squares =
            unit starts, green circles = assigned targets
          </p>
        </div>
        <div className="flex items-center gap-2 text-[11px] text-[#94a3b8]">
          <span>0.0</span>
          <div
            className="w-24 h-2.5 rounded-sm border border-[#2d3748]"
            style={{
              background: isUncertainty
                ? 'linear-gradient(90deg, rgb(15,23,42), rgb(56,189,248), rgb(250,204,21))'
                : 'linear-gradient(90deg, rgb(15,23,42), rgb(30,58,95), rgb(234,179,8), rgb(239,68,68))',
            }}
          />
          <span>1.0</span>
          <span className="ml-2 inline-flex items-center gap-1">
            <span className="w-2.5 h-2.5 bg-[#1e293b] border border-[#475569] inline-block" /> Rock
          </span>
        </div>
      </div>

      <div className="flex flex-col lg:flex-row gap-4 items-start">
        <canvas
          ref={canvasRef}
          width={CANVAS_PX}
          height={CANVAS_PX}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHovered(null)}
          className="w-full max-w-[448px] aspect-square rounded-lg border border-[#232c3d] cursor-crosshair bg-[#0b1120]"
        />

        <div className="flex-1 w-full bg-[#0b1120] border border-[#1f2937] rounded-lg p-3 text-xs space-y-2">
          <div className="text-[11px] uppercase tracking-wider text-[#94a3b8] font-semibold">
            Cell Inspector (Hover Grid)
          </div>
          {hovered ? (
            <div className="grid grid-cols-2 gap-y-1.5 gap-x-3 font-mono text-[#e2e8f0]">
              <span className="text-[#94a3b8]">Coord:</span>
              <span>({hovered.row}, {hovered.col})</span>
              <span className="text-[#94a3b8]">Burnable:</span>
              <span>{hovered.burnable ? 'Yes' : 'No (rock)'}</span>
              <span className="text-[#94a3b8]">p_burning_now:</span>
              <span>{hovered.p_burning_now.toFixed(4)}</span>
              <span className="text-[#94a3b8]">p_affected_now:</span>
              <span>{hovered.p_affected_now.toFixed(4)}</span>
              <span className="text-[#94a3b8]">p_new_30m:</span>
              <span>{hovered.p_new_affected_30m.toFixed(4)}</span>
              <span className="text-[#94a3b8]">p_new_60m:</span>
              <span>{hovered.p_new_affected_60m.toFixed(4)}</span>
              <span className="text-[#94a3b8]">unc_30m / 60m:</span>
              <span>
                {hovered.uncertainty_30m.toFixed(3)} / {hovered.uncertainty_60m.toFixed(3)}
              </span>
              <span className="text-[#94a3b8]">Provenance:</span>
              <span className="text-[#38bdf8] truncate" title={hovered.provenance}>
                {hovered.provenance}
              </span>
            </div>
          ) : (
            <p className="text-[#64748b]">
              Hover over any cell in the 64×64 grid to inspect probabilities, burnability, and
              causal provenance.
            </p>
          )}
        </div>
      </div>
    </div>
  );
};
