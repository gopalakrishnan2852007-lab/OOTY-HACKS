import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Crosshair, Maximize2, Minus, Plus } from 'lucide-react';
import {
  CELL_SIZE_METRES,
  CellState,
  EnvironmentCell,
  FirefightingUnit,
  GRID_SIZE,
  GridPosition,
  InterceptionLocation,
  PredictedFireFrontPoint,
} from '../types';

export type GridLayerMode = 'simulation' | 'risk' | 'moisture' | 'wind' | 'elevation';

interface FireGridProps {
  cells: Uint8Array;
  environmentGrid?: EnvironmentCell[] | null;
  gridWidth?: number;
  gridHeight?: number;
  layerMode?: GridLayerMode;
  showUnits?: boolean;
  showUnitPaths?: boolean;
  showGridLines?: boolean;
  showRiskOverlay?: boolean;
  units?: FirefightingUnit[];
  interceptionLocations?: InterceptionLocation[];
  predictedFireFront?: PredictedFireFrontPoint[];
  selectedCell?: GridPosition | null;
  selectedUnitId?: string | null;
  focusTarget?: GridPosition | null;
  interactive?: boolean;
  compact?: boolean;
  isTrainedMl?: boolean;
  onSelectCell?: (pos: GridPosition) => void;
  onSelectUnit?: (unit: FirefightingUnit) => void;
  className?: string;
}

export const CELL_STATE_LABEL: Record<CellState, string> = {
  0: 'Unburned',
  1: 'Burning',
  2: 'Burned',
  3: 'Contained',
};

const UNIT_STATUS_COLOR: Record<FirefightingUnit['status'], string> = {
  Available: '#34d399',
  Moving: '#38bdf8',
  Fighting: '#fb923c',
  Cooldown: '#facc15',
  Returning: '#a78bfa',
};

function lerp(a: number, b: number, t: number): number {
  return Math.round(a + (b - a) * t);
}

function rgb(r: number, g: number, b: number): string {
  return `rgb(${r},${g},${b})`;
}

function riskColor(score: number): string {
  const s = Math.max(0, Math.min(1, score));
  if (s < 0.35) {
    const t = s / 0.35;
    return rgb(lerp(20, 42, t), lerp(52, 112, t), lerp(74, 88, t));
  }
  if (s < 0.6) {
    const t = (s - 0.35) / 0.25;
    return rgb(lerp(42, 234, t), lerp(112, 179, t), lerp(88, 8, t));
  }
  if (s < 0.8) {
    const t = (s - 0.6) / 0.2;
    return rgb(lerp(234, 234, t), lerp(179, 88, t), lerp(8, 12, t));
  }
  const t = (s - 0.8) / 0.2;
  return rgb(lerp(234, 195, t), lerp(88, 28, t), lerp(12, 28, t));
}

function moistureColor(pct: number): string {
  const t = Math.max(0, Math.min(1, pct / 85));
  return rgb(lerp(138, 14, t), lerp(74, 116, t), lerp(36, 178, t));
}

function windColor(exposure: number): string {
  const t = Math.max(0, Math.min(1, exposure));
  return rgb(lerp(20, 56, t), lerp(38, 189, t), lerp(68, 248, t));
}

function elevationColor(elevM: number): string {
  const t = Math.max(0, Math.min(1, (elevM - 1765) / 380));
  return rgb(lerp(28, 168, t), lerp(48, 152, t), lerp(38, 132, t));
}

function cellStateColor(state: number, env?: EnvironmentCell): string {
  if (state === 1) {
    const d = env?.fuelDensity ?? 0.7;
    return d > 0.78 ? '#dc2626' : '#ea580c';
  }
  if (state === 2) return '#232830';
  if (state === 3) return '#0f766e';
  if (!env) return '#18362a';
  if (env.fuelType === 'Wetland') return '#153442';
  if (env.fuelType === 'Bare Rock') return '#2c323c';
  const shade = Math.round(((env.elevationM - 1765) / 380) * 18);
  return rgb(20 + shade, 52 + shade, 38 + Math.round(shade * 0.6));
}

/**
 * Optimised HTML Canvas renderer for the FIRELINE wildfire grid.
 * Uses an offscreen cached bitmap for the base cell raster so hover,
 * pointer tracking, and overlay animations never re-rasterize 4,096 cells unnecessarily.
 */
export const FireGrid: React.FC<FireGridProps> = ({
  cells,
  environmentGrid,
  gridWidth = GRID_SIZE,
  gridHeight = GRID_SIZE,
  layerMode = 'simulation',
  showUnits = true,
  showUnitPaths = false,
  showGridLines = true,
  showRiskOverlay = false,
  units = [],
  interceptionLocations = [],
  predictedFireFront = [],
  selectedCell = null,
  selectedUnitId = null,
  focusTarget = null,
  interactive = true,
  compact = false,
  isTrainedMl = false,
  onSelectCell,
  onSelectUnit,
  className = '',
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const baseCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement>(null);

  const [canvasSize, setCanvasSize] = useState<{ w: number; h: number }>({ w: 560, h: 560 });
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [hoveredCell, setHoveredCell] = useState<{ row: number; col: number } | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const hoverPosRef = useRef<{ row: number; col: number } | null>(null);
  const pointerClientRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });

  const dragRef = useRef<{
    active: boolean;
    moved: boolean;
    startX: number;
    startY: number;
    origX: number;
    origY: number;
  }>({ active: false, moved: false, startX: 0, startY: 0, origX: 0, origY: 0 });

  // Measure container cleanly
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.floor(entry.contentRect.width);
        const h = Math.floor(entry.contentRect.height);
        if (w > 40 && h > 40) {
          setCanvasSize({ w, h });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const baseScale = useMemo(() => {
    const padding = compact ? 8 : 24;
    const availW = Math.max(120, canvasSize.w - padding * 2);
    const availH = Math.max(120, canvasSize.h - padding * 2);
    return Math.min(availW / gridWidth, availH / gridHeight);
  }, [canvasSize, compact, gridWidth, gridHeight]);

  const cellPx = baseScale * zoom;
  const gridPixelW = cellPx * gridWidth;
  const gridPixelH = cellPx * gridHeight;
  const originX = (canvasSize.w - gridPixelW) / 2 + pan.x;
  const originY = (canvasSize.h - gridPixelH) / 2 + pan.y;

  const resetView = useCallback(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  const handleZoomBy = useCallback((factor: number) => {
    setZoom((prev) => Math.max(0.8, Math.min(6, Number((prev * factor).toFixed(2)))));
  }, []);

  // Clamp pan gently whenever grid resizes or zooms out
  const clampPan = useCallback(
    (nx: number, ny: number, nextGridW: number, nextGridH: number) => {
      const limitX = Math.max(canvasSize.w * 0.45, nextGridW * 0.55);
      const limitY = Math.max(canvasSize.h * 0.45, nextGridH * 0.55);
      return {
        x: Math.max(-limitX, Math.min(limitX, nx)),
        y: Math.max(-limitY, Math.min(limitY, ny)),
      };
    },
    [canvasSize.w, canvasSize.h]
  );

  // Center on external focusTarget cleanly
  useEffect(() => {
    if (!focusTarget || !interactive) return;
    const targetZoom = Math.max(zoom, 2.2);
    const nextCellPx = baseScale * targetZoom;
    const nextW = nextCellPx * gridWidth;
    const nextH = nextCellPx * gridHeight;
    const offsetX = nextW / 2 - (focusTarget.col + 0.5) * nextCellPx;
    const offsetY = nextH / 2 - (focusTarget.row + 0.5) * nextCellPx;
    setZoom(targetZoom);
    setPan(clampPan(offsetX, offsetY, nextW, nextH));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focusTarget?.row, focusTarget?.col]);

  // Attach native non-passive wheel listener so e.preventDefault() works cleanly without warnings
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !interactive) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 0.87;
      setZoom((prevZoom) => {
        const nextZoom = Math.max(0.8, Math.min(6, prevZoom * factor));
        const rect = canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const prevCell = baseScale * prevZoom;
        const nextCell = baseScale * nextZoom;
        const prevW = prevCell * gridWidth;
        const prevH = prevCell * gridHeight;
        const nextW = nextCell * gridWidth;
        const nextH = nextCell * gridHeight;
        setPan((prevPan) => {
          const prevOX = (canvasSize.w - prevW) / 2 + prevPan.x;
          const prevOY = (canvasSize.h - prevH) / 2 + prevPan.y;
          const worldX = (mx - prevOX) / prevCell;
          const worldY = (my - prevOY) / prevCell;
          const centeredX = (canvasSize.w - nextW) / 2;
          const centeredY = (canvasSize.h - nextH) / 2;
          return clampPan(mx - worldX * nextCell - centeredX, my - worldY * nextCell - centeredY, nextW, nextH);
        });
        return nextZoom;
      });
    };
    canvas.addEventListener('wheel', onWheel, { passive: false });
    return () => canvas.removeEventListener('wheel', onWheel);
  }, [interactive, baseScale, gridWidth, gridHeight, canvasSize.w, canvasSize.h, clampPan]);

  // Rebuild offscreen cell raster cache ONLY when underlying cell data or layer changes
  useEffect(() => {
    if (!baseCanvasRef.current) {
      baseCanvasRef.current = document.createElement('canvas');
    }
    const off = baseCanvasRef.current;
    const cellUnit = 8; // crisp cached pixel size per cell
    off.width = gridWidth * cellUnit;
    off.height = gridHeight * cellUnit;
    const octx = off.getContext('2d');
    if (!octx) return;

    for (let r = 0; r < gridHeight; r++) {
      const y = r * cellUnit;
      for (let c = 0; c < gridWidth; c++) {
        const idx = r * gridWidth + c;
        const env = environmentGrid ? environmentGrid[idx] : undefined;
        const state = cells[idx] ?? 0;

        let fill: string;
        if (layerMode === 'risk') {
          fill = riskColor(env?.heuristicRiskIndex ?? 0);
        } else if (layerMode === 'moisture') {
          fill = moistureColor(env?.moisturePct ?? 30);
        } else if (layerMode === 'wind') {
          fill = windColor(env?.windExposure ?? 0.5);
        } else if (layerMode === 'elevation') {
          fill = elevationColor(env?.elevationM ?? 1900);
        } else {
          fill = cellStateColor(state, env);
        }

        octx.fillStyle = fill;
        octx.fillRect(c * cellUnit, y, cellUnit, cellUnit);

        if (showRiskOverlay && layerMode === 'simulation' && state === 0 && env && env.heuristicRiskIndex >= 0.52) {
          octx.fillStyle =
            env.heuristicRiskIndex >= 0.75
              ? 'rgba(234, 88, 12, 0.38)'
              : 'rgba(234, 179, 8, 0.25)';
          octx.fillRect(c * cellUnit, y, cellUnit, cellUnit);
        }
      }
    }
  }, [cells, environmentGrid, gridWidth, gridHeight, layerMode, showRiskOverlay]);

  // Composite main display canvas (very fast blit + crisp vector overlays)
  useEffect(() => {
    const canvas = canvasRef.current;
    const off = baseCanvasRef.current;
    if (!canvas || !off) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(canvasSize.w * dpr);
    canvas.height = Math.floor(canvasSize.h * dpr);
    canvas.style.width = `${canvasSize.w}px`;
    canvas.style.height = `${canvasSize.h}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background field
    ctx.fillStyle = '#090c12';
    ctx.fillRect(0, 0, canvasSize.w, canvasSize.h);

    // Crisp pixelated blit of cached cell grid
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, originX, originY, gridPixelW, gridPixelH);
    ctx.imageSmoothingEnabled = true;

    // Optional gridlines
    if (showGridLines && cellPx >= 5) {
      ctx.strokeStyle = 'rgba(11, 14, 20, 0.4)';
      ctx.lineWidth = 0.75;
      ctx.beginPath();
      for (let c = 0; c <= gridWidth; c++) {
        const gx = originX + c * cellPx;
        if (gx < 0 || gx > canvasSize.w) continue;
        ctx.moveTo(gx, Math.max(0, originY));
        ctx.lineTo(gx, Math.min(canvasSize.h, originY + gridPixelH));
      }
      for (let r = 0; r <= gridHeight; r++) {
        const gy = originY + r * cellPx;
        if (gy < 0 || gy > canvasSize.h) continue;
        ctx.moveTo(Math.max(0, originX), gy);
        ctx.lineTo(Math.min(canvasSize.w, originX + gridPixelW), gy);
      }
      ctx.stroke();
    }

    // Outer frame border
    ctx.strokeStyle = '#323f56';
    ctx.lineWidth = 1;
    ctx.strokeRect(originX - 0.5, originY - 0.5, gridPixelW + 1, gridPixelH + 1);

    // Axis ticks when not compact
    if (!compact) {
      ctx.fillStyle = '#64748b';
      ctx.font = '10px "IBM Plex Mono", monospace';
      const xTicks = [0, Math.floor(gridWidth * 0.25), Math.floor(gridWidth * 0.5), Math.floor(gridWidth * 0.75), gridWidth - 1];
      const yTicks = [0, Math.floor(gridHeight * 0.25), Math.floor(gridHeight * 0.5), Math.floor(gridHeight * 0.75), gridHeight - 1];

      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      for (const t of xTicks) {
        const tx = originX + (t + 0.5) * cellPx;
        if (tx >= 12 && tx <= canvasSize.w - 12 && originY >= 14) {
          ctx.fillText(String(t), tx, originY - 5);
        }
      }
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (const t of yTicks) {
        const ty = originY + (t + 0.5) * cellPx;
        if (ty >= 12 && ty <= canvasSize.h - 12 && originX >= 18) {
          ctx.fillText(String(t), originX - 6, ty);
        }
      }
    }

    // Predicted fire-front markers (amber dashed rings)
    if (predictedFireFront.length > 0) {
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = '#facc15';
      ctx.lineWidth = 1.5;
      for (const pt of predictedFireFront) {
        const px = originX + (pt.col + 0.5) * cellPx;
        const py = originY + (pt.row + 0.5) * cellPx;
        ctx.beginPath();
        ctx.arc(px, py, Math.max(4, cellPx * 0.65), 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Interception location diamond markers (teal crosshair)
    if (interceptionLocations.length > 0) {
      ctx.save();
      for (const loc of interceptionLocations) {
        const ix = originX + (loc.col + 0.5) * cellPx;
        const iy = originY + (loc.row + 0.5) * cellPx;
        const r = Math.max(5, Math.min(10, cellPx * 0.6));
        ctx.beginPath();
        ctx.moveTo(ix, iy - r);
        ctx.lineTo(ix + r, iy);
        ctx.lineTo(ix, iy + r);
        ctx.lineTo(ix - r, iy);
        ctx.closePath();
        ctx.fillStyle = 'rgba(20, 184, 166, 0.25)';
        ctx.fill();
        ctx.strokeStyle = '#2dd4bf';
        ctx.lineWidth = 1.75;
        ctx.stroke();
      }
      ctx.restore();
    }

    // Unit movement history trails + destination target vectors
    if (showUnits && showUnitPaths && units.length > 0) {
      ctx.save();
      for (const u of units) {
        const color = UNIT_STATUS_COLOR[u.status];
        // Movement history trail
        if (u.movementHistory && u.movementHistory.length > 1) {
          ctx.setLineDash([]);
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = color;
          ctx.globalAlpha = u.id === selectedUnitId ? 0.65 : 0.3;
          ctx.beginPath();
          u.movementHistory.forEach((pt, idx) => {
            const tx = originX + (pt.col + 0.5) * cellPx;
            const ty = originY + (pt.row + 0.5) * cellPx;
            if (idx === 0) ctx.moveTo(tx, ty);
            else ctx.lineTo(tx, ty);
          });
          ctx.stroke();
        }

        // Assigned target dashed vector
        const target = u.assignedTarget ?? u.destination;
        if (target) {
          ctx.setLineDash([4, 4]);
          ctx.lineWidth = 1.4;
          ctx.strokeStyle = color;
          ctx.globalAlpha = u.id === selectedUnitId ? 0.95 : 0.55;
          const x1 = originX + (u.position.col + 0.5) * cellPx;
          const y1 = originY + (u.position.row + 0.5) * cellPx;
          const x2 = originX + (target.col + 0.5) * cellPx;
          const y2 = originY + (target.row + 0.5) * cellPx;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();

          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.arc(x2, y2, Math.max(2.5, cellPx * 0.25), 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // Unit markers
    if (showUnits && units.length > 0) {
      for (const u of units) {
        const ux = originX + (u.position.col + 0.5) * cellPx;
        const uy = originY + (u.position.row + 0.5) * cellPx;
        const radius = Math.max(compact ? 3 : 5, Math.min(11, cellPx * 0.55));
        const isSel = u.id === selectedUnitId;

        if (isSel) {
          ctx.beginPath();
          ctx.arc(ux, uy, radius + 4, 0, Math.PI * 2);
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }

        ctx.beginPath();
        ctx.arc(ux, uy, radius, 0, Math.PI * 2);
        ctx.fillStyle = '#0b0e14';
        ctx.fill();
        ctx.lineWidth = isSel ? 2.5 : 2;
        ctx.strokeStyle = UNIT_STATUS_COLOR[u.status];
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(ux, uy, Math.max(1.5, radius * 0.42), 0, Math.PI * 2);
        ctx.fillStyle = UNIT_STATUS_COLOR[u.status];
        ctx.fill();

        if (!compact && zoom >= 1.35) {
          ctx.font = '600 10px "IBM Plex Mono", monospace';
          ctx.textAlign = 'left';
          ctx.textBaseline = 'middle';
          const tag = u.id.replace('UNIT-', 'U');
          ctx.fillStyle = 'rgba(11, 14, 20, 0.85)';
          ctx.fillRect(ux + radius + 3, uy - 7, 22, 14);
          ctx.fillStyle = '#f8fafc';
          ctx.fillText(tag, ux + radius + 6, uy + 0.5);
        }
      }
    }

    // Selected cell highlight
    if (selectedCell) {
      const sx = originX + selectedCell.col * cellPx;
      const sy = originY + selectedCell.row * cellPx;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.strokeRect(sx + 0.5, sy + 0.5, Math.max(2, cellPx - 1), Math.max(2, cellPx - 1));
    }

    // Hover outline
    if (hoveredCell && interactive) {
      const hx = originX + hoveredCell.col * cellPx;
      const hy = originY + hoveredCell.row * cellPx;
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.72)';
      ctx.lineWidth = 1.25;
      ctx.strokeRect(hx, hy, cellPx, cellPx);
    }
  }, [
    canvasSize,
    cells,
    environmentGrid,
    gridWidth,
    gridHeight,
    layerMode,
    showUnits,
    showUnitPaths,
    showGridLines,
    showRiskOverlay,
    units,
    interceptionLocations,
    predictedFireFront,
    selectedCell,
    selectedUnitId,
    hoveredCell,
    originX,
    originY,
    cellPx,
    gridPixelW,
    gridPixelH,
    compact,
    zoom,
    interactive,
  ]);

  const pointerToCell = useCallback(
    (clientX: number, clientY: number): GridPosition | null => {
      const canvas = canvasRef.current;
      if (!canvas) return null;
      const rect = canvas.getBoundingClientRect();
      const x = clientX - rect.left;
      const y = clientY - rect.top;
      const col = Math.floor((x - originX) / cellPx);
      const row = Math.floor((y - originY) / cellPx);
      if (row >= 0 && row < gridHeight && col >= 0 && col < gridWidth) {
        return { row, col };
      }
      return null;
    },
    [originX, originY, cellPx, gridWidth, gridHeight]
  );

  const positionTooltip = (clientX: number, clientY: number) => {
    const tip = tooltipRef.current;
    if (!tip) return;
    tip.style.left = `${Math.min(window.innerWidth - 220, clientX + 14)}px`;
    tip.style.top = `${Math.max(12, clientY - 12)}px`;
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!interactive) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      active: true,
      moved: false,
      startX: e.clientX,
      startY: e.clientY,
      origX: pan.x,
      origY: pan.y,
    };
    setIsDragging(true);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!interactive) return;
    pointerClientRef.current = { x: e.clientX, y: e.clientY };

    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      if (Math.abs(dx) > 4 || Math.abs(dy) > 4) {
        dragRef.current.moved = true;
      }
      setPan(clampPan(dragRef.current.origX + dx, dragRef.current.origY + dy, gridPixelW, gridPixelH));
      return;
    }

    // Move tooltip imperatively without triggering React re-renders
    positionTooltip(e.clientX, e.clientY);

    // Only update React state when hovered cell coordinates actually change
    const pos = pointerToCell(e.clientX, e.clientY);
    const prev = hoverPosRef.current;
    if (pos?.row !== prev?.row || pos?.col !== prev?.col) {
      hoverPosRef.current = pos;
      setHoveredCell(pos);
    }
  };

  const endDrag = (e: React.PointerEvent<HTMLCanvasElement>, allowClick: boolean) => {
    if (!interactive) return;
    const wasMoved = dragRef.current.moved;
    dragRef.current.active = false;
    setIsDragging(false);
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore release errors
    }

    if (allowClick && !wasMoved) {
      const pos = pointerToCell(e.clientX, e.clientY);
      if (!pos) return;
      if (showUnits && onSelectUnit) {
        const hitUnit = units.find(
          (u) => Math.abs(u.position.row - pos.row) <= 1 && Math.abs(u.position.col - pos.col) <= 1
        );
        if (hitUnit) onSelectUnit(hitUnit);
      }
      onSelectCell?.(pos);
    }
  };

  const hoveredEnv =
    hoveredCell && environmentGrid
      ? environmentGrid[hoveredCell.row * gridWidth + hoveredCell.col] ?? null
      : null;
  const hoveredState =
    hoveredCell ? ((cells[hoveredCell.row * gridWidth + hoveredCell.col] ?? 0) as CellState) : null;

  return (
    <div
      ref={containerRef}
      className={`relative w-full h-full min-h-[300px] overflow-hidden bg-[#090c12] rounded-md select-none ${className}`}
    >
      <canvas
        ref={canvasRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={(e) => endDrag(e, true)}
        onPointerCancel={(e) => endDrag(e, false)}
        onPointerLeave={() => {
          dragRef.current.active = false;
          setIsDragging(false);
          hoverPosRef.current = null;
          setHoveredCell(null);
        }}
        className={`block w-full h-full touch-none ${
          interactive ? (isDragging ? 'cursor-grabbing' : 'cursor-crosshair') : 'cursor-default'
        }`}
        aria-label={`${gridWidth} by ${gridHeight} wildfire grid canvas showing ${gridWidth * gridHeight} cells`}
      />

      {interactive && !compact && (
        <div className="absolute top-3 right-3 flex items-center gap-1 bg-[#111622]/95 border border-[#232c3d] rounded-md p-1">
          <button
            type="button"
            onClick={() => handleZoomBy(0.8)}
            className="p-1.5 rounded text-[#cbd5e1] hover:text-white hover:bg-[#1e2738]"
            title="Zoom out"
            aria-label="Zoom out"
          >
            <Minus className="w-3.5 h-3.5" />
          </button>
          <span className="px-1.5 font-mono text-[11px] text-[#cbd5e1] tabular-nums min-w-[40px] text-center">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => handleZoomBy(1.25)}
            className="p-1.5 rounded text-[#cbd5e1] hover:text-white hover:bg-[#1e2738]"
            title="Zoom in"
            aria-label="Zoom in"
          >
            <Plus className="w-3.5 h-3.5" />
          </button>
          <span className="w-px h-4 bg-[#232c3d] mx-0.5" aria-hidden="true" />
          <button
            type="button"
            onClick={resetView}
            className="p-1.5 rounded text-[#cbd5e1] hover:text-white hover:bg-[#1e2738]"
            title="Reset zoom and pan"
            aria-label="Reset view"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {interactive && !compact && (
        <div className="absolute bottom-3 left-3 flex items-center gap-2 px-2.5 py-1 rounded bg-[#111622]/90 border border-[#232c3d] text-[11px] text-[#94a3b8] font-mono tabular-nums pointer-events-none">
          <Crosshair className="w-3 h-3 text-[#64748b]" aria-hidden="true" />
          <span>{gridWidth}×{gridHeight} · {(gridWidth * gridHeight).toLocaleString()} cells · {CELL_SIZE_METRES}m/cell</span>
        </div>
      )}

      {/* Imperatively positioned tooltip updated only when cell changes */}
      {interactive && hoveredCell && hoveredState !== null && (
        <div
          ref={tooltipRef}
          className="fixed z-40 pointer-events-none bg-[#0e131d]/95 border border-[#323f56] rounded-md px-3 py-2 shadow-xl text-[11px] leading-snug min-w-[200px]"
          style={{
            left: Math.min(window.innerWidth - 220, pointerClientRef.current.x + 14),
            top: Math.max(12, pointerClientRef.current.y - 12),
          }}
        >
          <div className="flex items-center justify-between gap-3 font-mono text-[#f8fafc] font-medium">
            <span>Cell [{hoveredCell.row}, {hoveredCell.col}]</span>
            <span className="text-[#94a3b8]">{CELL_STATE_LABEL[hoveredState]}</span>
          </div>
          {hoveredEnv ? (
            <>
              <div className="mt-1.5 grid grid-cols-2 gap-x-3 gap-y-0.5 text-[#94a3b8] font-mono tabular-nums">
                <span>Elev: {hoveredEnv.elevationM}m</span>
                <span>Slope: {hoveredEnv.slopeDeg}°</span>
                <span>Fuel: {hoveredEnv.moisturePct}% RH</span>
                <span>{isTrainedMl ? 'ML Prob.:' : 'Risk Idx:'} {Math.round(hoveredEnv.heuristicRiskIndex * 100)}%</span>
              </div>
              <div className="mt-1 text-[10px] text-[#64748b]">
                {hoveredEnv.fuelType} · {isTrainedMl ? 'Trained ML' : 'Heuristic Risk Index'} · Click to inspect
              </div>
            </>
          ) : (
            <div className="mt-1.5 text-[10px] text-[#64748b]">
              State code {hoveredState} · {hoveredCell.col * CELL_SIZE_METRES}m E, {hoveredCell.row * CELL_SIZE_METRES}m S · Terrain fields not streamed by live WS
            </div>
          )}
        </div>
      )}
    </div>
  );
};
