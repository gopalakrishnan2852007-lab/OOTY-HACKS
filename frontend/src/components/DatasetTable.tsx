import React, { useMemo, useState } from 'react';
import { ArrowUpDown, ChevronLeft, ChevronRight, Download, Search } from 'lucide-react';
import { DatasetColumnMeta, DatasetRow } from '../types';

interface DatasetTableProps {
  rows: DatasetRow[];
  columns: DatasetColumnMeta[];
  scenarios?: string[];
  search: string;
  onSearchChange: (val: string) => void;
  labelFilter: 'all' | '0' | '1';
  onLabelFilterChange: (val: 'all' | '0' | '1') => void;
  scenarioFilter: string;
  onScenarioFilterChange: (val: string) => void;
  onExportCsv: (visibleColumns: string[]) => void;
}

const PAGE_SIZE = 12;

function formatCellValue(value: unknown): string {
  if (value === null || value === undefined || value === '') return '—';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

function isNumericColumn(col: DatasetColumnMeta): boolean {
  return /^(int|float|number|double)/i.test(col.dataType);
}

export const DatasetTable: React.FC<DatasetTableProps> = ({
  rows,
  columns,
  scenarios = [],
  search,
  onSearchChange,
  labelFilter,
  onLabelFilterChange,
  scenarioFilter,
  onScenarioFilterChange,
  onExportCsv,
}) => {
  const [sortKey, setSortKey] = useState<string>(columns[0]?.name ?? '');
  const [sortAsc, setSortAsc] = useState(true);
  const [page, setPage] = useState(0);

  const effectiveCols = useMemo<DatasetColumnMeta[]>(() => {
    if (columns.length > 0) return columns;
    const keys = new Set<string>();
    rows.slice(0, 50).forEach((r) => Object.keys(r).forEach((k) => keys.add(k)));
    return Array.from(keys).map((name) => ({ name, dataType: 'unknown', missingCount: 0 }));
  }, [columns, rows]);

  const hasScenarioCol = effectiveCols.some((c) => /scenario/i.test(c.name));
  const hasLabelCol = effectiveCols.some((c) => /ignition_label|ignitionLabel|^label$|^target$/i.test(c.name));

  const sortedRows = useMemo(() => {
    if (!sortKey) return rows;
    const copy = [...rows];
    copy.sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      if (av === null || av === undefined) return 1;
      if (bv === null || bv === undefined) return -1;
      if (typeof av === 'number' && typeof bv === 'number') {
        return sortAsc ? av - bv : bv - av;
      }
      return sortAsc
        ? formatCellValue(av).localeCompare(formatCellValue(bv))
        : formatCellValue(bv).localeCompare(formatCellValue(av));
    });
    return copy;
  }, [rows, sortKey, sortAsc]);

  const totalPages = Math.max(1, Math.ceil(sortedRows.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages - 1);
  const pageRows = sortedRows.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);

  const toggleSort = (key: string) => {
    if (sortKey === key) setSortAsc((p) => !p);
    else {
      setSortKey(key);
      setSortAsc(true);
    }
    setPage(0);
  };

  return (
    <div className="panel-surface overflow-hidden">
      {/* Toolbar */}
      <div className="p-4 border-b border-[#232c3d] flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5 flex-1 min-w-[240px]">
          <div className="relative flex-1 min-w-[180px] max-w-[280px]">
            <Search className="w-3.5 h-3.5 text-[#64748b] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
            <input
              type="text"
              value={search}
              onChange={(e) => {
                onSearchChange(e.target.value);
                setPage(0);
              }}
              placeholder="Search across all columns..."
              className="w-full bg-[#0b0e14] border border-[#232c3d] rounded-md pl-8 pr-3 py-2 text-xs text-[#f1f5f9] placeholder:text-[#475569] focus:border-[#38bdf8]"
            />
          </div>

          {hasScenarioCol && scenarios.length > 0 && (
            <select
              value={scenarioFilter}
              onChange={(e) => {
                onScenarioFilterChange(e.target.value);
                setPage(0);
              }}
              aria-label="Filter by scenario"
              className="bg-[#0b0e14] border border-[#232c3d] rounded-md px-3 py-2 text-xs text-[#f1f5f9]"
            >
              <option value="all">All scenarios</option>
              {scenarios.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          )}

          {hasLabelCol && (
            <div className="flex items-center gap-1 p-1 rounded-md bg-[#0b0e14] border border-[#232c3d]">
              {([
                { id: 'all', label: 'All' },
                { id: '1', label: 'Positive (1)' },
                { id: '0', label: 'Negative (0)' },
              ] as const).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => {
                    onLabelFilterChange(opt.id);
                    setPage(0);
                  }}
                  className={`px-2.5 py-1 rounded text-xs font-medium whitespace-nowrap ${
                    labelFilter === opt.id ? 'bg-[#1e293b] text-[#f8fafc]' : 'text-[#64748b] hover:text-[#cbd5e1]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={() => onExportCsv(effectiveCols.map((c) => c.name))}
          disabled={rows.length === 0 || effectiveCols.length === 0}
          className="flex items-center gap-1.5 px-3 py-2 rounded-md bg-[#161d2b] hover:bg-[#1f293c] border border-[#232c3d] text-xs font-medium text-[#e2e8f0] disabled:opacity-40 whitespace-nowrap"
        >
          <Download className="w-3.5 h-3.5" />
          Export CSV
        </button>
      </div>

      {/* Dynamic columns table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse">
          <thead className="bg-[#0e131d] border-b border-[#232c3d]">
            <tr>
              {effectiveCols.map((col) => {
                const numeric = isNumericColumn(col);
                return (
                  <th
                    key={col.name}
                    className={`px-3 py-2.5 text-[11px] font-semibold text-[#94a3b8] whitespace-nowrap ${
                      numeric ? 'text-right' : 'text-left'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => toggleSort(col.name)}
                      className={`inline-flex items-center gap-1 hover:text-[#f1f5f9] ${
                        numeric ? 'flex-row-reverse' : ''
                      }`}
                    >
                      <span className="font-mono">{col.name}</span>
                      <ArrowUpDown
                        className={`w-3 h-3 ${sortKey === col.name ? 'text-[#38bdf8]' : 'text-[#475569]'}`}
                      />
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody className="divide-y divide-[#1a2232] text-xs font-mono tabular-nums">
            {pageRows.length === 0 ? (
              <tr>
                <td
                  colSpan={Math.max(1, effectiveCols.length)}
                  className="px-4 py-10 text-center font-sans text-[#64748b]"
                >
                  No records match the current filters.
                </td>
              </tr>
            ) : (
              pageRows.map((row, rIdx) => (
                <tr key={`row-${safePage * PAGE_SIZE + rIdx}`} className="hover:bg-[#161d2b] transition-colors h-10">
                  {effectiveCols.map((col) => {
                    const numeric = isNumericColumn(col);
                    const val = row[col.name];
                    const formatted = formatCellValue(val);
                    const isNull = formatted === '—';
                    return (
                      <td
                        key={col.name}
                        title={formatted.length > 36 ? formatted : undefined}
                        className={`px-3 py-2 whitespace-nowrap max-w-[260px] truncate ${
                          numeric ? 'text-right' : 'text-left'
                        } ${isNull ? 'text-[#475569]' : 'text-[#cbd5e1]'}`}
                      >
                        {formatted}
                      </td>
                    );
                  })}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {/* Pagination */}
      <div className="px-4 py-3 border-t border-[#232c3d] flex items-center justify-between text-xs text-[#94a3b8]">
        <span className="tabular-nums">
          Showing {rows.length === 0 ? 0 : safePage * PAGE_SIZE + 1}–{Math.min((safePage + 1) * PAGE_SIZE, rows.length)} of {rows.length} rows · {effectiveCols.length} columns
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setPage((p) => Math.max(0, p - 1))}
            disabled={safePage === 0}
            className="p-1.5 rounded border border-[#232c3d] bg-[#0b0e14] text-[#cbd5e1] disabled:opacity-40"
            aria-label="Previous page"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
          </button>
          <span className="font-mono tabular-nums text-[#e2e8f0]">
            {safePage + 1} / {totalPages}
          </span>
          <button
            type="button"
            onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
            disabled={safePage >= totalPages - 1}
            className="p-1.5 rounded border border-[#232c3d] bg-[#0b0e14] text-[#cbd5e1] disabled:opacity-40"
            aria-label="Next page"
          >
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
};
