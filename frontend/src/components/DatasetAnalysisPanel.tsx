import React from 'react';
import { AlertTriangle, FileText, Info } from 'lucide-react';
import { DatasetAnalysisReport } from '../types';

interface DatasetAnalysisPanelProps {
  report: DatasetAnalysisReport;
  sourceLabel: string;
}

export const DatasetAnalysisPanel: React.FC<DatasetAnalysisPanelProps> = ({
  report,
  sourceLabel,
}) => {
  return (
    <div className="panel-surface p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FileText className="w-4 h-4 text-[#38bdf8]" aria-hidden="true" />
          <h3 className="text-sm font-semibold text-[#f1f5f9]">Schema Analysis &amp; Pipeline Report</h3>
        </div>
        <span className="font-mono text-[11px] text-[#64748b]">{sourceLabel}</span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
        <div className="panel-surface-subtle p-3">
          <div className="text-[#64748b]">Identified Task</div>
          <div className="mt-1 font-medium text-[#e6ebf5]">{report.identifiedTask}</div>
        </div>
        <div className="panel-surface-subtle p-3">
          <div className="text-[#64748b]">Selected Method</div>
          <div className="mt-1 font-medium text-[#e6ebf5]">{report.selectedMethod}</div>
        </div>
        <div className="panel-surface-subtle p-3">
          <div className="text-[#64748b]">Report Status</div>
          <div className="mt-1 font-mono font-semibold text-[#facc15]">{report.reportStatus}</div>
        </div>
      </div>

      <div className="space-y-2">
        <h4 className="text-xs font-semibold text-[#cbd5e1]">
          Schema Ambiguity Warnings ({report.ambiguityWarnings.length})
        </h4>
        {report.ambiguityWarnings.length === 0 ? (
          <p className="text-xs text-[#64748b]">No schema ambiguities detected in the current preview.</p>
        ) : (
          <div className="space-y-2">
            {report.ambiguityWarnings.map((w) => {
              const isWarn = w.severity === 'warning';
              return (
                <div
                  key={w.id}
                  className={`flex items-start gap-2.5 px-3 py-2 rounded border text-xs ${
                    isWarn
                      ? 'bg-[#eab308]/8 border-[#eab308]/25 text-[#fde047]'
                      : 'bg-[#38bdf8]/8 border-[#38bdf8]/25 text-[#7dd3fc]'
                  }`}
                >
                  {isWarn ? (
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                  ) : (
                    <Info className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                  )}
                  <div className="min-w-0">
                    {w.column && (
                      <span className="font-mono font-semibold text-[#f1f5f9] mr-1.5">
                        {w.column}:
                      </span>
                    )}
                    <span className="text-[#cbd5e1]">{w.message}</span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
