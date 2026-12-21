import React from 'react';
import { RefreshCw, ShieldCheck } from 'lucide-react';
import { BlackoutJobStatus, BlackoutSummaryResponse } from '../../types';

interface BlackoutExecutionStatusBarProps {
  summary: BlackoutSummaryResponse;
  activeJob: BlackoutJobStatus | null;
  isStartingRun: boolean;
  onTriggerRun: () => void;
}

export const BlackoutExecutionStatusBar: React.FC<BlackoutExecutionStatusBarProps> = ({
  summary,
  activeJob,
  isStartingRun,
  onTriggerRun,
}) => {
  const rep = summary.report;
  const man = summary.manifest;
  const jobBusy =
    isStartingRun ||
    activeJob?.status === 'queued' ||
    activeJob?.status === 'running';

  return (
    <div className="bg-[#111827] border border-[#232c3d] rounded-xl p-4 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
      <div className="space-y-1">
        <div className="flex items-center gap-2">
          <ShieldCheck className="w-4 h-4 text-[#34d399]" />
          <span className="text-sm font-semibold text-[#f1f5f9]">
            Offline Pipeline Status:{' '}
            <span className="font-mono text-[#34d399]">
              {rep ? rep.status : 'NOT GENERATED'}
            </span>
          </span>
          {rep?.offline_execution && (
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-[#064e3b] text-[#6ee7b7]">
              OFFLINE VERIFIED
            </span>
          )}
        </div>
        <div className="text-xs text-[#94a3b8] font-mono flex flex-wrap gap-x-4 gap-y-1">
          <span>
            Runtime: {rep ? `${rep.total_runtime_seconds.toFixed(2)}s` : 'Unavailable'}
          </span>
          <span>
            Traced Heap Peak: {rep ? `${rep.peak_traced_memory_mb} MB` : 'Unavailable'}
          </span>
          <span>
            Archive SHA-256:{' '}
            {man?.archive_sha256 ? `${man.archive_sha256.slice(0, 14)}…` : 'Unavailable'}
          </span>
          <span>
            Git: {man?.git_commit ? man.git_commit.slice(0, 8) : 'Unavailable'}
          </span>
        </div>
        {activeJob && (
          <div className="text-xs font-mono text-[#38bdf8]">
            Background Job {activeJob.job_id}: {activeJob.status.toUpperCase()}
            {activeJob.duration_seconds !== null ? ` (${activeJob.duration_seconds}s)` : ''}
            {activeJob.error ? ` — Error: ${activeJob.error}` : ''}
          </div>
        )}
      </div>

      <button
        type="button"
        onClick={onTriggerRun}
        disabled={jobBusy}
        className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold transition-colors shrink-0 ${
          jobBusy
            ? 'bg-[#1f2937] text-[#64748b] cursor-not-allowed'
            : 'bg-[#ea580c] hover:bg-[#c2410c] text-white'
        }`}
      >
        <RefreshCw className={`w-3.5 h-3.5 ${jobBusy ? 'animate-spin' : ''}`} />
        {jobBusy ? 'Running Offline Pipeline…' : 'Re-run Offline Pipeline'}
      </button>
    </div>
  );
};
