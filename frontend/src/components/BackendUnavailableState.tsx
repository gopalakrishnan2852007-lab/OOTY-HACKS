import React from 'react';
import { RefreshCw, Settings, ServerOff } from 'lucide-react';
import { BackendErrorInfo, ENDPOINT_LABELS_SAFE } from './backendLabels';

interface BackendUnavailableStateProps {
  title: string;
  error: BackendErrorInfo | null;
  onRetry: () => void;
  onOpenSettings: () => void;
  onSwitchToDemo: () => void;
  isRetrying?: boolean;
}

export const BackendUnavailableState: React.FC<BackendUnavailableStateProps> = ({
  title,
  error,
  onRetry,
  onOpenSettings,
  onSwitchToDemo,
  isRetrying = false,
}) => {
  const endpointLabel = error?.endpointKey ? ENDPOINT_LABELS_SAFE[error.endpointKey] : null;

  return (
    <div className="panel-surface p-8 lg:p-10 max-w-2xl mx-auto my-6 text-center space-y-5">
      <div className="w-11 h-11 rounded-lg bg-[#dc2626]/12 border border-[#dc2626]/30 text-[#f87171] flex items-center justify-center mx-auto">
        <ServerOff className="w-5 h-5" aria-hidden="true" />
      </div>

      <div className="space-y-2">
        <div className="text-xs font-mono text-[#f87171]">
          LIVE MODE · MOCK DATA DISABLED
        </div>
        <h2 className="text-lg font-semibold text-[#f1f5f9]">{title}</h2>
        <p className="text-xs text-[#94a3b8] leading-relaxed max-w-lg mx-auto">
          {error?.message ??
            'No live backend response is available. Live mode will not silently display demo or mock data.'}
        </p>
      </div>

      {error && (
        <div className="panel-surface-subtle p-3.5 text-left text-xs font-mono space-y-1 max-w-lg mx-auto">
          <div className="flex items-center justify-between gap-2 text-[#cbd5e1]">
            <span>Error Code</span>
            <span className="text-[#f87171]">{error.code}</span>
          </div>
          {error.status !== undefined && (
            <div className="flex items-center justify-between gap-2 text-[#cbd5e1]">
              <span>HTTP Status</span>
              <span>{error.status}</span>
            </div>
          )}
          {endpointLabel && (
            <div className="flex items-center justify-between gap-2 text-[#cbd5e1]">
              <span>Endpoint</span>
              <span className="text-[#38bdf8]">{endpointLabel}</span>
            </div>
          )}
          <div className="flex items-center justify-between gap-2 text-[#64748b]">
            <span>Checked At</span>
            <span>{error.timestamp}</span>
          </div>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-center gap-2.5 pt-2">
        <button
          type="button"
          onClick={onRetry}
          disabled={isRetrying}
          className="flex items-center gap-2 px-4 py-2 rounded-md bg-[#ea580c] hover:bg-[#dc4c05] disabled:opacity-60 text-white text-xs font-semibold transition-colors"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${isRetrying ? 'animate-spin' : ''}`} />
          {isRetrying ? 'Checking...' : 'Retry connection'}
        </button>

        <button
          type="button"
          onClick={onOpenSettings}
          className="flex items-center gap-2 px-4 py-2 rounded-md bg-[#161d2b] hover:bg-[#1f293c] border border-[#323f56] text-[#e2e8f0] text-xs font-medium transition-colors"
        >
          <Settings className="w-3.5 h-3.5" />
          Connection settings
        </button>

        <button
          type="button"
          onClick={onSwitchToDemo}
          className="px-4 py-2 rounded-md bg-[#0e131d] hover:bg-[#161d2b] border border-[#232c3d] text-[#94a3b8] hover:text-[#f1f5f9] text-xs font-medium transition-colors"
        >
          Switch to Demo Mode
        </button>
      </div>
    </div>
  );
};
