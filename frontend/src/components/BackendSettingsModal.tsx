import React, { useEffect, useState } from 'react';
import { CheckCircle2, RefreshCw, RotateCcw, Server, X } from 'lucide-react';
import {
  REAL_ENDPOINT_LABELS,
  firelineApi,
  isValidHttpUrl,
  isValidWsUrl,
} from '../services/api';
import {
  BackendConnectionConfig,
  BackendStatusSnapshot,
  DataMode,
  RealEndpointKey,
} from '../types';

interface BackendSettingsModalProps {
  open: boolean;
  onClose: () => void;
  status: BackendStatusSnapshot;
  onApplyConfig: (next: BackendConnectionConfig, testAfterSave: boolean) => void;
  onResetToEnv: () => void;
  isChecking: boolean;
}

const ENDPOINT_ORDER: RealEndpointKey[] = [
  'health',
  'capabilities',
  'analyze',
  'simulate',
  'simulationStatus',
  'simulationResult',
  'simulationWs',
];

export const BackendSettingsModal: React.FC<BackendSettingsModalProps> = ({
  open,
  onClose,
  status,
  onApplyConfig,
  onResetToEnv,
  isChecking,
}) => {
  const [draftMode, setDraftMode] = useState<DataMode>('demo');
  const [draftBaseUrl, setDraftBaseUrl] = useState('');
  const [draftWsUrl, setDraftWsUrl] = useState('');
  const [validationError, setValidationError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    const cfg = firelineApi.getConfig();
    setDraftMode(cfg.mode);
    setDraftBaseUrl(cfg.baseUrl);
    setDraftWsUrl(cfg.wsBaseUrl);
    setValidationError(null);
  }, [open]);

  if (!open) return null;

  const handleSave = (testAfterSave: boolean) => {
    const trimmedBase = draftBaseUrl.trim();
    const trimmedWs = draftWsUrl.trim();
    if (trimmedBase && !isValidHttpUrl(trimmedBase)) {
      setValidationError('Base URL must start with http:// or https:// (e.g. http://localhost:8000).');
      return;
    }
    if (trimmedWs && !isValidWsUrl(trimmedWs)) {
      setValidationError('WebSocket override URL must start with ws:// or wss:// (or leave blank to auto-derive).');
      return;
    }

    setValidationError(null);
    const updated = firelineApi.updateConfig({
      mode: draftMode,
      baseUrl: trimmedBase,
      wsBaseUrl: trimmedWs,
    });
    onApplyConfig(updated, testAfterSave);
    if (!testAfterSave) onClose();
  };

  const mlModel = status.health?.ml_model;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div
        className="fixed inset-0 bg-black/75"
        onClick={onClose}
        aria-hidden="true"
      />
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="backend-settings-title"
        className="relative z-10 w-full max-w-2xl max-h-[88vh] flex flex-col bg-[#111622] border border-[#323f56] rounded-lg shadow-2xl overflow-hidden"
      >
        <div className="flex items-center justify-between px-5 py-4 border-b border-[#232c3d]">
          <div className="flex items-center gap-2.5">
            <Server className="w-4 h-4 text-[#38bdf8]" aria-hidden="true" />
            <h2 id="backend-settings-title" className="text-sm font-semibold text-[#f1f5f9]">
              Data Source &amp; FastAPI Connection Settings
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded text-[#94a3b8] hover:text-white hover:bg-[#1a2233]"
            aria-label="Close connection settings"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 overflow-y-auto space-y-5 text-xs">
          {/* Mode selector */}
          <div className="space-y-2">
            <label className="font-semibold text-[#cbd5e1] block">Active Data Mode</label>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <button
                type="button"
                onClick={() => setDraftMode('demo')}
                className={`p-3 rounded-md border text-left transition-colors ${
                  draftMode === 'demo'
                    ? 'bg-[#1a2436] border-[#38bdf8] text-[#f1f5f9]'
                    : 'bg-[#0b0e14] border-[#232c3d] text-[#94a3b8] hover:text-[#e2e8f0]'
                }`}
              >
                <div className="font-semibold">Demo Mode (Offline Fixtures)</div>
                <p className="mt-1 text-[11px] text-[#64748b] leading-snug">
                  Uses local pre-authored 64×64 replay frames. Isolated from live backend APIs.
                </p>
              </button>

              <button
                type="button"
                onClick={() => setDraftMode('live')}
                className={`p-3 rounded-md border text-left transition-colors ${
                  draftMode === 'live'
                    ? 'bg-[#1a2436] border-[#ea580c] text-[#f1f5f9]'
                    : 'bg-[#0b0e14] border-[#232c3d] text-[#94a3b8] hover:text-[#e2e8f0]'
                }`}
              >
                <div className="font-semibold">Live Mode (FastAPI Backend)</div>
                <p className="mt-1 text-[11px] text-[#64748b] leading-snug">
                  Strict mode: never falls back silently to mock data. Connects to real REST &amp; WebSocket endpoints.
                </p>
              </button>
            </div>
          </div>

          {/* Base URL */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <label htmlFor="api-base-url" className="font-semibold text-[#cbd5e1] block">
                Backend HTTP URL <span className="font-mono font-normal text-[#64748b]">(VITE_API_BASE_URL)</span>
              </label>
              <input
                id="api-base-url"
                type="url"
                value={draftBaseUrl}
                onChange={(e) => setDraftBaseUrl(e.target.value)}
                placeholder="http://localhost:8000"
                className="w-full bg-[#0b0e14] border border-[#232c3d] rounded-md px-3 py-2 font-mono text-xs text-[#f1f5f9] placeholder:text-[#475569] focus:border-[#38bdf8]"
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="ws-base-url" className="font-semibold text-[#cbd5e1] block">
                WebSocket Override <span className="font-mono font-normal text-[#64748b]">(optional)</span>
              </label>
              <input
                id="ws-base-url"
                type="url"
                value={draftWsUrl}
                onChange={(e) => setDraftWsUrl(e.target.value)}
                placeholder="Auto-derived from HTTP URL"
                className="w-full bg-[#0b0e14] border border-[#232c3d] rounded-md px-3 py-2 font-mono text-xs text-[#f1f5f9] placeholder:text-[#475569] focus:border-[#38bdf8]"
              />
            </div>
          </div>

          {/* Current status summary */}
          <div className="panel-surface-subtle p-3 space-y-1.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-[#94a3b8]">
                Connection:{' '}
                <span className="font-mono font-semibold text-[#e2e8f0]">
                  {status.connectionState}
                </span>
                {status.lastCheckedAt && (
                  <span className="text-[#64748b]"> · checked {status.lastCheckedAt}</span>
                )}
              </div>
              <div className="font-mono text-[#64748b]">
                {status.configuredEndpointCount} / {status.totalEndpointCount} endpoints integrated
              </div>
            </div>
            {status.health && (
              <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] font-mono text-[#94a3b8]">
                <span>Simulator: <strong className={status.health.simulator.available ? 'text-[#34d399]' : 'text-[#f87171]'}>{status.health.simulator.status}</strong></span>
                <span>Intelligence: <strong className={status.health.intelligence.available ? 'text-[#34d399]' : 'text-[#f87171]'}>{status.health.intelligence.status}</strong></span>
                <span>ML artifact: <strong className="text-[#facc15]">{mlModel?.status ?? 'unknown'}</strong></span>
                <span>Real-world validated: <strong className="text-[#f87171]">{String(status.health.validated_on_real_wildfires)}</strong></span>
              </div>
            )}
          </div>

          {status.lastError && draftMode === 'live' && (
            <div className="p-3 rounded-md bg-[#dc2626]/10 border border-[#dc2626]/30 text-[#fca5a5] font-mono text-[11px] leading-relaxed">
              [{status.lastError.code}] {status.lastError.message}
            </div>
          )}

          {validationError && (
            <div className="p-3 rounded-md bg-[#eab308]/10 border border-[#eab308]/35 text-[#fde047] text-xs">
              {validationError}
            </div>
          )}

          {/* Integrated FastAPI routes */}
          <div className="space-y-2 pt-2 border-t border-[#232c3d]">
            <h3 className="font-semibold text-[#cbd5e1]">
              Integrated FastAPI Routes
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {ENDPOINT_ORDER.map((key) => (
                <div
                  key={key}
                  className="px-2.5 py-1.5 rounded bg-[#0b0e14] border border-[#232c3d] flex items-center justify-between gap-2 font-mono text-[11px]"
                >
                  <span className="text-[#38bdf8] truncate">{REAL_ENDPOINT_LABELS[key]}</span>
                  <span className={status.connectionState === 'connected' ? 'text-[#34d399]' : 'text-[#64748b]'}>
                    {status.connectionState === 'connected' ? 'active' : 'ready'}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="px-5 py-3.5 border-t border-[#232c3d] bg-[#0e131d] flex flex-wrap items-center justify-between gap-2">
          <button
            type="button"
            onClick={() => {
              onResetToEnv();
              const cfg = firelineApi.getConfig();
              setDraftMode(cfg.mode);
              setDraftBaseUrl(cfg.baseUrl);
              setDraftWsUrl(cfg.wsBaseUrl);
              setValidationError(null);
            }}
            className="flex items-center gap-1.5 px-3 py-2 rounded-md text-xs text-[#94a3b8] hover:text-[#f1f5f9] hover:bg-[#1a2233]"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset to .env defaults
          </button>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => handleSave(true)}
              disabled={isChecking}
              className="flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-[#161d2b] hover:bg-[#1f293c] border border-[#323f56] text-xs font-medium text-[#e2e8f0] disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isChecking ? 'animate-spin' : ''}`} />
              Save &amp; test
            </button>
            <button
              type="button"
              onClick={() => handleSave(false)}
              className="flex items-center gap-1.5 px-4 py-2 rounded-md bg-[#ea580c] hover:bg-[#dc4c05] text-xs font-semibold text-white"
            >
              <CheckCircle2 className="w-3.5 h-3.5" />
              Save &amp; apply
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
