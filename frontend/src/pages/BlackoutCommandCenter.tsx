import React, { useCallback, useEffect, useState } from 'react';
import { ShieldAlert } from 'lucide-react';
import { BackendUnavailableState } from '../components/BackendUnavailableState';
import { DemoNotice } from '../components/DemoNotice';
import { LoadingState } from '../components/LoadingState';
import { BlackoutBaselineMetricsPanel } from '../components/blackout/BlackoutBaselineMetricsPanel';
import { BlackoutContainmentPanel } from '../components/blackout/BlackoutContainmentPanel';
import { BlackoutControlBar } from '../components/blackout/BlackoutControlBar';
import { BlackoutExecutionStatusBar } from '../components/blackout/BlackoutExecutionStatusBar';
import { BlackoutGridPanel } from '../components/blackout/BlackoutGridPanel';
import { BlackoutSensorPanel } from '../components/blackout/BlackoutSensorPanel';
import { blackoutApi } from '../services/blackoutApi';
import {
  BackendErrorInfo,
  BlackoutCheckpoint,
  BlackoutJobStatus,
  BlackoutLayerMode,
  BlackoutScenarioCheckpointResponse,
  BlackoutScenarioId,
  BlackoutStrategyId,
  BlackoutSummaryResponse,
  DataMode,
} from '../types';

interface BlackoutCommandCenterProps {
  mode: DataMode;
  isConnected: boolean;
  isRetrying: boolean;
  backendError: BackendErrorInfo | null;
  onRetryBackend: () => void;
  onOpenSettings: () => void;
  onSwitchToDemo: () => void;
}

export const BlackoutCommandCenter: React.FC<BlackoutCommandCenterProps> = ({
  mode,
  isConnected,
  isRetrying,
  backendError,
  onRetryBackend,
  onOpenSettings,
  onSwitchToDemo,
}) => {
  const [summary, setSummary] = useState<BlackoutSummaryResponse | null>(null);
  const [checkpointData, setCheckpointData] =
    useState<BlackoutScenarioCheckpointResponse | null>(null);
  const [loadingSummary, setLoadingSummary] = useState(false);
  const [loadingCheckpoint, setLoadingCheckpoint] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [scenarioId, setScenarioId] = useState<BlackoutScenarioId>('BLIND01');
  const [checkpoint, setCheckpoint] = useState<BlackoutCheckpoint>(18);
  const [layerMode, setLayerMode] = useState<BlackoutLayerMode>('p_new_affected_60m');
  const [strategy, setStrategy] = useState<BlackoutStrategyId>('uncertainty_aware');

  const [activeJob, setActiveJob] = useState<BlackoutJobStatus | null>(null);
  const [isStartingRun, setIsStartingRun] = useState(false);

  const loadSummary = useCallback(async () => {
    if (mode !== 'live') return;
    setLoadingSummary(true);
    setErrorMsg(null);
    const res = await blackoutApi.getSummary();
    setLoadingSummary(false);
    if (res.source !== 'live' || !res.data) {
      setErrorMsg(res.error?.message || 'Failed to load BLACKOUT summary.');
      setSummary(null);
      return;
    }
    setSummary(res.data);
    if (res.data.active_job) {
      setActiveJob(res.data.active_job);
    }
  }, [mode]);

  const loadCheckpoint = useCallback(
    async (sc: BlackoutScenarioId, ck: BlackoutCheckpoint) => {
      if (mode !== 'live') return;
      setLoadingCheckpoint(true);
      setErrorMsg(null);
      const res = await blackoutApi.getScenarioCheckpoint(sc, ck);
      setLoadingCheckpoint(false);
      if (res.source !== 'live' || !res.data) {
        setErrorMsg(res.error?.message || `Failed to load ${sc} T=${ck}.`);
        setCheckpointData(null);
        return;
      }
      setCheckpointData(res.data);
    },
    [mode]
  );

  useEffect(() => {
    if (mode === 'live' && isConnected) {
      void loadSummary();
    }
  }, [mode, isConnected, loadSummary]);

  useEffect(() => {
    if (mode === 'live' && isConnected && summary?.available) {
      void loadCheckpoint(scenarioId, checkpoint);
    }
  }, [mode, isConnected, summary?.available, scenarioId, checkpoint, loadCheckpoint]);

  // Poll running background job
  useEffect(() => {
    if (!activeJob || (activeJob.status !== 'queued' && activeJob.status !== 'running')) {
      return;
    }
    const timer = window.setInterval(async () => {
      const res = await blackoutApi.getJobStatus(activeJob.job_id);
      if (res.source === 'live' && res.data) {
        setActiveJob(res.data);
        if (res.data.status === 'completed') {
          void loadSummary();
        }
      }
    }, 2000);
    return () => window.clearInterval(timer);
  }, [activeJob, loadSummary]);

  const handleTriggerRun = async () => {
    setIsStartingRun(true);
    setErrorMsg(null);
    const res = await blackoutApi.startRun('hybrid_probabilistic');
    setIsStartingRun(false);
    if (res.source !== 'live' || !res.data) {
      setErrorMsg(res.error?.message || 'Could not start BLACKOUT offline pipeline.');
      return;
    }
    setActiveJob(res.data);
  };

  if (mode === 'demo') {
    return (
      <div className="space-y-4">
        <DemoNotice
          title="BLACKOUT Command Center Requires Live Backend Artifacts"
          message="BLACKOUT evaluates real offline archive outputs (CAL01, BLIND01, BLIND02) and never fabricates blind predictions in Demo Mode. Switch to Live Mode in Connection Settings to inspect actual BLACKOUT forecasts and containment plans."
        />
      </div>
    );
  }

  if (!isConnected && !summary) {
    return (
      <BackendUnavailableState
        title="Backend Disconnected"
        error={backendError}
        isRetrying={isRetrying}
        onRetry={onRetryBackend}
        onOpenSettings={onOpenSettings}
        onSwitchToDemo={onSwitchToDemo}
      />
    );
  }

  if (loadingSummary && !summary) {
    return <LoadingState title="Loading BLACKOUT offline pipeline summary…" />;
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <ShieldAlert className="w-5 h-5 text-[#ea580c]" />
          <div>
            <h2 className="text-lg font-display font-bold text-[#f1f5f9]">
              BLACKOUT Command Center
            </h2>
            <p className="text-xs text-[#94a3b8]">
              Causal hidden-state reconstruction, 30m/60m spread forecasts, sensor intelligence, and
              6-unit containment under partial observability
            </p>
          </div>
        </div>
      </div>

      {summary && (
        <BlackoutExecutionStatusBar
          summary={summary}
          activeJob={activeJob}
          isStartingRun={isStartingRun}
          onTriggerRun={() => void handleTriggerRun()}
        />
      )}

      {errorMsg && (
        <div className="bg-[#450a0a] border border-[#991b1b] text-[#fecaca] text-xs rounded-xl px-4 py-3">
          {errorMsg}
        </div>
      )}

      {summary && !summary.available && (
        <div className="bg-[#111827] border border-[#232c3d] rounded-xl p-6 text-sm text-[#cbd5e1] space-y-2">
          <div className="font-semibold text-[#f1f5f9]">
            BLACKOUT Offline Artifacts Not Yet Generated
          </div>
          <p className="text-xs text-[#94a3b8]">
            {summary.message ||
              'Click "Re-run Offline Pipeline" above to execute the offline BLACKOUT pipeline.'}
          </p>
        </div>
      )}

      {summary?.available && (
        <>
          <BlackoutControlBar
            scenarioId={scenarioId}
            onChangeScenario={setScenarioId}
            checkpoint={checkpoint}
            onChangeCheckpoint={setCheckpoint}
            layerMode={layerMode}
            onChangeLayerMode={setLayerMode}
            strategy={strategy}
            onChangeStrategy={setStrategy}
            availableScenarios={summary.scenarios}
            availableCheckpoints={summary.checkpoints}
          />

          {loadingCheckpoint && !checkpointData ? (
            <LoadingState title={`Loading ${scenarioId} T=${checkpoint}…`} />
          ) : (
            checkpointData && (
              <div className="space-y-4">
                <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
                  <div className="xl:col-span-7">
                    <BlackoutGridPanel
                      cells={checkpointData.cells}
                      layerMode={layerMode}
                      allocations={
                        checkpointData.containment.strategies[strategy]?.allocations ?? []
                      }
                      units={checkpointData.units}
                      scenarioId={checkpointData.scenario_id}
                      checkpointStep={checkpointData.checkpoint_step}
                    />
                  </div>
                  <div className="xl:col-span-5 space-y-4">
                    <BlackoutSensorPanel data={checkpointData} />
                  </div>
                </div>

                <BlackoutContainmentPanel data={checkpointData} strategy={strategy} />
                <BlackoutBaselineMetricsPanel comparison={summary.cal01_baseline_comparison} />
              </div>
            )
          )}
        </>
      )}
    </div>
  );
};
