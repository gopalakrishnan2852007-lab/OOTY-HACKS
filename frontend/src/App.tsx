import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BackendSettingsModal } from './components/BackendSettingsModal';
import { Header } from './components/Header';
import { Sidebar } from './components/Sidebar';
import { DatasetExplorer } from './pages/DatasetExplorer';
import { BlackoutCommandCenter } from './pages/BlackoutCommandCenter';
import { FirefightingUnits } from './pages/FirefightingUnits';
import { LiveSimulation } from './pages/LiveSimulation';
import { Overview } from './pages/Overview';
import { PerformanceAnalysis } from './pages/PerformanceAnalysis';
import { PredictionRisk } from './pages/PredictionRisk';
import {
  TOTAL_REAL_ENDPOINTS,
  firelineApi,
  getDefaultDatasetRef,
} from './services/api';
import { datasetService } from './services/datasetService';
import {
  runLiveDatasetAnalysis,
  mapAnalyzeResponseToMetadata,
} from './services/liveDatasetService';
import {
  LiveSimulationController,
  createDefaultLiveRunParams,
  createEmptyLiveSimulationState,
} from './services/liveSimulationClient';
import { simulationService } from './services/simulationService';
import { deriveMlStatus } from './utils/mlStatus';
import {
  ApiCapabilitiesResponse,
  ApiDatasetListEntry,
  ApiDatasetUploadResponse,
  ApiHealthResponse,
  BackendConnectionConfig,
  BackendErrorInfo,
  BackendStatusSnapshot,
  ConnectionState,
  DataMode,
  DatasetMetadata,
  LiveRunParams,
  LiveSimulationState,
  NotificationItem,
  PageId,
  PerformancePayload,
  PredictionPayload,
  SimulationEvent,
  SimulationStatus,
} from './types';

export default function App() {
  const [dataMode, setDataMode] = useState<DataMode>(() => firelineApi.getConfig().mode);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [connectionState, setConnectionState] = useState<ConnectionState>(() =>
    firelineApi.getConfig().mode === 'demo' ? 'demo' : 'connecting'
  );
  const [lastError, setLastError] = useState<BackendErrorInfo | null>(null);
  const [lastCheckedAt, setLastCheckedAt] = useState<string | null>(null);
  const [isCheckingBackend, setIsCheckingBackend] = useState(false);
  const [liveHealth, setLiveHealth] = useState<ApiHealthResponse | null>(null);
  const [liveCapabilities, setLiveCapabilities] = useState<ApiCapabilitiesResponse | null>(null);

  const [activePage, setActivePage] = useState<PageId>('overview');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  // Demo fixtures (strictly isolated: NEVER read when dataMode === 'live')
  const demoScenarios = useMemo(() => simulationService.getDemoScenarios(), []);
  const demoEnvironmentGrid = useMemo(() => simulationService.getDemoEnvironmentGrid(), []);
  const demoAmbient = useMemo(() => simulationService.getDemoAmbientConditions(), []);
  const demoDatasetMeta = useMemo(() => datasetService.getDemoMetadata(), []);
  const demoPerformance = useMemo(
    () => simulationService.getDemoPerformancePayload(demoScenarios[0].id),
    [demoScenarios]
  );

  // Live backend state (zero mock data)
  const [liveParams, setLiveParams] = useState<LiveRunParams>(() => createDefaultLiveRunParams());
  const [liveState, setLiveState] = useState<LiveSimulationState>(() =>
    createEmptyLiveSimulationState()
  );
  const [liveFrameIndex, setLiveFrameIndex] = useState(0);
  const [liveDatasetMeta, setLiveDatasetMeta] = useState<DatasetMetadata | null>(null);
  const [liveDatasetRef, setLiveDatasetRef] = useState<string>(() => getDefaultDatasetRef());
  const [isAnalyzingDataset, setIsAnalyzingDataset] = useState(false);
  const [availableDatasets, setAvailableDatasets] = useState<ApiDatasetListEntry[]>([]);
  const [lastUploadResult, setLastUploadResult] = useState<ApiDatasetUploadResponse | null>(null);

  const liveCtrlRef = useRef<LiveSimulationController | null>(null);
  if (!liveCtrlRef.current) {
    liveCtrlRef.current = new LiveSimulationController((updater) => {
      setLiveState((prev) => {
        const next = updater(prev);
        if (next.frames.length > prev.frames.length) {
          setLiveFrameIndex(next.frames.length - 1);
        }
        return next;
      });
    });
  }

  useEffect(() => {
    const ctrl = liveCtrlRef.current;
    return () => ctrl?.dispose();
  }, []);

  // Demo playback state
  const [activeScenarioId, setActiveScenarioId] = useState(demoScenarios[0].id);
  const [demoStep, setDemoStep] = useState(4);
  const [demoSimStatus, setDemoSimStatus] = useState<SimulationStatus>('paused');
  const [speed, setSpeed] = useState(1);

  const [notifications, setNotifications] = useState<NotificationItem[]>([
    {
      id: 'init-mode',
      title:
        firelineApi.getConfig().mode === 'live'
          ? 'Live Mode Selected'
          : 'Status: Demo (Offline Fixtures)',
      detail:
        firelineApi.getConfig().mode === 'live'
          ? 'Connecting to FastAPI backend. Silent mock fallback is disabled.'
          : 'Serving local pre-authored 64×64 replay frames. Switch to Live Mode in Connection Settings.',
      timeLabel: 'System',
      severity: firelineApi.getConfig().mode === 'live' ? 'warning' : 'info',
      read: false,
    },
    {
      id: 'init-ml',
      title: 'ML Inference Sidecar Status',
      detail: 'When Live Mode connects, runtime ML availability and per-cell p_ml scoring are read from /health and simulation events (synthetic-data-trained; p_combined = null).',
      timeLabel: 'Model',
      severity: 'info',
      read: false,
    },
  ]);

  const checkLiveBackend = useCallback(async () => {
    setIsCheckingBackend(true);
    setConnectionState('connecting');
    setLastError(null);

    const [healthRes, capRes, dsRes] = await Promise.all([
      firelineApi.checkHealth(),
      firelineApi.getCapabilities(),
      firelineApi.listDatasets(),
    ]);
    setLastCheckedAt(new Date().toLocaleTimeString());

    if (healthRes.source !== 'live' || !healthRes.data) {
      setLiveHealth(null);
      setLiveCapabilities(null);
      setAvailableDatasets([]);
      setLastError(healthRes.error);
      setConnectionState('disconnected');
      setIsCheckingBackend(false);
      return;
    }

    setLiveHealth(healthRes.data);
    setLiveCapabilities(capRes.source === 'live' ? capRes.data : null);
    if (dsRes.source === 'live' && dsRes.data) {
      setAvailableDatasets([...dsRes.data.uploads, ...dsRes.data.builtins]);
    }
    setConnectionState('connected');
    setLastError(capRes.error);
    setIsCheckingBackend(false);

    // Trigger initial dataset schema analysis automatically once connected if not loaded yet
    setLiveDatasetMeta((existing) => existing);
  }, []);

  useEffect(() => {
    if (dataMode === 'live') {
      void checkLiveBackend();
    } else {
      setConnectionState('demo');
      setLastError(null);
    }
  }, [dataMode, checkLiveBackend]);

  // Demo timer
  useEffect(() => {
    if (dataMode !== 'demo' || demoSimStatus !== 'running') return;
    const scenario = simulationService.getDemoScenarioById(activeScenarioId);
    const intervalMs = Math.max(200, Math.round(1100 / speed));
    const timer = window.setInterval(() => {
      setDemoStep((prev) => {
        if (prev >= scenario.frames.length - 1) {
          setDemoSimStatus('completed');
          return prev;
        }
        return prev + 1;
      });
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [dataMode, demoSimStatus, speed, activeScenarioId]);

  const handleAnalyzeLiveDataset = useCallback(
    async (datasetRef: string, dataSource: 'synthetic' | 'official') => {
      setIsAnalyzingDataset(true);
      setLiveDatasetRef(datasetRef);
      setLastError(null);
      const res = await runLiveDatasetAnalysis({ datasetRef, dataSource });
      setIsAnalyzingDataset(false);
      if (res.source !== 'live' || !res.data) {
        setLastError(res.error);
        return;
      }
      setLiveDatasetMeta(res.data);
    },
    []
  );

  const handleBackendUploaded = useCallback((result: ApiDatasetUploadResponse) => {
    setLastUploadResult(result);
    setLiveDatasetRef(result.dataset_ref);
    if (result.analysis) {
      setLiveDatasetMeta(mapAnalyzeResponseToMetadata(result.analysis));
    }
    void firelineApi.listDatasets().then((dsRes) => {
      if (dsRes.source === 'live' && dsRes.data) {
        setAvailableDatasets([...dsRes.data.uploads, ...dsRes.data.builtins]);
      }
    });
  }, []);

  const handleUseUploadedForSimulation = useCallback(
    (environmentRef: string, dataSource: 'synthetic' | 'official', label: string) => {
      setLiveParams((prev) => ({
        ...prev,
        environmentRef,
        dataSource,
      }));
      liveCtrlRef.current?.reset();
      setLiveFrameIndex(0);
      setNotifications((prev) => [
        {
          id: `env-switch-${Date.now()}`,
          title: 'Active Simulation Environment Updated',
          detail: `Now targeting uploaded dataset "${label}" (${environmentRef}).`,
          timeLabel: 'Just now',
          severity: 'info',
          read: false,
        },
        ...prev,
      ]);
      setActivePage('simulation');
    },
    []
  );

  // Auto-run /analyze once when user enters Dataset Explorer in live mode
  useEffect(() => {
    if (
      dataMode === 'live' &&
      connectionState === 'connected' &&
      activePage === 'dataset' &&
      !liveDatasetMeta &&
      !isAnalyzingDataset
    ) {
      void handleAnalyzeLiveDataset(liveDatasetRef, 'synthetic');
    }
  }, [
    dataMode,
    connectionState,
    activePage,
    liveDatasetMeta,
    isAnalyzingDataset,
    liveDatasetRef,
    handleAnalyzeLiveDataset,
  ]);

  const handleStartLiveRun = useCallback(() => {
    setLiveFrameIndex(0);
    void liveCtrlRef.current?.start(liveParams);
  }, [liveParams]);

  const handleResetLiveRun = useCallback(() => {
    setLiveFrameIndex(0);
    liveCtrlRef.current?.reset();
  }, []);

  const handleRunLiveComparison = useCallback(
    (strategies: string[]) => {
      void liveCtrlRef.current?.runComparison(liveParams, strategies);
    },
    [liveParams]
  );

  // Strict data mode projection: zero demo leakage into LIVE mode
  const activeDemoScenario = useMemo(
    () => simulationService.getDemoScenarioById(activeScenarioId),
    [activeScenarioId]
  );

  const currentFrame = useMemo(() => {
    if (dataMode === 'live') {
      return (
        liveState.frames[liveFrameIndex] ??
        liveState.frames[liveState.frames.length - 1] ??
        null
      );
    }
    return simulationService.getDemoFrame(activeScenarioId, demoStep);
  }, [dataMode, liveState.frames, liveFrameIndex, activeScenarioId, demoStep]);

  const environmentGrid = dataMode === 'live' ? null : demoEnvironmentGrid;
  const ambient = dataMode === 'live' ? null : demoAmbient;
  const datasetRecordCount =
    dataMode === 'live'
      ? liveDatasetMeta?.totalRecords ?? null
      : demoDatasetMeta.totalRecords;

  const derivedMlStatus = useMemo(
    () => deriveMlStatus(dataMode, liveHealth, liveState),
    [dataMode, liveHealth, liveState]
  );

  const predictionPayload: PredictionPayload | null = useMemo(() => {
    if (dataMode === 'live') {
      if (liveState.latestFrontCells.length === 0) return null;
      return {
        source: 'live',
        modelType: derivedMlStatus.mlPredictionsProduced ? 'trained_ml' : 'physics_only',
        modelName: derivedMlStatus.mlPredictionsProduced
          ? `FireSimulator + ${derivedMlStatus.modelId ?? 'gb_regularized'} (${derivedMlStatus.probabilityMode})`
          : `FireSimulator physics approximation (${derivedMlStatus.probabilityMode})`,
        note: `${derivedMlStatus.summaryText} ${derivedMlStatus.disclaimer}`,
        timestep: liveState.currentStep,
        scenarioId: liveState.simulationId,
        factors: [],
        interceptionLocations: [],
        predictedFireFront: liveState.latestFrontCells.map((cell, idx) => ({
          id: `live-pf-${idx}`,
          row: cell.row,
          col: cell.col,
          leadTimeMinutes: 10,
          sector: 'Frontier',
          intensityIndex: cell.p_physics,
          pPhysics: cell.p_physics,
          pMl: cell.p_ml,
          pCombined: cell.p_combined,
        })),
        mlAvailableInLiveSim: derivedMlStatus.mlPredictionsProduced,
      };
    }
    const frame = simulationService.getDemoFrame(activeScenarioId, demoStep);
    return {
      source: 'demo',
      modelType: 'heuristic',
      modelName: 'Static terrain Heuristic Risk Index (NOT a trained ML model)',
      note: 'Heuristic Risk Index estimates derived from local demo terrain only.',
      timestep: frame.timestep,
      scenarioId: frame.scenarioId,
      factors: simulationService.getDemoRiskFactors(),
      interceptionLocations: simulationService.getDemoInterceptionLocations(frame),
      predictedFireFront: simulationService.getDemoPredictedFront(frame),
    };
  }, [dataMode, liveState.latestFrontCells, liveState.currentStep, liveState.simulationId, activeScenarioId, demoStep]);

  const performancePayload: PerformancePayload | null =
    dataMode === 'live' ? null : demoPerformance;

  const cumulativeEvents: SimulationEvent[] = useMemo(() => {
    if (dataMode === 'live') return liveState.events;
    const collected: SimulationEvent[] = [];
    for (let i = Math.min(demoStep, activeDemoScenario.frames.length - 1); i >= 0; i--) {
      const f = activeDemoScenario.frames[i];
      if (f.events.length > 0) collected.push(...f.events);
    }
    return collected;
  }, [dataMode, liveState.events, activeDemoScenario, demoStep]);

  const effectiveSimStatus: SimulationStatus =
    dataMode === 'live'
      ? liveState.jobStatus === 'running' || liveState.jobStatus === 'queued' || liveState.jobStatus === 'submitting'
        ? 'running'
        : liveState.jobStatus === 'completed'
        ? 'completed'
        : 'idle'
      : demoSimStatus;

  const handleSwitchToDemo = useCallback(() => {
    liveCtrlRef.current?.reset();
    firelineApi.setMode('demo');
    setDataMode('demo');
    setConnectionState('demo');
    setLastError(null);
    setActiveScenarioId(demoScenarios[0].id);
    setDemoStep(4);
    setDemoSimStatus('paused');
    setNotifications((prev) => [
      {
        id: `mode-demo-${Date.now()}`,
        title: 'Switched to Demo Mode',
        detail: 'Showing local offline replay fixtures.',
        timeLabel: new Date().toLocaleTimeString(),
        severity: 'info',
        read: false,
      },
      ...prev.slice(0, 14),
    ]);
  }, [demoScenarios]);

  const handleApplyBackendConfig = useCallback(
    (next: BackendConnectionConfig, testAfterSave: boolean) => {
      setDataMode(next.mode);
      if (next.mode === 'demo') {
        liveCtrlRef.current?.reset();
        setConnectionState('demo');
        setLastError(null);
      } else {
        setLiveDatasetMeta(null);
        if (testAfterSave || next.mode === 'live') {
          void checkLiveBackend();
        }
      }
    },
    [checkLiveBackend]
  );

  const handleResetBackendConfig = useCallback(() => {
    const reset = firelineApi.resetConfigToEnv();
    setDataMode(reset.mode);
    if (reset.mode === 'demo') {
      liveCtrlRef.current?.reset();
      setConnectionState('demo');
      setLastError(null);
    } else {
      setLiveDatasetMeta(null);
      void checkLiveBackend();
    }
  }, [checkLiveBackend]);

  const backendStatus: BackendStatusSnapshot = {
    mode: dataMode,
    connectionState,
    lastCheckedAt,
    lastError,
    configuredEndpointCount: TOTAL_REAL_ENDPOINTS,
    totalEndpointCount: TOTAL_REAL_ENDPOINTS,
    health: liveHealth,
    capabilities: liveCapabilities,
  };

  return (
    <div className="min-h-screen flex bg-[#0b0e14] text-[#e6ebf5]">
      <Sidebar
        activePage={activePage}
        onSelectPage={setActivePage}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((p) => !p)}
        mobileOpen={mobileNavOpen}
        onCloseMobile={() => setMobileNavOpen(false)}
        backendStatus={backendStatus}
        onOpenBackendSettings={() => setSettingsOpen(true)}
      />

      <div className="flex-1 flex flex-col min-w-0">
        <Header
          activePage={activePage}
          simStatus={effectiveSimStatus}
          timeLabel={currentFrame?.timeLabel ?? '—'}
          seedLabel={currentFrame?.seed ?? (dataMode === 'live' ? liveParams.seed : null)}
          ambient={ambient}
          backendStatus={backendStatus}
          notifications={notifications}
          onMarkAllRead={() => setNotifications((prev) => prev.map((n) => ({ ...n, read: true })))}
          onOpenMobileNav={() => setMobileNavOpen(true)}
          onOpenBackendSettings={() => setSettingsOpen(true)}
        />

        <main className="flex-1 p-4 lg:p-6 max-w-[1600px] w-full mx-auto">
          {activePage === 'overview' && (
            <Overview
              mode={dataMode}
              scenario={dataMode === 'live' ? null : activeDemoScenario}
              frame={currentFrame}
              environmentGrid={environmentGrid}
              ambient={ambient}
              datasetRecordCount={datasetRecordCount}
              recentEvents={cumulativeEvents}
              backendError={lastError}
              isConnected={connectionState === 'connected'}
              isRetrying={isCheckingBackend}
              health={liveHealth}
              liveState={liveState}
              mlStatus={derivedMlStatus}
              onRetryBackend={() => void checkLiveBackend()}
              onOpenSettings={() => setSettingsOpen(true)}
              onSwitchToDemo={handleSwitchToDemo}
              onNavigate={setActivePage}
            />
          )}

          {activePage === 'simulation' && (
            <LiveSimulation
              mode={dataMode}
              scenarios={dataMode === 'live' ? [] : demoScenarios}
              activeScenario={dataMode === 'live' ? null : activeDemoScenario}
              onChangeScenario={(id) => {
                setActiveScenarioId(id);
                setDemoStep(0);
                setDemoSimStatus('idle');
              }}
              frame={currentFrame}
              environmentGrid={environmentGrid}
              ambient={ambient}
              interceptionLocations={predictionPayload?.interceptionLocations ?? []}
              predictedFireFront={predictionPayload?.predictedFireFront ?? []}
              status={effectiveSimStatus}
              speed={speed}
              backendError={lastError}
              isConnected={connectionState === 'connected'}
              isRetrying={isCheckingBackend}
              availableStrategies={liveCapabilities?.available_simulation_strategies ?? []}
              availableEnvironments={availableDatasets}
              liveParams={liveParams}
              liveState={liveState}
              mlStatus={derivedMlStatus}
              liveFrameIndex={liveFrameIndex}
              onChangeLiveParams={(patch) => setLiveParams((prev) => ({ ...prev, ...patch }))}
              onStartLiveRun={handleStartLiveRun}
              onResetLiveRun={handleResetLiveRun}
              onScrubLiveFrame={setLiveFrameIndex}
              onRetryBackend={() => void checkLiveBackend()}
              onOpenSettings={() => setSettingsOpen(true)}
              onSwitchToDemo={handleSwitchToDemo}
              onChangeSpeed={setSpeed}
              onStartOrResume={() => {
                const maxLen = activeDemoScenario.frames.length;
                setDemoStep((prev) => (prev >= maxLen - 1 ? 0 : prev));
                setDemoSimStatus('running');
              }}
              onPause={() => setDemoSimStatus('paused')}
              onReset={() => {
                setDemoSimStatus('idle');
                setDemoStep(0);
              }}
              onStepBack={() => {
                setDemoSimStatus('paused');
                setDemoStep((p) => Math.max(0, p - 1));
              }}
              onStepForward={() => {
                setDemoSimStatus('paused');
                setDemoStep((p) => Math.min(activeDemoScenario.frames.length - 1, p + 1));
              }}
              onScrub={(nextStep) => {
                setDemoSimStatus('paused');
                setDemoStep(Math.max(0, Math.min(activeDemoScenario.frames.length - 1, nextStep)));
              }}
            />
          )}

          {activePage === 'prediction' && (
            <PredictionRisk
              mode={dataMode}
              frame={currentFrame}
              environmentGrid={environmentGrid}
              predictionPayload={predictionPayload}
              backendError={lastError}
              isConnected={connectionState === 'connected'}
              isRetrying={isCheckingBackend}
              liveState={liveState}
              mlStatus={derivedMlStatus}
              onRetryBackend={() => void checkLiveBackend()}
              onOpenSettings={() => setSettingsOpen(true)}
              onSwitchToDemo={handleSwitchToDemo}
            />
          )}

          {activePage === 'units' && (
            <FirefightingUnits
              mode={dataMode}
              frame={currentFrame}
              environmentGrid={environmentGrid}
              backendError={lastError}
              isConnected={connectionState === 'connected'}
              isRetrying={isCheckingBackend}
              onRetryBackend={() => void checkLiveBackend()}
              onOpenSettings={() => setSettingsOpen(true)}
              onSwitchToDemo={handleSwitchToDemo}
            />
          )}

          {activePage === 'performance' && (
            <PerformanceAnalysis
              mode={dataMode}
              payload={performancePayload}
              backendError={lastError}
              isConnected={connectionState === 'connected'}
              isRetrying={isCheckingBackend}
              liveParams={liveParams}
              liveState={liveState}
              onRunLiveComparison={handleRunLiveComparison}
              onRetryBackend={() => void checkLiveBackend()}
              onOpenSettings={() => setSettingsOpen(true)}
              onSwitchToDemo={handleSwitchToDemo}
            />
          )}

          {activePage === 'dataset' && (
            <DatasetExplorer
              mode={dataMode}
              liveMetadata={liveDatasetMeta}
              liveDatasetRef={liveDatasetRef}
              activeUploadResult={lastUploadResult}
              isAnalyzing={isAnalyzingDataset}
              onAnalyzeLiveDataset={(ref, src) => void handleAnalyzeLiveDataset(ref, src)}
              onBackendUploaded={handleBackendUploaded}
              onUseForSimulation={handleUseUploadedForSimulation}
              onClearBackendUpload={() => setLastUploadResult(null)}
              backendError={lastError}
              isConnected={connectionState === 'connected'}
              isRetrying={isCheckingBackend}
              onRetryBackend={() => void checkLiveBackend()}
              onOpenSettings={() => setSettingsOpen(true)}
              onSwitchToDemo={handleSwitchToDemo}
            />
          )}

          {activePage === 'blackout' && (
            <BlackoutCommandCenter
              mode={dataMode}
              isConnected={connectionState === 'connected'}
              isRetrying={isCheckingBackend}
              backendError={lastError}
              onRetryBackend={() => void checkLiveBackend()}
              onOpenSettings={() => setSettingsOpen(true)}
              onSwitchToDemo={handleSwitchToDemo}
            />
          )}
        </main>
      </div>

      <BackendSettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        status={backendStatus}
        onApplyConfig={handleApplyBackendConfig}
        onResetToEnv={handleResetBackendConfig}
        isChecking={isCheckingBackend}
      />
    </div>
  );
}
