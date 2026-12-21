import React, { useMemo, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { BackendUnavailableState } from '../components/BackendUnavailableState';
import { DatasetAnalysisPanel } from '../components/DatasetAnalysisPanel';
import { DatasetTable } from '../components/DatasetTable';
import { DatasetUploadPanel } from '../components/DatasetUploadPanel';
import { DemoNotice } from '../components/DemoNotice';
import { LoadingState } from '../components/LoadingState';
import { MetricCard } from '../components/MetricCard';
import { datasetService, filterDynamicRows } from '../services/datasetService';
import {
  ApiDatasetUploadResponse,
  BackendErrorInfo,
  DataMode,
  DatasetMetadata,
  DatasetRow,
} from '../types';

interface DatasetExplorerProps {
  mode: DataMode;
  liveMetadata: DatasetMetadata | null;
  liveDatasetRef: string;
  activeUploadResult?: ApiDatasetUploadResponse | null;
  isAnalyzing: boolean;
  onAnalyzeLiveDataset: (datasetRef: string, dataSource: 'synthetic' | 'official') => void;
  onBackendUploaded?: (result: ApiDatasetUploadResponse) => void;
  onUseForSimulation?: (
    environmentRef: string,
    dataSource: 'synthetic' | 'official',
    label: string
  ) => void;
  onClearBackendUpload?: () => void;
  backendError: BackendErrorInfo | null;
  isConnected: boolean;
  isRetrying: boolean;
  onRetryBackend: () => void;
  onOpenSettings: () => void;
  onSwitchToDemo: () => void;
}

export const DatasetExplorer: React.FC<DatasetExplorerProps> = ({
  mode,
  liveMetadata,
  liveDatasetRef,
  activeUploadResult = null,
  isAnalyzing,
  onAnalyzeLiveDataset,
  onBackendUploaded,
  onUseForSimulation,
  onClearBackendUpload,
  backendError,
  isConnected,
  isRetrying,
  onRetryBackend,
  onOpenSettings,
  onSwitchToDemo,
}) => {
  const demoMetadata = useMemo(() => datasetService.getDemoMetadata(), []);
  const demoScenarios = useMemo(() => datasetService.getDemoScenariosList(), []);

  const [selectedRef, setSelectedRef] = useState(liveDatasetRef || 'synthetic/environment.csv');
  const [selectedSource, setSelectedSource] = useState<'synthetic' | 'official'>('synthetic');

  const [uploadedMetadata, setUploadedMetadata] = useState<DatasetMetadata | null>(null);
  const [uploadedRows, setUploadedRows] = useState<DatasetRow[] | null>(null);

  const [search, setSearch] = useState('');
  const [labelFilter, setLabelFilter] = useState<'all' | '0' | '1'>('all');
  const [scenarioFilter, setScenarioFilter] = useState('all');

  const isUsingUpload = uploadedMetadata !== null && uploadedRows !== null;

  const baseRows: DatasetRow[] = useMemo(() => {
    if (isUsingUpload) return uploadedRows!;
    if (mode === 'live') return [];
    return datasetService.getDemoPreviewRows({});
  }, [isUsingUpload, uploadedRows, mode]);

  const filteredRows = useMemo(
    () => filterDynamicRows(baseRows, { search, label: labelFilter, scenario: scenarioFilter }),
    [baseRows, search, labelFilter, scenarioFilter]
  );

  if (!isUsingUpload && mode === 'live' && isRetrying) {
    return (
      <LoadingState
        title="Connecting to analysis service..."
        detail="Verifying GET /health and POST /analyze availability."
      />
    );
  }

  if (!isUsingUpload && mode === 'live' && !isConnected) {
    return (
      <div className="space-y-5">
        <DatasetUploadPanel
          mode={mode}
          isConnected={isConnected}
          activeUploadName={null}
          activeUploadResult={null}
          onDatasetLoaded={(m, r) => {
            setUploadedMetadata(m);
            setUploadedRows(r);
          }}
          onClearUpload={() => {
            setUploadedMetadata(null);
            setUploadedRows(null);
          }}
        />
        <BackendUnavailableState
          title="Live dataset analysis unavailable"
          error={backendError}
          onRetry={onRetryBackend}
          onOpenSettings={onOpenSettings}
          onSwitchToDemo={onSwitchToDemo}
          isRetrying={isRetrying}
        />
      </div>
    );
  }

  const metadata = isUsingUpload
    ? uploadedMetadata!
    : mode === 'live' && liveMetadata
    ? liveMetadata
    : mode === 'live'
    ? null
    : demoMetadata;

  const isLive = !isUsingUpload && mode === 'live' && Boolean(liveMetadata);
  const sourceLabel = isUsingUpload ? 'Local Upload' : isLive ? 'Live Backend (/analyze)' : 'Demo Fixtures';

  const scenarios =
    isUsingUpload
      ? Array.from(
          new Set(
            baseRows
              .map((r) => r.scenario_id ?? r.scenarioId ?? r.scenario)
              .filter((v) => v !== undefined && v !== null && String(v).trim() !== '')
              .map(String)
          )
        ).sort()
      : mode === 'live'
      ? []
      : demoScenarios;

  const handleExportCsv = (visibleColumns: string[]) => {
    if (!metadata) return;
    const csv = datasetService.exportRowsToCsv(filteredRows, visibleColumns);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${metadata.datasetName.replace(/[^a-zA-Z0-9._-]/g, '_')}_preview.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      {/* Live POST /analyze selector */}
      {mode === 'live' && !isUsingUpload && (
        <div className="panel-surface p-4 flex flex-wrap items-end justify-between gap-3">
          <div className="flex flex-wrap items-end gap-3 flex-1 min-w-[260px]">
            <div className="space-y-1 flex-1 min-w-[220px]">
              <label htmlFor="live-dataset-ref" className="block text-[11px] text-[#94a3b8]">
                Approved Dataset Reference (POST /analyze)
              </label>
              <input
                id="live-dataset-ref"
                type="text"
                list="approved-datasets"
                value={selectedRef}
                onChange={(e) => setSelectedRef(e.target.value)}
                placeholder="synthetic/environment.csv"
                className="w-full bg-[#0b0e14] border border-[#2a3448] rounded-md px-3 py-2 text-xs font-mono text-[#f1f5f9] min-h-[38px]"
              />
              <datalist id="approved-datasets">
                <option value="synthetic/environment.csv" />
                <option value="synthetic/fire_training.csv" />
              </datalist>
            </div>
            <div className="space-y-1">
              <label htmlFor="live-dataset-source" className="block text-[11px] text-[#94a3b8]">
                Provenance Tag
              </label>
              <select
                id="live-dataset-source"
                value={selectedSource}
                onChange={(e) => setSelectedSource(e.target.value as 'synthetic' | 'official')}
                className="bg-[#161d2b] border border-[#2a3448] rounded-md px-3 py-2 text-xs text-[#f1f5f9] min-h-[38px]"
              >
                <option value="synthetic">synthetic</option>
                <option value="official">official</option>
              </select>
            </div>
          </div>
          <button
            type="button"
            disabled={isAnalyzing || !selectedRef.trim()}
            onClick={() => onAnalyzeLiveDataset(selectedRef.trim(), selectedSource)}
            className="flex items-center gap-2 px-4 py-2 rounded-md bg-[#ea580c] hover:bg-[#dc4c05] disabled:opacity-50 text-white text-xs font-semibold min-h-[38px] whitespace-nowrap"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isAnalyzing ? 'animate-spin' : ''}`} />
            {isAnalyzing ? 'Analyzing...' : 'Run Schema Analysis'}
          </button>
        </div>
      )}

      {mode === 'live' && backendError && !isUsingUpload && (
        <div className="p-3 rounded-md bg-[#dc2626]/10 border border-[#dc2626]/30 text-[#fca5a5] text-xs font-mono">
          [{backendError.code}] {backendError.message}
        </div>
      )}

      <DatasetUploadPanel
        mode={mode}
        isConnected={isConnected}
        activeUploadName={isUsingUpload ? uploadedMetadata!.datasetName : null}
        activeUploadResult={mode === 'live' ? activeUploadResult : null}
        onDatasetLoaded={(m, r) => {
          setUploadedMetadata(m);
          setUploadedRows(r);
          setSearch('');
          setLabelFilter('all');
          setScenarioFilter('all');
        }}
        onBackendUploaded={onBackendUploaded}
        onUseForSimulation={onUseForSimulation}
        onClearUpload={() => {
          setUploadedMetadata(null);
          setUploadedRows(null);
          setSearch('');
          setLabelFilter('all');
          setScenarioFilter('all');
          onClearBackendUpload?.();
        }}
      />

      {!metadata ? (
        <div className="panel-surface p-8 text-center text-xs text-[#94a3b8]">
          {isAnalyzing
            ? 'Running backend autonomous schema inference (POST /analyze)...'
            : 'Click "Run Schema Analysis" above to inspect any approved dataset dynamically (no fixed column count assumed).'}
        </div>
      ) : (
        <>
          <DemoNotice
            title={`${sourceLabel} · ${metadata.datasetName}`}
            message={`${metadata.schemaNote} ML model status: ${metadata.modelStatus}.`}
            tone={isLive ? 'blue' : 'amber'}
          />

          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <MetricCard
              label="Dataset Name"
              value={metadata.datasetName}
              subtext={metadata.gridSize ? metadata.gridSize : 'Dynamic schema'}
              monoValue={false}
            />
            <MetricCard
              label="Total Records"
              value={metadata.totalRecords.toLocaleString()}
              subtext={metadata.scenarioCount !== null ? `${metadata.scenarioCount} scenarios` : 'Backend /analyze'}
              accent="env"
            />
            <MetricCard
              label="Total Columns"
              value={metadata.featureCount}
              subtext={`${metadata.columns.length} mapped/inferred`}
            />
            <MetricCard
              label="Missing Values"
              value={metadata.missingValues}
              subtext={metadata.missingValues === 0 ? 'None reported' : 'Check warnings'}
              accent={metadata.missingValues === 0 ? 'safe' : 'warn'}
            />
          </div>

          <DatasetAnalysisPanel report={metadata.analysisReport} sourceLabel={sourceLabel} />

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
            <div className="xl:col-span-4 panel-surface p-4">
              <h3 className="text-sm font-semibold text-[#f1f5f9]">Class Label Distribution</h3>
              {metadata.positiveLabels !== null && metadata.negativeLabels !== null && metadata.totalRecords > 0 ? (
                <div className="mt-4 h-[230px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={[
                        { name: 'Negative (0)', count: metadata.negativeLabels, color: '#38bdf8' },
                        { name: 'Positive (1)', count: metadata.positiveLabels, color: '#ea580c' },
                      ]}
                      margin={{ top: 10, right: 12, left: 0, bottom: 0 }}
                    >
                      <XAxis dataKey="name" tick={{ fill: '#cbd5e1', fontSize: 11 }} axisLine={{ stroke: '#232c3d' }} tickLine={false} />
                      <YAxis tick={{ fill: '#64748b', fontSize: 11, fontFamily: 'IBM Plex Mono' }} axisLine={false} tickLine={false} width={54} />
                      <Tooltip contentStyle={{ backgroundColor: '#0e131d', borderColor: '#323f56', borderRadius: '6px', fontSize: '12px', color: '#f1f5f9' }} />
                      <Bar dataKey="count" radius={[4, 4, 0, 0]} maxBarSize={68}>
                        <Cell fill="#38bdf8" />
                        <Cell fill="#ea580c" />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="mt-4 text-xs text-[#64748b] py-8 text-center">
                  No confirmed supervised label distribution returned for this dataset.
                </p>
              )}
            </div>

            <div className="xl:col-span-8 panel-surface overflow-hidden">
              <div className="p-4 border-b border-[#232c3d]">
                <h3 className="text-sm font-semibold text-[#f1f5f9]">
                  Dynamic Column Schema ({sourceLabel})
                </h3>
                <p className="text-xs text-[#64748b] mt-0.5">
                  {metadata.columns.length} inferred/detected column entries (total dataset columns: {metadata.featureCount}).
                </p>
              </div>
              <div className="overflow-x-auto max-h-[300px]">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="bg-[#0e131d] border-b border-[#232c3d] sticky top-0">
                    <tr>
                      <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8]">Column</th>
                      <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8]">Type / Status</th>
                      <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8]">Role</th>
                      <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8] text-right">Missing</th>
                      <th className="px-4 py-2.5 text-[11px] font-semibold text-[#94a3b8]">Inference Notes</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1a2232]">
                    {metadata.columns.map((col) => (
                      <tr key={col.name} className="hover:bg-[#161d2b]">
                        <td className="px-4 py-2 font-mono text-[#f1f5f9] whitespace-nowrap">{col.name}</td>
                        <td className="px-4 py-2 font-mono text-[#38bdf8] whitespace-nowrap">{col.dataType}</td>
                        <td className="px-4 py-2 text-[#cbd5e1] whitespace-nowrap">{col.role ?? 'Unknown'}</td>
                        <td className={`px-4 py-2 font-mono text-right tabular-nums ${col.missingCount > 0 ? 'text-[#facc15]' : 'text-[#34d399]'}`}>
                          {col.missingCount}
                        </td>
                        <td className="px-4 py-2 text-[#94a3b8]">{col.description ?? col.uniqueNote ?? '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Dynamic rows table preview (shown for Demo & Local Upload; Live /analyze returns metadata only) */}
          {!isLive ? (
            <div className="space-y-2">
              <div className="flex items-center justify-between px-1">
                <h3 className="text-sm font-semibold text-[#f1f5f9]">
                  Records Preview ({filteredRows.length} rows · {sourceLabel})
                </h3>
                <span className="text-[11px] text-[#64748b]">Click column headers to sort · RFC-4180 CSV export</span>
              </div>
              <DatasetTable
                rows={filteredRows}
                columns={metadata.columns}
                scenarios={scenarios}
                search={search}
                onSearchChange={setSearch}
                labelFilter={labelFilter}
                onLabelFilterChange={setLabelFilter}
                scenarioFilter={scenarioFilter}
                onScenarioFilterChange={setScenarioFilter}
                onExportCsv={handleExportCsv}
              />
            </div>
          ) : (
            metadata.liveAnalysis && metadata.liveAnalysis.recommended_actions.length > 0 && (
              <div className="panel-surface p-4 space-y-2">
                <h3 className="text-sm font-semibold text-[#f1f5f9]">
                  Recommended Actions from POST /analyze
                </h3>
                <ul className="list-disc pl-5 text-xs text-[#cbd5e1] space-y-1">
                  {metadata.liveAnalysis.recommended_actions.map((act, i) => (
                    <li key={i}>{act}</li>
                  ))}
                </ul>
              </div>
            )
          )}
        </>
      )}
    </div>
  );
};
