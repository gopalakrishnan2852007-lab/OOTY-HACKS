import React, { useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  FileSpreadsheet,
  Play,
  Upload,
  X,
} from 'lucide-react';
import { firelineApi } from '../services/api';
import { parseUploadedDatasetFile } from '../services/datasetService';
import {
  ApiDatasetUploadResponse,
  DataMode,
  DatasetMetadata,
  DatasetRow,
} from '../types';

interface DatasetUploadPanelProps {
  mode: DataMode;
  isConnected?: boolean;
  activeUploadName: string | null;
  activeUploadResult?: ApiDatasetUploadResponse | null;
  onDatasetLoaded: (metadata: DatasetMetadata, rows: DatasetRow[]) => void;
  onBackendUploaded?: (result: ApiDatasetUploadResponse) => void;
  onUseForSimulation?: (
    environmentRef: string,
    dataSource: 'synthetic' | 'official',
    label: string
  ) => void;
  onClearUpload: () => void;
}

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

export const DatasetUploadPanel: React.FC<DatasetUploadPanelProps> = ({
  mode,
  isConnected = false,
  activeUploadName,
  activeUploadResult = null,
  onDatasetLoaded,
  onBackendUploaded,
  onUseForSimulation,
  onClearUpload,
}) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [dataSource, setDataSource] = useState<'official' | 'synthetic'>('official');
  const [showMapping, setShowMapping] = useState(false);
  const [schemaMappingText, setSchemaMappingText] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);

  const isLive = mode === 'live';

  const handleFile = async (file: File) => {
    setBusy(true);
    setError(null);
    setNote(null);
    setProgressPct(0);

    try {
      if (isLive) {
        if (!isConnected) {
          throw new Error('Backend is disconnected. Reconnect before uploading in Live Mode.');
        }
        const ext = file.name.toLowerCase().split('.').pop() ?? '';
        if (!['csv', 'json', 'jsonl'].includes(ext)) {
          throw new Error('Unsupported format. Upload a .csv, .json, or .jsonl file.');
        }
        if (file.size > MAX_UPLOAD_BYTES) {
          throw new Error('File exceeds the 10 MB backend upload limit.');
        }

        const res = await firelineApi.uploadDataset(file, {
          dataSource,
          schemaMappingJson: schemaMappingText.trim() || undefined,
          onProgress: (pct) => setProgressPct(pct),
        });

        if (res.source !== 'live' || !res.data) {
          throw new Error(res.error?.message ?? 'Backend upload failed.');
        }

        const payload = res.data;
        onBackendUploaded?.(payload);
        setNote(
          payload.grid_simulation_ready
            ? `Uploaded & validated (${payload.upload_id}): 64×64 environment ready at ${payload.environment_ref}.`
            : `Uploaded (${payload.upload_id}) for analysis, but NOT simulation-ready. Review validation errors below.`
        );
        return;
      }

      // Demo mode remains strictly client-side local preview (unchanged)
      const result = await parseUploadedDatasetFile(file);
      onDatasetLoaded(result.metadata, result.rows);
      setNote(
        `Demo preview loaded locally in browser (${result.rows.length.toLocaleString()} rows). Switch to Live Mode to upload directly to the FastAPI backend.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to process dataset file.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="panel-surface p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-[#f1f5f9]">
            {isLive
              ? 'Upload Fresh Dataset to Backend (.csv / .json / .jsonl)'
              : 'Upload Dataset Preview (.csv / .json)'}
          </h3>
          <p className="text-xs text-[#64748b] mt-0.5">
            {isLive
              ? 'Uploads via multipart/form-data to POST /datasets/upload (max 10 MB), validates 64×64 grid integrity without inventing missing values, and prepares it for FireSimulator.'
              : 'Demo Mode: inspects arbitrary columns client-side only without contacting the backend.'}
          </p>
        </div>
        {(activeUploadName || activeUploadResult) && (
          <button
            type="button"
            onClick={() => {
              onClearUpload();
              setNote(null);
              setError(null);
              setProgressPct(0);
              if (inputRef.current) inputRef.current.value = '';
            }}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded bg-[#161d2b] hover:bg-[#1f293c] border border-[#232c3d] text-xs text-[#cbd5e1]"
          >
            <X className="w-3.5 h-3.5" />
            Clear upload
          </button>
        )}
      </div>

      {isLive && (
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <div className="flex items-center gap-2">
            <label htmlFor="upload-data-source" className="text-[#94a3b8]">
              Provenance
            </label>
            <select
              id="upload-data-source"
              value={dataSource}
              disabled={busy}
              onChange={(e) => setDataSource(e.target.value as 'official' | 'synthetic')}
              className="bg-[#161d2b] border border-[#2a3448] rounded px-2.5 py-1.5 text-xs text-[#f1f5f9]"
            >
              <option value="official">official</option>
              <option value="synthetic">synthetic</option>
            </select>
          </div>
          <button
            type="button"
            onClick={() => setShowMapping((v) => !v)}
            className="px-2.5 py-1.5 rounded bg-[#161d2b] hover:bg-[#1f293c] border border-[#2a3448] text-[#cbd5e1]"
          >
            {showMapping ? 'Hide Schema Mapping JSON' : 'Optional Schema Mapping JSON'}
          </button>
        </div>
      )}

      {isLive && showMapping && (
        <div className="space-y-1">
          <label htmlFor="upload-schema-mapping" className="block text-[11px] text-[#94a3b8]">
            Explicit schema_mapping JSON (optional: column_mapping, fuel_type_mapping, unit_conversions)
          </label>
          <textarea
            id="upload-schema-mapping"
            rows={4}
            value={schemaMappingText}
            onChange={(e) => setSchemaMappingText(e.target.value)}
            placeholder='{"dataset_name":"organiser","column_mapping":{"row":"r","col":"c","elevation_m":"elev","vegetation_density":"veg","fuel_type":"fuel","fuel_moisture":"moist","temperature_c":"temp","humidity_pct":"rh","wind_speed_ms":"wspd","wind_direction_deg":"wdir"}}'
            className="w-full bg-[#0b0e14] border border-[#2a3448] rounded-md px-3 py-2 text-[11px] font-mono text-[#e2e8f0]"
          />
        </div>
      )}

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const file = e.dataTransfer.files?.[0];
          if (file) void handleFile(file);
        }}
        className={`border border-dashed rounded-md px-4 py-5 flex flex-col sm:flex-row items-center justify-between gap-3 transition-colors ${
          dragging ? 'border-[#38bdf8] bg-[#38bdf8]/8' : 'border-[#323f56] bg-[#0b0e14]'
        }`}
      >
        <div className="flex items-center gap-3 min-w-0">
          <span className="w-9 h-9 rounded-md bg-[#161d2b] border border-[#232c3d] flex items-center justify-center shrink-0">
            {activeUploadName || activeUploadResult ? (
              <FileSpreadsheet className="w-4 h-4 text-[#34d399]" aria-hidden="true" />
            ) : (
              <Upload className="w-4 h-4 text-[#38bdf8]" aria-hidden="true" />
            )}
          </span>
          <div className="min-w-0 text-xs">
            <div className="font-medium text-[#e6ebf5] truncate">
              {activeUploadResult
                ? `Uploaded: ${activeUploadResult.original_filename} (${activeUploadResult.upload_id})`
                : activeUploadName
                ? `Loaded local file: ${activeUploadName}`
                : isLive
                ? 'Drag and drop a CSV, JSON, or JSONL dataset file here'
                : 'Drag and drop a CSV or JSON array file here'}
            </div>
            <div className="text-[11px] text-[#64748b]">
              {isLive
                ? 'Saved strictly under data/uploads/{upload_id}/ · Original filename is never used as a disk path'
                : 'Supports arbitrary schemas (CSV capped at 2,000 preview rows in browser)'}
            </div>
          </div>
        </div>

        <div className="shrink-0">
          <input
            ref={inputRef}
            type="file"
            accept={
              isLive
                ? '.csv,.json,.jsonl,text/csv,application/json'
                : '.csv,.json,text/csv,application/json'
            }
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void handleFile(file);
            }}
            className="hidden"
          />
          <button
            type="button"
            disabled={busy || (isLive && !isConnected)}
            onClick={() => inputRef.current?.click()}
            className="px-3.5 py-2 rounded-md bg-[#ea580c] hover:bg-[#dc4c05] disabled:opacity-50 text-xs font-semibold text-white whitespace-nowrap"
          >
            {busy ? (isLive ? `Uploading ${progressPct}%...` : 'Parsing file...') : 'Choose file'}
          </button>
        </div>
      </div>

      {isLive && busy && (
        <div className="space-y-1">
          <div className="flex justify-between text-[11px] font-mono text-[#94a3b8]">
            <span>Uploading & validating on backend...</span>
            <span>{progressPct}%</span>
          </div>
          <div className="h-1.5 w-full rounded bg-[#161d2b] overflow-hidden">
            <div
              className="h-full bg-[#38bdf8] transition-all duration-150"
              style={{ width: `${progressPct}%` }}
            />
          </div>
        </div>
      )}

      {error && (
        <div className="flex items-start gap-2 text-xs text-[#fca5a5] bg-[#dc2626]/10 border border-[#dc2626]/30 rounded px-3 py-2">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {note && (
        <div className="flex items-start gap-2 text-xs text-[#cbd5e1] bg-[#38bdf8]/8 border border-[#38bdf8]/25 rounded px-3 py-2">
          <CheckCircle2 className="w-4 h-4 text-[#38bdf8] shrink-0 mt-0.5" aria-hidden="true" />
          <span>{note}</span>
        </div>
      )}

      {isLive && activeUploadResult && (
        <div className="rounded-md border border-[#2a3448] bg-[#0e131d] p-3 space-y-2.5 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
              <span className="px-2 py-0.5 rounded bg-[#161d2b] border border-[#2a3448] text-[#e2e8f0]">
                {activeUploadResult.upload_id}
              </span>
              <span
                className={`px-2 py-0.5 rounded font-semibold ${
                  activeUploadResult.grid_simulation_ready
                    ? 'bg-[#10b981]/15 text-[#34d399] border border-[#10b981]/30'
                    : 'bg-[#f59e0b]/15 text-[#fcd34d] border border-[#f59e0b]/30'
                }`}
              >
                {activeUploadResult.grid_simulation_ready
                  ? `SIM READY (${activeUploadResult.grid_shape?.join('×') ?? '64×64'})`
                  : 'NOT SIMULATION READY'}
              </span>
              <span className="text-[#94a3b8]">
                {(activeUploadResult.size_bytes / 1024).toFixed(1)} KB · {activeUploadResult.file_type.toUpperCase()}
              </span>
            </div>

            {activeUploadResult.grid_simulation_ready &&
              activeUploadResult.environment_ref &&
              onUseForSimulation && (
                <button
                  type="button"
                  onClick={() =>
                    onUseForSimulation(
                      activeUploadResult.environment_ref!,
                      activeUploadResult.data_source,
                      activeUploadResult.original_filename
                    )
                  }
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#10b981] hover:bg-[#059669] text-[#052e16] font-semibold text-xs whitespace-nowrap"
                >
                  <Play className="w-3.5 h-3.5 fill-current" />
                  Use for Live Simulation
                </button>
              )}
          </div>

          {activeUploadResult.validation_errors.length > 0 && (
            <div className="rounded bg-[#dc2626]/10 border border-[#dc2626]/30 p-2.5 space-y-1 text-[#fca5a5]">
              <div className="font-semibold">Validation errors (missing values are never invented):</div>
              <ul className="list-disc pl-4 space-y-0.5">
                {activeUploadResult.validation_errors.map((e, i) => (
                  <li key={i}>{e}</li>
                ))}
              </ul>
            </div>
          )}

          {activeUploadResult.warnings.length > 0 && (
            <div className="rounded bg-[#f59e0b]/10 border border-[#f59e0b]/25 p-2.5 space-y-1 text-[#fde68a]">
              <div className="font-semibold">Conversion notes & warnings:</div>
              <ul className="list-disc pl-4 space-y-0.5">
                {activeUploadResult.warnings.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] font-mono text-[#94a3b8]">
            <span>
              ML artifact:{' '}
              <strong className="text-[#e2e8f0]">
                {activeUploadResult.ml_readiness.artifact_present ? 'present' : 'missing'}
              </strong>
            </span>
            <span>
              Runtime loadable:{' '}
              <strong
                className={
                  activeUploadResult.ml_readiness.runtime_loadable
                    ? 'text-[#34d399]'
                    : 'text-[#fbbf24]'
                }
              >
                {String(activeUploadResult.ml_readiness.runtime_loadable)}
              </strong>
            </span>
            {activeUploadResult.ml_readiness.reason && (
              <span>
                Reason: <strong className="text-[#fcd34d]">{activeUploadResult.ml_readiness.reason}</strong>
              </span>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
