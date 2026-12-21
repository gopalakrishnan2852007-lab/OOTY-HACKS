import React, { useRef, useState } from 'react';
import { AlertCircle, CheckCircle2, FileSpreadsheet, Upload, X } from 'lucide-react';
import { parseUploadedDatasetFile } from '../services/datasetService';
import { DatasetMetadata, DatasetRow } from '../types';

interface DatasetUploadPanelProps {
  activeUploadName: string | null;
  onDatasetLoaded: (metadata: DatasetMetadata, rows: DatasetRow[]) => void;
  onClearUpload: () => void;
}

export const DatasetUploadPanel: React.FC<DatasetUploadPanelProps> = ({
  activeUploadName,
  onDatasetLoaded,
  onClearUpload,
}) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [parsing, setParsing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [uploadNote, setUploadNote] = useState<string | null>(null);

  const handleFile = async (file: File) => {
    setParsing(true);
    setError(null);
    setUploadNote(null);
    try {
      const result = await parseUploadedDatasetFile(file);
      onDatasetLoaded(result.metadata, result.rows);

      // Explicitly note that backend multipart file upload is not exposed by the FastAPI API
      setUploadNote(
        `Preview loaded locally in browser (${result.rows.length.toLocaleString()} rows). Backend file upload is not implemented; use POST /analyze above for approved server datasets.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to parse dataset file.');
    } finally {
      setParsing(false);
    }
  };

  return (
    <div className="panel-surface p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-[#f1f5f9]">Upload Dataset Preview (.csv / .json)</h3>
          <p className="text-xs text-[#64748b] mt-0.5">
            Inspect arbitrary columns client-side. Backend upload route is clearly marked unimplemented until configured.
          </p>
        </div>
        {activeUploadName && (
          <button
            type="button"
            onClick={() => {
              onClearUpload();
              setUploadNote(null);
              setError(null);
              if (inputRef.current) inputRef.current.value = '';
            }}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded bg-[#161d2b] hover:bg-[#1f293c] border border-[#232c3d] text-xs text-[#cbd5e1]"
          >
            <X className="w-3.5 h-3.5" />
            Clear upload
          </button>
        )}
      </div>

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
          dragging
            ? 'border-[#38bdf8] bg-[#38bdf8]/8'
            : 'border-[#323f56] bg-[#0b0e14]'
        }`}
      >
        <div className="flex items-center gap-3 min-w-0">
          <span className="w-9 h-9 rounded-md bg-[#161d2b] border border-[#232c3d] flex items-center justify-center shrink-0">
            {activeUploadName ? (
              <FileSpreadsheet className="w-4 h-4 text-[#34d399]" aria-hidden="true" />
            ) : (
              <Upload className="w-4 h-4 text-[#38bdf8]" aria-hidden="true" />
            )}
          </span>
          <div className="min-w-0 text-xs">
            <div className="font-medium text-[#e6ebf5] truncate">
              {activeUploadName
                ? `Loaded local file: ${activeUploadName}`
                : 'Drag and drop a CSV or JSON array file here'}
            </div>
            <div className="text-[11px] text-[#64748b]">
              Supports arbitrary schemas (CSV capped at 2,000 preview rows in browser)
            </div>
          </div>
        </div>

        <div className="shrink-0">
          <input
            ref={inputRef}
            type="file"
            accept=".csv,.json,text/csv,application/json"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void handleFile(file);
            }}
            className="hidden"
          />
          <button
            type="button"
            disabled={parsing}
            onClick={() => inputRef.current?.click()}
            className="px-3.5 py-2 rounded-md bg-[#161d2b] hover:bg-[#1f293c] border border-[#323f56] text-xs font-medium text-[#f1f5f9] disabled:opacity-50 whitespace-nowrap"
          >
            {parsing ? 'Parsing file...' : 'Choose file'}
          </button>
        </div>
      </div>

      {error && (
        <div className="flex items-start gap-2 text-xs text-[#fca5a5] bg-[#dc2626]/10 border border-[#dc2626]/30 rounded px-3 py-2">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {uploadNote && (
        <div className="flex items-start gap-2 text-xs text-[#cbd5e1] bg-[#38bdf8]/8 border border-[#38bdf8]/25 rounded px-3 py-2">
          <CheckCircle2 className="w-4 h-4 text-[#38bdf8] shrink-0 mt-0.5" aria-hidden="true" />
          <span>{uploadNote}</span>
        </div>
      )}
    </div>
  );
};
