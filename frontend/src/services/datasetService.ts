import { DEMO_DATASET_METADATA, DEMO_DATASET_PREVIEW } from '../data/mockDataset';
import {
  DatasetAnalysisReport,
  DatasetColumnMeta,
  DatasetMetadata,
  DatasetRow,
  SchemaAmbiguityWarning,
} from '../types';

export interface DatasetFilterOptions {
  search?: string;
  label?: 'all' | '0' | '1';
  scenario?: string;
}

/**
 * RFC-4180 compliant CSV cell escaping with spreadsheet formula-injection guard.
 */
export function escapeCsvField(value: unknown): string {
  if (value === null || value === undefined) return '';
  let str =
    typeof value === 'object' ? JSON.stringify(value) : String(value);

  // Guard against spreadsheet formula execution when opened in Excel/Sheets
  if (/^[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }

  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * RFC-4180 compliant CSV line parser handling quoted commas and escaped quotes.
 */
export function parseCsvLine(line: string): string[] {
  const result: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (i + 1 < line.length && line[i + 1] === '"') {
          current += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        current += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      result.push(current);
      current = '';
    } else {
      current += ch;
    }
  }
  result.push(current);
  return result;
}

export function inferColumnType(values: unknown[]): string {
  const nonEmpty = values.filter((v) => v !== null && v !== undefined && String(v).trim() !== '');
  if (nonEmpty.length === 0) return 'unknown';

  const allBool = nonEmpty.every(
    (v) => typeof v === 'boolean' || v === 'true' || v === 'false'
  );
  if (allBool) return 'boolean';

  const allNum = nonEmpty.every((v) => {
    if (typeof v === 'number') return Number.isFinite(v);
    if (typeof v === 'string') return v.trim() !== '' && Number.isFinite(Number(v));
    return false;
  });
  if (allNum) {
    const allInt = nonEmpty.every((v) => Number.isInteger(Number(v)));
    return allInt ? 'int' : 'float';
  }

  const anyObj = nonEmpty.some((v) => typeof v === 'object');
  if (anyObj) return 'json';
  return 'string';
}

export function inferColumnsFromRows(rows: DatasetRow[]): DatasetColumnMeta[] {
  const keySet = new Set<string>();
  for (const row of rows) {
    for (const k of Object.keys(row)) keySet.add(k);
  }
  return Array.from(keySet).map((name) => {
    const values = rows.map((r) => r[name]);
    const missingCount = values.filter(
      (v) => v === null || v === undefined || String(v).trim() === ''
    ).length;
    return {
      name,
      dataType: inferColumnType(values),
      missingCount,
      role: /label|target|class|y$/i.test(name)
        ? 'Target Label'
        : /id$|timestamp|time|step|scenario/i.test(name)
        ? 'Metadata'
        : 'Feature',
    };
  });
}

export function detectAmbiguities(columns: DatasetColumnMeta[]): SchemaAmbiguityWarning[] {
  const warnings: SchemaAmbiguityWarning[] = [];
  const labelCandidates = columns.filter((c) => /label|target|ignition|class|outcome/i.test(c.name));
  if (labelCandidates.length === 0) {
    warnings.push({
      id: 'amb-no-label',
      severity: 'warning',
      message: 'No obvious target label column detected. Task identification requires backend confirmation.',
    });
  } else if (labelCandidates.length > 1) {
    warnings.push({
      id: 'amb-multi-label',
      severity: 'warning',
      message: `Multiple potential target columns found (${labelCandidates.map((c) => c.name).join(', ')}). Confirm the target before training.`,
    });
  }

  const timeCandidates = columns.filter((c) => /time|date|step|epoch/i.test(c.name));
  if (timeCandidates.length > 1) {
    warnings.push({
      id: 'amb-multi-time',
      severity: 'info',
      message: `Multiple temporal columns present (${timeCandidates.map((c) => c.name).join(', ')}). Check ordering for leakage-free splits.`,
    });
  }

  const missingCols = columns.filter((c) => c.missingCount > 0);
  if (missingCols.length > 0) {
    warnings.push({
      id: 'amb-missing',
      severity: 'warning',
      message: `Missing values detected in ${missingCols.length} column(s): ${missingCols.map((c) => c.name).slice(0, 4).join(', ')}.`,
    });
  }

  return warnings;
}

export async function parseUploadedDatasetFile(file: File): Promise<{
  metadata: DatasetMetadata;
  rows: DatasetRow[];
}> {
  const text = await file.text();
  const ext = file.name.toLowerCase().split('.').pop();
  let rows: DatasetRow[] = [];

  if (ext === 'json') {
    const parsed: unknown = JSON.parse(text);
    if (Array.isArray(parsed)) {
      rows = parsed.filter((item): item is DatasetRow => !!item && typeof item === 'object' && !Array.isArray(item));
    } else if (parsed && typeof parsed === 'object' && Array.isArray((parsed as { rows?: unknown }).rows)) {
      rows = (parsed as { rows: DatasetRow[] }).rows;
    } else {
      throw new Error('JSON file must contain an array of row objects or an object with a "rows" array.');
    }
  } else if (ext === 'csv') {
    const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) {
      throw new Error('CSV file must include a header row and at least one data row.');
    }
    const headers = parseCsvLine(lines[0]).map((h, i) => h.trim() || `col_${i + 1}`);
    rows = lines.slice(1, 2001).map((line) => {
      const vals = parseCsvLine(line);
      const obj: DatasetRow = {};
      headers.forEach((h, i) => {
        const raw = vals[i] ?? '';
        const trimmed = raw.trim();
        if (trimmed === '') {
          obj[h] = null;
        } else if (Number.isFinite(Number(trimmed)) && !/^0\d+/.test(trimmed)) {
          obj[h] = Number(trimmed);
        } else {
          obj[h] = trimmed;
        }
      });
      return obj;
    });
  } else {
    throw new Error('Unsupported file format. Please upload a .csv or .json dataset file.');
  }

  if (rows.length === 0) {
    throw new Error('No valid row objects were found in the uploaded file.');
  }

  const columns = inferColumnsFromRows(rows);
  const missingValues = columns.reduce((sum, c) => sum + c.missingCount, 0);
  const warnings = detectAmbiguities(columns);

  const report: DatasetAnalysisReport = {
    identifiedTask: 'Pending backend inspection (client-side preview only)',
    selectedMethod: 'Not selected',
    reportStatus: 'Not started',
    ambiguityWarnings: warnings,
  };

  const metadata: DatasetMetadata = {
    datasetName: file.name,
    totalRecords: rows.length,
    featureCount: columns.filter((c) => c.role === 'Feature').length || columns.length,
    scenarioCount: null,
    positiveLabels: null,
    negativeLabels: null,
    missingValues,
    duplicateRecords: null,
    gridSize: null,
    totalCells: null,
    modelStatus: 'Not evaluated',
    schemaNote: `Local browser preview loaded from "${file.name}" (${rows.length.toLocaleString()} rows inspected). Backend upload and schema profiling are pending integration.`,
    source: 'uploaded',
    columns,
    analysisReport: report,
  };

  return { metadata, rows };
}

export const datasetService = {
  getDemoMetadata(): DatasetMetadata {
    return { ...DEMO_DATASET_METADATA, source: 'demo' };
  },

  getDemoScenariosList(): string[] {
    return Array.from({ length: 12 }, (_, i) => `S${String(i + 1).padStart(2, '0')}`);
  },

  getDemoPreviewRows(filters: DatasetFilterOptions = {}): DatasetRow[] {
    return filterDynamicRows(DEMO_DATASET_PREVIEW as unknown as DatasetRow[], filters);
  },

  exportRowsToCsv(rows: DatasetRow[], columns?: string[]): string {
    const headers =
      columns && columns.length > 0
        ? columns
        : inferColumnsFromRows(rows).map((c) => c.name);
    if (headers.length === 0) return '';

    const headerLine = headers.map((h) => escapeCsvField(h)).join(',');
    const lines = rows.map((row) =>
      headers.map((h) => escapeCsvField(row[h])).join(',')
    );
    return [headerLine, ...lines].join('\n');
  },
};

export function filterDynamicRows(
  rows: DatasetRow[],
  filters: DatasetFilterOptions
): DatasetRow[] {
  const query = (filters.search ?? '').trim().toLowerCase();
  return rows.filter((row) => {
    if (filters.label === '1' || filters.label === '0') {
      const labelVal = row.ignition_label ?? row.ignitionLabel ?? row.label ?? row.target;
      if (labelVal !== undefined && String(labelVal) !== filters.label) return false;
    }
    if (filters.scenario && filters.scenario !== 'all') {
      const scenVal = row.scenario_id ?? row.scenarioId ?? row.scenario;
      if (scenVal !== undefined && String(scenVal) !== filters.scenario) return false;
    }
    if (query) {
      return Object.values(row).some((val) =>
        (typeof val === 'object' ? JSON.stringify(val) : String(val ?? ''))
          .toLowerCase()
          .includes(query)
      );
    }
    return true;
  });
}
