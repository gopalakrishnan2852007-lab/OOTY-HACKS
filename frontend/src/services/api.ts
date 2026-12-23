import {
  ApiAnalyzeRequest,
  ApiAnalyzeResponse,
  ApiCapabilitiesResponse,
  ApiDatasetListResponse,
  ApiDatasetUploadResponse,
  ApiHealthResponse,
  ApiSimulationAcceptedResponse,
  ApiSimulationRequest,
  ApiSimulationResultResponse,
  ApiSimulationStatusResponse,
  BackendConnectionConfig,
  BackendErrorInfo,
  DataMode,
  ProviderResult,
  RealEndpointKey,
} from '../types';

/**
 * FIRELINE AI Central API Client (FastAPI REST + WebSocket)
 *
 * Connects strictly to the implemented FastAPI backend routes:
 *   GET  /health
 *   GET  /capabilities
 *   POST /analyze
 *   POST /simulate
 *   GET  /simulation/{id}/status
 *   GET  /simulation/{id}/result
 *   WS   /ws/simulation/{id}
 *
 * Strictly zero mock imports and zero silent fallback to demo data.
 */

const STORAGE_KEY = 'fireline_backend_config_v3';

export const REAL_ENDPOINT_LABELS: Record<RealEndpointKey, string> = {
  health: 'GET /health',
  capabilities: 'GET /capabilities',
  datasets: 'GET /datasets',
  datasetUpload: 'POST /datasets/upload',
  analyze: 'POST /analyze',
  simulate: 'POST /simulate',
  simulationStatus: 'GET /simulation/{id}/status',
  simulationResult: 'GET /simulation/{id}/result',
  simulationWs: 'WS /ws/simulation/{id}',
  blackoutSummary: 'GET /blackout/summary',
  blackoutCheckpoint: 'GET /blackout/scenario/{id}/checkpoint/{step}',
  blackoutRun: 'POST /blackout/run',
  blackoutRunStatus: 'GET /blackout/run/{job_id}/status',
};

export const TOTAL_REAL_ENDPOINTS = Object.keys(REAL_ENDPOINT_LABELS).length;

function readEnvString(value: unknown): string {
  return typeof value === 'string' ? value.trim() : '';
}

export function isValidHttpUrl(raw: string): boolean {
  if (!raw) return false;
  try {
    const parsed = new URL(raw);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}

export function isValidWsUrl(raw: string): boolean {
  if (!raw) return false;
  try {
    const parsed = new URL(raw);
    return parsed.protocol === 'ws:' || parsed.protocol === 'wss:';
  } catch {
    return false;
  }
}

function getEnvDefaultConfig(): BackendConnectionConfig {
  const env = import.meta.env;
  const envMode = readEnvString(env.VITE_DATA_MODE);
  const envBase = readEnvString(env.VITE_API_BASE_URL) || 'http://127.0.0.1:8000';
  return {
    mode: envMode === 'live' ? 'live' : 'demo',
    baseUrl: envBase,
    wsBaseUrl: readEnvString(env.VITE_WS_BASE_URL),
    timeoutMs: 15000,
  };
}

export function getDefaultEnvironmentRef(): string {
  return readEnvString(import.meta.env.VITE_DEFAULT_ENVIRONMENT_REF) || 'synthetic/environment.csv';
}

export function getDefaultDatasetRef(): string {
  return readEnvString(import.meta.env.VITE_DEFAULT_DATASET_REF) || 'synthetic/environment.csv';
}

function loadStoredOverrides(): Partial<BackendConnectionConfig> {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Partial<BackendConnectionConfig>;
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

let currentConfig: BackendConnectionConfig = (() => {
  const base = getEnvDefaultConfig();
  const overrides = typeof window !== 'undefined' ? loadStoredOverrides() : {};
  return {
    mode: overrides.mode === 'live' || overrides.mode === 'demo' ? overrides.mode : base.mode,
    baseUrl: typeof overrides.baseUrl === 'string' && overrides.baseUrl.trim() ? overrides.baseUrl.trim() : base.baseUrl,
    wsBaseUrl: typeof overrides.wsBaseUrl === 'string' ? overrides.wsBaseUrl.trim() : base.wsBaseUrl,
    timeoutMs:
      typeof overrides.timeoutMs === 'number' && overrides.timeoutMs >= 1000 && overrides.timeoutMs <= 120000
        ? overrides.timeoutMs
        : base.timeoutMs,
  };
})();

function persistConfig(cfg: BackendConnectionConfig) {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(cfg));
  } catch {
    // Ignore storage quota or sandbox restrictions
  }
}

export function makeBackendError(
  code: BackendErrorInfo['code'],
  message: string,
  endpointKey?: RealEndpointKey,
  status?: number,
  details?: Record<string, unknown>
): BackendErrorInfo {
  return {
    code,
    message,
    endpointKey,
    status,
    details,
    timestamp: new Date().toLocaleTimeString(),
  };
}

function buildHttpUrl(baseUrl: string, path: string): string {
  const cleanBase = baseUrl.replace(/\/+$/, '');
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  return new URL(`${cleanBase}${cleanPath}`).toString();
}

export function buildWebSocketUrl(simulationId: string): string {
  const explicitWs = currentConfig.wsBaseUrl.trim();
  let wsBase: string;
  if (explicitWs && isValidWsUrl(explicitWs)) {
    wsBase = explicitWs.replace(/\/+$/, '');
  } else {
    const httpUrl = new URL(currentConfig.baseUrl.trim());
    const protocol = httpUrl.protocol === 'https:' ? 'wss:' : 'ws:';
    wsBase = `${protocol}//${httpUrl.host}${httpUrl.pathname.replace(/\/+$/, '')}`;
  }
  return `${wsBase}/ws/simulation/${encodeURIComponent(simulationId)}`;
}

async function parseErrorEnvelope(
  res: Response,
  endpointKey: RealEndpointKey
): Promise<BackendErrorInfo> {
  let code: BackendErrorInfo['code'] = res.status === 422 ? 'VALIDATION_ERROR' : 'HTTP_ERROR';
  let message = `Backend returned HTTP ${res.status} (${res.statusText || 'Request failed'}) for ${REAL_ENDPOINT_LABELS[endpointKey]}.`;
  let details: Record<string, unknown> | undefined;

  try {
    const contentType = res.headers.get('content-type') ?? '';
    if (contentType.includes('application/json')) {
      const payload = (await res.json()) as {
        error_code?: string;
        message?: string;
        detail?: unknown;
        details?: Record<string, unknown>;
      };
      if (payload.error_code === 'VALIDATION_ERROR') code = 'VALIDATION_ERROR';
      else if (payload.error_code === 'SIMULATION_TIMED_OUT') code = 'SIMULATION_TIMED_OUT';
      else if (payload.error_code?.startsWith('SIMULATION_')) code = 'SIMULATION_FAILED';

      if (typeof payload.message === 'string' && payload.message.trim()) {
        message = payload.message;
      } else if (typeof payload.detail === 'string') {
        message = payload.detail;
      }

      if (payload.details && typeof payload.details === 'object') {
        details = payload.details;
        const errs = (payload.details as { errors?: Array<{ loc?: string[]; msg?: string }> }).errors;
        if (Array.isArray(errs) && errs.length > 0) {
          const summary = errs
            .slice(0, 3)
            .map((e) => `${(e.loc ?? []).join('.')}: ${e.msg ?? 'invalid'}`)
            .join('; ');
          message = `${message} (${summary})`;
        }
      }
    }
  } catch {
    // Keep HTTP fallback message
  }

  return makeBackendError(code, message, endpointKey, res.status, details);
}

export const firelineApi = {
  getConfig(): BackendConnectionConfig {
    return { ...currentConfig };
  },

  setMode(mode: DataMode): BackendConnectionConfig {
    currentConfig = { ...currentConfig, mode };
    persistConfig(currentConfig);
    return this.getConfig();
  },

  updateConfig(patch: Partial<BackendConnectionConfig>): BackendConnectionConfig {
    currentConfig = {
      ...currentConfig,
      mode: patch.mode ?? currentConfig.mode,
      baseUrl: patch.baseUrl !== undefined ? patch.baseUrl.trim() : currentConfig.baseUrl,
      wsBaseUrl: patch.wsBaseUrl !== undefined ? patch.wsBaseUrl.trim() : currentConfig.wsBaseUrl,
      timeoutMs: patch.timeoutMs ?? currentConfig.timeoutMs,
    };
    persistConfig(currentConfig);
    return this.getConfig();
  },

  resetConfigToEnv(): BackendConnectionConfig {
    currentConfig = getEnvDefaultConfig();
    try {
      window.localStorage.removeItem(STORAGE_KEY);
    } catch {
      // Ignore storage error
    }
    return this.getConfig();
  },

  async request<T>(
    endpointKey: RealEndpointKey,
    path: string,
    options?: {
      method?: 'GET' | 'POST';
      body?: unknown;
      signal?: AbortSignal;
      timeoutMs?: number;
    }
  ): Promise<ProviderResult<T>> {
    const baseUrl = currentConfig.baseUrl.trim();
    if (!baseUrl || !isValidHttpUrl(baseUrl)) {
      return {
        source: 'unavailable',
        data: null,
        error: makeBackendError(
          'NOT_CONFIGURED',
          'Backend Base URL must be a valid http:// or https:// URL (e.g. http://localhost:8000).',
          endpointKey
        ),
      };
    }

    const controller = new AbortController();
    const timeout = options?.timeoutMs ?? currentConfig.timeoutMs;
    const timer = window.setTimeout(() => controller.abort(), timeout);
    const onExternalAbort = () => controller.abort();
    options?.signal?.addEventListener('abort', onExternalAbort, { once: true });

    try {
      const targetUrl = buildHttpUrl(baseUrl, path);
      const res = await fetch(targetUrl, {
        method: options?.method ?? 'GET',
        headers: {
          Accept: 'application/json',
          ...(options?.body !== undefined ? { 'Content-Type': 'application/json' } : {}),
        },
        body: options?.body !== undefined ? JSON.stringify(options.body) : undefined,
        signal: controller.signal,
      });

      if (!res.ok) {
        return {
          source: 'unavailable',
          data: null,
          error: await parseErrorEnvelope(res, endpointKey),
        };
      }

      const contentType = res.headers.get('content-type') ?? '';
      if (!contentType.includes('application/json')) {
        return {
          source: 'unavailable',
          data: null,
          error: makeBackendError(
            'INVALID_RESPONSE',
            `Expected JSON response from ${REAL_ENDPOINT_LABELS[endpointKey]}, received "${contentType || 'unknown'}".`,
            endpointKey,
            res.status
          ),
        };
      }

      const data = (await res.json()) as T;
      return { source: 'live', data, error: null };
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        if (options?.signal?.aborted) {
          return {
            source: 'unavailable',
            data: null,
            error: makeBackendError('TIMEOUT', 'Request cancelled.', endpointKey),
          };
        }
        return {
          source: 'unavailable',
          data: null,
          error: makeBackendError(
            'TIMEOUT',
            `Request to ${REAL_ENDPOINT_LABELS[endpointKey]} timed out after ${timeout} ms.`,
            endpointKey
          ),
        };
      }
      return {
        source: 'unavailable',
        data: null,
        error: makeBackendError(
          'NETWORK_ERROR',
          err instanceof Error
            ? `Cannot reach FIRELINE backend at ${baseUrl} (${err.message}). Verify FastAPI is running and CORS allows this origin.`
            : `Cannot reach FIRELINE backend at ${baseUrl}.`,
          endpointKey
        ),
      };
    } finally {
      window.clearTimeout(timer);
      options?.signal?.removeEventListener('abort', onExternalAbort);
    }
  },

  checkHealth: (signal?: AbortSignal) =>
    firelineApi.request<ApiHealthResponse>('health', '/health', { signal }),

  getCapabilities: (signal?: AbortSignal) =>
    firelineApi.request<ApiCapabilitiesResponse>('capabilities', '/capabilities', { signal }),

  listDatasets: (signal?: AbortSignal) =>
    firelineApi.request<ApiDatasetListResponse>('datasets', '/datasets', { signal }),

  uploadDataset: (
    file: File,
    options?: {
      dataSource?: 'synthetic' | 'official';
      schemaMappingJson?: string;
      availableTeams?: number | null;
      onProgress?: (percent: number) => void;
    }
  ): Promise<ProviderResult<ApiDatasetUploadResponse>> => {
    const baseUrl = currentConfig.baseUrl.trim();
    if (!baseUrl || !isValidHttpUrl(baseUrl)) {
      return Promise.resolve({
        source: 'unavailable',
        data: null,
        error: makeBackendError(
          'NOT_CONFIGURED',
          'Backend Base URL must be a valid http:// or https:// URL (e.g. http://localhost:8000).',
          'datasetUpload'
        ),
      });
    }

    return new Promise((resolve) => {
      const xhr = new XMLHttpRequest();
      const targetUrl = buildHttpUrl(baseUrl, '/datasets/upload');
      xhr.open('POST', targetUrl, true);
      xhr.timeout = Math.max(currentConfig.timeoutMs, 60000);
      xhr.setRequestHeader('Accept', 'application/json');

      if (options?.onProgress) {
        xhr.upload.onprogress = (ev) => {
          if (ev.lengthComputable && ev.total > 0) {
            options.onProgress!(Math.min(100, Math.round((ev.loaded / ev.total) * 100)));
          }
        };
      }

      xhr.onload = () => {
        const contentType = xhr.getResponseHeader('content-type') ?? '';
        let parsed: Record<string, unknown> | null = null;
        if (contentType.includes('application/json') && xhr.responseText) {
          try {
            parsed = JSON.parse(xhr.responseText) as Record<string, unknown>;
          } catch {
            parsed = null;
          }
        }
        if (xhr.status >= 200 && xhr.status < 300 && parsed) {
          options?.onProgress?.(100);
          resolve({
            source: 'live',
            data: parsed as unknown as ApiDatasetUploadResponse,
            error: null,
          });
          return;
        }
        const errMsg =
          (parsed && typeof parsed.message === 'string' && parsed.message.trim())
            ? parsed.message
            : `Backend returned HTTP ${xhr.status} (${xhr.statusText || 'Upload failed'}) for POST /datasets/upload.`;
        const errCode: BackendErrorInfo['code'] =
          xhr.status === 422 ? 'VALIDATION_ERROR' : 'HTTP_ERROR';
        resolve({
          source: 'unavailable',
          data: null,
          error: makeBackendError(
            errCode,
            errMsg,
            'datasetUpload',
            xhr.status,
            parsed?.details && typeof parsed.details === 'object'
              ? (parsed.details as Record<string, unknown>)
              : undefined
          ),
        });
      };

      xhr.ontimeout = () => {
        resolve({
          source: 'unavailable',
          data: null,
          error: makeBackendError(
            'TIMEOUT',
            'Dataset upload timed out waiting for backend processing.',
            'datasetUpload'
          ),
        });
      };

      xhr.onerror = () => {
        resolve({
          source: 'unavailable',
          data: null,
          error: makeBackendError(
            'NETWORK_ERROR',
            `Cannot reach FIRELINE backend at ${baseUrl} for POST /datasets/upload. Verify FastAPI is running and CORS allows this origin.`,
            'datasetUpload'
          ),
        });
      };

      const form = new FormData();
      form.append('file', file, file.name);
      form.append('data_source', options?.dataSource ?? 'official');
      if (options?.schemaMappingJson && options.schemaMappingJson.trim()) {
        form.append('schema_mapping', options.schemaMappingJson.trim());
      }
      if (options?.availableTeams !== undefined && options.availableTeams !== null) {
        form.append('available_teams', String(options.availableTeams));
      }
      xhr.send(form);
    });
  },

  analyzeDataset: (payload: ApiAnalyzeRequest, signal?: AbortSignal) =>
    firelineApi.request<ApiAnalyzeResponse>('analyze', '/analyze', {
      method: 'POST',
      body: payload,
      signal,
      timeoutMs: 30000,
    }),

  startSimulation: (payload: ApiSimulationRequest, signal?: AbortSignal) =>
    firelineApi.request<ApiSimulationAcceptedResponse>('simulate', '/simulate', {
      method: 'POST',
      body: payload,
      signal,
      timeoutMs: 30000,
    }),

  getSimulationStatus: (simulationId: string, signal?: AbortSignal) =>
    firelineApi.request<ApiSimulationStatusResponse>(
      'simulationStatus',
      `/simulation/${encodeURIComponent(simulationId)}/status`,
      { signal }
    ),

  getSimulationResult: (simulationId: string, signal?: AbortSignal) =>
    firelineApi.request<ApiSimulationResultResponse>(
      'simulationResult',
      `/simulation/${encodeURIComponent(simulationId)}/result`,
      { signal }
    ),

  getWebSocketUrl: buildWebSocketUrl,
};
