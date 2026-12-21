import { firelineApi } from './api';
import {
  BackendErrorInfo,
  BlackoutCheckpoint,
  BlackoutJobStatus,
  BlackoutScenarioCheckpointResponse,
  BlackoutScenarioId,
  BlackoutSummaryResponse,
  ProviderResult,
  RealEndpointKey,
} from '../types';

async function blackoutFetch<T>(
  endpointKey: RealEndpointKey,
  path: string,
  init?: RequestInit
): Promise<ProviderResult<T>> {
  const cfg = firelineApi.getConfig();
  if (cfg.mode !== 'live') {
    return {
      source: 'demo',
      data: null,
      error: {
        code: 'NOT_CONFIGURED',
        message: 'BLACKOUT Command Center requires Live Mode.',
        endpointKey,
        timestamp: new Date().toISOString(),
      },
    };
  }

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), cfg.timeoutMs);
  try {
    const res = await fetch(`${cfg.baseUrl}${path}`, {
      ...init,
      signal: controller.signal,
      headers: {
        Accept: 'application/json',
        ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
        ...(init?.headers ?? {}),
      },
    });
    const text = await res.text();
    let parsed: unknown = null;
    try {
      parsed = text ? JSON.parse(text) : null;
    } catch {
      parsed = null;
    }

    if (!res.ok) {
      const errObj = (parsed as { error_code?: string; message?: string }) ?? {};
      const err: BackendErrorInfo = {
        code: 'HTTP_ERROR',
        message: errObj.message || `HTTP ${res.status} from ${path}`,
        endpointKey,
        status: res.status,
        timestamp: new Date().toISOString(),
      };
      return { source: 'unavailable', data: null, error: err };
    }

    return { source: 'live', data: parsed as T, error: null };
  } catch (exc) {
    const isAbort = exc instanceof Error && exc.name === 'AbortError';
    return {
      source: 'unavailable',
      data: null,
      error: {
        code: isAbort ? 'TIMEOUT' : 'NETWORK_ERROR',
        message: exc instanceof Error ? exc.message : 'Network request failed',
        endpointKey,
        timestamp: new Date().toISOString(),
      },
    };
  } finally {
    window.clearTimeout(timer);
  }
}

export const blackoutApi = {
  getSummary(): Promise<ProviderResult<BlackoutSummaryResponse>> {
    return blackoutFetch<BlackoutSummaryResponse>('blackoutSummary', '/blackout/summary');
  },

  getScenarioCheckpoint(
    scenarioId: BlackoutScenarioId,
    checkpointStep: BlackoutCheckpoint
  ): Promise<ProviderResult<BlackoutScenarioCheckpointResponse>> {
    return blackoutFetch<BlackoutScenarioCheckpointResponse>(
      'blackoutCheckpoint',
      `/blackout/scenario/${encodeURIComponent(scenarioId)}/checkpoint/${checkpointStep}`
    );
  },

  startRun(forecastModelId = 'hybrid_probabilistic'): Promise<ProviderResult<BlackoutJobStatus>> {
    return blackoutFetch<BlackoutJobStatus>('blackoutRun', '/blackout/run', {
      method: 'POST',
      body: JSON.stringify({ forecast_model_id: forecastModelId }),
    });
  },

  getJobStatus(jobId: string): Promise<ProviderResult<BlackoutJobStatus>> {
    return blackoutFetch<BlackoutJobStatus>(
      'blackoutRunStatus',
      `/blackout/run/${encodeURIComponent(jobId)}/status`
    );
  },
};
