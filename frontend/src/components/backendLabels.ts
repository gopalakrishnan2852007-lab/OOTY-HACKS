import { BackendErrorInfo, RealEndpointKey } from '../types';
import { REAL_ENDPOINT_LABELS } from '../services/api';

export type { BackendErrorInfo };
export const ENDPOINT_LABELS_SAFE: Record<RealEndpointKey, string> = REAL_ENDPOINT_LABELS;
