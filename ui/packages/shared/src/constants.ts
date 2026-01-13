/**
 * Shared constants.
 */

export const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';
export const WS_BASE_URL = import.meta.env.VITE_WS_URL || 'ws://localhost:8000/ws';

export const RUN_STATUSES = [
  'PENDING',
  'QUEUED',
  'RUNNING',
  'PAUSED',
  'COMPLETED',
  'FAILED',
  'CANCELLED',
] as const;

export const COMPUTE_BACKENDS = ['cuda', 'mps', 'cpu'] as const;

export const REFRESH_INTERVALS = {
  RUNS: 5000,
  WORKERS: 10000,
  USAGE: 30000,
} as const;
