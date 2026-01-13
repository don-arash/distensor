/**
 * Shared type definitions.
 */

export interface Run {
  id: string;
  userId: string;
  status: RunStatus;
  currentStep: number;
  totalSteps: number;
  progress: number;
  errorMessage: string;
  checkpointUri: string | null;
  logsUri: string | null;
  parallelConfig: Record<string, unknown>;
  createdAt: number;
  startedAt: number | null;
  completedAt: number | null;
  metadata: Record<string, unknown>;
}

export type RunStatus =
  | 'UNSPECIFIED'
  | 'PENDING'
  | 'QUEUED'
  | 'RUNNING'
  | 'PAUSED'
  | 'COMPLETED'
  | 'FAILED'
  | 'CANCELLED';

export interface Worker {
  id: string;
  nodeId: string;
  providerId: string;
  endpoint: string;
  p2pEndpoint: string;
  gpuType: string;
  gpuMemoryGb: number;
  computeBackend: string;
  region: string;
  status: string;
  trustScore: number;
  distensorVersion: string;
  isAlive: boolean;
  capabilities: Record<string, string>;
}

export interface Allocation {
  id: string;
  runId: string;
  workerId: string;
  nodeId: string;
  endpoint: string;
  p2pEndpoint: string;
  status: string;
  leaseExpiresAt: number;
  role: string;
  dpRank: number;
  tpRank: number;
  ppRank: number;
}

export interface UsageSummary {
  runId: string;
  totalDurationSeconds: number;
  totalSteps: number;
  totalBytesTransferred: number;
  workerCount: number;
  eventCount: number;
}

export interface Provider {
  id: string;
  email: string;
  name: string;
  isActive: boolean;
  trustScore: number;
  workerCount: number;
  createdAt: string | null;
}

export interface User {
  id: string;
  email: string;
  name: string;
}
