// Mirrors distensor/cloud/api/schemas.py — keep in sync.

export type RunStatus =
  | "pending"
  | "queued"
  | "running"
  | "paused"
  | "completed"
  | "failed"
  | "cancelled";

export interface RunResponse {
  id: string;
  user_id: string;
  status: RunStatus;
  current_step: number;
  total_steps: number;
  progress: number;
  error_message: string;
  checkpoint_uri: string | null;
  logs_uri: string | null;
  parallel_config: Record<string, unknown>;
  created_at: number;
  started_at: number | null;
  completed_at: number | null;
  metadata: Record<string, unknown>;
}

export interface RunListResponse {
  items: RunResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface RunHistoryPoint {
  step: number;
  loss: number | null;
  grad_norm: number | null;
  flops_cumulative: number;
  timestamp: number;
}

export interface RunHistoryResponse {
  run_id: string;
  points: RunHistoryPoint[];
  total: number;
  downsampled: boolean;
}

export interface RunCreate {
  total_steps?: number;
  parallel_config?: Record<string, unknown> | null;
  metadata?: Record<string, unknown> | null;
}

export type WorkerStatus = "idle" | "busy" | "draining";
export type ComputeBackend = "cuda" | "rocm" | "mlx" | "mps" | "cpu";

export interface WorkerResponse {
  id: string;
  node_id: string;
  provider_id: string;
  endpoint: string;
  p2p_endpoint: string;
  gpu_type: string;
  gpu_memory_gb: number;
  compute_backend: ComputeBackend;
  region: string;
  status: WorkerStatus;
  trust_score: number;
  distensor_version: string;
  is_alive: boolean;
  capabilities: Record<string, unknown>;
}

export interface WorkerListResponse {
  items: WorkerResponse[];
  total: number;
}

export interface WorkerMetricsPoint {
  timestamp: number;
  gpu_utilization: number;
  memory_utilization: number;
  memory_allocated_bytes: number;
  cpu_utilization: number;
}

export interface WorkerMetricsResponse {
  node_id: string;
  points: WorkerMetricsPoint[];
}

export type WorkerHealthSummary = "ok" | "degraded" | "unhealthy" | "unknown";

export interface WorkerHealthCheck {
  name: string;
  ok: boolean;
  detail: string;
}

export interface WorkerHealthResponse {
  node_id: string;
  captured_at: number;
  checks: WorkerHealthCheck[];
}

export interface CapacityBucket {
  total: number;
  available: number;
  total_memory_gb: number;
  available_memory_gb: number;
}

export interface CapacityResponse {
  total_workers: number;
  available_workers: number;
  total_memory_gb: number;
  available_memory_gb: number;
  by_backend: Record<string, CapacityBucket>;
  by_region: Record<string, CapacityBucket>;
}

export interface AllocationResponse {
  id: string;
  run_id: string;
  worker_id: string;
  node_id: string;
  endpoint: string;
  p2p_endpoint: string;
  status: string;
  lease_expires_at: number;
  role: string;
  dp_rank: number;
  tp_rank: number;
  pp_rank: number;
}

export interface UsageSummaryResponse {
  run_id: string;
  total_duration_seconds: number;
  total_steps: number;
  total_bytes_transferred: number;
  total_flops: number;
  worker_count: number;
  event_count: number;
}

export interface ProviderUsageResponse {
  provider_id: string;
  total_duration_seconds: number;
  total_steps: number;
  total_bytes_transferred: number;
  total_flops: number;
  run_count: number;
  worker_count: number;
}

export interface RegisterUserRequest {
  email: string;
  name: string;
}

export interface RegisterUserResponse {
  user_id: string;
  api_key: string;
  key_prefix: string;
}

export interface RegisterProviderRequest {
  email: string;
  name: string;
}

export interface RegisterProviderResponse {
  provider_id: string;
  api_key: string;
  key_prefix: string;
}

export interface ProviderResponse {
  id: string;
  email: string;
  name: string;
  is_active: boolean;
  trust_score: number;
  worker_count: number;
  created_at: string | null;
}

export interface ProviderListResponse {
  items: ProviderResponse[];
  total: number;
}

export interface AdminWorkerResponse {
  id: string;
  node_id: string;
  provider_id: string;
  provider_email: string;
  endpoint: string;
  gpu_type: string;
  compute_backend: ComputeBackend;
  region: string;
  status: WorkerStatus;
  trust_score: number;
  distensor_version: string;
  is_active: boolean;
  created_at: string | null;
  health_summary: WorkerHealthSummary;
}

export interface AdminWorkerListResponse {
  items: AdminWorkerResponse[];
  total: number;
}

export interface GoogleAuthorizeResponse {
  authorization_url: string;
  state: string;
}

export interface GoogleCallbackResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  api_key: string | null;
  key_prefix: string | null;
  is_new_user: boolean;
  roles: string[];
  user_id: string | null;
  provider_id: string | null;
  name: string | null;
  email: string | null;
  avatar_url: string | null;
}

export interface MeResponse {
  user_id: string;
  email: string;
  name: string;
  avatar_url: string | null;
  roles: string[];
  scopes: string[];
  provider_id?: string;
  trust_score?: number;
  payout_method?: string;
}

export interface ApiKeyInfo {
  id: string;
  name: string;
  key_prefix: string;
  owner_type: "user" | "provider";
  scopes: string[];
  is_active: boolean;
  created_at: number;
  last_used_at: number | null;
}

export interface AddProviderRoleResponse {
  provider_id: string;
  api_key: string;
  key_prefix: string;
  access_token: string;
  roles: string[];
}

export interface CreateApiKeyRequest {
  name?: string;
  owner_type: "user" | "provider";
}

export interface CreateApiKeyResponse {
  id: string;
  api_key: string;
  key_prefix: string;
}

/** Identity inferred from the auth probe. Drives role-based routing. */
export type Identity =
  | { kind: "user"; user_id: string; scopes: string[] }
  | { kind: "provider"; provider_id: string; scopes: string[] }
  | { kind: "admin"; user_id: string; scopes: string[] };
