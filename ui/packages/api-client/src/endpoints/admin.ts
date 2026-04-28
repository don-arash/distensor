import { request } from "../client";
import type {
  AdminWorkerListResponse,
  CapacityResponse,
  ProviderListResponse,
  WorkerHealthResponse,
} from "../types";

export function capacity(): Promise<CapacityResponse> {
  return request("/admin/capacity");
}

export function listProviders(opts: { active_only?: boolean } = {}): Promise<ProviderListResponse> {
  return request("/admin/providers", { query: opts });
}

export function listWorkers(opts: { active_only?: boolean; compute_backend?: string } = {}): Promise<AdminWorkerListResponse> {
  return request("/admin/workers", { query: opts });
}

export function revokeWorker(nodeId: string): Promise<void> {
  return request(`/admin/workers/${nodeId}/revoke`, { method: "POST" });
}

export function workerHealth(nodeId: string): Promise<WorkerHealthResponse> {
  return request(`/admin/workers/${nodeId}/health`);
}

export function suspendProvider(providerId: string): Promise<void> {
  return request(`/admin/providers/${providerId}/suspend`, { method: "POST" });
}

export function activateProvider(providerId: string): Promise<void> {
  return request(`/admin/providers/${providerId}/activate`, { method: "POST" });
}
