import { request } from "../client";
import type { WorkerHealthResponse, WorkerListResponse, WorkerMetricsResponse, WorkerResponse } from "../types";

export function list(): Promise<WorkerListResponse> {
  return request("/workers");
}

export function get(nodeId: string): Promise<WorkerResponse> {
  return request(`/workers/${nodeId}`);
}

export function metrics(nodeId: string): Promise<WorkerMetricsResponse> {
  return request(`/workers/${nodeId}/metrics`);
}

export function health(nodeId: string): Promise<WorkerHealthResponse> {
  return request(`/workers/${nodeId}/health`);
}

export function remove(nodeId: string): Promise<void> {
  return request(`/workers/${nodeId}`, { method: "DELETE" });
}
