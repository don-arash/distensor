import { request } from "../client";
import type { RunCreate, RunListResponse, RunResponse } from "../types";

export function list(opts: { limit?: number; offset?: number; status?: string } = {}): Promise<RunListResponse> {
  return request("/runs", { query: opts });
}

export function get(runId: string): Promise<RunResponse> {
  return request(`/runs/${runId}`);
}

export function create(body: RunCreate): Promise<RunResponse> {
  return request("/runs", { method: "POST", body });
}

export function cancel(runId: string): Promise<RunResponse> {
  return request(`/runs/${runId}/cancel`, { method: "POST" });
}
