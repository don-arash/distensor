import { request } from "../client";
import type {
  RunCreate,
  RunHistoryResponse,
  RunListResponse,
  RunResponse,
} from "../types";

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

export function history(
  runId: string,
  opts: { from?: number; to?: number; max_points?: number } = {},
): Promise<RunHistoryResponse> {
  return request(`/runs/${runId}/history`, { query: opts });
}
