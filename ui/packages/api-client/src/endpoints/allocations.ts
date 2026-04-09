import { request } from "../client";
import type { AllocationResponse } from "../types";

export interface AllocationListResponse {
  items: AllocationResponse[];
  total: number;
}

export function listForRun(runId: string): Promise<AllocationListResponse> {
  return request(`/allocations/run/${runId}`);
}

export function releaseAllForRun(runId: string): Promise<void> {
  return request(`/allocations/run/${runId}/release-all`, { method: "POST" });
}
