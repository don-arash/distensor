import { request } from "../client";
import type { ProviderUsageResponse, UsageSummaryResponse } from "../types";

export function forRun(runId: string): Promise<UsageSummaryResponse> {
  return request(`/usage/run/${runId}`);
}

export function forProvider(): Promise<ProviderUsageResponse> {
  return request("/usage/provider");
}
