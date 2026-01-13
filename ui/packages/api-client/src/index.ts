/**
 * API client for disTensor Cloud.
 *
 * This module provides a type-safe API client generated from the OpenAPI spec.
 * Run `pnpm generate-api` to regenerate after API changes.
 */

// Export generated client when available
// export * from './generated';

// Manual client until OpenAPI generation is run
import { API_BASE_URL } from '@distensor/shared';

export interface ApiConfig {
  baseUrl: string;
  apiKey?: string;
}

export class ApiClient {
  private baseUrl: string;
  private apiKey?: string;

  constructor(config: Partial<ApiConfig> = {}) {
    this.baseUrl = config.baseUrl || API_BASE_URL;
    this.apiKey = config.apiKey;
  }

  private async request<T>(
    method: string,
    path: string,
    body?: unknown,
  ): Promise<T> {
    const headers: HeadersInit = {
      'Content-Type': 'application/json',
    };

    if (this.apiKey) {
      headers['X-API-Key'] = this.apiKey;
    }

    const response = await fetch(`${this.baseUrl}${path}`, {
      method,
      headers,
      body: body ? JSON.stringify(body) : undefined,
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || `API error: ${response.status}`);
    }

    return response.json();
  }

  // Runs
  async getRuns(params?: { status?: string[]; limit?: number; offset?: number }) {
    const searchParams = new URLSearchParams();
    if (params?.status) {
      params.status.forEach((s) => searchParams.append('status', s));
    }
    if (params?.limit) searchParams.set('limit', String(params.limit));
    if (params?.offset) searchParams.set('offset', String(params.offset));
    const query = searchParams.toString();
    return this.request<{ items: unknown[]; total: number }>(
      'GET',
      `/runs${query ? `?${query}` : ''}`,
    );
  }

  async getRun(runId: string) {
    return this.request<unknown>('GET', `/runs/${runId}`);
  }

  async createRun(body: { total_steps?: number; parallel_config?: unknown }) {
    return this.request<unknown>('POST', '/runs', body);
  }

  async cancelRun(runId: string) {
    return this.request<unknown>('POST', `/runs/${runId}/cancel`);
  }

  // Workers
  async getWorkers() {
    return this.request<{ items: unknown[]; total: number }>('GET', '/workers');
  }

  async registerWorker(body: unknown) {
    return this.request<unknown>('POST', '/workers', body);
  }

  // Allocations
  async getRunAllocations(runId: string) {
    return this.request<{ items: unknown[]; total: number }>(
      'GET',
      `/allocations/run/${runId}`,
    );
  }

  // Usage
  async getRunUsage(runId: string) {
    return this.request<unknown>('GET', `/usage/run/${runId}`);
  }

  async getProviderUsage() {
    return this.request<unknown>('GET', '/usage/provider');
  }

  // Health
  async health() {
    return this.request<{ status: string }>('GET', '/health');
  }
}

export const createApiClient = (config?: Partial<ApiConfig>) => new ApiClient(config);
