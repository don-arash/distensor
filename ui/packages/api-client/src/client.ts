/**
 * Base fetch wrapper used by every endpoint module.
 *
 * The API key is read from a singleton store (set on login) and sent on
 * every request via the X-API-Key header. Errors throw ApiError so callers
 * can render meaningful messages.
 */

let baseUrl = "/api";
let apiKey: string | null = null;
let bearerToken: string | null = null;

export function configureClient(opts: { baseUrl?: string; apiKey?: string | null; token?: string | null }): void {
  if (opts.baseUrl !== undefined) baseUrl = opts.baseUrl;
  if (opts.apiKey !== undefined) apiKey = opts.apiKey;
  if (opts.token !== undefined) bearerToken = opts.token;
}

export function getBaseUrl(): string {
  return baseUrl;
}

export function getApiKey(): string | null {
  return apiKey;
}

export class ApiError extends Error {
  status: number;
  body: unknown;
  constructor(status: number, message: string, body: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
  }
}

export interface RequestOptions {
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  body?: unknown;
  query?: Record<string, string | number | boolean | undefined | null>;
  unauthenticated?: boolean;
}

function buildUrl(path: string, query?: RequestOptions["query"]): string {
  const url = new URL(`${baseUrl}${path}`, window.location.origin);
  if (query) {
    for (const [k, v] of Object.entries(query)) {
      if (v !== undefined && v !== null) url.searchParams.set(k, String(v));
    }
  }
  // Use the path+search; baseUrl may itself be absolute.
  if (baseUrl.startsWith("http")) {
    return `${baseUrl}${path}${url.search}`;
  }
  return `${baseUrl}${path}${url.search}`;
}

export async function request<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: "application/json",
  };
  if (!opts.unauthenticated) {
    if (apiKey) {
      headers["X-API-Key"] = apiKey;
    } else if (bearerToken) {
      headers["Authorization"] = `Bearer ${bearerToken}`;
    }
  }

  const init: RequestInit = {
    method: opts.method ?? "GET",
    headers,
  };
  if (opts.body !== undefined) {
    init.body = JSON.stringify(opts.body);
  }

  const url = buildUrl(path, opts.query);
  const res = await fetch(url, init);

  let payload: unknown = null;
  const text = await res.text();
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = text;
    }
  }

  if (!res.ok) {
    const detail =
      (payload && typeof payload === "object" && "detail" in payload
        ? String((payload as { detail: unknown }).detail)
        : null) || res.statusText || `HTTP ${res.status}`;
    throw new ApiError(res.status, detail, payload);
  }

  return payload as T;
}
