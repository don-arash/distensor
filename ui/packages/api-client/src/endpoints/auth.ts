import { request } from "../client";
import type {
  RegisterUserRequest,
  RegisterUserResponse,
  RegisterProviderRequest,
  RegisterProviderResponse,
  GoogleAuthorizeResponse,
  GoogleCallbackResponse,
  MeResponse,
  ApiKeyInfo,
  CreateApiKeyRequest,
  CreateApiKeyResponse,
  AddProviderRoleResponse,
} from "../types";

export function registerUser(body: RegisterUserRequest): Promise<RegisterUserResponse> {
  return request("/auth/register", { method: "POST", body, unauthenticated: true });
}

export function registerProvider(
  body: RegisterProviderRequest,
): Promise<RegisterProviderResponse> {
  return request("/auth/providers", { method: "POST", body, unauthenticated: true });
}

export function googleAuthorize(): Promise<GoogleAuthorizeResponse> {
  return request("/auth/google/authorize", { unauthenticated: true });
}

export function googleCallback(code: string, state: string): Promise<GoogleCallbackResponse> {
  return request(`/auth/google/callback?code=${encodeURIComponent(code)}&state=${encodeURIComponent(state)}`, {
    unauthenticated: true,
  });
}

export function me(): Promise<MeResponse> {
  return request("/auth/me");
}

export function listApiKeys(): Promise<ApiKeyInfo[]> {
  return request("/auth/api-keys");
}

export function createApiKey(body: CreateApiKeyRequest): Promise<CreateApiKeyResponse> {
  return request("/auth/api-keys", { method: "POST", body });
}

export function revokeApiKey(id: string): Promise<void> {
  return request(`/auth/api-keys/${id}`, { method: "DELETE" });
}

export function addProviderRole(): Promise<AddProviderRoleResponse> {
  return request("/auth/add-provider-role", { method: "POST" });
}
