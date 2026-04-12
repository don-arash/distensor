import { request } from "../client";
import type {
  RegisterUserRequest,
  RegisterUserResponse,
  RegisterProviderRequest,
  RegisterProviderResponse,
  GoogleAuthorizeResponse,
  GoogleCallbackResponse,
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
