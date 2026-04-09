import { request } from "../client";
import type {
  RegisterUserRequest,
  RegisterUserResponse,
  RegisterProviderRequest,
  RegisterProviderResponse,
} from "../types";

export function registerUser(body: RegisterUserRequest): Promise<RegisterUserResponse> {
  return request("/auth/register", { method: "POST", body, unauthenticated: true });
}

export function registerProvider(
  body: RegisterProviderRequest,
): Promise<RegisterProviderResponse> {
  return request("/auth/providers", { method: "POST", body, unauthenticated: true });
}
