/**
 * Auth state singleton.
 *
 * Supports two credential types:
 * - API key: stored and sent via X-API-Key header (dt_u_… / dt_p_…)
 * - JWT session token: stored and sent via Authorization: Bearer header
 *   (issued by Google OAuth callback)
 *
 * Both are persisted in localStorage and pushed into the api-client on
 * every page load. The view (trainer/provider/admin) is selected by
 * which scope/role the key carries.
 */

import { create } from "zustand";
import { configureClient } from "@distensor/api-client";

export type Role = "user" | "provider" | "admin" | null;

interface AuthState {
  apiKey: string | null;
  token: string | null;
  role: Role;
  identity: { id: string; email?: string } | null;
  setKey: (key: string, role: Role, identity: { id: string; email?: string }) => void;
  setToken: (token: string, role: Role, identity: { id: string; email?: string }, apiKey?: string | null) => void;
  signOut: () => void;
  hydrate: () => void;
}

const STORAGE_KEY = "distensor.auth.v1";

interface PersistedAuth {
  apiKey: string | null;
  token: string | null;
  role: Role;
  identity: { id: string; email?: string };
}

function load(): PersistedAuth | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    return JSON.parse(raw) as PersistedAuth;
  } catch {
    return null;
  }
}

function save(state: PersistedAuth | null): void {
  if (state) localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  else localStorage.removeItem(STORAGE_KEY);
}

export const useAuth = create<AuthState>((set) => ({
  apiKey: null,
  token: null,
  role: null,
  identity: null,

  setKey: (apiKey, role, identity) => {
    save({ apiKey, token: null, role, identity });
    configureClient({ apiKey });
    set({ apiKey, token: null, role, identity });
  },

  setToken: (token, role, identity, apiKey = null) => {
    save({ apiKey, token, role, identity });
    configureClient({ apiKey: apiKey ?? undefined, token });
    set({ apiKey, token, role, identity });
  },

  signOut: () => {
    save(null);
    configureClient({ apiKey: null, token: null });
    set({ apiKey: null, token: null, role: null, identity: null });
  },

  hydrate: () => {
    const persisted = load();
    if (persisted) {
      configureClient({
        apiKey: persisted.apiKey ?? undefined,
        token: persisted.token ?? undefined,
      });
      set({
        apiKey: persisted.apiKey,
        token: persisted.token,
        role: persisted.role,
        identity: persisted.identity,
      });
    }
  },
}));

/** Detect role from the raw API key prefix. dt_u_ → user, dt_p_ → provider. */
export function detectRoleFromKey(rawKey: string): Role {
  if (rawKey.startsWith("dt_u_")) return "user";
  if (rawKey.startsWith("dt_p_")) return "provider";
  return null;
}
