/**
 * Auth state singleton.
 *
 * The console is API-key based — there is no JWT, no refresh token. The
 * key is stored in localStorage and pushed into the api-client on every
 * page load. The view (trainer/provider/admin) is selected by which
 * scope/role the key carries.
 */

import { create } from "zustand";
import { configureClient } from "@distensor/api-client";

export type Role = "user" | "provider" | "admin" | null;

interface AuthState {
  apiKey: string | null;
  role: Role;
  identity: { id: string; email?: string } | null;
  setKey: (key: string, role: Role, identity: { id: string; email?: string }) => void;
  signOut: () => void;
  hydrate: () => void;
}

const STORAGE_KEY = "distensor.auth.v1";

interface PersistedAuth {
  apiKey: string;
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
  role: null,
  identity: null,

  setKey: (apiKey, role, identity) => {
    save({ apiKey, role, identity });
    configureClient({ apiKey });
    set({ apiKey, role, identity });
  },

  signOut: () => {
    save(null);
    configureClient({ apiKey: null });
    set({ apiKey: null, role: null, identity: null });
  },

  hydrate: () => {
    const persisted = load();
    if (persisted) {
      configureClient({ apiKey: persisted.apiKey });
      set({
        apiKey: persisted.apiKey,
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
