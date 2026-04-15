/**
 * Auth state singleton (multi-role).
 *
 * Supports two credential types:
 * - API key: stored and sent via X-API-Key header (dt_u_… / dt_p_…)
 * - JWT session token: stored and sent via Authorization: Bearer header
 *   (issued by Google OAuth callback)
 *
 * A user can hold multiple roles simultaneously (e.g. trainer + provider).
 * `activeRole` controls which view is rendered; `switchRole` changes it.
 */

import { create } from "zustand";
import { configureClient } from "@distensor/api-client";

export type Role = "user" | "provider" | "admin";

interface Identity {
  id: string;
  email?: string;
  name?: string;
  avatar_url?: string;
  provider_id?: string;
}

interface AuthState {
  apiKey: string | null;
  providerKey: string | null;
  token: string | null;
  roles: Role[];
  activeRole: Role | null;
  identity: Identity | null;
  setKey: (key: string) => void;
  setToken: (token: string, roles: Role[], identity: Identity, apiKey?: string | null) => void;
  switchRole: (role: Role) => void;
  addRole: (role: Role, providerKey?: string, newToken?: string) => void;
  signOut: () => void;
  hydrate: () => void;
}

const STORAGE_KEY = "distensor.auth.v1";

interface PersistedAuth {
  apiKey: string | null;
  providerKey: string | null;
  token: string | null;
  roles: Role[];
  activeRole: Role | null;
  identity: Identity;
}

function load(): PersistedAuth | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    // Migrate v1 single-role format → multi-role.
    if (parsed && typeof parsed.role === "string" && !Array.isArray(parsed.roles)) {
      const role = parsed.role as Role;
      return {
        apiKey: parsed.apiKey ?? null,
        providerKey: parsed.providerKey ?? null,
        token: parsed.token ?? null,
        roles: [role],
        activeRole: role,
        identity: parsed.identity ?? { id: "" },
      };
    }
    return parsed as PersistedAuth;
  } catch {
    return null;
  }
}

function save(state: PersistedAuth | null): void {
  if (state) localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  else localStorage.removeItem(STORAGE_KEY);
}

function applyClient(state: { token: string | null; apiKey: string | null }) {
  configureClient({
    token: state.token ?? undefined,
    apiKey: !state.token ? (state.apiKey ?? undefined) : undefined,
  });
}

export const useAuth = create<AuthState>((set, get) => ({
  apiKey: null,
  providerKey: null,
  token: null,
  roles: [],
  activeRole: null,
  identity: null,

  setKey: (key) => {
    const role = detectRoleFromKey(key);
    const identity: Identity = { id: "" };
    const isProvider = key.startsWith("dt_p_");
    const providerKey = isProvider ? key : null;
    const apiKey = key;
    const roles = role ? [role] : [];
    const activeRole = role;
    const persisted: PersistedAuth = { apiKey, providerKey, token: null, roles, activeRole, identity };
    save(persisted);
    applyClient({ token: null, apiKey });
    set({ apiKey, providerKey, token: null, roles, activeRole, identity });
  },

  setToken: (token, roles, identity, apiKey = null) => {
    const activeRole = roles[0] ?? null;
    const persisted: PersistedAuth = { apiKey, providerKey: null, token, roles, activeRole, identity };
    save(persisted);
    applyClient({ token, apiKey });
    set({ apiKey, providerKey: null, token, roles, activeRole, identity });
  },

  switchRole: (role) => {
    const { roles } = get();
    if (!roles.includes(role)) return;
    const persisted = load();
    if (persisted) { persisted.activeRole = role; save(persisted); }
    set({ activeRole: role });
  },

  addRole: (role, providerKey?, newToken?) => {
    const state = get();
    const roles = state.roles.includes(role) ? state.roles : [...state.roles, role];
    const token = newToken ?? state.token;
    const pKey = providerKey ?? state.providerKey;
    const persisted: PersistedAuth = {
      apiKey: state.apiKey,
      providerKey: pKey,
      token,
      roles,
      activeRole: state.activeRole ?? role,
      identity: state.identity ?? { id: "" },
    };
    save(persisted);
    if (newToken) applyClient({ token, apiKey: state.apiKey });
    set({ roles, providerKey: pKey, token, activeRole: persisted.activeRole });
  },

  signOut: () => {
    save(null);
    configureClient({ apiKey: null, token: null });
    set({ apiKey: null, providerKey: null, token: null, roles: [], activeRole: null, identity: null });
  },

  hydrate: () => {
    const persisted = load();
    if (!persisted) return;
    applyClient({ token: persisted.token, apiKey: persisted.apiKey });
    set({
      apiKey: persisted.apiKey,
      providerKey: persisted.providerKey,
      token: persisted.token,
      roles: persisted.roles,
      activeRole: persisted.activeRole,
      identity: persisted.identity,
    });
  },
}));

/** Detect role from the raw API key prefix. dt_u_ → user, dt_p_ → provider. */
export function detectRoleFromKey(rawKey: string): Role | null {
  if (rawKey.startsWith("dt_u_")) return "user";
  if (rawKey.startsWith("dt_p_")) return "provider";
  return null;
}
