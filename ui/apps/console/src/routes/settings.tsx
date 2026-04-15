import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { auth as authApi } from "@distensor/api-client";

import { useAuth } from "../lib/store";

export default function SettingsRoute() {
  const signOut = useAuth((s) => s.signOut);

  return (
    <>
      <div className="page-header">
        <h1>Settings</h1>
      </div>

      <ProfileCard />
      <ApiKeysCard />

      <div style={{ marginTop: 32 }}>
        <button className="danger" onClick={signOut}>
          Sign out
        </button>
      </div>
    </>
  );
}

/* ── Profile ── */

function ProfileCard() {
  const identity = useAuth((s) => s.identity);
  const roles = useAuth((s) => s.roles);
  const addRole = useAuth((s) => s.addRole);

  const [issuedKey, setIssuedKey] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const me = useQuery({ queryKey: ["auth", "me"], queryFn: () => authApi.me() });
  const profile = me.data;

  const hasProvider = roles.includes("provider");

  async function handleAddProvider() {
    setError(null);
    setBusy(true);
    try {
      const res = await authApi.addProviderRole();
      addRole("provider", res.api_key, res.access_token);
      setIssuedKey(res.api_key);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="card">
      <h2>Profile</h2>

      <div style={{ display: "flex", alignItems: "center", gap: 16, marginBottom: 16 }}>
        {(profile?.avatar_url || identity?.avatar_url) && (
          <img
            src={profile?.avatar_url ?? identity?.avatar_url}
            alt=""
            referrerPolicy="no-referrer"
            onError={(e) => {
              (e.currentTarget as HTMLImageElement).style.display = "none";
            }}
            style={{
              width: 48,
              height: 48,
              minWidth: 48,
              minHeight: 48,
              flexShrink: 0,
              display: "block",
              objectFit: "cover",
              borderRadius: "50%",
              background: "var(--surface-raised)",
            }}
          />
        )}
        <div>
          <div style={{ fontFamily: "var(--font-body)", fontWeight: 600, fontSize: 15 }}>
            {profile?.name ?? identity?.name ?? "—"}
          </div>
          <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--text-faint)" }}>
            {profile?.email ?? identity?.email ?? "—"}
          </div>
        </div>
      </div>

      <div style={{ display: "flex", gap: 6, marginBottom: 16 }}>
        {(profile?.roles ?? roles).map((r) => (
          <span key={r} className="badge">{r}</span>
        ))}
      </div>

      {!hasProvider && !issuedKey && (
        <>
          <button className="primary" onClick={handleAddProvider} disabled={busy}>
            {busy ? "Adding…" : "Add provider role"}
          </button>
          {error && <div className="error" style={{ marginTop: 8 }}>{error}</div>}
        </>
      )}

      {issuedKey && (
        <div style={{ marginTop: 12 }}>
          <p
            style={{
              color: "var(--text-muted)",
              fontSize: 12,
              lineHeight: 1.7,
              marginBottom: 8,
            }}
          >
            Provider key — shown only once. Copy it now.
          </p>
          <div className="code">{issuedKey}</div>
        </div>
      )}
    </div>
  );
}

/* ── API Keys ── */

function ApiKeysCard() {
  const qc = useQueryClient();
  const keys = useQuery({ queryKey: ["auth", "api-keys"], queryFn: () => authApi.listApiKeys() });

  const [showForm, setShowForm] = useState(false);
  const [newName, setNewName] = useState("");
  const [newType, setNewType] = useState<"user" | "provider">("user");
  const [issuedKey, setIssuedKey] = useState<string | null>(null);

  const createMut = useMutation({
    mutationFn: () => authApi.createApiKey({ name: newName || undefined, owner_type: newType }),
    onSuccess: (res) => {
      setIssuedKey(res.api_key);
      setShowForm(false);
      setNewName("");
      qc.invalidateQueries({ queryKey: ["auth", "api-keys"] });
    },
  });

  const revokeMut = useMutation({
    mutationFn: (id: string) => authApi.revokeApiKey(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["auth", "api-keys"] }),
  });

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <h2>API Keys</h2>
        <button className="primary" onClick={() => { setShowForm(true); setIssuedKey(null); }}>
          + New key
        </button>
      </div>

      {showForm && (
        <div style={{ marginBottom: 16, padding: 16, background: "var(--surface-raised)", borderRadius: 6 }}>
          <div className="field">
            <label>Name (optional)</label>
            <input value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="e.g. ci-pipeline" />
          </div>
          <div className="field">
            <label>Type</label>
            <select value={newType} onChange={(e) => setNewType(e.target.value as "user" | "provider")}>
              <option value="user">User</option>
              <option value="provider">Provider</option>
            </select>
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <button className="primary" onClick={() => createMut.mutate()} disabled={createMut.isPending}>
              {createMut.isPending ? "Creating…" : "Create"}
            </button>
            <button onClick={() => setShowForm(false)}>Cancel</button>
          </div>
          {createMut.error && (
            <div className="error" style={{ marginTop: 8 }}>
              {(createMut.error as Error).message}
            </div>
          )}
        </div>
      )}

      {issuedKey && (
        <div style={{ marginBottom: 16 }}>
          <p style={{ color: "var(--text-muted)", fontSize: 12, lineHeight: 1.7, marginBottom: 8 }}>
            New key — shown only once. Copy it now.
          </p>
          <div className="code">{issuedKey}</div>
        </div>
      )}

      {keys.isLoading && <div className="loading">Loading…</div>}
      {keys.error && <div className="error">{(keys.error as Error).message}</div>}

      {keys.data && keys.data.length > 0 && (
        <table>
          <thead>
            <tr>
              <th>Name</th>
              <th>Prefix</th>
              <th>Type</th>
              <th>Status</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {keys.data.map((k) => (
              <tr key={k.id}>
                <td>{k.name || "—"}</td>
                <td><span className="kbd">{k.key_prefix}</span></td>
                <td>{k.owner_type}</td>
                <td>
                  <span className={`badge ${k.is_active ? "running" : "failed"}`}>
                    {k.is_active ? "active" : "revoked"}
                  </span>
                </td>
                <td>
                  {k.is_active && (
                    <button
                      className="danger"
                      onClick={() => revokeMut.mutate(k.id)}
                      disabled={revokeMut.isPending}
                      style={{ fontSize: 11, padding: "4px 10px" }}
                    >
                      Revoke
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {keys.data && keys.data.length === 0 && (
        <div className="empty">No API keys yet.</div>
      )}
    </div>
  );
}
