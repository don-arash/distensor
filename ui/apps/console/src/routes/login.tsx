import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { auth as authApi } from "@distensor/api-client";

import { detectRoleFromKey, useAuth } from "../lib/store";

type Tab = "signin" | "register-trainer" | "register-provider";

export default function LoginRoute() {
  const navigate = useNavigate();
  const setKey = useAuth((s) => s.setKey);

  const [tab, setTab] = useState<Tab>("signin");
  const [apiKey, setApiKey] = useState("");
  const [email, setEmail] = useState("");
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [issuedKey, setIssuedKey] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function handleSignIn() {
    setError(null);
    const role = detectRoleFromKey(apiKey);
    if (!role) {
      setError("Invalid API key format. Expected dt_u_… or dt_p_…");
      return;
    }
    // For provider keys we treat them as 'provider' role; admin scope is
    // surfaced via the validate path on first protected request.
    setKey(apiKey, role, { id: role });
    navigate("/");
  }

  async function handleRegister(kind: "user" | "provider") {
    setError(null);
    setBusy(true);
    try {
      const result =
        kind === "user"
          ? await authApi.registerUser({ email, name })
          : await authApi.registerProvider({ email, name });
      setIssuedKey(result.api_key);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  function handleContinueAfterRegister() {
    if (!issuedKey) return;
    const role = detectRoleFromKey(issuedKey);
    if (!role) {
      setError("Invalid issued key");
      return;
    }
    setKey(issuedKey, role, { id: role, email });
    navigate("/");
  }

  return (
    <div className="login">
      <div className="panel">
        <h1>disTensor Console</h1>
        <div className="sub">Sign in with an API key, or create an account.</div>

        <div className="tabs">
          <button className={tab === "signin" ? "active" : ""} onClick={() => setTab("signin")}>
            Sign in
          </button>
          <button
            className={tab === "register-trainer" ? "active" : ""}
            onClick={() => setTab("register-trainer")}
          >
            New trainer
          </button>
          <button
            className={tab === "register-provider" ? "active" : ""}
            onClick={() => setTab("register-provider")}
          >
            New provider
          </button>
        </div>

        {tab === "signin" && (
          <>
            <div className="field">
              <label>API key</label>
              <input
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="dt_u_…  or  dt_p_…"
              />
            </div>
            <button className="primary" onClick={handleSignIn} disabled={!apiKey}>
              Sign in
            </button>
          </>
        )}

        {(tab === "register-trainer" || tab === "register-provider") && !issuedKey && (
          <>
            <div className="field">
              <label>Name</label>
              <input value={name} onChange={(e) => setName(e.target.value)} />
            </div>
            <div className="field">
              <label>Email</label>
              <input
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </div>
            <button
              className="primary"
              disabled={busy || !email || !name}
              onClick={() =>
                handleRegister(tab === "register-trainer" ? "user" : "provider")
              }
            >
              {busy ? "Creating…" : "Create account"}
            </button>
          </>
        )}

        {issuedKey && (
          <>
            <h2>Save your API key</h2>
            <p style={{ color: "var(--text-dim)", fontSize: 12 }}>
              This is the only time the raw key is shown. Copy it now and store it
              somewhere safe (e.g. a password manager). Provider keys go in the
              <span className="kbd">DISTENSOR_API_KEY</span> env var on your Mac
              installer.
            </p>
            <div className="code">{issuedKey}</div>
            <button
              className="primary"
              style={{ marginTop: 12, width: "100%" }}
              onClick={handleContinueAfterRegister}
            >
              Continue to console
            </button>
          </>
        )}

        {error && <div className="error">{error}</div>}
      </div>
    </div>
  );
}
