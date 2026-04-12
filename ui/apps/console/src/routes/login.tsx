import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { auth as authApi } from "@distensor/api-client";

import { detectRoleFromKey, useAuth } from "../lib/store";

type View = "signin" | "register" | "pick-role" | "issued";

export default function LoginRoute() {
  const navigate = useNavigate();
  const setKey = useAuth((s) => s.setKey);

  const [view, setView] = useState<View>("signin");
  const [apiKey, setApiKey] = useState("");
  const [email, setEmail] = useState("");
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [issuedKey, setIssuedKey] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  function handleSignIn() {
    setError(null);
    const role = detectRoleFromKey(apiKey);
    if (!role) {
      setError("Invalid API key format. Expected dt_u_… or dt_p_…");
      return;
    }
    setKey(apiKey, role, { id: role });
    navigate("/");
  }

  async function handleGoogleSignIn() {
    setError(null);
    setBusy(true);
    try {
      const { authorization_url } = await authApi.googleAuthorize();
      window.location.href = authorization_url;
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  }

  function handleStartRegister() {
    setError(null);
    if (!email || !name) {
      setError("Name and email are required.");
      return;
    }
    setView("pick-role");
  }

  async function handlePickRole(kind: "user" | "provider") {
    setError(null);
    setBusy(true);
    try {
      const result =
        kind === "user"
          ? await authApi.registerUser({ email, name })
          : await authApi.registerProvider({ email, name });
      setIssuedKey(result.api_key);
      setView("issued");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setView("register");
    } finally {
      setBusy(false);
    }
  }

  function handleContinue() {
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
        <div style={{ marginBottom: 24 }}>
          <Link
            to="/"
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: 11,
              color: "var(--text-muted)",
            }}
          >
            ← Back
          </Link>
        </div>

        <h1>
          dis<span style={{ color: "var(--text)" }}>T</span>ensor
        </h1>

        {/* ── Sign In ── */}
        {view === "signin" && (
          <>
            <div className="sub">Sign in to your account.</div>

            <button
              onClick={handleGoogleSignIn}
              disabled={busy}
              style={{
                width: "100%",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                gap: 10,
                padding: "12px 20px",
                marginBottom: 20,
                background: "var(--surface-2)",
                border: "1px solid var(--border-bright)",
                borderRadius: 6,
                color: "var(--text)",
                fontFamily: "var(--font-body)",
                fontSize: 14,
                fontWeight: 500,
                cursor: "pointer",
                transition: "border-color 0.15s ease, background 0.15s ease",
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.borderColor = "var(--text-muted)";
                e.currentTarget.style.background = "var(--surface-3)";
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.borderColor = "var(--border-bright)";
                e.currentTarget.style.background = "var(--surface-2)";
              }}
            >
              <svg width="18" height="18" viewBox="0 0 24 24">
                <path
                  d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92a5.06 5.06 0 0 1-2.2 3.32v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.1z"
                  fill="#4285F4"
                />
                <path
                  d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"
                  fill="#34A853"
                />
                <path
                  d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"
                  fill="#FBBC05"
                />
                <path
                  d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"
                  fill="#EA4335"
                />
              </svg>
              Continue with Google
            </button>

            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 12,
                marginBottom: 20,
              }}
            >
              <div style={{ flex: 1, height: 1, background: "var(--border)" }} />
              <span
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 10,
                  color: "var(--text-muted)",
                  textTransform: "uppercase",
                  letterSpacing: "0.1em",
                }}
              >
                or
              </span>
              <div style={{ flex: 1, height: 1, background: "var(--border)" }} />
            </div>

            <div className="field">
              <label>API key</label>
              <input
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="dt_u_…  or  dt_p_…"
                onKeyDown={(e) => e.key === "Enter" && apiKey && handleSignIn()}
              />
            </div>
            <button
              className="primary"
              onClick={handleSignIn}
              disabled={!apiKey}
              style={{ width: "100%" }}
            >
              Sign in with API key
            </button>
            <div
              style={{
                textAlign: "center",
                marginTop: 20,
                paddingTop: 20,
                borderTop: "1px solid var(--border)",
              }}
            >
              <span
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 12,
                  color: "var(--text-muted)",
                }}
              >
                No account?{" "}
              </span>
              <button
                onClick={() => { setView("register"); setError(null); }}
                style={{
                  background: "none",
                  border: "none",
                  color: "var(--accent)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 12,
                  padding: 0,
                  cursor: "pointer",
                }}
              >
                Create one
              </button>
            </div>
          </>
        )}

        {/* ── Register: name + email ── */}
        {view === "register" && (
          <>
            <div className="sub">Create your account.</div>

            <button
              onClick={handleGoogleSignIn}
              disabled={busy}
              style={{
                width: "100%",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                gap: 10,
                padding: "12px 20px",
                marginBottom: 20,
                background: "var(--surface-2)",
                border: "1px solid var(--border-bright)",
                borderRadius: 6,
                color: "var(--text)",
                fontFamily: "var(--font-body)",
                fontSize: 14,
                fontWeight: 500,
                cursor: "pointer",
                transition: "border-color 0.15s ease, background 0.15s ease",
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.borderColor = "var(--text-muted)";
                e.currentTarget.style.background = "var(--surface-3)";
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.borderColor = "var(--border-bright)";
                e.currentTarget.style.background = "var(--surface-2)";
              }}
            >
              <svg width="18" height="18" viewBox="0 0 24 24">
                <path
                  d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92a5.06 5.06 0 0 1-2.2 3.32v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.1z"
                  fill="#4285F4"
                />
                <path
                  d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"
                  fill="#34A853"
                />
                <path
                  d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"
                  fill="#FBBC05"
                />
                <path
                  d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"
                  fill="#EA4335"
                />
              </svg>
              Sign up with Google
            </button>

            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 12,
                marginBottom: 20,
              }}
            >
              <div style={{ flex: 1, height: 1, background: "var(--border)" }} />
              <span
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 10,
                  color: "var(--text-muted)",
                  textTransform: "uppercase",
                  letterSpacing: "0.1em",
                }}
              >
                or
              </span>
              <div style={{ flex: 1, height: 1, background: "var(--border)" }} />
            </div>

            <div className="field">
              <label>Name</label>
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                onKeyDown={(e) =>
                  e.key === "Enter" && name && email && handleStartRegister()
                }
              />
            </div>
            <div className="field">
              <label>Email</label>
              <input
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                onKeyDown={(e) =>
                  e.key === "Enter" && name && email && handleStartRegister()
                }
              />
            </div>
            <button
              className="primary"
              disabled={!email || !name}
              onClick={handleStartRegister}
              style={{ width: "100%" }}
            >
              Continue
            </button>
            <div style={{ textAlign: "center", marginTop: 16 }}>
              <button
                onClick={() => { setView("signin"); setError(null); }}
                style={{
                  background: "none",
                  border: "none",
                  color: "var(--text-muted)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 12,
                  padding: 0,
                  cursor: "pointer",
                }}
              >
                Already have a key? Sign in
              </button>
            </div>
          </>
        )}

        {/* ── Pick Role ── */}
        {view === "pick-role" && (
          <>
            <div className="sub">What do you want to do?</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <button
                onClick={() => handlePickRole("user")}
                disabled={busy}
                style={{
                  width: "100%",
                  padding: "16px 20px",
                  textAlign: "left",
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                }}
              >
                <span
                  style={{
                    fontFamily: "var(--font-display)",
                    fontSize: 15,
                    fontWeight: 600,
                    color: "var(--text)",
                  }}
                >
                  Train models
                </span>
                <span
                  style={{
                    fontFamily: "var(--font-mono)",
                    fontSize: 11,
                    color: "var(--text-muted)",
                  }}
                >
                  Submit runs, define parallelism, monitor loss curves
                </span>
              </button>
              <button
                onClick={() => handlePickRole("provider")}
                disabled={busy}
                style={{
                  width: "100%",
                  padding: "16px 20px",
                  textAlign: "left",
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                }}
              >
                <span
                  style={{
                    fontFamily: "var(--font-display)",
                    fontSize: 15,
                    fontWeight: 600,
                    color: "var(--text)",
                  }}
                >
                  Provide compute
                </span>
                <span
                  style={{
                    fontFamily: "var(--font-mono)",
                    fontSize: 11,
                    color: "var(--text-muted)",
                  }}
                >
                  Contribute GPUs, earn per compute-hour, track your fleet
                </span>
              </button>
            </div>
            {busy && (
              <div
                className="loading"
                style={{ textAlign: "center", marginTop: 12 }}
              >
                Creating account...
              </div>
            )}
            <div style={{ textAlign: "center", marginTop: 16 }}>
              <button
                onClick={() => { setView("register"); setError(null); }}
                disabled={busy}
                style={{
                  background: "none",
                  border: "none",
                  color: "var(--text-muted)",
                  fontFamily: "var(--font-mono)",
                  fontSize: 12,
                  padding: 0,
                  cursor: "pointer",
                }}
              >
                ← Back
              </button>
            </div>
          </>
        )}

        {/* ── Issued Key ── */}
        {view === "issued" && issuedKey && (
          <>
            <h2 style={{ marginTop: 8 }}>Save your API key</h2>
            <p
              style={{
                color: "var(--text-dim)",
                fontSize: 12,
                lineHeight: 1.7,
              }}
            >
              This is the only time the raw key is shown. Copy it now and store
              it somewhere safe. Provider keys go in the{" "}
              <span className="kbd">DISTENSOR_API_KEY</span> env var on your
              worker node.
            </p>
            <div className="code">{issuedKey}</div>
            <button
              className="primary"
              style={{ marginTop: 16, width: "100%" }}
              onClick={handleContinue}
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
