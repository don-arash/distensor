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
            <div className="sub">Sign in with your API key.</div>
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
              Sign in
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
                Creating account…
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
