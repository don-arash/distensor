import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { auth as authApi } from "@distensor/api-client";

import { useAuth } from "../lib/store";

type View = "pick-role" | "issued";

export default function OnboardingRoute() {
  const navigate = useNavigate();
  const identity = useAuth((s) => s.identity);
  const addRole = useAuth((s) => s.addRole);

  const [wantProvider, setWantProvider] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<View>("pick-role");
  const [issuedKey, setIssuedKey] = useState<string | null>(null);

  async function handleContinue() {
    if (!wantProvider) {
      navigate("/");
      return;
    }
    setError(null);
    setBusy(true);
    try {
      const res = await authApi.addProviderRole();
      addRole("provider", res.api_key, res.access_token);
      setIssuedKey(res.api_key);
      setView("issued");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="login">
      <div className="panel">
        <h1>
          dis<span style={{ color: "var(--text)" }}>T</span>ensor
        </h1>

        {view === "pick-role" && (
          <>
            <div className="sub">
              Welcome{identity?.name ? `, ${identity.name}` : ""}. Choose your
              role(s).
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <button
                style={{
                  width: "100%",
                  padding: "16px 20px",
                  textAlign: "left",
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                  borderColor: "var(--accent)",
                  opacity: 1,
                  cursor: "default",
                }}
                disabled
              >
                <span
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 8,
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
                      fontSize: 10,
                      color: "var(--accent)",
                    }}
                  >
                    active
                  </span>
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
                onClick={() => setWantProvider((v) => !v)}
                style={{
                  width: "100%",
                  padding: "16px 20px",
                  textAlign: "left",
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                  borderColor: wantProvider
                    ? "var(--accent)"
                    : "var(--border)",
                }}
              >
                <span
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 8,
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
                  {wantProvider && (
                    <span
                      style={{
                        fontFamily: "var(--font-mono)",
                        fontSize: 10,
                        color: "var(--accent)",
                      }}
                    >
                      selected
                    </span>
                  )}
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

            <button
              className="primary"
              onClick={handleContinue}
              disabled={busy}
              style={{ width: "100%", marginTop: 20 }}
            >
              {busy ? "Setting up…" : "Continue"}
            </button>
          </>
        )}

        {view === "issued" && issuedKey && (
          <>
            <h2 style={{ marginTop: 8 }}>Save your provider key</h2>
            <p
              style={{
                color: "var(--text-dim)",
                fontSize: 12,
                lineHeight: 1.7,
              }}
            >
              This is the only time the raw key is shown. Copy it now and store
              it somewhere safe. Use it as the{" "}
              <span className="kbd">DISTENSOR_API_KEY</span> env var on your
              worker node.
            </p>
            <div className="code">{issuedKey}</div>
            <button
              className="primary"
              style={{ marginTop: 16, width: "100%" }}
              onClick={() => navigate("/")}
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
