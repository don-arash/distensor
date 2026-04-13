import { useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { auth as authApi } from "@distensor/api-client";

import { useAuth, type Role } from "../lib/store";

/**
 * Handles the Google OAuth callback.
 *
 * Google redirects here with ?code=...&state=... after the user
 * consents. We exchange the code for a JWT session token via the
 * backend, store credentials, and navigate to the dashboard.
 */
export default function LoginCallbackRoute() {
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const setToken = useAuth((s) => s.setToken);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const code = params.get("code");
    const state = params.get("state");

    if (!code || !state) {
      setError("Missing code or state from Google. Please try again.");
      return;
    }

    let cancelled = false;

    authApi
      .googleCallback(code, state)
      .then((res) => {
        if (cancelled) return;
        const roles = (res.roles ?? ["user"]) as Role[];
        const identity = {
          id: res.user_id ?? "user",
          email: res.email ?? undefined,
          name: res.name ?? undefined,
          avatar_url: res.avatar_url ?? undefined,
          provider_id: res.provider_id ?? undefined,
        };
        setToken(res.access_token, roles, identity, res.api_key);
        navigate(res.is_new_user ? "/onboarding" : "/", { replace: true });
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : String(err));
      });

    return () => {
      cancelled = true;
    };
  }, [params, setToken, navigate]);

  return (
    <div className="login">
      <div className="panel">
        <h1>
          dis<span style={{ color: "var(--text)" }}>T</span>ensor
        </h1>
        {error ? (
          <>
            <div className="error" style={{ marginBottom: 16 }}>
              {error}
            </div>
            <button
              className="primary"
              onClick={() => navigate("/login")}
              style={{ width: "100%" }}
            >
              Back to login
            </button>
          </>
        ) : (
          <div className="loading" style={{ textAlign: "center", padding: 24 }}>
            Signing in with Google...
          </div>
        )}
      </div>
    </div>
  );
}
