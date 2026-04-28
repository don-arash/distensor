import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { admin as adminApi } from "@distensor/api-client";
import type { WorkerHealthSummary } from "@distensor/api-client";

function HealthBadge({ summary }: { summary: WorkerHealthSummary }) {
  const cls: Record<WorkerHealthSummary, string> = {
    ok: "status-dot live",
    degraded: "status-dot stale",
    unhealthy: "status-dot dead",
    unknown: "status-dot stale",
  };
  return <span className={cls[summary]} title={summary} />;
}

export default function AdminWorkersRoute() {
  const qc = useQueryClient();
  const [backend, setBackend] = useState<string>("");

  const q = useQuery({
    queryKey: ["admin", "workers", backend],
    queryFn: () =>
      adminApi.listWorkers({
        active_only: true,
        compute_backend: backend || undefined,
      }),
  });

  const revoke = useMutation({
    mutationFn: (nodeId: string) => adminApi.revokeWorker(nodeId),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ["admin", "workers"] }),
  });

  return (
    <>
      <h1>Workers</h1>

      <div
        className="card"
        style={{
          marginBottom: 16,
          display: "flex",
          gap: 12,
          alignItems: "center",
          padding: "12px 16px",
        }}
      >
        <label
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 10,
            fontWeight: 500,
            color: "var(--text-faint)",
            textTransform: "uppercase",
            letterSpacing: "0.1em",
          }}
        >
          Backend
        </label>
        <select
          value={backend}
          onChange={(e) => setBackend(e.target.value)}
          style={{ width: 140 }}
        >
          <option value="">all</option>
          <option value="cuda">cuda</option>
          <option value="rocm">rocm</option>
          <option value="mlx">mlx</option>
          <option value="mps">mps</option>
          <option value="cpu">cpu</option>
        </select>
        {q.data && (
          <span
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: 11,
              color: "var(--text-faint)",
              marginLeft: "auto",
            }}
          >
            {q.data.total} workers
          </span>
        )}
      </div>

      <div className="card">
        {q.isLoading && <div className="loading">Loading…</div>}
        {q.error && (
          <div className="error">{(q.error as Error).message}</div>
        )}
        {q.data && q.data.items.length === 0 && (
          <div className="empty">No workers found.</div>
        )}
        {q.data && q.data.items.length > 0 && (
          <table>
            <thead>
              <tr>
                <th>Node</th>
                <th>Provider</th>
                <th>Device</th>
                <th>Backend</th>
                <th>Region</th>
                <th>Status</th>
                <th>Health</th>
                <th>Trust</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {q.data.items.map((w) => (
                <tr key={w.node_id}>
                  <td>
                    <span className="kbd">{w.node_id.slice(0, 12)}</span>
                  </td>
                  <td>{w.provider_email}</td>
                  <td>{w.gpu_type}</td>
                  <td>
                    <span className="kbd">{w.compute_backend}</span>
                  </td>
                  <td style={{ color: "var(--text-faint)" }}>{w.region}</td>
                  <td>
                    <span className={`badge ${w.status}`}>{w.status}</span>
                  </td>
                  <td>
                    <HealthBadge summary={w.health_summary} />
                  </td>
                  <td>
                    <span
                      style={{
                        color:
                          w.trust_score >= 0.9
                            ? "var(--status-success)"
                            : w.trust_score >= 0.7
                              ? "var(--status-warning)"
                              : "var(--status-error)",
                      }}
                    >
                      {w.trust_score.toFixed(2)}
                    </span>
                  </td>
                  <td>
                    <button
                      className="danger"
                      onClick={() => revoke.mutate(w.node_id)}
                      disabled={revoke.isPending}
                    >
                      Revoke
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}
