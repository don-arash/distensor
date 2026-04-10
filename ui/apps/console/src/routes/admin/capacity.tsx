import { useQuery } from "@tanstack/react-query";
import { admin as adminApi } from "@distensor/api-client";

import { ProgressBar } from "../../components/ProgressBar";

export default function AdminCapacityRoute() {
  const q = useQuery({
    queryKey: ["capacity"],
    queryFn: () => adminApi.capacity(),
    refetchInterval: 10_000,
  });

  if (q.isLoading) return <div className="loading">Loading…</div>;
  if (q.error)
    return <div className="error">{(q.error as Error).message}</div>;
  if (!q.data) return null;
  const cap = q.data;

  const utilization =
    cap.total_workers > 0
      ? (cap.total_workers - cap.available_workers) / cap.total_workers
      : 0;

  return (
    <>
      <div className="page-header">
        <h1>Global Capacity</h1>
        <span
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 11,
            color: "var(--text-muted)",
          }}
        >
          <span className="status-dot live" style={{ marginRight: 6 }} />
          auto-refresh 10s
        </span>
      </div>

      <div className="cards">
        <div className="card metric">
          <div className="label">Total workers</div>
          <div className="value">{cap.total_workers}</div>
          <div className="sub">{cap.available_workers} available</div>
        </div>
        <div className="card metric">
          <div className="label">Total memory</div>
          <div className="value">{cap.total_memory_gb.toFixed(0)} GB</div>
          <div className="sub">
            {cap.available_memory_gb.toFixed(0)} GB available
          </div>
        </div>
        <div className="card metric">
          <div className="label">Utilization</div>
          <div className="value">
            {(utilization * 100).toFixed(1)}%
          </div>
          <div className="sub" style={{ marginTop: 6 }}>
            <ProgressBar value={utilization} />
          </div>
        </div>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: 16,
        }}
      >
        <div className="card">
          <h2>By backend</h2>
          {Object.entries(cap.by_backend).map(([k, b]) => (
            <div key={k} className="capacity-row">
              <span className="cap-label">
                <span className="kbd">{k}</span>
              </span>
              <div className="cap-bar">
                <div
                  className="cap-fill"
                  style={{
                    width: `${cap.total_workers > 0 ? (b.total / cap.total_workers) * 100 : 0}%`,
                  }}
                />
              </div>
              <span className="cap-count">
                {b.total} ({b.available} free)
              </span>
            </div>
          ))}
        </div>

        <div className="card">
          <h2>By region</h2>
          {Object.entries(cap.by_region).map(([k, b]) => (
            <div key={k} className="capacity-row">
              <span className="cap-label">{k}</span>
              <div className="cap-bar">
                <div
                  className="cap-fill"
                  style={{
                    width: `${cap.total_workers > 0 ? (b.total / cap.total_workers) * 100 : 0}%`,
                  }}
                />
              </div>
              <span className="cap-count">
                {b.total} ({b.total_memory_gb.toFixed(0)} GB)
              </span>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}
