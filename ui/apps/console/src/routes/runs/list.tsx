import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { runs as runsApi } from "@distensor/api-client";

import { formatDate } from "../../lib/format";
import { ProgressBar } from "../../components/ProgressBar";

export default function RunsListRoute() {
  const q = useQuery({
    queryKey: ["runs"],
    queryFn: () => runsApi.list({ limit: 50 }),
  });

  return (
    <>
      <div className="page-header">
        <h1>Runs</h1>
        <Link to="/runs/new">
          <button className="primary">+ New Run</button>
        </Link>
      </div>

      <div className="card">
        {q.isLoading && <div className="loading">Loading…</div>}
        {q.error && (
          <div className="error">{(q.error as Error).message}</div>
        )}
        {q.data && q.data.items.length === 0 && (
          <div className="empty">No runs yet.</div>
        )}
        {q.data && q.data.items.length > 0 && (
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Status</th>
                <th>Step</th>
                <th>Progress</th>
                <th>Created</th>
              </tr>
            </thead>
            <tbody>
              {q.data.items.map((r) => (
                <tr key={r.id}>
                  <td>
                    <Link to={`/runs/${r.id}`}>{r.id.slice(0, 8)}</Link>
                  </td>
                  <td>
                    <span className={`badge ${r.status}`}>{r.status}</span>
                  </td>
                  <td>
                    {r.current_step.toLocaleString()} /{" "}
                    {r.total_steps ? r.total_steps.toLocaleString() : "—"}
                  </td>
                  <td style={{ width: 160 }}>
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 8,
                      }}
                    >
                      <div style={{ flex: 1 }}>
                        <ProgressBar value={r.progress} status={r.status} />
                      </div>
                      <span
                        style={{
                          fontFamily: "var(--font-mono)",
                          fontSize: 11,
                          color: "var(--text-muted)",
                          width: 40,
                          textAlign: "right",
                        }}
                      >
                        {(r.progress * 100).toFixed(0)}%
                      </span>
                    </div>
                  </td>
                  <td>{formatDate(r.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}
