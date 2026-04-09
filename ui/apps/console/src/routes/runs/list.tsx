import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { runs as runsApi } from "@distensor/api-client";

import { formatDate } from "../../lib/format";

export default function RunsListRoute() {
  const q = useQuery({ queryKey: ["runs"], queryFn: () => runsApi.list({ limit: 50 }) });

  return (
    <>
      <h1>Runs</h1>
      <div className="card">
        {q.isLoading && <div>Loading…</div>}
        {q.error && <div className="error">{(q.error as Error).message}</div>}
        {q.data && (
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
                  <td><Link to={`/runs/${r.id}`}>{r.id.slice(0, 8)}…</Link></td>
                  <td><span className={`badge ${r.status}`}>{r.status}</span></td>
                  <td>{r.current_step} / {r.total_steps || "—"}</td>
                  <td>{(r.progress * 100).toFixed(1)}%</td>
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
