import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { workers as workersApi } from "@distensor/api-client";

import { StatusDot } from "../../components/StatusDot";

export default function WorkersListRoute() {
  const q = useQuery({
    queryKey: ["workers"],
    queryFn: () => workersApi.list(),
  });

  return (
    <>
      <h1>Workers</h1>

      <div className="card">
        {q.isLoading && <div className="loading">Loading…</div>}
        {q.error && (
          <div className="error">{(q.error as Error).message}</div>
        )}
        {q.data && q.data.items.length === 0 && (
          <div className="empty">No workers registered yet.</div>
        )}
        {q.data && q.data.items.length > 0 && (
          <table>
            <thead>
              <tr>
                <th>Node</th>
                <th>Device</th>
                <th>Backend</th>
                <th>Memory</th>
                <th>Region</th>
                <th>Status</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {q.data.items.map((w) => (
                <tr key={w.node_id}>
                  <td>
                    <Link to={`/workers/${w.node_id}`}>
                      {w.node_id.slice(0, 12)}
                    </Link>
                  </td>
                  <td>{w.gpu_type}</td>
                  <td>
                    <span className="kbd">{w.compute_backend}</span>
                  </td>
                  <td>{w.gpu_memory_gb.toFixed(1)} GB</td>
                  <td style={{ color: "var(--text-faint)" }}>{w.region}</td>
                  <td>
                    <span className={`badge ${w.status}`}>{w.status}</span>
                  </td>
                  <td>
                    <StatusDot alive={w.is_alive} />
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
