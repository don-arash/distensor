import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { admin as adminApi } from "@distensor/api-client";

export default function AdminWorkersRoute() {
  const qc = useQueryClient();
  const [backend, setBackend] = useState<string>("");

  const q = useQuery({
    queryKey: ["admin", "workers", backend],
    queryFn: () => adminApi.listWorkers({ active_only: true, compute_backend: backend || undefined }),
  });

  const revoke = useMutation({
    mutationFn: (nodeId: string) => adminApi.revokeWorker(nodeId),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["admin", "workers"] }),
  });

  return (
    <>
      <h1>Workers</h1>

      <div className="card" style={{ marginBottom: 16, display: "flex", gap: 12, alignItems: "center" }}>
        <label style={{ fontSize: 12, color: "var(--text-dim)" }}>Backend</label>
        <select value={backend} onChange={(e) => setBackend(e.target.value)} style={{ width: 160 }}>
          <option value="">all</option>
          <option value="cuda">cuda</option>
          <option value="rocm">rocm</option>
          <option value="mlx">mlx</option>
          <option value="mps">mps</option>
          <option value="cpu">cpu</option>
        </select>
      </div>

      <div className="card">
        {q.isLoading && <div>Loading…</div>}
        {q.error && <div className="error">{(q.error as Error).message}</div>}
        {q.data && (
          <table>
            <thead>
              <tr>
                <th>Node</th>
                <th>Provider</th>
                <th>Device</th>
                <th>Backend</th>
                <th>Region</th>
                <th>Status</th>
                <th>Trust</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {q.data.items.map((w) => (
                <tr key={w.node_id}>
                  <td><span className="kbd">{w.node_id.slice(0, 12)}…</span></td>
                  <td>{w.provider_email}</td>
                  <td>{w.gpu_type}</td>
                  <td><span className="kbd">{w.compute_backend}</span></td>
                  <td>{w.region}</td>
                  <td><span className={`badge ${w.status}`}>{w.status}</span></td>
                  <td>{w.trust_score.toFixed(2)}</td>
                  <td>
                    <button onClick={() => revoke.mutate(w.node_id)}>Revoke</button>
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
