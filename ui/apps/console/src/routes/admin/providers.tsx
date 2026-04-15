import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { admin as adminApi } from "@distensor/api-client";

export default function AdminProvidersRoute() {
  const qc = useQueryClient();
  const q = useQuery({
    queryKey: ["admin", "providers"],
    queryFn: () => adminApi.listProviders({ active_only: false }),
  });

  const suspend = useMutation({
    mutationFn: (id: string) => adminApi.suspendProvider(id),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ["admin", "providers"] }),
  });
  const activate = useMutation({
    mutationFn: (id: string) => adminApi.activateProvider(id),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ["admin", "providers"] }),
  });

  return (
    <>
      <h1>Providers</h1>

      <div className="card">
        {q.isLoading && <div className="loading">Loading…</div>}
        {q.error && (
          <div className="error">{(q.error as Error).message}</div>
        )}
        {q.data && q.data.items.length === 0 && (
          <div className="empty">No providers registered.</div>
        )}
        {q.data && q.data.items.length > 0 && (
          <table>
            <thead>
              <tr>
                <th>Name</th>
                <th>Email</th>
                <th>Workers</th>
                <th>Trust</th>
                <th>Status</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {q.data.items.map((p) => (
                <tr key={p.id}>
                  <td style={{ color: "var(--text)" }}>{p.name}</td>
                  <td>{p.email}</td>
                  <td>{p.worker_count}</td>
                  <td>
                    <span
                      style={{
                        color:
                          p.trust_score >= 0.9
                            ? "var(--status-success)"
                            : p.trust_score >= 0.7
                              ? "var(--status-warning)"
                              : "var(--status-error)",
                      }}
                    >
                      {p.trust_score.toFixed(2)}
                    </span>
                  </td>
                  <td>
                    <span
                      className={`badge ${p.is_active ? "idle" : "failed"}`}
                    >
                      {p.is_active ? "active" : "suspended"}
                    </span>
                  </td>
                  <td>
                    {p.is_active ? (
                      <button
                        className="danger"
                        onClick={() => suspend.mutate(p.id)}
                        disabled={suspend.isPending}
                      >
                        Suspend
                      </button>
                    ) : (
                      <button
                        onClick={() => activate.mutate(p.id)}
                        disabled={activate.isPending}
                      >
                        Activate
                      </button>
                    )}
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
