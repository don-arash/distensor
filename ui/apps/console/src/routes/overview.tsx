import { useQuery } from "@tanstack/react-query";
import { runs as runsApi, workers as workersApi, usage as usageApi, admin as adminApi } from "@distensor/api-client";

import { useAuth } from "../lib/store";
import { formatBytes, formatDuration } from "../lib/format";

export default function OverviewRoute() {
  const role = useAuth((s) => s.role);

  if (role === "user") return <TrainerOverview />;
  if (role === "provider") return <ProviderOverview />;
  if (role === "admin") return <AdminOverview />;
  return null;
}

function TrainerOverview() {
  const runs = useQuery({
    queryKey: ["runs", "overview"],
    queryFn: () => runsApi.list({ limit: 5 }),
  });

  const items = runs.data?.items ?? [];
  const active = items.filter((r) => r.status === "running" || r.status === "queued").length;

  return (
    <>
      <h1>Overview</h1>
      <div className="cards">
        <div className="card metric">
          <div className="label">Active runs</div>
          <div className="value">{active}</div>
        </div>
        <div className="card metric">
          <div className="label">Recent runs</div>
          <div className="value">{runs.data?.total ?? "—"}</div>
        </div>
      </div>

      <div className="card">
        <h2>Recent runs</h2>
        {runs.isLoading && <div>Loading…</div>}
        {runs.error && <div className="error">{(runs.error as Error).message}</div>}
        {items.length === 0 && !runs.isLoading && <div style={{ color: "var(--text-dim)" }}>No runs yet — submit one from the Runs tab.</div>}
        {items.length > 0 && (
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Status</th>
                <th>Step</th>
                <th>Progress</th>
              </tr>
            </thead>
            <tbody>
              {items.map((r) => (
                <tr key={r.id}>
                  <td><a href={`/runs/${r.id}`}>{r.id.slice(0, 8)}…</a></td>
                  <td><span className={`badge ${r.status}`}>{r.status}</span></td>
                  <td>{r.current_step} / {r.total_steps || "—"}</td>
                  <td>{(r.progress * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}

function ProviderOverview() {
  const workersQ = useQuery({ queryKey: ["workers"], queryFn: () => workersApi.list() });
  const usageQ = useQuery({ queryKey: ["usage", "provider"], queryFn: () => usageApi.forProvider() });

  const total = workersQ.data?.total ?? 0;
  const idle = workersQ.data?.items.filter((w) => w.status === "idle").length ?? 0;
  const busy = workersQ.data?.items.filter((w) => w.status === "busy").length ?? 0;

  return (
    <>
      <h1>Overview</h1>
      <div className="cards">
        <div className="card metric">
          <div className="label">Workers</div>
          <div className="value">{total}</div>
          <div className="sub">{idle} idle · {busy} busy</div>
        </div>
        <div className="card metric">
          <div className="label">Compute time delivered</div>
          <div className="value">{usageQ.data ? formatDuration(usageQ.data.total_duration_seconds) : "—"}</div>
          <div className="sub">{usageQ.data?.run_count ?? 0} runs supported</div>
        </div>
        <div className="card metric">
          <div className="label">Bytes transferred</div>
          <div className="value">{usageQ.data ? formatBytes(usageQ.data.total_bytes_transferred) : "—"}</div>
        </div>
      </div>

      <div className="card">
        <h2>Workers</h2>
        {workersQ.isLoading && <div>Loading…</div>}
        {workersQ.error && <div className="error">{(workersQ.error as Error).message}</div>}
        {workersQ.data && workersQ.data.items.length === 0 && (
          <div style={{ color: "var(--text-dim)" }}>
            No workers yet. Run the Mac installer to register your first device:
            <div className="code" style={{ marginTop: 12 }}>
              DISTENSOR_API_KEY=&lt;your key&gt; curl -fsSL https://install.distensor.io | bash
            </div>
          </div>
        )}
        {workersQ.data && workersQ.data.items.length > 0 && (
          <table>
            <thead>
              <tr>
                <th>Node</th>
                <th>Device</th>
                <th>Backend</th>
                <th>Memory</th>
                <th>Status</th>
                <th>Live</th>
              </tr>
            </thead>
            <tbody>
              {workersQ.data.items.map((w) => (
                <tr key={w.node_id}>
                  <td><a href={`/workers/${w.node_id}`}>{w.node_id.slice(0, 12)}…</a></td>
                  <td>{w.gpu_type}</td>
                  <td><span className="kbd">{w.compute_backend}</span></td>
                  <td>{w.gpu_memory_gb.toFixed(1)} GB</td>
                  <td><span className={`badge ${w.status}`}>{w.status}</span></td>
                  <td>{w.is_alive ? "✓" : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}

function AdminOverview() {
  const cap = useQuery({ queryKey: ["capacity"], queryFn: () => adminApi.capacity() });

  return (
    <>
      <h1>Global capacity</h1>
      <div className="cards">
        <div className="card metric">
          <div className="label">Workers</div>
          <div className="value">{cap.data?.total_workers ?? "—"}</div>
          <div className="sub">{cap.data?.available_workers ?? 0} idle</div>
        </div>
        <div className="card metric">
          <div className="label">Memory pool</div>
          <div className="value">{cap.data ? `${cap.data.total_memory_gb.toFixed(0)} GB` : "—"}</div>
          <div className="sub">{cap.data ? `${cap.data.available_memory_gb.toFixed(0)} GB available` : ""}</div>
        </div>
      </div>

      {cap.data && (
        <div className="card">
          <h2>By backend</h2>
          <table>
            <thead>
              <tr>
                <th>Backend</th>
                <th>Workers</th>
                <th>Idle</th>
                <th>Memory</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(cap.data.by_backend).map(([k, b]) => (
                <tr key={k}>
                  <td><span className="kbd">{k}</span></td>
                  <td>{b.total}</td>
                  <td>{b.available}</td>
                  <td>{b.total_memory_gb.toFixed(0)} GB</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
