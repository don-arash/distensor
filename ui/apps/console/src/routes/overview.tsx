import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import {
  runs as runsApi,
  workers as workersApi,
  usage as usageApi,
  admin as adminApi,
} from "@distensor/api-client";

import { useAuth } from "../lib/store";
import { formatBytes, formatDuration } from "../lib/format";
import { ProgressBar } from "../components/ProgressBar";
import { StatusDot } from "../components/StatusDot";

export default function OverviewRoute() {
  const role = useAuth((s) => s.activeRole);

  if (role === "user") return <TrainerOverview />;
  if (role === "provider") return <ProviderOverview />;
  if (role === "admin") return <AdminOverview />;
  return null;
}

/* ── Trainer ── */

function TrainerOverview() {
  const runs = useQuery({
    queryKey: ["runs", "overview"],
    queryFn: () => runsApi.list({ limit: 10 }),
  });

  const items = runs.data?.items ?? [];
  const active = items.filter(
    (r) => r.status === "running" || r.status === "queued",
  ).length;

  return (
    <>
      <div className="page-header">
        <h1>Overview</h1>
        <Link to="/runs/new">
          <button className="primary">+ New Run</button>
        </Link>
      </div>

      <div className="cards">
        <div className="card metric">
          <div className="label">Active runs</div>
          <div className="value">{active}</div>
        </div>
        <div className="card metric">
          <div className="label">Total runs</div>
          <div className="value">{runs.data?.total ?? "—"}</div>
        </div>
      </div>

      <div className="card">
        <h2>Recent runs</h2>
        {runs.isLoading && <div className="loading">Loading…</div>}
        {runs.error && (
          <div className="error">{(runs.error as Error).message}</div>
        )}
        {items.length === 0 && !runs.isLoading && (
          <div className="empty">
            No runs yet — submit one from the Runs tab.
          </div>
        )}
        {items.length > 0 && (
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Status</th>
                <th>Step</th>
                <th>Progress</th>
                <th style={{ width: 120 }}></th>
              </tr>
            </thead>
            <tbody>
              {items.map((r) => (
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
                          color: "var(--text-faint)",
                          width: 40,
                          textAlign: "right",
                        }}
                      >
                        {(r.progress * 100).toFixed(0)}%
                      </span>
                    </div>
                  </td>
                  <td></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}

/* ── Provider ── */

function ProviderOverview() {
  const workersQ = useQuery({
    queryKey: ["workers"],
    queryFn: () => workersApi.list(),
  });
  const usageQ = useQuery({
    queryKey: ["usage", "provider"],
    queryFn: () => usageApi.forProvider(),
  });

  const total = workersQ.data?.total ?? 0;
  const idle =
    workersQ.data?.items.filter((w) => w.status === "idle").length ?? 0;
  const busy =
    workersQ.data?.items.filter((w) => w.status === "busy").length ?? 0;

  return (
    <>
      <h1>Fleet Overview</h1>

      <div className="cards">
        <div className="card metric">
          <div className="label">Workers</div>
          <div className="value">{total}</div>
          <div className="sub">
            {idle} idle · {busy} busy
          </div>
        </div>
        <div className="card metric">
          <div className="label">Compute delivered</div>
          <div className="value">
            {usageQ.data
              ? formatDuration(usageQ.data.total_duration_seconds)
              : "—"}
          </div>
          <div className="sub">{usageQ.data?.run_count ?? 0} runs</div>
        </div>
        <div className="card metric">
          <div className="label">Data transferred</div>
          <div className="value">
            {usageQ.data
              ? formatBytes(usageQ.data.total_bytes_transferred)
              : "—"}
          </div>
        </div>
      </div>

      <div className="card">
        <h2>Workers</h2>
        {workersQ.isLoading && <div className="loading">Loading…</div>}
        {workersQ.error && (
          <div className="error">{(workersQ.error as Error).message}</div>
        )}
        {workersQ.data && workersQ.data.items.length === 0 && (
          <div className="empty">
            No workers yet. Run the installer to register your first device:
            <div className="code" style={{ marginTop: 12 }}>
              DISTENSOR_API_KEY=&lt;your key&gt; curl -fsSL
              https://install.distensor.io | bash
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
                <th></th>
              </tr>
            </thead>
            <tbody>
              {workersQ.data.items.map((w) => (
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

/* ── Admin ── */

function AdminOverview() {
  const cap = useQuery({
    queryKey: ["capacity"],
    queryFn: () => adminApi.capacity(),
    refetchInterval: 10_000,
  });

  const utilization =
    cap.data && cap.data.total_workers > 0
      ? (
          ((cap.data.total_workers - cap.data.available_workers) /
            cap.data.total_workers) *
          100
        ).toFixed(1)
      : "0";

  return (
    <>
      <h1>Cluster Capacity</h1>

      <div className="cards">
        <div className="card metric">
          <div className="label">Workers</div>
          <div className="value">{cap.data?.total_workers ?? "—"}</div>
          <div className="sub">{cap.data?.available_workers ?? 0} available</div>
        </div>
        <div className="card metric">
          <div className="label">Memory pool</div>
          <div className="value">
            {cap.data ? `${cap.data.total_memory_gb.toFixed(0)} GB` : "—"}
          </div>
          <div className="sub">
            {cap.data
              ? `${cap.data.available_memory_gb.toFixed(0)} GB free`
              : ""}
          </div>
        </div>
        <div className="card metric">
          <div className="label">Utilization</div>
          <div className="value">{utilization}%</div>
          <div className="sub">
            <ProgressBar
              value={
                cap.data && cap.data.total_workers > 0
                  ? (cap.data.total_workers - cap.data.available_workers) /
                    cap.data.total_workers
                  : 0
              }
            />
          </div>
        </div>
      </div>

      {cap.data && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
          <div className="card">
            <h2>By backend</h2>
            {Object.entries(cap.data.by_backend).map(([k, b]) => (
              <div key={k} className="capacity-row">
                <span className="cap-label">
                  <span className="kbd">{k}</span>
                </span>
                <div className="cap-bar">
                  <div
                    className="cap-fill"
                    style={{
                      width: `${cap.data!.total_workers > 0 ? (b.total / cap.data!.total_workers) * 100 : 0}%`,
                    }}
                  />
                </div>
                <span className="cap-count">{b.total} workers</span>
              </div>
            ))}
          </div>

          <div className="card">
            <h2>By region</h2>
            {Object.entries(cap.data.by_region).map(([k, b]) => (
              <div key={k} className="capacity-row">
                <span className="cap-label">{k}</span>
                <div className="cap-bar">
                  <div
                    className="cap-fill"
                    style={{
                      width: `${cap.data!.total_workers > 0 ? (b.total / cap.data!.total_workers) * 100 : 0}%`,
                    }}
                  />
                </div>
                <span className="cap-count">{b.total} workers</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </>
  );
}
