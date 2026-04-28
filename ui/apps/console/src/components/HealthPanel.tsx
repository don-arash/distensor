import type { WorkerHealthCheck } from "@distensor/api-client";

export interface HealthPanelProps {
  capturedAt: number;
  checks: WorkerHealthCheck[];
  loading?: boolean;
  error?: unknown;
}

function age(capturedAt: number): string {
  const secs = Math.floor(Date.now() / 1000 - capturedAt);
  if (secs < 60) return `${secs}s ago`;
  if (secs < 3600) return `${Math.floor(secs / 60)}m ago`;
  return `${Math.floor(secs / 3600)}h ago`;
}

export function HealthPanel({ capturedAt, checks, loading, error }: HealthPanelProps) {
  if (loading) {
    return <div className="panel-empty">Loading health…</div>;
  }

  if (error) {
    const msg = error instanceof Error ? error.message : String(error);
    return <div className="panel-empty">Error loading health: {msg}</div>;
  }

  if (checks.length === 0 || capturedAt === 0) {
    return (
      <div className="panel-empty">
        No health snapshot yet — worker has not heartbeat since the feature became available.
      </div>
    );
  }

  return (
    <div className="health-panel">
      <div className="health-panel-head">
        <span className="panel-label">Health</span>
        <span className="panel-label">Updated {age(capturedAt)}</span>
      </div>
      <div className="health-panel-body">
        {checks.map((check) => (
          <div key={check.name} className="panel-row">
            <span className={`status-dot ${check.ok ? "live" : "dead"}`} />
            <span className="panel-label">{check.name}</span>
            <span className="panel-value mono">{check.detail}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
