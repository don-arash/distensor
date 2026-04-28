import { useCallback, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import {
  runs as runsApi,
  workers as workersApi,
  allocations as allocationsApi,
} from "@distensor/api-client";

import { useAuth } from "../lib/store";
import LiveMesh, { type MeshSelection } from "../components/LiveMesh";
import RunPanel from "../components/RunPanel";
import WorkerPanel from "../components/WorkerPanel";
import ActivityFeed from "../components/ActivityFeed";

type FilterMode = "all" | "mine";

export default function OverviewRoute() {
  const identity = useAuth((s) => s.identity);
  const activeRole = useAuth((s) => s.activeRole);

  const workersQ = useQuery({
    queryKey: ["workers"],
    queryFn: () => workersApi.list(),
    refetchInterval: 3_000,
  });
  const runsQ = useQuery({
    queryKey: ["runs", "dashboard"],
    queryFn: () => runsApi.list({ limit: 50 }),
    refetchInterval: 3_000,
  });

  const workers = workersQ.data?.items ?? [];
  const runs = runsQ.data?.items ?? [];

  const activeRuns = runs.filter(
    (r) => r.status === "running" || r.status === "queued",
  );
  const onlineWorkers = workers.filter((w) => w.is_alive);
  const busyWorkers = workers.filter((w) => w.status === "busy");

  // "Yours" inference.
  const myRunIds = useMemo<Set<string>>(() => {
    if (!identity) return new Set();
    return new Set(runs.filter((r) => r.user_id === identity.id).map((r) => r.id));
  }, [runs, identity]);

  const myWorkerIds = useMemo(() => {
    if (!identity?.provider_id) return new Set<string>();
    return new Set(
      workers
        .filter((w) => w.provider_id === identity.provider_id)
        .map((w) => w.node_id),
    );
  }, [workers, identity]);

  const [filter, setFilter] = useState<FilterMode>(
    activeRole === "admin" ? "all" : "mine",
  );

  const [selection, setSelection] = useState<MeshSelection | null>(null);

  // When a run is selected, fetch its allocations to know which workers light up.
  const selectedRunId = selection?.kind === "run" ? selection.id : null;
  const allocQ = useQuery({
    queryKey: ["allocations", selectedRunId ?? "none"],
    queryFn: () => allocationsApi.listForRun(selectedRunId!),
    enabled: !!selectedRunId,
  });

  const selectedRunWorkerIds = useMemo(() => {
    if (selection?.kind !== "run") return new Set<string>();
    return new Set((allocQ.data?.items ?? []).map((a) => a.node_id));
  }, [selection, allocQ.data]);

  // Step tick — bumped by RunPanel when progress arrives.
  const [stepTick, setStepTick] = useState(0);
  const bumpTick = useCallback(() => setStepTick((t) => t + 1), []);

  // Respect filter for the metrics strip.
  const filteredRuns =
    filter === "mine" ? runs.filter((r) => myRunIds.has(r.id)) : runs;
  const filteredActive = filteredRuns.filter(
    (r) => r.status === "running" || r.status === "queued",
  );

  const onSelect = useCallback((s: MeshSelection | null) => setSelection(s), []);

  const selectedRun =
    selection?.kind === "run"
      ? runs.find((r) => r.id === selection.id)
      : undefined;
  const selectedWorker =
    selection?.kind === "worker"
      ? workers.find((w) => w.node_id === selection.id)
      : undefined;

  return (
    <div className="dashboard">
      {/* Metric strip */}
      <div className="metric-strip">
        <MetricCell label="workers" value={workers.length} sub={`${onlineWorkers.length} online`} />
        <MetricCell label="busy" value={busyWorkers.length} sub={`${workers.length ? Math.round((busyWorkers.length / workers.length) * 100) : 0}% util`} />
        <MetricCell label="active runs" value={filteredActive.length} sub={filter === "mine" ? "yours" : "cluster"} />
        <MetricCell label="total runs" value={filteredRuns.length} />
        <MetricCell
          label="yours"
          value={activeRole === "provider" ? myWorkerIds.size : myRunIds.size}
          sub={activeRole === "provider" ? "workers" : "runs"}
        />
        <div className="metric-filter">
          <button
            type="button"
            className={filter === "all" ? "active" : ""}
            onClick={() => setFilter("all")}
          >
            all
          </button>
          <button
            type="button"
            className={filter === "mine" ? "active" : ""}
            onClick={() => setFilter("mine")}
          >
            mine
          </button>
        </div>
      </div>

      {/* Hero: live mesh */}
      <div className="mesh-hero">
        <LiveMesh
          workers={workers}
          runs={activeRuns}
          myWorkerIds={myWorkerIds}
          myRunIds={myRunIds}
          selection={selection}
          selectedRunWorkerIds={selectedRunWorkerIds}
          onSelect={onSelect}
          tick={stepTick}
        />
        {workers.length === 0 && !workersQ.isLoading && <EmptyMesh />}

        {/* Active-run chips overlay */}
        {activeRuns.length > 0 && (
          <div className="run-chips">
            {activeRuns.slice(0, 6).map((r) => {
              const mine = myRunIds.has(r.id);
              const active = selection?.kind === "run" && selection.id === r.id;
              return (
                <button
                  key={r.id}
                  type="button"
                  className={`run-chip ${active ? "active" : ""} ${mine ? "mine" : ""}`}
                  onClick={() => setSelection({ kind: "run", id: r.id })}
                >
                  <span className="chip-id">{r.id.slice(0, 8)}</span>
                  <span className="chip-step">
                    {r.current_step.toLocaleString()}
                    {r.total_steps ? `/${r.total_steps.toLocaleString()}` : ""}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Bottom split: feed + side panel */}
      <div className="dash-split">
        <ActivityFeed
          runs={runs}
          workers={workers}
          onSelect={(kind, id) => setSelection({ kind, id })}
        />

        <div className="dash-panel-col">
          {!selection && <EmptyPanel workerCount={workers.length} runCount={activeRuns.length} />}
          {selection?.kind === "run" && (
            <RunPanel
              runId={selection.id}
              onClose={() => setSelection(null)}
              onStep={bumpTick}
              initialRun={selectedRun}
            />
          )}
          {selection?.kind === "worker" && (
            <WorkerPanel
              nodeId={selection.id}
              onClose={() => setSelection(null)}
              initialWorker={selectedWorker}
            />
          )}
        </div>
      </div>
    </div>
  );
}

function MetricCell({
  label,
  value,
  sub,
}: {
  label: string;
  value: number | string;
  sub?: string;
}) {
  return (
    <div className="metric-cell">
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      {sub && <div className="metric-sub">{sub}</div>}
    </div>
  );
}

function EmptyMesh() {
  return (
    <div className="mesh-empty">
      <div className="mesh-empty-icon">◇</div>
      <h2>No workers registered yet</h2>
      <p>
        Once a node joins the mesh it appears here in real time. Providers can
        install the node app to register their first device.
      </p>
      <div className="mesh-empty-actions">
        <a
          href="/docs/runbooks/providers/install-macos.html"
          className="panel-btn primary"
        >
          Install the node app
        </a>
        <Link to="/settings" className="panel-btn">
          Get API key
        </Link>
      </div>
    </div>
  );
}

function EmptyPanel({ workerCount, runCount }: { workerCount: number; runCount: number }) {
  return (
    <div className="side-panel empty-panel">
      <div className="side-panel-head">
        <span className="side-panel-title">[ sandbox ]</span>
      </div>
      <div className="side-panel-body">
        <p className="empty-hint">
          Click a worker in the mesh, or a run chip above, to inspect it live.
        </p>
        <div className="empty-stats">
          <div>
            <span className="n">{workerCount}</span>
            <span className="l">workers in mesh</span>
          </div>
          <div>
            <span className="n">{runCount}</span>
            <span className="l">runs in flight</span>
          </div>
        </div>
      </div>
    </div>
  );
}
