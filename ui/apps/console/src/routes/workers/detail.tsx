import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  workers as workersApi,
  ReconnectingSocket,
  type WorkerMetricsPoint,
  type WsMessage,
} from "@distensor/api-client";

import { formatBytes, formatPercent } from "../../lib/format";
import { StatusDot } from "../../components/StatusDot";
import { HealthPanel } from "../../components/HealthPanel";

export default function WorkerDetailRoute() {
  const { nodeId = "" } = useParams();

  const workerQ = useQuery({
    queryKey: ["workers", nodeId],
    queryFn: () => workersApi.get(nodeId),
  });

  const metricsQ = useQuery({
    queryKey: ["workers", nodeId, "metrics"],
    queryFn: () => workersApi.metrics(nodeId),
  });

  const healthQ = useQuery({
    queryKey: ["workers", nodeId, "health"],
    queryFn: () => workersApi.health(nodeId),
    refetchInterval: 15_000,
  });

  const [livePoints, setLivePoints] = useState<WorkerMetricsPoint[]>([]);
  const sockRef = useRef<ReconnectingSocket | null>(null);

  useEffect(() => {
    if (!nodeId) return;
    sockRef.current = new ReconnectingSocket(
      `/ws/workers/${nodeId}`,
      (msg: WsMessage) => {
        if (msg.type !== "metrics") return;
        const data = (msg.data ?? {}) as Record<string, unknown>;
        const point: WorkerMetricsPoint = {
          timestamp:
            typeof msg.timestamp === "number"
              ? msg.timestamp
              : Date.now() / 1000,
          gpu_utilization: Number(data.gpu_utilization ?? 0),
          memory_utilization: Number(data.memory_utilization ?? 0),
          memory_allocated_bytes: Number(data.memory_allocated_bytes ?? 0),
          cpu_utilization: Number(data.cpu_utilization ?? 0),
        };
        setLivePoints((cur) => {
          const next = [...cur, point];
          if (next.length > 60) next.shift();
          return next;
        });
      },
    );
    return () => sockRef.current?.close();
  }, [nodeId]);

  useEffect(() => {
    if (metricsQ.data && livePoints.length === 0 && metricsQ.data.points.length > 0) {
      setLivePoints(metricsQ.data.points.slice(-60));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [metricsQ.data]);

  if (workerQ.isLoading) return <div className="loading">Loading…</div>;
  if (workerQ.error)
    return <div className="error">{(workerQ.error as Error).message}</div>;
  if (!workerQ.data) return null;

  const w = workerQ.data;
  const latest = livePoints[livePoints.length - 1];

  return (
    <>
      <div className="page-header">
        <div style={{ display: "flex", alignItems: "center" }}>
          <Link to="/workers" className="back">
            ← Workers
          </Link>
          <h1 style={{ margin: 0 }}>{w.gpu_type}</h1>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <span className={`badge ${w.status}`}>{w.status}</span>
          <StatusDot alive={w.is_alive} />
        </div>
      </div>

      <div
        style={{
          fontFamily: "var(--font-mono)",
          fontSize: 11,
          color: "var(--text-faint)",
          marginBottom: 24,
          display: "flex",
          gap: 16,
        }}
      >
        <span>
          <span className="kbd">{w.node_id}</span>
        </span>
        <span>
          backend <span className="kbd">{w.compute_backend}</span>
        </span>
        <span>region {w.region}</span>
      </div>

      <div className="cards">
        <div className="card metric">
          <div className="label">Memory used</div>
          <div className="value">
            {latest ? formatPercent(latest.memory_utilization) : "—"}
          </div>
          <div className="sub">
            {latest ? formatBytes(latest.memory_allocated_bytes) : ""} of{" "}
            {w.gpu_memory_gb.toFixed(1)} GB
          </div>
        </div>
        <div className="card metric">
          <div className="label">GPU utilization</div>
          <div className="value">
            {latest ? formatPercent(latest.gpu_utilization) : "—"}
          </div>
        </div>
        <div className="card metric">
          <div className="label">CPU utilization</div>
          <div className="value">
            {latest ? formatPercent(latest.cpu_utilization) : "—"}
          </div>
        </div>
        <div className="card metric">
          <div className="label">Trust score</div>
          <div className="value">{w.trust_score.toFixed(2)}</div>
        </div>
      </div>

      <HealthPanel
        capturedAt={healthQ.data?.captured_at ?? 0}
        checks={healthQ.data?.checks ?? []}
        loading={healthQ.isLoading}
        error={healthQ.error}
      />

      <div className="card">
        <h2>
          Utilization
          {livePoints.length > 0 && (
            <span
              className="status-dot live"
              style={{ marginLeft: 8, verticalAlign: "middle" }}
            />
          )}
        </h2>
        {livePoints.length === 0 && (
          <div className="empty">
            Waiting for first heartbeat metric…
          </div>
        )}
        {livePoints.length > 0 && (
          <div style={{ height: 280 }}>
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart
                data={livePoints.map((p) => ({
                  time: new Date(p.timestamp * 1000).toLocaleTimeString(),
                  mem: p.memory_utilization * 100,
                  gpu: p.gpu_utilization * 100,
                }))}
              >
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="var(--border)"
                  strokeOpacity={0.5}
                />
                <XAxis
                  dataKey="time"
                  stroke="var(--text-faint)"
                  hide
                />
                <YAxis
                  stroke="var(--text-faint)"
                  domain={[0, 100]}
                  unit="%"
                  fontSize={10}
                  fontFamily="var(--font-mono)"
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={{
                    background: "var(--surface)",
                    border: "1px solid var(--border)",
                    borderRadius: 4,
                    fontFamily: "var(--font-mono)",
                    fontSize: 11,
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="mem"
                  stroke="var(--accent)"
                  fill="var(--accent-dim)"
                  strokeWidth={2}
                  name="Memory %"
                />
                <Area
                  type="monotone"
                  dataKey="gpu"
                  stroke="var(--accent)"
                  fill="var(--accent-dim)"
                  strokeWidth={2}
                  name="GPU %"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </>
  );
}
