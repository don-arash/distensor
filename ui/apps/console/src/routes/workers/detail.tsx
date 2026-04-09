import { useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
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

  // Live metrics from /ws/workers/{node_id}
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
          timestamp: typeof msg.timestamp === "number" ? msg.timestamp : Date.now() / 1000,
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

  // Seed live buffer with the historical points the first time they arrive.
  useEffect(() => {
    if (metricsQ.data && livePoints.length === 0 && metricsQ.data.points.length > 0) {
      setLivePoints(metricsQ.data.points.slice(-60));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [metricsQ.data]);

  if (workerQ.isLoading) return <div>Loading…</div>;
  if (workerQ.error) return <div className="error">{(workerQ.error as Error).message}</div>;
  if (!workerQ.data) return null;

  const w = workerQ.data;
  const latest = livePoints[livePoints.length - 1];

  return (
    <>
      <h1>{w.gpu_type}</h1>
      <div style={{ color: "var(--text-dim)", fontSize: 12, marginBottom: 24 }}>
        <span className="kbd">{w.node_id}</span> · backend <span className="kbd">{w.compute_backend}</span> · region {w.region}
      </div>

      <div className="cards">
        <div className="card metric">
          <div className="label">Status</div>
          <div className="value"><span className={`badge ${w.status}`}>{w.status}</span></div>
          <div className="sub">{w.is_alive ? "live" : "stale"}</div>
        </div>
        <div className="card metric">
          <div className="label">Memory used</div>
          <div className="value">{latest ? formatPercent(latest.memory_utilization) : "—"}</div>
          <div className="sub">{latest ? formatBytes(latest.memory_allocated_bytes) : ""} of {w.gpu_memory_gb.toFixed(1)} GB</div>
        </div>
        <div className="card metric">
          <div className="label">GPU utilization</div>
          <div className="value">{latest ? formatPercent(latest.gpu_utilization) : "—"}</div>
        </div>
        <div className="card metric">
          <div className="label">Trust score</div>
          <div className="value">{w.trust_score.toFixed(2)}</div>
        </div>
      </div>

      <div className="card">
        <h2>Memory utilization (last 60 points · ~10 minutes)</h2>
        {livePoints.length === 0 && (
          <div style={{ color: "var(--text-dim)", fontSize: 12 }}>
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
                <CartesianGrid strokeDasharray="3 3" stroke="#2a3038" />
                <XAxis dataKey="time" stroke="#9aa3ad" hide />
                <YAxis stroke="#9aa3ad" domain={[0, 100]} unit="%" />
                <Tooltip
                  contentStyle={{ background: "#14181d", border: "1px solid #2a3038" }}
                />
                <Area
                  type="monotone"
                  dataKey="mem"
                  stroke="#4a9eff"
                  fill="rgba(74,158,255,0.2)"
                  name="Memory %"
                />
                <Area
                  type="monotone"
                  dataKey="gpu"
                  stroke="#4ade80"
                  fill="rgba(74,222,128,0.15)"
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
