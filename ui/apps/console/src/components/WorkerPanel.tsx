import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  workers as workersApi,
  ReconnectingSocket,
  type WorkerMetricsPoint,
  type WsMessage,
  type WorkerResponse,
} from "@distensor/api-client";

import { StatusDot } from "./StatusDot";

interface WorkerPanelProps {
  nodeId: string;
  onClose: () => void;
  initialWorker?: WorkerResponse;
}

export default function WorkerPanel({ nodeId, onClose, initialWorker }: WorkerPanelProps) {
  const workerQ = useQuery({
    queryKey: ["workers", nodeId],
    queryFn: () => workersApi.get(nodeId),
    refetchInterval: 5_000,
    initialData: initialWorker,
  });
  const metricsQ = useQuery({
    queryKey: ["workers", nodeId, "metrics"],
    queryFn: () => workersApi.metrics(nodeId),
  });

  const [points, setPoints] = useState<WorkerMetricsPoint[]>([]);
  const sockRef = useRef<ReconnectingSocket | null>(null);

  useEffect(() => {
    setPoints([]);
    sockRef.current = new ReconnectingSocket(
      `/ws/workers/${nodeId}`,
      (msg: WsMessage) => {
        if (msg.type !== "metrics") return;
        const data = (msg.data ?? {}) as Record<string, unknown>;
        const pt: WorkerMetricsPoint = {
          timestamp:
            typeof msg.timestamp === "number" ? msg.timestamp : Date.now() / 1000,
          gpu_utilization: Number(data.gpu_utilization ?? 0),
          memory_utilization: Number(data.memory_utilization ?? 0),
          memory_allocated_bytes: Number(data.memory_allocated_bytes ?? 0),
          cpu_utilization: Number(data.cpu_utilization ?? 0),
        };
        setPoints((cur) => {
          const next = [...cur, pt];
          if (next.length > 60) next.shift();
          return next;
        });
      },
    );
    return () => sockRef.current?.close();
  }, [nodeId]);

  useEffect(() => {
    if (metricsQ.data && points.length === 0 && metricsQ.data.points.length > 0) {
      setPoints(metricsQ.data.points.slice(-60));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [metricsQ.data]);

  const latest = points[points.length - 1];

  const sparkPath = useMemo(() => {
    if (points.length < 2) return { gpu: "", mem: "" };
    const w = 240;
    const h = 48;
    const mk = (key: "gpu_utilization" | "memory_utilization") =>
      points
        .map((p, i) => {
          const x = (i / (points.length - 1)) * w;
          const y = h - Math.max(0, Math.min(1, p[key])) * h;
          return `${i === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`;
        })
        .join(" ");
    return { gpu: mk("gpu_utilization"), mem: mk("memory_utilization") };
  }, [points]);

  const worker = workerQ.data;
  if (!worker) {
    return (
      <div className="side-panel">
        <div className="side-panel-head">
          <span className="side-panel-title">Loading worker…</span>
          <button type="button" className="side-panel-close" onClick={onClose}>×</button>
        </div>
      </div>
    );
  }

  return (
    <div className="side-panel">
      <div className="side-panel-head">
        <div>
          <div className="side-panel-kicker">WORKER</div>
          <div className="side-panel-title">
            {worker.gpu_type}
            <span className={`badge ${worker.status}`} style={{ marginLeft: 8 }}>
              {worker.status}
            </span>
            <StatusDot alive={worker.is_alive} />
          </div>
        </div>
        <button type="button" className="side-panel-close" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>

      <div className="side-panel-body">
        <div className="panel-row">
          <span className="panel-label">Node</span>
          <span className="panel-value mono">{worker.node_id.slice(0, 16)}</span>
        </div>
        <div className="panel-row">
          <span className="panel-label">Backend</span>
          <span className="panel-value mono">{worker.compute_backend}</span>
        </div>
        <div className="panel-row">
          <span className="panel-label">Memory</span>
          <span className="panel-value mono">{worker.gpu_memory_gb.toFixed(1)} GB</span>
        </div>
        <div className="panel-row">
          <span className="panel-label">Region</span>
          <span className="panel-value mono">{worker.region}</span>
        </div>
        <div className="panel-row">
          <span className="panel-label">Trust</span>
          <span className="panel-value mono">{worker.trust_score.toFixed(2)}</span>
        </div>

        <div className="panel-sparkline">
          <div className="panel-label spark-label">
            GPU {latest ? `${(latest.gpu_utilization * 100).toFixed(0)}%` : "—"}
            {points.length > 0 && <span className="status-dot live" />}
          </div>
          {sparkPath.gpu ? (
            <svg viewBox="0 0 240 48" preserveAspectRatio="none" className="spark-svg">
              <path d={sparkPath.gpu} />
            </svg>
          ) : (
            <div className="panel-empty">awaiting heartbeat…</div>
          )}
        </div>

        <div className="panel-sparkline">
          <div className="panel-label spark-label">
            Memory {latest ? `${(latest.memory_utilization * 100).toFixed(0)}%` : "—"}
          </div>
          {sparkPath.mem ? (
            <svg viewBox="0 0 240 48" preserveAspectRatio="none" className="spark-svg">
              <path d={sparkPath.mem} className="spark-alt" />
            </svg>
          ) : (
            <div className="panel-empty">awaiting heartbeat…</div>
          )}
        </div>

        <div className="panel-actions">
          <Link to={`/workers/${nodeId}`} className="panel-btn primary">
            Open full page →
          </Link>
        </div>
      </div>
    </div>
  );
}
