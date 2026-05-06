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
  runs as runsApi,
  allocations as allocationsApi,
  usage as usageApi,
  ReconnectingSocket,
  type WsMessage,
} from "@distensor/api-client";

import { formatDate, formatFlops } from "../../lib/format";
import { ProgressBar } from "../../components/ProgressBar";

interface ProgressPoint {
  step: number;
  loss: number | null;
  ts: number;
}

export default function RunDetailRoute() {
  const { runId = "" } = useParams();
  const q = useQuery({
    queryKey: ["runs", runId],
    queryFn: () => runsApi.get(runId),
    refetchInterval: 5_000,
  });

  const allocQ = useQuery({
    queryKey: ["allocations", runId],
    queryFn: () => allocationsApi.listForRun(runId),
    enabled: !!runId,
  });

  const usageQ = useQuery({
    queryKey: ["usage", "run", runId],
    queryFn: () => usageApi.forRun(runId),
    enabled: !!runId,
    refetchInterval: 5000,
  });

  const [points, setPoints] = useState<ProgressPoint[]>([]);
  const sockRef = useRef<ReconnectingSocket | null>(null);

  const historyQ = useQuery({
    queryKey: ["runs", runId, "history"],
    queryFn: () => runsApi.history(runId, { max_points: 2000 }),
    enabled: !!runId,
  });

  // Seed the chart from server-side history once on mount / runId change.
  useEffect(() => {
    if (!historyQ.data) return;
    setPoints(
      historyQ.data.points.map((p) => ({
        step: p.step,
        loss: p.loss,
        ts: p.timestamp,
      })),
    );
  }, [historyQ.data, runId]);

  useEffect(() => {
    if (!runId) return;
    sockRef.current = new ReconnectingSocket(
      `/ws/runs/${runId}`,
      (msg: WsMessage) => {
        if (msg.type !== "progress") return;
        const data = (msg.data ?? {}) as Record<string, unknown>;
        const step = typeof data.step === "number" ? data.step : null;
        const loss = typeof data.loss === "number" ? data.loss : null;
        const ts =
          typeof msg.timestamp === "number" ? msg.timestamp : Date.now() / 1000;
        if (step === null) return;
        setPoints((cur) => {
          if (cur.length && step <= cur[cur.length - 1].step) return cur;
          return [...cur, { step, loss, ts }];
        });
      },
    );
    return () => sockRef.current?.close();
  }, [runId]);

  if (q.isLoading) return <div className="loading">Loading…</div>;
  if (q.error)
    return <div className="error">{(q.error as Error).message}</div>;
  if (!q.data) return null;

  const r = q.data;
  const pc = r.parallel_config as Record<string, number> | undefined;
  const workerCount =
    pc && pc.data_parallel && pc.tensor_parallel && pc.pipeline_parallel
      ? pc.data_parallel * pc.tensor_parallel * pc.pipeline_parallel
      : null;

  return (
    <>
      <div className="page-header">
        <div style={{ display: "flex", alignItems: "center" }}>
          <Link to="/runs" className="back">
            ← Runs
          </Link>
          <h1 style={{ margin: 0 }}>
            Run {r.id.slice(0, 8)}
          </h1>
        </div>
        <span className={`badge ${r.status}`}>{r.status}</span>
      </div>

      <div className="cards">
        <div className="card metric">
          <div className="label">Step</div>
          <div className="value">
            {r.current_step.toLocaleString()}
            <span
              style={{
                fontSize: 14,
                color: "var(--text-faint)",
                fontWeight: 400,
              }}
            >
              {" "}
              / {r.total_steps ? r.total_steps.toLocaleString() : "—"}
            </span>
          </div>
        </div>
        <div className="card metric">
          <div className="label">Progress</div>
          <div className="value">{(r.progress * 100).toFixed(1)}%</div>
          <div className="sub" style={{ marginTop: 6 }}>
            <ProgressBar value={r.progress} status={r.status} />
          </div>
        </div>
        <div className="card metric">
          <div className="label">Compute consumed</div>
          <div className="value">
            {usageQ.data ? formatFlops(usageQ.data.total_flops) : "—"}
          </div>
        </div>
        <div className="card metric">
          <div className="label">Started</div>
          <div className="value" style={{ fontSize: 14 }}>
            {formatDate(r.started_at)}
          </div>
        </div>
        {pc && (
          <div className="card metric">
            <div className="label">Parallelism</div>
            <div
              className="value"
              style={{ fontSize: 14, fontFamily: "var(--font-mono)" }}
            >
              DP:{pc.data_parallel ?? "—"} TP:{pc.tensor_parallel ?? "—"} PP:
              {pc.pipeline_parallel ?? "—"}
            </div>
            {workerCount && (
              <div className="sub">{workerCount} workers</div>
            )}
          </div>
        )}
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <h2>
          Loss curve
          {points.length > 0 && (
            <span
              className="status-dot live"
              style={{ marginLeft: 8, verticalAlign: "middle" }}
            />
          )}
        </h2>
        {points.length === 0 && (
          <div className="empty">
            Waiting for first progress event from the trainer…
          </div>
        )}
        {points.length > 0 && (
          <div style={{ height: 320 }}>
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={points}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="var(--border)"
                  strokeOpacity={0.5}
                />
                <XAxis
                  dataKey="step"
                  stroke="var(--text-faint)"
                  fontSize={10}
                  fontFamily="var(--font-mono)"
                  tickLine={false}
                />
                <YAxis
                  stroke="var(--text-faint)"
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
                  dataKey="loss"
                  stroke="var(--accent)"
                  fill="var(--accent-dim)"
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {allocQ.data && allocQ.data.items.length > 0 && (
        <div className="card">
          <h2>Allocated workers</h2>
          <table>
            <thead>
              <tr>
                <th>Node</th>
                <th>Endpoint</th>
                <th>Role</th>
                <th>Rank (DP, TP, PP)</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {allocQ.data.items.map((a) => (
                <tr key={a.id}>
                  <td>
                    <span className="kbd">{a.node_id.slice(0, 12)}</span>
                  </td>
                  <td style={{ color: "var(--text-faint)" }}>
                    {a.endpoint}
                  </td>
                  <td>{a.role}</td>
                  <td style={{ fontFamily: "var(--font-mono)" }}>
                    ({a.dp_rank}, {a.tp_rank}, {a.pp_rank})
                  </td>
                  <td>
                    <span className={`badge ${a.status}`}>{a.status}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {r.error_message && (
        <div
          className="card"
          style={{ marginTop: 16, borderColor: "var(--status-error)" }}
        >
          <h2>Error</h2>
          <div className="code">{r.error_message}</div>
        </div>
      )}
    </>
  );
}
