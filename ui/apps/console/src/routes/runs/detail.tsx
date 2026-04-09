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
import { runs as runsApi, ReconnectingSocket, type WsMessage } from "@distensor/api-client";

import { formatDate } from "../../lib/format";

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

  // Live progress points pushed via /ws/runs/{id}
  const [points, setPoints] = useState<ProgressPoint[]>([]);
  const sockRef = useRef<ReconnectingSocket | null>(null);

  useEffect(() => {
    if (!runId) return;
    sockRef.current = new ReconnectingSocket(
      `/ws/runs/${runId}`,
      (msg: WsMessage) => {
        if (msg.type !== "progress") return;
        const data = (msg.data ?? {}) as Record<string, unknown>;
        const step = typeof data.step === "number" ? data.step : null;
        const loss = typeof data.loss === "number" ? data.loss : null;
        const ts = typeof msg.timestamp === "number" ? msg.timestamp : Date.now() / 1000;
        if (step === null) return;
        setPoints((cur) => {
          const next = [...cur, { step, loss, ts }];
          if (next.length > 500) next.shift();
          return next;
        });
      },
    );
    return () => sockRef.current?.close();
  }, [runId]);

  if (q.isLoading) return <div>Loading…</div>;
  if (q.error) return <div className="error">{(q.error as Error).message}</div>;
  if (!q.data) return null;

  const r = q.data;

  return (
    <>
      <h1>Run {r.id.slice(0, 8)}…</h1>

      <div className="cards">
        <div className="card metric">
          <div className="label">Status</div>
          <div className="value"><span className={`badge ${r.status}`}>{r.status}</span></div>
        </div>
        <div className="card metric">
          <div className="label">Step</div>
          <div className="value">{r.current_step}<span style={{ fontSize: 14, color: "var(--text-dim)" }}> / {r.total_steps || "—"}</span></div>
        </div>
        <div className="card metric">
          <div className="label">Progress</div>
          <div className="value">{(r.progress * 100).toFixed(1)}%</div>
        </div>
        <div className="card metric">
          <div className="label">Started</div>
          <div className="value" style={{ fontSize: 14 }}>{formatDate(r.started_at)}</div>
        </div>
      </div>

      <div className="card">
        <h2>Loss (live)</h2>
        {points.length === 0 && (
          <div style={{ color: "var(--text-dim)", fontSize: 12 }}>
            Waiting for first progress event from the trainer…
          </div>
        )}
        {points.length > 0 && (
          <div style={{ height: 320 }}>
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={points}>
                <CartesianGrid strokeDasharray="3 3" stroke="#2a3038" />
                <XAxis dataKey="step" stroke="#9aa3ad" />
                <YAxis stroke="#9aa3ad" />
                <Tooltip
                  contentStyle={{ background: "#14181d", border: "1px solid #2a3038" }}
                />
                <Area
                  type="monotone"
                  dataKey="loss"
                  stroke="#4a9eff"
                  fill="rgba(74,158,255,0.2)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {r.error_message && (
        <div className="card" style={{ marginTop: 16, borderColor: "var(--error)" }}>
          <h2>Error</h2>
          <div className="code">{r.error_message}</div>
        </div>
      )}
    </>
  );
}
