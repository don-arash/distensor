import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  runs as runsApi,
  allocations as allocationsApi,
  ReconnectingSocket,
  type WsMessage,
  type RunResponse,
} from "@distensor/api-client";

import { ProgressBar } from "./ProgressBar";

interface Point {
  step: number;
  loss: number | null;
}

interface RunPanelProps {
  runId: string;
  onClose: () => void;
  onStep: () => void;
  initialRun?: RunResponse;
}

/**
 * Docked panel showing live run stats. Subscribes to /ws/runs/:id.
 */
export default function RunPanel({ runId, onClose, onStep, initialRun }: RunPanelProps) {
  const runQ = useQuery({
    queryKey: ["runs", runId],
    queryFn: () => runsApi.get(runId),
    refetchInterval: 5_000,
    initialData: initialRun,
  });
  const allocQ = useQuery({
    queryKey: ["allocations", runId],
    queryFn: () => allocationsApi.listForRun(runId),
  });

  const [points, setPoints] = useState<Point[]>([]);
  const sockRef = useRef<ReconnectingSocket | null>(null);

  useEffect(() => {
    setPoints([]);
    sockRef.current = new ReconnectingSocket(
      `/ws/runs/${runId}`,
      (msg: WsMessage) => {
        if (msg.type !== "progress") return;
        const data = (msg.data ?? {}) as Record<string, unknown>;
        const step = typeof data.step === "number" ? data.step : null;
        const loss = typeof data.loss === "number" ? data.loss : null;
        if (step === null) return;
        onStep();
        setPoints((cur) => {
          const next = [...cur, { step, loss }];
          if (next.length > 100) next.shift();
          return next;
        });
      },
    );
    return () => sockRef.current?.close();
  }, [runId, onStep]);

  const run = runQ.data;
  const pc = run?.parallel_config as Record<string, number> | undefined;

  const sparkPath = useMemo(() => {
    const losses = points.map((p) => p.loss).filter((v): v is number => v !== null);
    if (losses.length < 2) return "";
    const min = Math.min(...losses);
    const max = Math.max(...losses);
    const range = max - min || 1;
    const w = 240;
    const h = 48;
    return losses
      .map((v, i) => {
        const x = (i / (losses.length - 1)) * w;
        const y = h - ((v - min) / range) * h;
        return `${i === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(" ");
  }, [points]);

  if (!run) {
    return (
      <div className="side-panel">
        <div className="side-panel-head">
          <span className="side-panel-title">Loading run…</span>
          <button type="button" className="side-panel-close" onClick={onClose}>×</button>
        </div>
      </div>
    );
  }

  const latestLoss = points[points.length - 1]?.loss ?? null;

  return (
    <div className="side-panel">
      <div className="side-panel-head">
        <div>
          <div className="side-panel-kicker">RUN</div>
          <div className="side-panel-title">
            <code>{run.id.slice(0, 12)}</code>
            <span className={`badge ${run.status}`} style={{ marginLeft: 8 }}>
              {run.status}
            </span>
          </div>
        </div>
        <button type="button" className="side-panel-close" onClick={onClose} aria-label="Close">
          ×
        </button>
      </div>

      <div className="side-panel-body">
        <div className="panel-row">
          <span className="panel-label">Step</span>
          <span className="panel-value mono">
            {run.current_step.toLocaleString()}
            <span className="muted">
              {" "}/ {run.total_steps ? run.total_steps.toLocaleString() : "—"}
            </span>
          </span>
        </div>

        <ProgressBar value={run.progress} status={run.status} />

        <div className="panel-row">
          <span className="panel-label">Progress</span>
          <span className="panel-value mono">{(run.progress * 100).toFixed(1)}%</span>
        </div>

        {latestLoss !== null && (
          <div className="panel-row">
            <span className="panel-label">Loss</span>
            <span className="panel-value mono accent">{latestLoss.toFixed(4)}</span>
          </div>
        )}

        <div className="panel-sparkline">
          <div className="panel-label spark-label">
            loss · last {points.length} steps
            {points.length > 0 && <span className="status-dot live" />}
          </div>
          {sparkPath ? (
            <svg viewBox="0 0 240 48" preserveAspectRatio="none" className="spark-svg">
              <path d={sparkPath} />
            </svg>
          ) : (
            <div className="panel-empty">waiting for progress…</div>
          )}
        </div>

        {pc && (
          <div className="panel-row">
            <span className="panel-label">Topology</span>
            <span className="panel-value mono">
              DP:{pc.data_parallel ?? "—"} · TP:{pc.tensor_parallel ?? "—"} · PP:
              {pc.pipeline_parallel ?? "—"}
            </span>
          </div>
        )}

        {allocQ.data && (
          <div className="panel-row">
            <span className="panel-label">Workers</span>
            <span className="panel-value mono">{allocQ.data.items.length}</span>
          </div>
        )}

        <div className="panel-actions">
          <Link to={`/runs/${runId}`} className="panel-btn primary">
            Open full page →
          </Link>
        </div>
      </div>
    </div>
  );
}
