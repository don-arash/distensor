import { useEffect, useRef } from "react";
import type { RunResponse, WorkerResponse } from "@distensor/api-client";

export interface FeedEvent {
  id: string;
  ts: number;
  kind: "run-new" | "run-status" | "worker-new" | "worker-status" | "worker-offline";
  entity: { kind: "run" | "worker"; id: string };
  text: string;
}

interface ActivityFeedProps {
  runs: RunResponse[];
  workers: WorkerResponse[];
  onSelect: (kind: "run" | "worker", id: string) => void;
}

function fmtTime(ts: number): string {
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function useActivityEvents(
  runs: RunResponse[],
  workers: WorkerResponse[],
): FeedEvent[] {
  const eventsRef = useRef<FeedEvent[]>([]);
  const prevRunsRef = useRef<Map<string, RunResponse>>(new Map());
  const prevWorkersRef = useRef<Map<string, WorkerResponse>>(new Map());
  const initializedRef = useRef(false);

  useEffect(() => {
    const prevRuns = prevRunsRef.current;
    const prevWorkers = prevWorkersRef.current;
    const now = Date.now() / 1000;
    const events = eventsRef.current;
    const isInit = !initializedRef.current;

    if (!isInit) {
      runs.forEach((r) => {
        const prev = prevRuns.get(r.id);
        if (!prev) {
          events.unshift({
            id: `rn-${r.id}-${now}`,
            ts: now,
            kind: "run-new",
            entity: { kind: "run", id: r.id },
            text: `run ${r.id.slice(0, 8)} appeared (${r.status})`,
          });
        } else if (prev.status !== r.status) {
          events.unshift({
            id: `rs-${r.id}-${now}`,
            ts: now,
            kind: "run-status",
            entity: { kind: "run", id: r.id },
            text: `run ${r.id.slice(0, 8)} → ${r.status}`,
          });
        }
      });
      workers.forEach((w) => {
        const prev = prevWorkers.get(w.node_id);
        if (!prev) {
          events.unshift({
            id: `wn-${w.node_id}-${now}`,
            ts: now,
            kind: "worker-new",
            entity: { kind: "worker", id: w.node_id },
            text: `worker ${w.gpu_type} joined`,
          });
        } else if (prev.is_alive && !w.is_alive) {
          events.unshift({
            id: `wo-${w.node_id}-${now}`,
            ts: now,
            kind: "worker-offline",
            entity: { kind: "worker", id: w.node_id },
            text: `worker ${w.gpu_type} went offline`,
          });
        } else if (prev.status !== w.status) {
          events.unshift({
            id: `ws-${w.node_id}-${now}`,
            ts: now,
            kind: "worker-status",
            entity: { kind: "worker", id: w.node_id },
            text: `${w.gpu_type} → ${w.status}`,
          });
        }
      });
      if (events.length > 40) events.length = 40;
    }

    prevRunsRef.current = new Map(runs.map((r) => [r.id, r]));
    prevWorkersRef.current = new Map(workers.map((w) => [w.node_id, w]));
    initializedRef.current = true;
  }, [runs, workers]);

  return eventsRef.current;
}

export default function ActivityFeed({ runs, workers, onSelect }: ActivityFeedProps) {
  const events = useActivityEvents(runs, workers);

  return (
    <div className="activity-feed">
      <div className="feed-head">
        <span className="feed-title">[ activity ]</span>
        <span className="feed-sub">live · last {events.length}</span>
      </div>
      <div className="feed-body">
        {events.length === 0 && (
          <div className="feed-empty">no events yet · watching for changes…</div>
        )}
        {events.map((e) => (
          <button
            key={e.id}
            type="button"
            className={`feed-row kind-${e.kind}`}
            onClick={() => onSelect(e.entity.kind, e.entity.id)}
          >
            <span className="feed-time">{fmtTime(e.ts)}</span>
            <span className="feed-dot" />
            <span className="feed-text">{e.text}</span>
          </button>
        ))}
      </div>
    </div>
  );
}
