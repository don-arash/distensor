import { useEffect, useState } from 'react';
import { useParams } from 'react-router-dom';

import { Badge, Button, Card, PageHeader, Progress, Spinner } from '@distensor/ui-kit';

import { useApi } from '../hooks/useApi';
import { useWebSocket } from '../hooks/useWebSocket';

interface Run {
  id: string;
  status: string;
  current_step: number;
  total_steps: number;
  progress: number;
  error_message: string;
  checkpoint_uri: string | null;
  logs_uri: string | null;
  parallel_config: Record<string, unknown>;
  created_at: number;
  started_at: number | null;
  completed_at: number | null;
  metadata: Record<string, unknown>;
}

interface Allocation {
  id: string;
  worker_id: string;
  node_id: string;
  endpoint: string;
  status: string;
  dp_rank: number;
  tp_rank: number;
  pp_rank: number;
}

const statusColors: Record<string, 'gray' | 'blue' | 'green' | 'red' | 'yellow'> = {
  PENDING: 'gray',
  QUEUED: 'gray',
  RUNNING: 'blue',
  COMPLETED: 'green',
  FAILED: 'red',
  CANCELLED: 'yellow',
};

export function RunDetail() {
  const { runId } = useParams<{ runId: string }>();
  const api = useApi();
  const [run, setRun] = useState<Run | null>(null);
  const [allocations, setAllocations] = useState<Allocation[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // WebSocket for real-time updates
  useWebSocket(runId!, (event) => {
    if (event.type === 'progress') {
      const step = Number(event.data.step);
      const progress = Number(event.data.progress);
      if (!Number.isFinite(step) || !Number.isFinite(progress)) {
        return;
      }
      setRun((prev) =>
        prev
          ? {
              ...prev,
              current_step: step,
              progress,
            }
          : prev,
      );
    } else if (event.type === 'status_change') {
      const status =
        typeof event.data.new_status === 'string' ? event.data.new_status : 'UNKNOWN';
      const errorMessage =
        typeof event.data.error_message === 'string' ? event.data.error_message : '';
      setRun((prev) =>
        prev
          ? {
              ...prev,
              status,
              error_message: errorMessage,
            }
          : prev,
      );
    }
  });

  useEffect(() => {
    const fetchData = async () => {
      if (!runId) return;

      try {
        const [runData, allocData] = await Promise.all([
          api.getRun(runId),
          api.getRunAllocations(runId),
        ]);
        setRun(runData as Run);
        setAllocations(allocData.items as Allocation[]);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to fetch run');
      } finally {
        setLoading(false);
      }
    };

    fetchData();
  }, [api, runId]);

  const handleCancel = async () => {
    if (!runId) return;
    try {
      await api.cancelRun(runId);
      setRun((prev) => (prev ? { ...prev, status: 'CANCELLED' } : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to cancel run');
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center py-12">
        <Spinner size="lg" />
      </div>
    );
  }

  if (error || !run) {
    return (
      <Card>
        <div className="text-center py-8">
          <p className="text-red-600">{error || 'Run not found'}</p>
        </div>
      </Card>
    );
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title={`Run ${run.id.slice(0, 8)}...`}
        meta={<p className="text-sm font-mono text-[rgb(var(--dt-text-muted))]">{run.id}</p>}
        actions={
          <div className="flex items-center gap-4">
            <Badge color={statusColors[run.status] || 'gray'} size="lg">
              {run.status}
            </Badge>
            {run.status === 'RUNNING' && (
              <Button variant="danger" onClick={handleCancel}>
                Cancel Run
              </Button>
            )}
          </div>
        }
      />

      {/* Progress */}
      <Card>
        <h2 className="text-lg font-semibold mb-4">Progress</h2>
        <Progress value={run.progress * 100} />
        <div className="mt-2 flex justify-between text-sm text-[rgb(var(--dt-text-muted))]">
          <span>
            Step {run.current_step} / {run.total_steps}
          </span>
          <span>{(run.progress * 100).toFixed(1)}%</span>
        </div>
      </Card>

      {/* Details */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <h2 className="text-lg font-semibold mb-4">Details</h2>
          <dl className="space-y-3">
            <div className="flex justify-between">
              <dt className="text-[rgb(var(--dt-text-muted))]">Created</dt>
              <dd>{new Date(run.created_at * 1000).toLocaleString()}</dd>
            </div>
            {run.started_at && (
              <div className="flex justify-between">
                <dt className="text-[rgb(var(--dt-text-muted))]">Started</dt>
                <dd>{new Date(run.started_at * 1000).toLocaleString()}</dd>
              </div>
            )}
            {run.completed_at && (
              <div className="flex justify-between">
                <dt className="text-[rgb(var(--dt-text-muted))]">Completed</dt>
                <dd>{new Date(run.completed_at * 1000).toLocaleString()}</dd>
              </div>
            )}
            {run.checkpoint_uri && (
              <div className="flex justify-between">
                <dt className="text-[rgb(var(--dt-text-muted))]">Checkpoint</dt>
                <dd className="font-mono text-sm truncate max-w-xs">{run.checkpoint_uri}</dd>
              </div>
            )}
          </dl>
        </Card>

        <Card>
          <h2 className="text-lg font-semibold mb-4">Workers ({allocations.length})</h2>
          {allocations.length > 0 ? (
            <ul className="space-y-2">
              {allocations.map((alloc) => (
                <li
                  key={alloc.id}
                  className="flex items-center justify-between p-2 bg-[rgb(var(--dt-muted))] rounded"
                >
                  <span className="font-mono text-sm">{alloc.node_id.slice(0, 12)}...</span>
                  <span className="text-xs text-[rgb(var(--dt-text-muted))]">
                    DP:{alloc.dp_rank} TP:{alloc.tp_rank} PP:{alloc.pp_rank}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-[rgb(var(--dt-text-muted))]">No workers allocated</p>
          )}
        </Card>
      </div>

      {/* Error message */}
      {run.error_message && (
        <Card>
          <h2 className="text-lg font-semibold mb-4 text-red-600">Error</h2>
          <pre className="bg-red-50 p-4 rounded text-sm text-red-800 overflow-auto">
            {run.error_message}
          </pre>
        </Card>
      )}
    </div>
  );
}
