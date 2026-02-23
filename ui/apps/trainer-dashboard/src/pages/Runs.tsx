import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';

import { Badge, Card, PageHeader, Spinner, Table } from '@distensor/ui-kit';

import { useApi } from '../hooks/useApi';

interface Run {
  id: string;
  status: string;
  current_step: number;
  total_steps: number;
  progress: number;
  created_at: number;
  started_at: number | null;
  completed_at: number | null;
}

const statusColors: Record<string, 'gray' | 'blue' | 'green' | 'red' | 'yellow'> = {
  PENDING: 'gray',
  QUEUED: 'gray',
  RUNNING: 'blue',
  COMPLETED: 'green',
  FAILED: 'red',
  CANCELLED: 'yellow',
};

export function Runs() {
  const api = useApi();
  const [runs, setRuns] = useState<Run[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchRuns = async () => {
      try {
        const data = await api.getRuns({ limit: 50 });
        setRuns(data.items as Run[]);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to fetch runs');
      } finally {
        setLoading(false);
      }
    };

    fetchRuns();
  }, [api]);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-12">
        <Spinner size="lg" />
      </div>
    );
  }

  if (error) {
    return (
      <Card>
        <div className="text-center py-8">
          <p className="text-red-600">{error}</p>
        </div>
      </Card>
    );
  }

  return (
    <div>
      <PageHeader
        title="Training Runs"
        subtitle="Track active and historical training workloads."
      />

      <Card>
        <Table
          columns={[
            { key: 'id', header: 'Run ID', width: '200px' },
            { key: 'status', header: 'Status' },
            { key: 'progress', header: 'Progress' },
            { key: 'created_at', header: 'Created' },
          ]}
          data={runs}
          renderCell={(run, column) => {
            switch (column.key) {
              case 'id':
                return (
                  <Link
                    to={`/runs/${run.id}`}
                    className="text-primary-600 hover:text-primary-700 font-mono text-sm"
                  >
                    {run.id.slice(0, 8)}...
                  </Link>
                );
              case 'status':
                return (
                  <Badge color={statusColors[run.status] || 'gray'}>{run.status}</Badge>
                );
              case 'progress':
                return (
                  <div className="flex items-center gap-2">
                    <div className="w-24 bg-[rgb(var(--dt-muted))] rounded-full h-2">
                      <div
                        className="bg-primary-600 h-2 rounded-full"
                        style={{ width: `${run.progress * 100}%` }}
                      />
                    </div>
                    <span className="text-sm text-[rgb(var(--dt-text-muted))]">
                      {(run.progress * 100).toFixed(0)}%
                    </span>
                  </div>
                );
              case 'created_at':
                return (
                  <span className="text-sm text-[rgb(var(--dt-text-muted))]">
                    {new Date(run.created_at * 1000).toLocaleString()}
                  </span>
                );
              default:
                return null;
            }
          }}
          emptyMessage="No runs yet"
        />
      </Card>
    </div>
  );
}
