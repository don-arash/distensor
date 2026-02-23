import { useEffect, useState } from 'react';

import { Badge, Card, PageHeader, Spinner, Table } from '@distensor/ui-kit';

import { useApi } from '../hooks/useApi';

interface WorkerRow {
  id: string;
  node_id: string;
  gpu_type: string;
  gpu_memory_gb: number;
  compute_backend: string;
  region: string;
  status: string;
  trust_score: number;
  is_alive: boolean;
  distensor_version: string;
}

export function Workers() {
  const api = useApi();
  const [items, setItems] = useState<WorkerRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchWorkers = async () => {
      try {
        const res = await api.getWorkers();
        setItems(res.items as WorkerRow[]);
        setError(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load workers');
      } finally {
        setLoading(false);
      }
    };

    fetchWorkers();
    const interval = window.setInterval(fetchWorkers, 10000);
    return () => window.clearInterval(interval);
  }, [api]);

  if (loading && items.length === 0) {
    return (
      <div className="flex items-center justify-center py-16">
        <Spinner size="lg" />
      </div>
    );
  }

  return (
    <div>
      <PageHeader title="My Workers" subtitle="Register and monitor your worker nodes." />

      <Card>
        {error && <p className="text-sm text-red-300 mb-4">{error}</p>}
        <Table
          columns={[
            { key: 'node_id', header: 'Node ID', width: '220px' },
            { key: 'gpu', header: 'GPU' },
            { key: 'compute_backend', header: 'Backend' },
            { key: 'region', header: 'Region' },
            { key: 'status', header: 'Status' },
            { key: 'trust_score', header: 'Trust', align: 'right' },
          ]}
          data={items}
          rowKey={(row) => row.id}
          renderCell={(row, column) => {
            switch (column.key) {
              case 'gpu':
                return (
                  <div className="flex flex-col">
                    <span className="text-white">{row.gpu_type}</span>
                    <span className="text-xs text-white/50 font-mono">
                      {row.gpu_memory_gb.toFixed(1)} GB • v{row.distensor_version || 'unknown'}
                    </span>
                  </div>
                );
              case 'status':
                return (
                  <Badge variant={row.is_alive ? 'info' : 'warning'}>
                    {(row.status || (row.is_alive ? 'online' : 'offline')).toUpperCase()}
                  </Badge>
                );
              case 'trust_score':
                return <span className="font-mono">{row.trust_score.toFixed(2)}</span>;
              default:
                return (row as any)[column.key as string];
            }
          }}
          emptyMessage="No workers registered. Start a daemon to register workers."
        />
      </Card>

      <div className="mt-6">
        <Card>
          <h2 className="text-lg font-semibold mb-4">Add a Worker</h2>
          <p className="text-white/60 mb-4">
            Run the disTensor daemon on your machine to contribute compute resources.
          </p>
          <code className="block bg-gray-900 text-green-400 p-3 rounded text-sm">
            distensor-node-daemon --api-key YOUR_API_KEY
          </code>
        </Card>
      </div>
    </div>
  );
}
