import { useEffect, useState } from 'react';

import { Badge, Button, Card, PageHeader, Spinner, Table } from '@distensor/ui-kit';

import { useApi } from '../hooks/useApi';

interface AdminWorkerRow {
  id: string;
  node_id: string;
  provider_email: string;
  gpu_type: string;
  compute_backend: string;
  region: string;
  status: string;
  trust_score: number;
  is_active: boolean;
}

export function Workers() {
  const api = useApi();
  const [items, setItems] = useState<AdminWorkerRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [actionLoading, setActionLoading] = useState<string | null>(null);

  const fetchWorkers = async () => {
    try {
      const res = await api.getAdminWorkers({ active_only: false, limit: 500, offset: 0 });
      setItems(res.items as AdminWorkerRow[]);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load workers');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchWorkers();
    const interval = window.setInterval(fetchWorkers, 10000);
    return () => window.clearInterval(interval);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const revoke = async (nodeId: string) => {
    if (!confirm(`Revoke worker ${nodeId}? This disables it in the registry.`)) return;
    setActionLoading(nodeId);
    try {
      await api.revokeWorker(nodeId);
      await fetchWorkers();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to revoke worker');
    } finally {
      setActionLoading(null);
    }
  };

  const bumpTrust = async (nodeId: string, delta: number) => {
    setActionLoading(nodeId);
    try {
      await api.updateWorkerTrustScore(nodeId, delta);
      await fetchWorkers();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update trust score');
    } finally {
      setActionLoading(null);
    }
  };

  if (loading && items.length === 0) {
    return (
      <div className="flex items-center justify-center py-16">
        <Spinner size="lg" />
      </div>
    );
  }

  return (
    <div>
      <PageHeader title="Workers" subtitle="Inspect worker health and capacity." />

      <Card>
        {error && <p className="text-sm text-red-300 mb-4">{error}</p>}
        <Table
          columns={[
            { key: 'node_id', header: 'Node ID' },
            { key: 'provider', header: 'Provider' },
            { key: 'gpu_type', header: 'GPU' },
            { key: 'compute_backend', header: 'Backend' },
            { key: 'region', header: 'Region' },
            { key: 'status', header: 'Status' },
            { key: 'trust_score', header: 'Trust' },
            { key: 'actions', header: '' },
          ]}
          data={items}
          rowKey={(row) => row.id}
          renderCell={(row, column) => {
            switch (column.key) {
              case 'provider':
                return <span className="text-white/80">{row.provider_email}</span>;
              case 'status':
                return (
                  <Badge variant={row.is_active ? 'info' : 'warning'}>
                    {(row.status || 'unknown').toUpperCase()}
                  </Badge>
                );
              case 'trust_score':
                return <span className="font-mono">{row.trust_score.toFixed(2)}</span>;
              case 'actions':
                return (
                  <div className="flex justify-end gap-2">
                    <Button
                      size="sm"
                      variant="ghost"
                      disabled={actionLoading === row.node_id}
                      onClick={() => bumpTrust(row.node_id, +0.05)}
                    >
                      +Trust
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      disabled={actionLoading === row.node_id}
                      onClick={() => bumpTrust(row.node_id, -0.05)}
                    >
                      -Trust
                    </Button>
                    <Button
                      size="sm"
                      variant="danger"
                      disabled={actionLoading === row.node_id}
                      onClick={() => revoke(row.node_id)}
                    >
                      Revoke
                    </Button>
                  </div>
                );
              default:
                return (row as any)[column.key as string];
            }
          }}
          emptyMessage="No workers registered"
        />
      </Card>
    </div>
  );
}
