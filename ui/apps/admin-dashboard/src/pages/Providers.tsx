import { useEffect, useState } from 'react';

import { Badge, Button, Card, PageHeader, Spinner, Table } from '@distensor/ui-kit';

import { useApi } from '../hooks/useApi';

interface ProviderRow {
  id: string;
  email: string;
  name: string;
  is_active: boolean;
  trust_score: number;
  worker_count: number;
}

export function Providers() {
  const api = useApi();
  const [items, setItems] = useState<ProviderRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [actionLoading, setActionLoading] = useState<string | null>(null);

  const fetchProviders = async () => {
    try {
      const res = await api.getAdminProviders({ active_only: false, limit: 200, offset: 0 });
      setItems(res.items as ProviderRow[]);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load providers');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchProviders();
    const interval = window.setInterval(fetchProviders, 10000);
    return () => window.clearInterval(interval);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const toggleProvider = async (providerId: string, isActive: boolean) => {
    setActionLoading(providerId);
    try {
      if (isActive) {
        await api.suspendProvider(providerId);
      } else {
        await api.activateProvider(providerId);
      }
      await fetchProviders();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Action failed');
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
      <PageHeader title="Providers" subtitle="Manage provider accounts and trust." />

      <Card>
        {error && <p className="text-sm text-red-300 mb-4">{error}</p>}
        <Table
          columns={[
            { key: 'email', header: 'Email' },
            { key: 'name', header: 'Name' },
            { key: 'worker_count', header: 'Workers', align: 'right' },
            { key: 'trust_score', header: 'Trust', align: 'right' },
            { key: 'status', header: 'Status' },
            { key: 'actions', header: '' },
          ]}
          data={items}
          rowKey={(row) => row.id}
          renderCell={(row, column) => {
            switch (column.key) {
              case 'worker_count':
                return <span className="font-mono">{row.worker_count}</span>;
              case 'trust_score':
                return <span className="font-mono">{row.trust_score.toFixed(2)}</span>;
              case 'status':
                return (
                  <Badge variant={row.is_active ? 'success' : 'warning'}>
                    {row.is_active ? 'ACTIVE' : 'SUSPENDED'}
                  </Badge>
                );
              case 'actions':
                return (
                  <div className="flex justify-end">
                    <Button
                      size="sm"
                      variant={row.is_active ? 'danger' : 'primary'}
                      disabled={actionLoading === row.id}
                      onClick={() => toggleProvider(row.id, row.is_active)}
                    >
                      {actionLoading === row.id ? '...' : row.is_active ? 'Suspend' : 'Activate'}
                    </Button>
                  </div>
                );
              default:
                return (row as any)[column.key as string];
            }
          }}
          emptyMessage="No providers registered"
        />
      </Card>
    </div>
  );
}
