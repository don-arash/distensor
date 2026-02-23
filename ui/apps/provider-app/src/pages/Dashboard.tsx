import { useEffect, useState } from 'react';

import { Card, PageHeader, Spinner } from '@distensor/ui-kit';

import { formatBytes, formatDuration } from '@distensor/shared';

import { useApi } from '../hooks/useApi';

interface ProviderUsage {
  provider_id: string;
  total_duration_seconds: number;
  total_steps: number;
  total_bytes_transferred: number;
  run_count: number;
  worker_count: number;
}

export function Dashboard() {
  const api = useApi();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [usage, setUsage] = useState<ProviderUsage | null>(null);
  const [workersTotal, setWorkersTotal] = useState<number>(0);
  const [workersActive, setWorkersActive] = useState<number>(0);

  useEffect(() => {
    let mounted = true;

    const fetchData = async () => {
      try {
        const [usageRes, workersRes] = await Promise.allSettled([
          api.getProviderUsage(),
          api.getWorkers(),
        ]);

        if (!mounted) return;

        if (usageRes.status === 'fulfilled') {
          setUsage(usageRes.value as ProviderUsage);
        }

        if (workersRes.status === 'fulfilled') {
          const items = (workersRes.value.items || []) as Array<{ is_alive?: boolean; status?: string }>;
          setWorkersTotal(workersRes.value.total || items.length);
          setWorkersActive(
            items.filter((w) => w.is_alive || ['ONLINE', 'BUSY', 'READY'].includes((w.status || '').toUpperCase()))
              .length,
          );
        }

        setError(null);
      } catch (err) {
        if (!mounted) return;
        setError(err instanceof Error ? err.message : 'Failed to load provider dashboard');
      } finally {
        if (mounted) setLoading(false);
      }
    };

    fetchData();
    const interval = window.setInterval(fetchData, 10000);
    return () => {
      mounted = false;
      window.clearInterval(interval);
    };
  }, [api]);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-16">
        <Spinner size="lg" />
      </div>
    );
  }

  return (
    <div>
      <PageHeader
        title="Provider Dashboard"
        subtitle="Live snapshot of your compute supply and earnings."
      />

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <Card>
          <h3 className="text-white/60 text-sm font-medium">Active Workers</h3>
          <p className="mt-2 text-3xl font-semibold text-white">{workersActive}</p>
          <p className="text-xs text-white/40 mt-1">{workersTotal} total</p>
        </Card>

        <Card>
          <h3 className="text-white/60 text-sm font-medium">Runs (30d)</h3>
          <p className="mt-2 text-3xl font-semibold text-white">{usage?.run_count ?? 0}</p>
          <p className="text-xs text-white/40 mt-1">Across your fleet</p>
        </Card>

        <Card>
          <h3 className="text-white/60 text-sm font-medium">Compute Time (30d)</h3>
          <p className="mt-2 text-3xl font-semibold text-primary-300">
            {formatDuration(usage?.total_duration_seconds ?? 0)}
          </p>
          <p className="text-xs text-white/40 mt-1">
            {formatBytes(usage?.total_bytes_transferred ?? 0)} transferred
          </p>
        </Card>
      </div>

      <div className="mt-8">
        <Card>
          <h2 className="text-lg font-semibold mb-3 text-white">Quick Setup</h2>
          {error && <p className="text-sm text-red-300 mb-4">{error}</p>}
          <div className="space-y-4">
            <div className="p-4 bg-[rgb(var(--dt-muted))] rounded-lg">
              <h3 className="font-medium mb-2">1. Install disTensor</h3>
              <code className="block bg-gray-900 text-green-400 p-3 rounded text-sm">
                pip install distensor[worker]
              </code>
            </div>
            <div className="p-4 bg-[rgb(var(--dt-muted))] rounded-lg">
              <h3 className="font-medium mb-2">2. Start the daemon</h3>
              <code className="block bg-gray-900 text-green-400 p-3 rounded text-sm">
                distensor-node-daemon --api-key YOUR_API_KEY
              </code>
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
}
