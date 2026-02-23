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

export function Earnings() {
  const api = useApi();
  const [usage, setUsage] = useState<ProviderUsage | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchUsage = async () => {
      try {
        const res = (await api.getProviderUsage()) as ProviderUsage;
        setUsage(res);
        setError(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load usage');
      } finally {
        setLoading(false);
      }
    };

    fetchUsage();
    const interval = window.setInterval(fetchUsage, 30000);
    return () => window.clearInterval(interval);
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
        title="Earnings"
        subtitle="Track usage across your worker fleet (last 30 days)."
      />

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-8">
        <Card>
          <h3 className="text-white/60 text-sm font-medium">Total Compute Time</h3>
          <p className="mt-2 text-3xl font-semibold text-white">
            {formatDuration(usage?.total_duration_seconds ?? 0)}
          </p>
        </Card>

        <Card>
          <h3 className="text-white/60 text-sm font-medium">Steps Processed</h3>
          <p className="mt-2 text-3xl font-semibold text-white">{usage?.total_steps ?? 0}</p>
        </Card>

        <Card>
          <h3 className="text-white/60 text-sm font-medium">Data Transferred</h3>
          <p className="mt-2 text-3xl font-semibold text-primary-300">
            {formatBytes(usage?.total_bytes_transferred ?? 0)}
          </p>
        </Card>
      </div>

      <Card>
        <h2 className="text-lg font-semibold mb-4">Usage History</h2>
        {error ? (
          <p className="text-sm text-red-300">{error}</p>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="glass-panel rounded-xl p-4">
              <p className="text-xs text-white/50 uppercase tracking-wider">Runs</p>
              <p className="text-2xl font-bold text-white mt-1">{usage?.run_count ?? 0}</p>
            </div>
            <div className="glass-panel rounded-xl p-4">
              <p className="text-xs text-white/50 uppercase tracking-wider">Workers</p>
              <p className="text-2xl font-bold text-white mt-1">{usage?.worker_count ?? 0}</p>
            </div>
            <div className="glass-panel rounded-xl p-4">
              <p className="text-xs text-white/50 uppercase tracking-wider">Provider</p>
              <p className="text-xs font-mono text-white/70 mt-2 break-all">{usage?.provider_id}</p>
            </div>
          </div>
        )}
      </Card>
    </div>
  );
}
