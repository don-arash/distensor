import { useEffect, useState } from 'react';

import { Card, PageHeader, Spinner } from '@distensor/ui-kit';

import { useApi } from '../hooks/useApi';

export function Overview() {
  const api = useApi();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [providersTotal, setProvidersTotal] = useState<number>(0);
  const [workersTotal, setWorkersTotal] = useState<number>(0);
  const [runningRuns, setRunningRuns] = useState<number>(0);

  useEffect(() => {
    let mounted = true;

    const fetchData = async () => {
      try {
        const [providersRes, workersRes, runsRes] = await Promise.allSettled([
          api.getAdminProviders({ active_only: true, limit: 1, offset: 0 }),
          api.getAdminWorkers({ active_only: true, limit: 1, offset: 0 }),
          api.getRuns({ status: ['RUNNING'], limit: 1, offset: 0 }),
        ]);

        if (!mounted) return;

        if (providersRes.status === 'fulfilled') {
          setProvidersTotal(providersRes.value.total);
        }

        if (workersRes.status === 'fulfilled') {
          setWorkersTotal(workersRes.value.total);
        }

        if (runsRes.status === 'fulfilled') {
          setRunningRuns(runsRes.value.total);
        } else {
          // If the key is admin-only and not user-scoped, runs may be forbidden.
          setRunningRuns(0);
        }

        setError(null);
      } catch (err) {
        if (!mounted) return;
        setError(err instanceof Error ? err.message : 'Failed to load overview');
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
        title="Admin Overview"
        subtitle="Platform-wide visibility for providers, workers, and jobs."
      />

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <Card>
          <h3 className="text-white/60 text-sm font-medium">Total Providers</h3>
          <p className="mt-2 text-3xl font-semibold text-white">{providersTotal}</p>
        </Card>

        <Card>
          <h3 className="text-white/60 text-sm font-medium">Active Workers</h3>
          <p className="mt-2 text-3xl font-semibold text-white">{workersTotal}</p>
        </Card>

        <Card>
          <h3 className="text-white/60 text-sm font-medium">Running Runs</h3>
          <p className="mt-2 text-3xl font-semibold text-white">{runningRuns}</p>
        </Card>
      </div>

      <div className="mt-8">
        <Card>
          <h2 className="text-lg font-semibold text-white mb-2">System Status</h2>
          {error ? (
            <p className="text-sm text-red-300">{error}</p>
          ) : (
            <p className="text-sm text-white/60">
              Connected. Overview refreshes every 10 seconds.
            </p>
          )}
        </Card>
      </div>
    </div>
  );
}
