import { Card, Table } from '@distensor/ui-kit';

export function Workers() {
  return (
    <div>
      <div className="mb-6 flex items-center justify-between">
        <h1 className="text-2xl font-bold text-white">Workers</h1>
      </div>

      <Card className="bg-gray-800 border-gray-700">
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
          data={[]}
          emptyMessage="No workers registered"
        />
      </Card>
    </div>
  );
}
