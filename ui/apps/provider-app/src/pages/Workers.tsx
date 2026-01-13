import { Badge, Card, Table } from '@distensor/ui-kit';

export function Workers() {
  return (
    <div>
      <div className="mb-6 flex items-center justify-between">
        <h1 className="text-2xl font-bold text-gray-900">My Workers</h1>
      </div>

      <Card>
        <Table
          columns={[
            { key: 'node_id', header: 'Node ID' },
            { key: 'gpu_type', header: 'GPU' },
            { key: 'compute_backend', header: 'Backend' },
            { key: 'region', header: 'Region' },
            { key: 'status', header: 'Status' },
          ]}
          data={[]}
          emptyMessage="No workers registered. Start a daemon to register workers."
        />
      </Card>

      <div className="mt-6">
        <Card>
          <h2 className="text-lg font-semibold mb-4">Add a Worker</h2>
          <p className="text-gray-600 mb-4">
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
