import { Card, Table } from '@distensor/ui-kit';

export function Providers() {
  return (
    <div>
      <div className="mb-6 flex items-center justify-between">
        <h1 className="text-2xl font-bold text-white">Providers</h1>
      </div>

      <Card className="bg-gray-800 border-gray-700">
        <Table
          columns={[
            { key: 'email', header: 'Email' },
            { key: 'name', header: 'Name' },
            { key: 'workers', header: 'Workers' },
            { key: 'trust_score', header: 'Trust Score' },
            { key: 'status', header: 'Status' },
            { key: 'actions', header: '' },
          ]}
          data={[]}
          emptyMessage="No providers registered"
        />
      </Card>
    </div>
  );
}
