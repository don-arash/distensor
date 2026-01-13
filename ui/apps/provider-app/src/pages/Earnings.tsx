import { Card } from '@distensor/ui-kit';

export function Earnings() {
  return (
    <div>
      <h1 className="text-2xl font-bold text-gray-900 mb-6">Earnings</h1>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-8">
        <Card>
          <h3 className="text-gray-500 text-sm font-medium">Total Compute Time</h3>
          <p className="mt-2 text-3xl font-bold text-gray-900">-- hrs</p>
        </Card>

        <Card>
          <h3 className="text-gray-500 text-sm font-medium">Jobs Completed</h3>
          <p className="mt-2 text-3xl font-bold text-gray-900">--</p>
        </Card>

        <Card>
          <h3 className="text-gray-500 text-sm font-medium">This Month</h3>
          <p className="mt-2 text-3xl font-bold text-primary-600">--</p>
        </Card>
      </div>

      <Card>
        <h2 className="text-lg font-semibold mb-4">Usage History</h2>
        <p className="text-gray-500 text-center py-8">
          No usage data available yet. Start contributing compute to see your earnings.
        </p>
      </Card>
    </div>
  );
}
