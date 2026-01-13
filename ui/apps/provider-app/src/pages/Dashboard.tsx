import { Card } from '@distensor/ui-kit';

export function Dashboard() {
  return (
    <div>
      <h1 className="text-2xl font-bold text-gray-900 mb-6">Provider Dashboard</h1>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <Card>
          <h3 className="text-gray-500 text-sm font-medium">Active Workers</h3>
          <p className="mt-2 text-3xl font-bold text-gray-900">--</p>
        </Card>

        <Card>
          <h3 className="text-gray-500 text-sm font-medium">Current Jobs</h3>
          <p className="mt-2 text-3xl font-bold text-gray-900">--</p>
        </Card>

        <Card>
          <h3 className="text-gray-500 text-sm font-medium">Today's Earnings</h3>
          <p className="mt-2 text-3xl font-bold text-primary-600">--</p>
        </Card>
      </div>

      <div className="mt-8">
        <Card>
          <h2 className="text-lg font-semibold mb-4">Quick Setup</h2>
          <div className="space-y-4">
            <div className="p-4 bg-gray-50 rounded-lg">
              <h3 className="font-medium mb-2">1. Install disTensor</h3>
              <code className="block bg-gray-900 text-green-400 p-3 rounded text-sm">
                pip install distensor[worker]
              </code>
            </div>
            <div className="p-4 bg-gray-50 rounded-lg">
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
