import { Card } from '@distensor/ui-kit';

export function Overview() {
  return (
    <div>
      <h1 className="text-2xl font-bold text-white mb-6">Admin Overview</h1>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <Card className="bg-gray-800 border-gray-700">
          <h3 className="text-gray-400 text-sm font-medium">Total Providers</h3>
          <p className="mt-2 text-3xl font-bold text-white">--</p>
        </Card>

        <Card className="bg-gray-800 border-gray-700">
          <h3 className="text-gray-400 text-sm font-medium">Active Workers</h3>
          <p className="mt-2 text-3xl font-bold text-white">--</p>
        </Card>

        <Card className="bg-gray-800 border-gray-700">
          <h3 className="text-gray-400 text-sm font-medium">Running Jobs</h3>
          <p className="mt-2 text-3xl font-bold text-white">--</p>
        </Card>
      </div>

      <div className="mt-8">
        <Card className="bg-gray-800 border-gray-700">
          <h2 className="text-lg font-semibold text-white mb-4">System Status</h2>
          <p className="text-gray-400">Connect to the API to view system metrics.</p>
        </Card>
      </div>
    </div>
  );
}
