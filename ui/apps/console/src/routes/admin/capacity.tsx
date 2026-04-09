import { useQuery } from "@tanstack/react-query";
import { admin as adminApi } from "@distensor/api-client";

export default function AdminCapacityRoute() {
  const q = useQuery({
    queryKey: ["capacity"],
    queryFn: () => adminApi.capacity(),
    refetchInterval: 10_000,
  });

  if (q.isLoading) return <div>Loading…</div>;
  if (q.error) return <div className="error">{(q.error as Error).message}</div>;
  if (!q.data) return null;
  const cap = q.data;

  return (
    <>
      <h1>Global capacity</h1>
      <div className="cards">
        <div className="card metric">
          <div className="label">Total workers</div>
          <div className="value">{cap.total_workers}</div>
          <div className="sub">{cap.available_workers} available</div>
        </div>
        <div className="card metric">
          <div className="label">Total memory</div>
          <div className="value">{cap.total_memory_gb.toFixed(0)} GB</div>
          <div className="sub">{cap.available_memory_gb.toFixed(0)} GB available</div>
        </div>
      </div>

      <div className="card">
        <h2>By backend</h2>
        <table>
          <thead>
            <tr>
              <th>Backend</th>
              <th>Total</th>
              <th>Available</th>
              <th>Total memory</th>
              <th>Available memory</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(cap.by_backend).map(([k, b]) => (
              <tr key={k}>
                <td><span className="kbd">{k}</span></td>
                <td>{b.total}</td>
                <td>{b.available}</td>
                <td>{b.total_memory_gb.toFixed(0)} GB</td>
                <td>{b.available_memory_gb.toFixed(0)} GB</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card" style={{ marginTop: 16 }}>
        <h2>By region</h2>
        <table>
          <thead>
            <tr>
              <th>Region</th>
              <th>Total</th>
              <th>Available</th>
              <th>Total memory</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(cap.by_region).map(([k, b]) => (
              <tr key={k}>
                <td>{k}</td>
                <td>{b.total}</td>
                <td>{b.available}</td>
                <td>{b.total_memory_gb.toFixed(0)} GB</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
