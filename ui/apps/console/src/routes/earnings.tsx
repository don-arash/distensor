import { useQuery } from "@tanstack/react-query";
import { usage as usageApi } from "@distensor/api-client";

import { formatBytes, formatDuration, formatFlops } from "../lib/format";

export default function EarningsRoute() {
  const q = useQuery({
    queryKey: ["usage", "provider"],
    queryFn: () => usageApi.forProvider(),
  });

  return (
    <>
      <h1>Compute Contribution</h1>

      <div className="cards">
        <div className="card metric">
          <div className="label">Compute delivered</div>
          <div className="value">{q.data ? formatFlops(q.data.total_flops) : "—"}</div>
        </div>
        <div className="card metric">
          <div className="label">Time online</div>
          <div className="value">
            {q.data ? formatDuration(q.data.total_duration_seconds) : "—"}
          </div>
        </div>
        <div className="card metric">
          <div className="label">Steps completed</div>
          <div className="value">
            {q.data?.total_steps.toLocaleString() ?? "—"}
          </div>
        </div>
        <div className="card metric">
          <div className="label">Data transferred</div>
          <div className="value">
            {q.data ? formatBytes(q.data.total_bytes_transferred) : "—"}
          </div>
        </div>
        <div className="card metric">
          <div className="label">Runs supported</div>
          <div className="value">{q.data?.run_count ?? "—"}</div>
        </div>
      </div>
    </>
  );
}
