interface Props {
  value: number; // 0–1
  status?: "running" | "completed" | "failed" | string;
}

export function ProgressBar({ value, status }: Props) {
  const pct = Math.min(100, Math.max(0, value * 100));
  const cls =
    status === "completed" ? "complete" : status === "failed" ? "failed" : "";

  return (
    <div className={`progress-bar ${cls}`}>
      <div className="fill" style={{ width: `${pct}%` }} />
    </div>
  );
}
