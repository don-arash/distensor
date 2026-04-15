interface Props {
  alive: boolean;
  /** Show blink animation for stale heartbeats. */
  stale?: boolean;
}

export function StatusDot({ alive, stale }: Props) {
  const cls = alive ? (stale ? "stale" : "live") : "dead";
  return <span className={`status-dot ${cls}`} />;
}
