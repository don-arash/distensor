export interface ProgressProps {
  value: number;
  max?: number;
  size?: 'sm' | 'md' | 'lg';
  showLabel?: boolean;
  className?: string;
}

export function Progress({
  value,
  max = 100,
  size = 'md',
  showLabel = false,
  className = '',
}: ProgressProps) {
  const percentage = Math.min(100, Math.max(0, (value / max) * 100));

  const sizeStyles = {
    sm: 'h-1',
    md: 'h-2',
    lg: 'h-3',
  };

  return (
    <div className={className}>
      <div className={`w-full bg-[rgb(var(--dt-muted))] rounded-full ${sizeStyles[size]}`}>
        <div
          className={`bg-primary-600 rounded-full transition-all duration-300 ${sizeStyles[size]}`}
          style={{ width: `${percentage}%` }}
        />
      </div>
      {showLabel && (
        <div className="mt-1 text-sm text-[rgb(var(--dt-text-muted))]">
          {percentage.toFixed(1)}%
        </div>
      )}
    </div>
  );
}
