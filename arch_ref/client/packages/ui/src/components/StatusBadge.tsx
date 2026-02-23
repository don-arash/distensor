import { cn } from '../utils';

export type StatusType = 'running' | 'stopped' | 'error' | 'idle' | 'starting' | 'stopping';

export interface StatusBadgeProps {
  status: StatusType;
  label?: string;
  size?: 'sm' | 'md';
  showPulse?: boolean;
  className?: string;
}

const statusConfig: Record<
  StatusType,
  { label: string; bgColor: string; textColor: string; dotColor: string }
> = {
  running: {
    label: 'Running',
    bgColor: 'bg-green-100 dark:bg-green-900/30',
    textColor: 'text-green-700 dark:text-green-400',
    dotColor: 'bg-green-500',
  },
  stopped: {
    label: 'Stopped',
    bgColor: 'bg-neutral-100 dark:bg-neutral-800',
    textColor: 'text-neutral-600 dark:text-neutral-400',
    dotColor: 'bg-neutral-400',
  },
  error: {
    label: 'Error',
    bgColor: 'bg-red-100 dark:bg-red-900/30',
    textColor: 'text-red-700 dark:text-red-400',
    dotColor: 'bg-red-500',
  },
  idle: {
    label: 'Idle',
    bgColor: 'bg-amber-100 dark:bg-amber-900/30',
    textColor: 'text-amber-700 dark:text-amber-400',
    dotColor: 'bg-amber-500',
  },
  starting: {
    label: 'Starting',
    bgColor: 'bg-blue-100 dark:bg-blue-900/30',
    textColor: 'text-blue-700 dark:text-blue-400',
    dotColor: 'bg-blue-500',
  },
  stopping: {
    label: 'Stopping',
    bgColor: 'bg-orange-100 dark:bg-orange-900/30',
    textColor: 'text-orange-700 dark:text-orange-400',
    dotColor: 'bg-orange-500',
  },
};

export function StatusBadge({
  status,
  label,
  size = 'md',
  showPulse = true,
  className,
}: StatusBadgeProps) {
  const config = statusConfig[status];
  const displayLabel = label ?? config.label;

  const sizeStyles = {
    sm: 'px-2 py-0.5 text-xs',
    md: 'px-2.5 py-1 text-sm',
  };

  const dotSizes = {
    sm: 'h-1.5 w-1.5',
    md: 'h-2 w-2',
  };

  const shouldPulse = showPulse && (status === 'running' || status === 'starting' || status === 'stopping');

  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-full font-medium',
        config.bgColor,
        config.textColor,
        sizeStyles[size],
        className
      )}
    >
      <span className="relative flex">
        <span
          className={cn(
            'rounded-full',
            config.dotColor,
            dotSizes[size],
            shouldPulse && 'animate-pulse'
          )}
        />
        {shouldPulse && (
          <span
            className={cn(
              'absolute inset-0 rounded-full opacity-75 animate-ping',
              config.dotColor,
              dotSizes[size]
            )}
          />
        )}
      </span>
      {displayLabel}
    </span>
  );
}

