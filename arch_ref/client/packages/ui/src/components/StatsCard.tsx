import { type ReactNode } from 'react';
import { cn } from '../utils';
import { Card } from './Card';

export interface StatsCardProps {
  title: string;
  value: string | number;
  change?: {
    value: number;
    type: 'increase' | 'decrease' | 'neutral';
  };
  icon?: ReactNode;
  description?: string;
  className?: string;
}

export function StatsCard({
  title,
  value,
  change,
  icon,
  description,
  className,
}: StatsCardProps) {
  const changeColors = {
    increase: 'text-green-600 dark:text-green-400',
    decrease: 'text-red-600 dark:text-red-400',
    neutral: 'text-neutral-500 dark:text-neutral-400',
  };

  const changeIcons = {
    increase: '↑',
    decrease: '↓',
    neutral: '→',
  };

  return (
    <Card className={cn('relative overflow-hidden', className)}>
      {/* Background decoration */}
      <div className="absolute inset-0 bg-gradient-to-br from-primary-500/5 to-transparent pointer-events-none" />

      <div className="relative">
        <div className="flex items-start justify-between">
          <div className="flex-1">
            <p className="text-sm font-medium text-neutral-500 dark:text-neutral-400">
              {title}
            </p>
            <p className="mt-2 text-3xl font-bold text-neutral-900 dark:text-white tabular-nums">
              {value}
            </p>
          </div>

          {icon && (
            <div className="flex-shrink-0 p-3 rounded-xl bg-primary-100 dark:bg-primary-900/30 text-primary-600 dark:text-primary-400">
              {icon}
            </div>
          )}
        </div>

        {(change || description) && (
          <div className="mt-4 flex items-center gap-2">
            {change && (
              <span
                className={cn(
                  'inline-flex items-center gap-0.5 text-sm font-medium',
                  changeColors[change.type]
                )}
              >
                <span>{changeIcons[change.type]}</span>
                <span>{Math.abs(change.value)}%</span>
              </span>
            )}
            {description && (
              <span className="text-sm text-neutral-500 dark:text-neutral-400">
                {description}
              </span>
            )}
          </div>
        )}
      </div>
    </Card>
  );
}

