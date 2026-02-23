import React from 'react';

export type BadgeColor = 'gray' | 'blue' | 'green' | 'red' | 'yellow' | 'indigo';

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: 'default' | 'success' | 'warning' | 'error' | 'info';
  color?: BadgeColor;
  size?: 'sm' | 'md' | 'lg';
}

export function Badge({
  variant = 'default',
  color,
  size = 'md',
  className = '',
  children,
  ...props
}: BadgeProps) {
  const variantStyles = {
    default: 'bg-white/5 text-white/80 border border-white/10',
    success: 'bg-emerald-500/10 text-emerald-300 border border-emerald-500/20',
    warning: 'bg-amber-500/10 text-amber-300 border border-amber-500/20',
    error: 'bg-red-500/10 text-red-300 border border-red-500/20',
    info: 'bg-primary-500/10 text-primary-300 border border-primary-500/20',
  };

  const colorStyles: Record<BadgeColor, string> = {
    gray: 'bg-white/5 text-white/70 border border-white/10',
    blue: 'bg-blue-500/10 text-blue-300 border border-blue-500/20',
    green: 'bg-emerald-500/10 text-emerald-300 border border-emerald-500/20',
    red: 'bg-red-500/10 text-red-300 border border-red-500/20',
    yellow: 'bg-amber-500/10 text-amber-300 border border-amber-500/20',
    indigo: 'bg-indigo-500/10 text-indigo-300 border border-indigo-500/20',
  };

  const sizeStyles = {
    sm: 'px-2 py-0.5 text-xs',
    md: 'px-2.5 py-1 text-sm',
    lg: 'px-3 py-1.5 text-sm',
  };

  return (
    <span
      className={`inline-flex items-center font-medium rounded-full backdrop-blur ${color ? colorStyles[color] : variantStyles[variant]} ${sizeStyles[size]} ${className}`}
      {...props}
    >
      {children}
    </span>
  );
}

export function StatusBadge({ status }: { status: string }) {
  const getVariant = (s: string): BadgeProps['variant'] => {
    switch (s.toUpperCase()) {
      case 'RUNNING':
        return 'info';
      case 'COMPLETED':
        return 'success';
      case 'FAILED':
        return 'error';
      case 'CANCELLED':
        return 'default';
      case 'PENDING':
      case 'QUEUED':
        return 'warning';
      default:
        return 'default';
    }
  };

  return <Badge variant={getVariant(status)}>{status}</Badge>;
}
