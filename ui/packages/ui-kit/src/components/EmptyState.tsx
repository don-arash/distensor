import React from 'react';

export interface EmptyStateProps {
  title: string;
  description?: string;
  action?: React.ReactNode;
}

export function EmptyState({ title, description, action }: EmptyStateProps) {
  return (
    <div className="rounded-xl border border-[rgb(var(--dt-border))] bg-[rgb(var(--dt-surface))] px-6 py-10 text-center">
      <h3 className="text-base font-semibold text-[rgb(var(--dt-text))]">{title}</h3>
      {description && (
        <p className="mt-2 text-sm text-[rgb(var(--dt-text-muted))]">{description}</p>
      )}
      {action && <div className="mt-4 flex justify-center">{action}</div>}
    </div>
  );
}
