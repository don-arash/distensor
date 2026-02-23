import React from 'react';

export interface PageHeaderProps {
  title: string;
  subtitle?: string;
  meta?: React.ReactNode;
  actions?: React.ReactNode;
}

export function PageHeader({ title, subtitle, meta, actions }: PageHeaderProps) {
  return (
    <div className="mb-6 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
      <div>
        <h1 className="text-2xl font-semibold text-[rgb(var(--dt-text))]">{title}</h1>
        {subtitle && (
          <p className="mt-1 text-sm text-[rgb(var(--dt-text-muted))]">{subtitle}</p>
        )}
        {meta && <div className="mt-1">{meta}</div>}
      </div>
      {actions && <div className="flex items-center gap-2">{actions}</div>}
    </div>
  );
}
