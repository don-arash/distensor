import React from 'react';

export interface InputProps extends React.InputHTMLAttributes<HTMLInputElement> {
  label?: string;
  error?: string;
}

export function Input({
  label,
  error,
  className = '',
  id,
  ...props
}: InputProps) {
  const inputId = id || label?.toLowerCase().replace(/\s+/g, '-');

  return (
    <div className="w-full">
      {label && (
        <label
          htmlFor={inputId}
          className="block text-sm font-medium text-white/70 mb-1"
        >
          {label}
        </label>
      )}
      <input
        id={inputId}
        className={`block w-full px-4 py-3 border rounded-xl shadow-sm bg-white/5 text-white placeholder:text-white/30 focus:outline-none focus:ring-1 focus:ring-primary-500/40 focus:border-primary-500/40 ${
          error
            ? 'border-red-500/30'
            : 'border-white/10'
        } ${className}`}
        {...props}
      />
      {error && <p className="mt-1 text-sm text-red-300">{error}</p>}
    </div>
  );
}
