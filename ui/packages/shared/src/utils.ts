/**
 * Shared utility functions.
 */

/**
 * Format a timestamp as a relative time string.
 */
export function formatRelativeTime(timestamp: number): string {
  const now = Date.now() / 1000;
  const diff = now - timestamp;

  if (diff < 60) {
    return 'just now';
  } else if (diff < 3600) {
    const mins = Math.floor(diff / 60);
    return `${mins} minute${mins > 1 ? 's' : ''} ago`;
  } else if (diff < 86400) {
    const hours = Math.floor(diff / 3600);
    return `${hours} hour${hours > 1 ? 's' : ''} ago`;
  } else {
    const days = Math.floor(diff / 86400);
    return `${days} day${days > 1 ? 's' : ''} ago`;
  }
}

/**
 * Format bytes as a human-readable string.
 */
export function formatBytes(bytes: number): string {
  if (bytes === 0) return '0 B';

  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.floor(Math.log(bytes) / Math.log(1024));

  return `${(bytes / Math.pow(1024, i)).toFixed(2)} ${units[i]}`;
}

/**
 * Format duration in seconds as a human-readable string.
 */
export function formatDuration(seconds: number): string {
  if (seconds < 60) {
    return `${seconds.toFixed(1)}s`;
  } else if (seconds < 3600) {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}m ${secs.toFixed(0)}s`;
  } else {
    const hours = Math.floor(seconds / 3600);
    const mins = Math.floor((seconds % 3600) / 60);
    return `${hours}h ${mins}m`;
  }
}

/**
 * Format a progress value (0-1) as a percentage string.
 */
export function formatProgress(progress: number): string {
  return `${(progress * 100).toFixed(1)}%`;
}

/**
 * Get status color for a run status.
 */
export function getStatusColor(status: string): string {
  switch (status.toUpperCase()) {
    case 'RUNNING':
      return 'text-blue-500';
    case 'COMPLETED':
      return 'text-green-500';
    case 'FAILED':
      return 'text-red-500';
    case 'CANCELLED':
      return 'text-gray-500';
    case 'PENDING':
    case 'QUEUED':
      return 'text-yellow-500';
    default:
      return 'text-gray-400';
  }
}

/**
 * Get background color for a run status.
 */
export function getStatusBgColor(status: string): string {
  switch (status.toUpperCase()) {
    case 'RUNNING':
      return 'bg-blue-100';
    case 'COMPLETED':
      return 'bg-green-100';
    case 'FAILED':
      return 'bg-red-100';
    case 'CANCELLED':
      return 'bg-gray-100';
    case 'PENDING':
    case 'QUEUED':
      return 'bg-yellow-100';
    default:
      return 'bg-gray-50';
  }
}
