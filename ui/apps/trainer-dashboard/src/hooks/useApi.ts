import { useMemo } from 'react';

import { ApiClient } from '@distensor/api-client';

export function useApi() {
  return useMemo(() => {
    // In development, use the proxy configured in vite
    const baseUrl = '/api';
    // Get API key from env var or localStorage
    const apiKey = import.meta.env.VITE_API_KEY || localStorage.getItem('distensor_api_key') || undefined;
    return new ApiClient({ baseUrl, apiKey });
  }, []);
}
