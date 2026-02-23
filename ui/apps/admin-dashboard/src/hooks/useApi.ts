import { useMemo } from 'react';

import { ApiClient } from '@distensor/api-client';

export function useApi() {
  return useMemo(() => {
    // In development, use the proxy configured in Vite
    const baseUrl = '/api';
    const apiKey =
      import.meta.env.VITE_API_KEY || localStorage.getItem('distensor_api_key') || undefined;
    return new ApiClient({ baseUrl, apiKey });
  }, []);
}

