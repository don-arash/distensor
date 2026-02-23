import { ReactNode } from 'react';
import { Activity, FileText } from 'lucide-react';
import { ApiKeyGate, Sidebar } from '@distensor/ui-kit';

import { useApi } from '../hooks/useApi';

interface LayoutProps {
  children: ReactNode;
}

// Docs are bundled at /docs in production, external in dev
const DOCS_URL = import.meta.env.PROD ? '/docs/index.html' : 'https://distensor.dev/docs';

export function Layout({ children }: LayoutProps) {
  const api = useApi();
  const navigation = [
    { name: 'Runs', href: '/runs', icon: Activity, visible: true },
    { name: 'Docs', href: DOCS_URL, icon: FileText, visible: true },
  ];

  const user = {
    name: "Trainer User",
    email: "trainer@distensor.dev",
    isResearcher: true
  };

  return (
    <ApiKeyGate
      title="Trainer access"
      subtitle="Enter a trainer/user-scoped API key to access runs and metrics."
      validate={async () => {
        // Validate the key by calling a user-scoped endpoint.
        await api.getRuns({ limit: 1, offset: 0 });
      }}
    >
      <div className="flex h-screen overflow-hidden bg-background text-white font-sans">
        <Sidebar
          navigation={navigation}
          user={user}
          onLogout={() => {
            localStorage.removeItem('distensor_api_key');
            window.location.reload();
          }}
        />
        <main className="flex-1 overflow-y-auto relative custom-scrollbar bg-background">
          <div className="absolute inset-0 bg-grid-pattern opacity-20 pointer-events-none fixed" />
          <div className="relative z-10 min-h-full p-8">
            <div className="max-w-7xl mx-auto">{children}</div>
          </div>
        </main>
      </div>
    </ApiKeyGate>
  );
}
