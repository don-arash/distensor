import { ReactNode } from 'react';
import { LayoutDashboard, Server, Users, FileText } from 'lucide-react';
import { ApiKeyGate, Sidebar } from '@distensor/ui-kit';

import { useApi } from '../hooks/useApi';

interface LayoutProps {
  children: ReactNode;
}

export function Layout({ children }: LayoutProps) {
  const api = useApi();
  const navigation = [
    { name: 'Overview', href: '/', icon: LayoutDashboard, visible: true },
    { name: 'Providers', href: '/providers', icon: Users, visible: true },
    { name: 'Workers', href: '/workers', icon: Server, visible: true },
    { name: 'Docs', href: 'https://distensor.dev/docs', icon: FileText, visible: true },
  ];

  return (
    <ApiKeyGate
      title="Admin access"
      subtitle="Enter an admin-scoped API key to open the dashboard."
      validate={async () => {
        // Admin-scoped endpoint
        await api.getAdminProviders({ limit: 1, offset: 0, active_only: true });
      }}
    >
      <div className="flex h-screen overflow-hidden bg-background text-white font-sans">
        <Sidebar
          navigation={navigation}
          user={{ name: 'Admin', email: 'admin@distensor.dev' }}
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
