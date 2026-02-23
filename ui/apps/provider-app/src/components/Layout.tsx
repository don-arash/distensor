import { ReactNode } from 'react';
import { LayoutDashboard, Server, Wallet } from 'lucide-react';
import { ApiKeyGate, Sidebar } from '@distensor/ui-kit';

import { useApi } from '../hooks/useApi';

interface LayoutProps {
  children: ReactNode;
}

export function Layout({ children }: LayoutProps) {
  const api = useApi();
  const navigation = [
    { name: 'Dashboard', href: '/', icon: LayoutDashboard, visible: true },
    { name: 'Workers', href: '/workers', icon: Server, visible: true },
    { name: 'Earnings', href: '/earnings', icon: Wallet, visible: true },
  ];

  const user = {
    name: "Provider User",
    email: "provider@distensor.dev",
    isProvider: true
  };

  return (
    <ApiKeyGate
      title="Provider access"
      subtitle="Enter a provider-scoped API key to continue."
      validate={async () => {
        // Provider-scoped endpoint
        await api.getWorkers();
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
          {/* Content Background */}
          <div className="absolute inset-0 bg-grid-pattern opacity-20 pointer-events-none fixed" />

          <div className="relative z-10 min-h-full p-8">
            <div className="max-w-7xl mx-auto">{children}</div>
          </div>
        </main>
      </div>
    </ApiKeyGate>
  );
}
