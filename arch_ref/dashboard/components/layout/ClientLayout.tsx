"use client";

import { usePathname } from "next/navigation";
import { useAuth } from "@/contexts/AuthContext";
import { Sidebar } from "@/components/layout/Sidebar";

export function ClientLayout({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const { user, isLoading } = useAuth();
  const isAuthRoute = pathname === '/login' || pathname === '/register';
  const isPublicWithSidebar = pathname === '/docs';

  if (isLoading) {
      return (
        <div className="flex h-screen w-screen items-center justify-center bg-background text-foreground">
          <div className="flex flex-col items-center gap-4">
            <div className="h-8 w-8 border-2 border-primary-500 border-t-transparent rounded-full animate-spin" />
            <p className="text-sm font-mono text-primary-400 tracking-widest">INITIALIZING...</p>
          </div>
        </div>
      );
  }

  if (isAuthRoute) {
      return (
        <main className="h-full bg-background relative overflow-hidden">
          <div className="absolute inset-0 bg-grid-pattern opacity-30 pointer-events-none" />
          <div className="absolute top-0 left-1/2 -translate-x-1/2 w-[1000px] h-[500px] bg-primary-500/5 blur-[100px] rounded-full pointer-events-none" />
          <div className="relative z-10 h-full">{children}</div>
        </main>
      );
  }

  // For authenticated routes (or public routes with sidebar like /docs)
  if (!user && !isPublicWithSidebar) {
      return null; // Will redirect in AuthProvider
  }

  return (
    <div className="flex h-full overflow-hidden bg-background text-foreground">
      <Sidebar />
      <main className="flex-1 overflow-y-auto relative">
        {/* Content Background */}
        <div className="absolute inset-0 bg-grid-pattern opacity-20 pointer-events-none fixed" />
        
        <div className="relative z-10 h-full p-8">
          <div className="max-w-7xl mx-auto">
            {children}
          </div>
        </div>
      </main>
    </div>
  );
}



