import { Routes, Route, Navigate } from 'react-router-dom';
import { useState, useEffect } from 'react';
import Dashboard from './pages/Dashboard';
import Onboarding from './pages/Onboarding';
import Settings from './pages/Settings';
import { DaemonProvider, useDaemon } from './lib/daemon';

function AppRoutes() {
  const { isAuthenticated, isLoading } = useDaemon();

  if (isLoading) {
    return (
      <div className="h-screen w-screen flex items-center justify-center bg-background">
        <div className="flex flex-col items-center gap-4">
          <div className="relative">
            <div className="h-12 w-12 rounded-full border-2 border-primary-500/20 border-t-primary-500 animate-spin" />
            <div className="absolute inset-0 h-12 w-12 rounded-full border-2 border-primary-500/20 blur-sm animate-pulse" />
          </div>
          <p className="text-neutral-400 text-sm tracking-wider font-mono animate-pulse">INITIALIZING SYSTEM...</p>
        </div>
      </div>
    );
  }

  return (
    <Routes>
      <Route
        path="/"
        element={isAuthenticated ? <Navigate to="/dashboard" /> : <Navigate to="/onboarding" />}
      />
      <Route path="/onboarding" element={<Onboarding />} />
      <Route path="/dashboard" element={<Dashboard />} />
      <Route path="/settings" element={<Settings />} />
    </Routes>
  );
}

export default function App() {
  return (
    <DaemonProvider>
      <div className="relative h-screen w-screen bg-background text-white overflow-hidden selection:bg-primary-500/30 selection:text-primary-200">
        {/* Background Effects */}
        <div className="absolute inset-0 bg-grid-pattern opacity-40 pointer-events-none" />
        <div className="absolute inset-0 bg-gradient-radial from-transparent via-background/50 to-background pointer-events-none" />
        <div className="absolute top-0 left-1/2 -translate-x-1/2 w-[800px] h-[400px] bg-primary-500/10 blur-[120px] rounded-full pointer-events-none mix-blend-screen" />
        
        {/* Content */}
        <div className="relative z-10 h-full">
          <AppRoutes />
        </div>
      </div>
    </DaemonProvider>
  );
}
