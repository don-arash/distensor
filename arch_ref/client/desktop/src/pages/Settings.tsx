import { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { tauriApi, isTauri } from '../lib/tauri';
import { useDaemon } from '../lib/daemon';

export default function Settings() {
  const navigate = useNavigate();
  const { hardware } = useDaemon();
  const [autostart, setAutostart] = useState(false);
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    if (isTauri()) {
      tauriApi.getAutostart().then(setAutostart).catch(console.error);
    }
  }, []);

  const handleAutostartToggle = async () => {
    setIsLoading(true);
    try {
      const newValue = !autostart;
      if (isTauri()) {
        await tauriApi.setAutostart(newValue);
      }
      setAutostart(newValue);
    } catch (err) {
      console.error('Failed to toggle autostart:', err);
    } finally {
      setIsLoading(false);
    }
  };

  const handleOpenDashboard = () => {
    const url = 'https://distensor.io/dashboard';
    if (isTauri()) {
      tauriApi.openExternal(url);
    } else {
      window.open(url, '_blank');
    }
  };

  const handleOpenBilling = () => {
    const url = 'https://distensor.io/billing';
    if (isTauri()) {
      tauriApi.openExternal(url);
    } else {
      window.open(url, '_blank');
    }
  };

  return (
    <div className="h-full flex flex-col">
      {/* Title bar */}
      <div className="titlebar h-12 flex items-center px-4 border-b border-white/5">
        <button
          onClick={() => navigate('/dashboard')}
          className="flex items-center gap-2 text-neutral-400 hover:text-white transition-colors"
        >
          <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
          </svg>
          <span className="text-sm">Back</span>
        </button>
      </div>

      {/* Content */}
      <div className="flex-1 p-6 overflow-auto">
        <h1 className="text-2xl font-bold text-white mb-6">Settings</h1>

        {/* General settings */}
        <div className="glass rounded-xl mb-6">
          <div className="p-4 border-b border-white/5">
            <h2 className="text-sm font-medium text-neutral-400">General</h2>
          </div>

          {/* Autostart */}
          <div className="p-4 flex items-center justify-between">
            <div>
              <p className="text-white font-medium">Start on login</p>
              <p className="text-sm text-neutral-500">Automatically start Distensor when you log in</p>
            </div>
            <button
              onClick={handleAutostartToggle}
              disabled={isLoading}
              className={`relative w-12 h-7 rounded-full transition-colors ${
                autostart ? 'bg-accent-600' : 'bg-neutral-700'
              }`}
            >
              <span
                className={`absolute top-1 w-5 h-5 rounded-full bg-white transition-transform ${
                  autostart ? 'left-6' : 'left-1'
                }`}
              />
            </button>
          </div>
        </div>

        {/* Hardware info */}
        <div className="glass rounded-xl mb-6">
          <div className="p-4 border-b border-white/5">
            <h2 className="text-sm font-medium text-neutral-400">Hardware</h2>
          </div>

          <div className="p-4 space-y-3">
            <div className="flex justify-between">
              <span className="text-neutral-500">Platform</span>
              <span className="text-white">{hardware?.platform || 'Unknown'}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-neutral-500">Device</span>
              <span className="text-white">{hardware?.device_name || 'Unknown'}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-neutral-500">Backend</span>
              <span className="text-white uppercase">{hardware?.backend_type || 'Unknown'}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-neutral-500">Memory</span>
              <span className="text-white">
                {hardware ? `${hardware.total_memory_gb.toFixed(1)} GB` : 'Unknown'}
              </span>
            </div>
            {hardware?.benchmark && (
              <div className="flex justify-between">
                <span className="text-neutral-500">Compute Budget</span>
                <span className="text-accent-400 font-medium">
                  {hardware.benchmark.compute_budget.toFixed(2)}x
                </span>
              </div>
            )}
          </div>
        </div>

        {/* Account */}
        <div className="glass rounded-xl mb-6">
          <div className="p-4 border-b border-white/5">
            <h2 className="text-sm font-medium text-neutral-400">Account</h2>
          </div>

          <button
            onClick={handleOpenDashboard}
            className="w-full p-4 flex items-center justify-between hover:bg-white/5 transition-colors"
          >
            <div className="flex items-center gap-3">
              <svg className="w-5 h-5 text-neutral-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 6a2 2 0 012-2h2a2 2 0 012 2v2a2 2 0 01-2 2H6a2 2 0 01-2-2V6zM14 6a2 2 0 012-2h2a2 2 0 012 2v2a2 2 0 01-2 2h-2a2 2 0 01-2-2V6zM4 16a2 2 0 012-2h2a2 2 0 012 2v2a2 2 0 01-2 2H6a2 2 0 01-2-2v-2zM14 16a2 2 0 012-2h2a2 2 0 012 2v2a2 2 0 01-2 2h-2a2 2 0 01-2-2v-2z" />
              </svg>
              <span className="text-white">Open Dashboard</span>
            </div>
            <svg className="w-5 h-5 text-neutral-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14" />
            </svg>
          </button>

          <button
            onClick={handleOpenBilling}
            className="w-full p-4 flex items-center justify-between hover:bg-white/5 transition-colors border-t border-white/5"
          >
            <div className="flex items-center gap-3">
              <svg className="w-5 h-5 text-neutral-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M3 10h18M7 15h1m4 0h1m-7 4h12a3 3 0 003-3V8a3 3 0 00-3-3H6a3 3 0 00-3 3v8a3 3 0 003 3z" />
              </svg>
              <span className="text-white">Billing & Payouts</span>
            </div>
            <svg className="w-5 h-5 text-neutral-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14" />
            </svg>
          </button>
        </div>

        {/* About */}
        <div className="glass rounded-xl">
          <div className="p-4 border-b border-white/5">
            <h2 className="text-sm font-medium text-neutral-400">About</h2>
          </div>

          <div className="p-4 space-y-3 text-sm">
            <div className="flex justify-between">
              <span className="text-neutral-500">Version</span>
              <span className="text-white">0.1.0</span>
            </div>
            <div className="flex justify-between">
              <span className="text-neutral-500">Build</span>
              <span className="text-neutral-400">darwin-arm64</span>
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="mt-8 text-center text-sm text-neutral-600">
          <p>Distensor © 2025</p>
          <div className="flex justify-center gap-4 mt-2">
            <button 
              onClick={() => isTauri() ? tauriApi.openExternal('https://distensor.io/privacy') : window.open('https://distensor.io/privacy', '_blank')}
              className="text-neutral-500 hover:text-neutral-400 transition-colors"
            >
              Privacy
            </button>
            <button 
              onClick={() => isTauri() ? tauriApi.openExternal('https://distensor.io/terms') : window.open('https://distensor.io/terms', '_blank')}
              className="text-neutral-500 hover:text-neutral-400 transition-colors"
            >
              Terms
            </button>
            <button 
              onClick={() => isTauri() ? tauriApi.openExternal('https://github.com/distensor') : window.open('https://github.com/distensor', '_blank')}
              className="text-neutral-500 hover:text-neutral-400 transition-colors"
            >
              GitHub
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

