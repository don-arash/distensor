import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useDaemon } from '../lib/daemon';

type Step = 'welcome' | 'hardware' | 'auth' | 'stripe' | 'complete';
type AuthMode = 'login' | 'register';

const API_URL = 'http://localhost:3001';

interface AuthResponse {
  user: {
    id: string;
    email: string;
    name?: string;
    isResearcher: boolean;
    isProvider: boolean;
  };
  accessToken: string;
  refreshToken: string;
}

export default function Onboarding() {
  const navigate = useNavigate();
  const { hardware, authenticate, isConnected, error: daemonError } = useDaemon();
  const [step, setStep] = useState<Step>('welcome');
  const [authMode, setAuthMode] = useState<AuthMode>('login');
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Form state
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [name, setName] = useState('');

  const handleAuth = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsLoading(true);
    setError(null);

    try {
      const endpoint = authMode === 'login' ? '/api/auth/login' : '/api/auth/register';
      // Desktop app users are always providers - they're contributing compute
      const body = authMode === 'login'
        ? { email, password }
        : { email, password, name: name || undefined, isProvider: true };

      const response = await fetch(`${API_URL}${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.message || `Authentication failed (${response.status})`);
      }

      const data: AuthResponse = await response.json();

      // If user logged in but is not a provider, make them one
      // (Desktop app users are compute providers by definition)
      if (!data.user.isProvider) {
        const providerResponse = await fetch(`${API_URL}/api/users/me/become-provider`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Authorization': `Bearer ${data.accessToken}`,
          },
        });
        if (providerResponse.ok) {
          data.user.isProvider = true;
        }
      }

      // Store tokens with daemon
      await authenticate(data.accessToken);

      // Store refresh token locally
      localStorage.setItem('refreshToken', data.refreshToken);
      localStorage.setItem('user', JSON.stringify(data.user));

      setStep('stripe');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed');
    } finally {
      setIsLoading(false);
    }
  };

  const handleStripeConnect = async () => {
    setIsLoading(true);
    try {
      // For now, skip Stripe - in production this would open Stripe Connect
      await new Promise((r) => setTimeout(r, 500));
      setStep('complete');
    } finally {
      setIsLoading(false);
    }
  };

  const handleComplete = () => {
    navigate('/dashboard');
  };

  return (
    <div className="h-full w-full flex items-center justify-center p-8">
      <div className="max-w-lg w-full">
        {/* Logo */}
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold bg-gradient-to-r from-primary-400 to-accent-400 bg-clip-text text-transparent">
            Distensor
          </h1>
          <p className="text-neutral-400 mt-2">Decentralized GPU Network</p>
        </div>

        {/* Step content */}
        <div className="glass rounded-2xl p-8">
          {step === 'welcome' && (
            <div className="space-y-6">
              <div className="text-center">
                <div className="inline-flex items-center justify-center w-16 h-16 rounded-2xl bg-primary-500/20 mb-4">
                  <svg className="w-8 h-8 text-primary-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z" />
                  </svg>
                </div>
                <h2 className="text-2xl font-bold text-white">Welcome to Distensor</h2>
                <p className="text-neutral-400 mt-2">
                  Turn your idle GPU into passive income by contributing to our decentralized compute network.
                </p>
              </div>

              <div className="space-y-3">
                <div className="flex items-center gap-3 p-3 rounded-lg bg-white/5">
                  <div className="w-8 h-8 rounded-full bg-accent-500/20 flex items-center justify-center">
                    <span className="text-accent-400 text-sm font-bold">1</span>
                  </div>
                  <span className="text-sm text-neutral-300">Detect your hardware</span>
                </div>
                <div className="flex items-center gap-3 p-3 rounded-lg bg-white/5">
                  <div className="w-8 h-8 rounded-full bg-accent-500/20 flex items-center justify-center">
                    <span className="text-accent-400 text-sm font-bold">2</span>
                  </div>
                  <span className="text-sm text-neutral-300">Sign in to your account</span>
                </div>
                <div className="flex items-center gap-3 p-3 rounded-lg bg-white/5">
                  <div className="w-8 h-8 rounded-full bg-accent-500/20 flex items-center justify-center">
                    <span className="text-accent-400 text-sm font-bold">3</span>
                  </div>
                  <span className="text-sm text-neutral-300">Connect Stripe for payouts</span>
                </div>
              </div>

              <button
                onClick={() => setStep('hardware')}
                className="w-full py-3 px-4 bg-white hover:bg-neutral-200 text-black font-medium rounded-xl transition-colors"
              >
                Get Started
              </button>
            </div>
          )}

          {step === 'hardware' && (
            <div className="space-y-6">
              <div className="text-center">
                <h2 className="text-2xl font-bold text-white">Hardware Detection</h2>
                <p className="text-neutral-400 mt-2">
                  {isConnected ? 'Your system is ready to contribute compute.' : 'Connecting to daemon...'}
                </p>
              </div>

              {!isConnected ? (
                <div className="flex flex-col items-center gap-4 py-8">
                  <div className="h-8 w-8 border-2 border-primary-500 border-t-transparent rounded-full animate-spin" />
                  <p className="text-sm text-neutral-500">
                    Make sure the daemon is running on port 19283
                  </p>
                </div>
              ) : hardware ? (
                <div className="space-y-4">
                  <div className="p-4 rounded-xl bg-white/5 space-y-3">
                    <div className="flex justify-between">
                      <span className="text-neutral-400">Platform</span>
                      <span className="text-white font-medium">{hardware.platform}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-400">Device</span>
                      <span className="text-white font-medium">{hardware.device_name}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-400">Backend</span>
                      <span className="text-white font-medium uppercase">{hardware.backend_type}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-neutral-400">Memory</span>
                      <span className="text-white font-medium">{hardware.total_memory_gb.toFixed(1)} GB</span>
                    </div>
                    {hardware.benchmark && (
                      <div className="flex justify-between">
                        <span className="text-neutral-400">Compute Budget</span>
                        <span className="text-accent-400 font-medium">
                          {hardware.benchmark.compute_budget.toFixed(2)}x
                        </span>
                      </div>
                    )}
                  </div>

                  <div className="p-3 rounded-lg bg-accent-500/10 border border-accent-500/20">
                    <p className="text-sm text-accent-400 text-center">
                      ✓ Hardware verified and ready
                    </p>
                  </div>
                </div>
              ) : (
                <div className="p-4 rounded-xl bg-red-500/10 border border-red-500/20">
                  <p className="text-sm text-red-400 text-center">
                    {daemonError?.message || 'Failed to detect hardware'}
                  </p>
                </div>
              )}

              <div className="flex gap-3">
                <button
                  onClick={() => setStep('welcome')}
                  className="flex-1 py-3 px-4 bg-white/5 hover:bg-white/10 text-white font-medium rounded-xl transition-colors"
                >
                  Back
                </button>
                <button
                  onClick={() => setStep('auth')}
                  disabled={!isConnected || !hardware}
                  className="flex-1 py-3 px-4 bg-white hover:bg-neutral-200 disabled:opacity-50 disabled:cursor-not-allowed text-black font-medium rounded-xl transition-colors"
                >
                  Continue
                </button>
              </div>
            </div>
          )}

          {step === 'auth' && (
            <div className="space-y-6">
              <div className="text-center">
                <h2 className="text-2xl font-bold text-white">
                  {authMode === 'login' ? 'Sign In' : 'Create Account'}
                </h2>
                <p className="text-neutral-400 mt-2">
                  {authMode === 'login'
                    ? 'Sign in to start earning with your compute.'
                    : 'Create an account to get started.'}
                </p>
              </div>

              <form onSubmit={handleAuth} className="space-y-4">
                {authMode === 'register' && (
                  <div>
                    <label className="block text-sm font-medium text-neutral-400 mb-1.5">
                      Name (optional)
                    </label>
                    <input
                      type="text"
                      value={name}
                      onChange={(e) => setName(e.target.value)}
                      placeholder="Your name"
                      className="w-full px-4 py-3 bg-white/5 border border-white/10 rounded-xl text-white placeholder-neutral-500 focus:outline-none focus:ring-2 focus:ring-primary-500 focus:border-transparent"
                    />
                  </div>
                )}

                <div>
                  <label className="block text-sm font-medium text-neutral-400 mb-1.5">
                    Email
                  </label>
                  <input
                    type="email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="you@example.com"
                    required
                    className="w-full px-4 py-3 bg-white/5 border border-white/10 rounded-xl text-white placeholder-neutral-500 focus:outline-none focus:ring-2 focus:ring-primary-500 focus:border-transparent"
                  />
                </div>

                <div>
                  <label className="block text-sm font-medium text-neutral-400 mb-1.5">
                    Password
                  </label>
                  <input
                    type="password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder={authMode === 'register' ? 'Min 8 characters' : '••••••••'}
                    required
                    minLength={authMode === 'register' ? 8 : undefined}
                    className="w-full px-4 py-3 bg-white/5 border border-white/10 rounded-xl text-white placeholder-neutral-500 focus:outline-none focus:ring-2 focus:ring-primary-500 focus:border-transparent"
                  />
                </div>

                {error && (
                  <div className="p-3 rounded-lg bg-red-500/10 border border-red-500/20">
                    <p className="text-sm text-red-400 text-center">{error}</p>
                  </div>
                )}

                <button
                  type="submit"
                  disabled={isLoading}
                  className="w-full py-3 px-4 bg-white hover:bg-neutral-200 disabled:opacity-50 text-black font-medium rounded-xl transition-colors flex items-center justify-center gap-2"
                >
                  {isLoading ? (
                    <div className="h-5 w-5 border-2 border-white/50 border-t-transparent rounded-full animate-spin" />
                  ) : authMode === 'login' ? (
                    'Sign In'
                  ) : (
                    'Create Account'
                  )}
                </button>
              </form>

              <div className="text-center">
                <button
                  onClick={() => {
                    setAuthMode(authMode === 'login' ? 'register' : 'login');
                    setError(null);
                  }}
                  className="text-sm text-neutral-400 hover:text-white transition-colors"
                >
                  {authMode === 'login'
                    ? "Don't have an account? Sign up"
                    : 'Already have an account? Sign in'}
                </button>
              </div>

              <button
                onClick={() => setStep('hardware')}
                className="w-full py-3 px-4 bg-transparent hover:bg-white/5 text-neutral-400 font-medium rounded-xl transition-colors"
              >
                Back
              </button>
            </div>
          )}

          {step === 'stripe' && (
            <div className="space-y-6">
              <div className="text-center">
                <h2 className="text-2xl font-bold text-white">Connect Stripe</h2>
                <p className="text-neutral-400 mt-2">
                  Connect your Stripe account to receive payouts.
                </p>
              </div>

              <div className="p-4 rounded-xl bg-white/5 space-y-3">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 rounded-lg bg-purple-500/20 flex items-center justify-center">
                    <svg className="w-6 h-6 text-purple-400" viewBox="0 0 24 24" fill="currentColor">
                      <path d="M13.976 9.15c-2.172-.806-3.356-1.426-3.356-2.409 0-.831.683-1.305 1.901-1.305 2.227 0 4.515.858 6.09 1.631l.89-5.494C18.252.975 15.697 0 12.165 0 9.667 0 7.589.654 6.104 1.872 4.56 3.147 3.757 4.992 3.757 7.218c0 4.039 2.467 5.76 6.476 7.219 2.585.92 3.445 1.574 3.445 2.583 0 .98-.84 1.545-2.354 1.545-1.875 0-4.965-.921-6.99-2.109l-.9 5.555C5.175 22.99 8.385 24 11.714 24c2.641 0 4.843-.624 6.328-1.813 1.664-1.305 2.525-3.236 2.525-5.732 0-4.128-2.524-5.851-6.591-7.305z"/>
                    </svg>
                  </div>
                  <div>
                    <p className="text-white font-medium">Stripe Connect</p>
                    <p className="text-neutral-400 text-sm">Secure payouts to your bank</p>
                  </div>
                </div>
              </div>

              <ul className="space-y-2 text-sm text-neutral-400">
                <li className="flex items-center gap-2">
                  <svg className="w-4 h-4 text-accent-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                  </svg>
                  Automatic weekly payouts
                </li>
                <li className="flex items-center gap-2">
                  <svg className="w-4 h-4 text-accent-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                  </svg>
                  Supports 40+ countries
                </li>
                <li className="flex items-center gap-2">
                  <svg className="w-4 h-4 text-accent-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                  </svg>
                  Bank or debit card deposits
                </li>
              </ul>

              <button
                onClick={handleStripeConnect}
                disabled={isLoading}
                className="w-full py-3 px-4 bg-purple-600 hover:bg-purple-700 disabled:opacity-50 text-white font-medium rounded-xl transition-colors flex items-center justify-center gap-2"
              >
                {isLoading ? (
                  <div className="h-5 w-5 border-2 border-white/50 border-t-transparent rounded-full animate-spin" />
                ) : (
                  'Connect Stripe Account'
                )}
              </button>

              <button
                onClick={() => setStep('complete')}
                className="w-full py-3 px-4 bg-transparent hover:bg-white/5 text-neutral-400 font-medium rounded-xl transition-colors"
              >
                Skip for now
              </button>
            </div>
          )}

          {step === 'complete' && (
            <div className="space-y-6 text-center">
              <div className="inline-flex items-center justify-center w-20 h-20 rounded-full bg-accent-500/20">
                <svg className="w-10 h-10 text-accent-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                </svg>
              </div>

              <div>
                <h2 className="text-2xl font-bold text-white">You're all set!</h2>
                <p className="text-neutral-400 mt-2">
                  Your worker is ready to start earning.
                </p>
              </div>

              <button
                onClick={handleComplete}
                className="w-full py-3 px-4 bg-accent-600 hover:bg-accent-700 text-white font-medium rounded-xl transition-colors"
              >
                Start Earning
              </button>
            </div>
          )}
        </div>

        {/* Progress dots */}
        <div className="flex justify-center gap-2 mt-6">
          {(['welcome', 'hardware', 'auth', 'stripe', 'complete'] as Step[]).map((s) => (
            <div
              key={s}
              className={`w-2 h-2 rounded-full transition-colors ${
                s === step ? 'bg-primary-500' : 'bg-white/20'
              }`}
            />
          ))}
        </div>
      </div>
    </div>
  );
}
