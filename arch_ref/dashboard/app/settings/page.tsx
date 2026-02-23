"use client";

import { useState, useEffect } from "react";
import { Settings, Key, User, Plus, Copy, Trash2, Check, Server, Wallet, ExternalLink, Loader2 } from "lucide-react";
import { useAuth } from "@/contexts/AuthContext";
import { api } from "@/lib/api";
import { useSearchParams } from "next/navigation";

interface ApiKey {
  id: string;
  name: string | null;
  keyPrefix: string;
  scope: string;
  isActive: boolean;
  lastUsedAt: string | null;
  createdAt: string;
  expiresAt: string | null;
}

interface CreateKeyResponse {
  key: string;
  id: string;
}

interface PayoutStatus {
  status: string;
  payoutEnabled: boolean;
  message: string;
}

export default function SettingsPage() {
  const { user } = useAuth();
  const searchParams = useSearchParams();
  const [activeTab, setActiveTab] = useState("profile");
  const [apiKeys, setApiKeys] = useState<ApiKey[]>([]);
  const [loading, setLoading] = useState(false);
  const [newKey, setNewKey] = useState<string | null>(null);
  const [keyName, setKeyName] = useState("");
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [copied, setCopied] = useState(false);
  const [becomeProviderLoading, setBecomeProviderLoading] = useState(false);
  const [payoutStatus, setPayoutStatus] = useState<PayoutStatus | null>(null);
  const [setupPayoutLoading, setSetupPayoutLoading] = useState(false);

  useEffect(() => {
    // Check for tab param
    const tab = searchParams.get("tab");
    if (tab === "provider") {
      setActiveTab("provider");
    }
    
    // Check for Stripe redirect
    const stripeParam = searchParams.get("stripe");
    if (stripeParam === "complete") {
      setActiveTab("provider");
      checkPayoutStatus();
      window.history.replaceState({}, "", "/settings?tab=provider");
    }
  }, [searchParams]);

  const fetchApiKeys = async () => {
    try {
      const response = await api.get<{ apiKeys: ApiKey[] }>('/api-keys');
      setApiKeys(response.apiKeys);
    } catch (error) {
      console.error("Failed to fetch API keys:", error);
    }
  };

  const checkPayoutStatus = async () => {
    if (!user?.isProvider) return;
    try {
      const status = await api.get<PayoutStatus>("/payouts/status");
      setPayoutStatus(status);
    } catch (error) {
      console.error("Failed to check payout status:", error);
    }
  };

  useEffect(() => {
    if (activeTab === "api-keys") {
      fetchApiKeys();
    }
    if (activeTab === "provider" && user?.isProvider) {
      checkPayoutStatus();
    }
  }, [activeTab, user?.isProvider]);

  const handleCreateKey = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    try {
      const response = await api.post<CreateKeyResponse>('/api-keys', {
        name: keyName,
        scope: 'full',
      });
      setNewKey(response.key);
      await fetchApiKeys();
      setKeyName("");
    } catch (error) {
      console.error("Failed to create key:", error);
    } finally {
      setLoading(false);
    }
  };

  const handleDeleteKey = async (id: string) => {
    if (!confirm("Are you sure you want to revoke this key? This cannot be undone.")) return;
    
    try {
      await api.delete(`/api-keys/${id}`);
      setApiKeys(apiKeys.filter(k => k.id !== id));
    } catch (error) {
      console.error("Failed to delete key:", error);
    }
  };

  const copyToClipboard = async (text: string) => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleBecomeProvider = async () => {
    setBecomeProviderLoading(true);
    try {
      await api.post("/users/me/become-provider", {});
      // Refresh user data - in a real app you'd update the context
      window.location.reload();
    } catch (error) {
      console.error("Failed to become provider:", error);
    } finally {
      setBecomeProviderLoading(false);
    }
  };

  const handleSetupPayouts = async () => {
    setSetupPayoutLoading(true);
    try {
      const response = await api.post<{ status: string; onboardingUrl?: string }>("/payouts/setup", {});
      if (response.onboardingUrl) {
        window.location.href = response.onboardingUrl;
      } else if (response.status === "complete") {
        checkPayoutStatus();
      }
    } catch (error) {
      console.error("Failed to setup payouts:", error);
    } finally {
      setSetupPayoutLoading(false);
    }
  };

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-3xl font-bold tracking-tight">Settings</h2>
        <p className="text-muted-foreground">Manage your account and preferences.</p>
      </div>

      <div className="flex flex-col space-y-8 lg:flex-row lg:space-x-12 lg:space-y-0">
        <aside className="-mx-4 lg:w-1/5">
          <nav className="flex space-x-2 lg:flex-col lg:space-x-0 lg:space-y-1">
            <button
              onClick={() => setActiveTab("profile")}
              className={`flex items-center rounded-md px-3 py-2 text-sm font-medium hover:bg-accent hover:text-accent-foreground ${
                activeTab === "profile" ? "bg-accent text-accent-foreground" : "text-muted-foreground"
              }`}
            >
              <User className="mr-2 h-4 w-4" />
              Profile
            </button>
            <button
              onClick={() => setActiveTab("api-keys")}
              className={`flex items-center rounded-md px-3 py-2 text-sm font-medium hover:bg-accent hover:text-accent-foreground ${
                activeTab === "api-keys" ? "bg-accent text-accent-foreground" : "text-muted-foreground"
              }`}
            >
              <Key className="mr-2 h-4 w-4" />
              API Keys
            </button>
            <button
              onClick={() => setActiveTab("provider")}
              className={`flex items-center rounded-md px-3 py-2 text-sm font-medium hover:bg-accent hover:text-accent-foreground ${
                activeTab === "provider" ? "bg-accent text-accent-foreground" : "text-muted-foreground"
              }`}
            >
              <Server className="mr-2 h-4 w-4" />
              Compute Provider
            </button>
          </nav>
        </aside>
        
        <div className="flex-1 lg:max-w-2xl">
          {/* Profile Tab */}
          {activeTab === "profile" && (
            <div className="space-y-6">
              <div>
                <h3 className="text-lg font-medium">Profile</h3>
                <p className="text-sm text-muted-foreground">
                  This is how others will see you on the site.
                </p>
              </div>
              <div className="rounded-md border border-border p-4">
                <div className="space-y-4">
                  <div className="grid gap-2">
                    <label className="text-sm font-medium">Name</label>
                    <div className="rounded-md border border-border bg-muted px-3 py-2 text-sm">
                      {user?.name || "Not set"}
                    </div>
                  </div>
                  <div className="grid gap-2">
                    <label className="text-sm font-medium">Email</label>
                    <div className="rounded-md border border-border bg-muted px-3 py-2 text-sm">
                      {user?.email}
                    </div>
                  </div>
                  <div className="grid gap-2">
                    <label className="text-sm font-medium">Account Type</label>
                    <div className="flex gap-2">
                      {user?.isResearcher && (
                        <span className="inline-flex items-center rounded-full border border-blue-500/20 bg-blue-500/10 px-2.5 py-0.5 text-xs font-semibold text-blue-600">
                          Researcher
                        </span>
                      )}
                      {user?.isProvider && (
                        <span className="inline-flex items-center rounded-full border border-green-500/20 bg-green-500/10 px-2.5 py-0.5 text-xs font-semibold text-green-600">
                          Compute Provider
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* API Keys Tab */}
          {activeTab === "api-keys" && (
            <div className="space-y-6">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-lg font-medium">API Keys</h3>
                  <p className="text-sm text-muted-foreground">
                    Manage keys for accessing the Distensor API programmatically.
                  </p>
                </div>
                <button 
                  onClick={() => setShowCreateModal(true)}
                  className="inline-flex items-center justify-center rounded-md text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:opacity-50 disabled:pointer-events-none ring-offset-background bg-primary text-primary-foreground hover:bg-primary/90 h-9 py-2 px-4"
                >
                  <Plus className="mr-2 h-4 w-4" />
                  Generate Key
                </button>
              </div>

              {newKey && (
                <div className="rounded-md bg-green-500/10 p-4 border border-green-500/20">
                  <h4 className="text-sm font-semibold text-green-600 mb-2">API Key Generated!</h4>
                  <p className="text-sm text-muted-foreground mb-3">
                    Make sure to copy your API key now. You won't be able to see it again!
                  </p>
                  <div className="flex items-center gap-2">
                    <code className="flex-1 rounded bg-background p-2 text-sm font-mono border border-border">
                      {newKey}
                    </code>
                    <button
                      onClick={() => copyToClipboard(newKey)}
                      className="inline-flex items-center justify-center rounded-md text-sm font-medium transition-colors hover:bg-secondary h-9 w-9"
                    >
                      {copied ? <Check className="h-4 w-4" /> : <Copy className="h-4 w-4" />}
                    </button>
                  </div>
                  <button 
                    onClick={() => setNewKey(null)}
                    className="mt-3 text-sm font-medium text-muted-foreground hover:text-foreground"
                  >
                    Done
                  </button>
                </div>
              )}

              {showCreateModal && !newKey && (
                <div className="rounded-md border border-border p-4 bg-card">
                  <form onSubmit={handleCreateKey} className="space-y-4">
                    <div>
                      <label htmlFor="keyName" className="block text-sm font-medium mb-1">
                        Key Name (Optional)
                      </label>
                      <input
                        id="keyName"
                        type="text"
                        value={keyName}
                        onChange={(e) => setKeyName(e.target.value)}
                        placeholder="e.g. Development Laptop"
                        className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
                      />
                    </div>
                    <div className="flex justify-end gap-2">
                      <button
                        type="button"
                        onClick={() => setShowCreateModal(false)}
                        className="px-3 py-2 text-sm font-medium hover:bg-secondary rounded-md"
                      >
                        Cancel
                      </button>
                      <button
                        type="submit"
                        disabled={loading}
                        className="bg-primary text-primary-foreground px-3 py-2 text-sm font-medium rounded-md hover:bg-primary/90 disabled:opacity-50"
                      >
                        {loading ? "Generating..." : "Create Key"}
                      </button>
                    </div>
                  </form>
                </div>
              )}

              {apiKeys.length === 0 && !newKey && !showCreateModal ? (
                <div className="rounded-md border border-border p-12 text-center">
                   <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-secondary">
                      <Key className="h-6 w-6 text-muted-foreground" />
                   </div>
                   <h3 className="mt-4 text-lg font-semibold">No API keys</h3>
                   <p className="mt-2 text-sm text-muted-foreground">
                     You haven't generated any API keys yet.
                   </p>
                </div>
              ) : (
                <div className="space-y-4">
                  {apiKeys.map((key) => (
                    <div key={key.id} className="flex items-center justify-between rounded-lg border border-border p-4">
                      <div className="space-y-1">
                        <div className="flex items-center gap-2">
                          <span className="font-medium">{key.name || "Unnamed Key"}</span>
                          <span className="text-xs text-muted-foreground bg-secondary px-2 py-0.5 rounded-full">
                            {key.scope}
                          </span>
                        </div>
                        <div className="flex items-center gap-4 text-sm text-muted-foreground">
                          <code className="bg-secondary/50 px-1 rounded">{key.keyPrefix}...</code>
                          <span>Created {new Date(key.createdAt).toLocaleDateString()}</span>
                        </div>
                      </div>
                      <button
                        onClick={() => handleDeleteKey(key.id)}
                        className="p-2 text-muted-foreground hover:text-destructive hover:bg-destructive/10 rounded-md transition-colors"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Compute Provider Tab */}
          {activeTab === "provider" && (
            <div className="space-y-6">
              <div>
                <h3 className="text-lg font-medium">Compute Provider</h3>
                <p className="text-sm text-muted-foreground">
                  Contribute your GPU to the Distensor network and earn money.
                </p>
              </div>

              {!user?.isProvider ? (
                // Not yet a provider - show onboarding
                <div className="rounded-xl border border-border p-6">
                  <div className="flex items-start gap-4">
                    <div className="flex h-12 w-12 items-center justify-center rounded-full bg-gradient-to-br from-green-500 to-emerald-600">
                      <Server className="h-6 w-6 text-white" />
                    </div>
                    <div className="flex-1">
                      <h4 className="font-semibold">Become a Compute Provider</h4>
                      <p className="mt-1 text-sm text-muted-foreground">
                        Have a GPU? Share your compute power with researchers and earn money 
                        while your machine is idle. Works with NVIDIA (CUDA), AMD (ROCm), 
                        and Apple Silicon (MLX).
                      </p>
                      <div className="mt-4 space-y-3">
                        <div className="flex items-center gap-2 text-sm">
                          <div className="h-5 w-5 rounded-full bg-green-500/10 flex items-center justify-center">
                            <Check className="h-3 w-3 text-green-600" />
                          </div>
                          <span>Get paid per task completed</span>
                        </div>
                        <div className="flex items-center gap-2 text-sm">
                          <div className="h-5 w-5 rounded-full bg-green-500/10 flex items-center justify-center">
                            <Check className="h-3 w-3 text-green-600" />
                          </div>
                          <span>Earn verification bonuses</span>
                        </div>
                        <div className="flex items-center gap-2 text-sm">
                          <div className="h-5 w-5 rounded-full bg-green-500/10 flex items-center justify-center">
                            <Check className="h-3 w-3 text-green-600" />
                          </div>
                          <span>Build reputation for higher-paying jobs</span>
                        </div>
                      </div>
                      <button
                        onClick={handleBecomeProvider}
                        disabled={becomeProviderLoading}
                        className="mt-6 inline-flex items-center justify-center rounded-md text-sm font-medium transition-colors bg-green-600 text-white hover:bg-green-700 h-10 py-2 px-6 disabled:opacity-50"
                      >
                        {becomeProviderLoading ? (
                          <>
                            <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                            Enabling...
                          </>
                        ) : (
                          "Enable Provider Mode"
                        )}
                      </button>
                    </div>
                  </div>
                </div>
              ) : (
                // Already a provider - show status and payout setup
                <div className="space-y-6">
                  {/* Provider Status */}
                  <div className="rounded-md border border-border p-4">
                    <div className="flex items-center gap-2 mb-4">
                      <div className="h-3 w-3 rounded-full bg-green-500"></div>
                      <span className="font-medium">Provider Mode Active</span>
                    </div>
                    <p className="text-sm text-muted-foreground">
                      You can now register workers and start earning. Download the worker app 
                      or use the CLI to connect your machine.
                    </p>
                    <div className="mt-4">
                      <code className="block bg-secondary/50 p-3 rounded-md text-sm font-mono">
                        pip install distensor[worker]<br />
                        distensor-worker start
                      </code>
                    </div>
                  </div>

                  {/* Payout Setup */}
                  <div className="rounded-md border border-border p-4">
                    <div className="flex items-center gap-2 mb-2">
                      <Wallet className="h-5 w-5" />
                      <h4 className="font-medium">Payout Settings</h4>
                    </div>
                    
                    {payoutStatus?.payoutEnabled ? (
                      <div className="flex items-center gap-2 text-sm text-green-600">
                        <Check className="h-4 w-4" />
                        <span>Payouts enabled via Stripe Connect</span>
                      </div>
                    ) : (
                      <div className="space-y-3">
                        <p className="text-sm text-muted-foreground">
                          Set up your payout method to receive earnings. We use Stripe Connect 
                          for secure, fast payouts to your bank account.
                        </p>
                        <button
                          onClick={handleSetupPayouts}
                          disabled={setupPayoutLoading}
                          className="inline-flex items-center justify-center rounded-md text-sm font-medium transition-colors bg-primary text-primary-foreground hover:bg-primary/90 h-9 py-2 px-4 disabled:opacity-50"
                        >
                          {setupPayoutLoading ? (
                            <>
                              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                              Setting up...
                            </>
                          ) : (
                            <>
                              Set Up Payouts
                              <ExternalLink className="ml-2 h-4 w-4" />
                            </>
                          )}
                        </button>
                      </div>
                    )}
                  </div>

                  {/* Worker Setup Instructions */}
                  <div className="rounded-md border border-border p-4">
                    <h4 className="font-medium mb-2">Quick Start Guide</h4>
                    <ol className="space-y-2 text-sm text-muted-foreground list-decimal list-inside">
                      <li>Install the worker package: <code className="bg-secondary/50 px-1 rounded">pip install distensor[worker]</code></li>
                      <li>Get your API key from the API Keys tab</li>
                      <li>Run: <code className="bg-secondary/50 px-1 rounded">distensor-worker start --api-key YOUR_KEY</code></li>
                      <li>Your worker will automatically connect and start receiving tasks</li>
                    </ol>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
