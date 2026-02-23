"use client";

import { useAuth } from "@/contexts/AuthContext";
import { api } from "@/lib/api";
import {
  AlertCircle,
  ArrowUpRight,
  CheckCircle,
  Clock,
  ExternalLink,
  Loader2,
  Server,
  TrendingUp,
  Wallet,
} from "lucide-react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";

interface Balance {
  pendingBalanceUsd: string;
  totalEarnedUsd: string;
  totalPaidOutUsd: string;
  payoutEnabled: boolean;
  stripeConnectId: boolean;
}

interface Payout {
  id: string;
  amountUsd: string;
  status: string;
  periodStart: string;
  periodEnd: string;
  initiatedAt: string | null;
  completedAt: string | null;
  createdAt: string;
}

interface Worker {
  id: string;
  name: string | null;
  backendType: string;
  status: string;
  totalEarnedUsd: string;
  pendingPayoutUsd: string;
  tasksCompleted: number;
  reputationScore: number;
}

export default function EarningsPage() {
  const { user } = useAuth();
  const router = useRouter();
  const searchParams = useSearchParams();
  const [balance, setBalance] = useState<Balance | null>(null);
  const [payouts, setPayouts] = useState<Payout[]>([]);
  const [workers, setWorkers] = useState<Worker[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [withdrawing, setWithdrawing] = useState(false);
  const [setupLoading, setSetupLoading] = useState(false);
  const [connectStatus, setConnectStatus] = useState<string | null>(null);

  useEffect(() => {
    // Check for Stripe Connect redirect
    const stripeParam = searchParams.get("stripe");
    if (stripeParam === "complete") {
      checkConnectStatus();
      window.history.replaceState({}, "", "/earnings");
    }
  }, [searchParams]);

  useEffect(() => {
    if (!user?.isProvider) {
      router.push("/settings?tab=provider");
      return;
    }
    fetchData();
  }, [user, router]);

  const fetchData = async () => {
    setLoading(true);
    try {
      const [balanceRes, payoutsRes, workersRes] = await Promise.allSettled([
        api.get<Balance>("/payouts/balance"),
        api.get<{ payouts: Payout[] }>("/payouts"),
        api.get<{ workers: Worker[] }>("/workers"),
      ]);

      if (balanceRes.status === "fulfilled") setBalance(balanceRes.value);
      if (payoutsRes.status === "fulfilled") setPayouts(payoutsRes.value.payouts);
      if (workersRes.status === "fulfilled") setWorkers(workersRes.value.workers);
    } catch (err: any) {
      setError(err.message || "Failed to load earnings data");
    } finally {
      setLoading(false);
    }
  };

  const checkConnectStatus = async () => {
    try {
      const status = await api.get<{ status: string; payoutEnabled: boolean }>("/payouts/status");
      setConnectStatus(status.status);
      if (status.payoutEnabled) {
        fetchData(); // Refresh data
      }
    } catch (err) {
      console.error("Failed to check Connect status", err);
    }
  };

  const handleSetupPayouts = async () => {
    setSetupLoading(true);
    try {
      const response = await api.post<{ status: string; onboardingUrl?: string }>("/payouts/setup", {});
      if (response.onboardingUrl) {
        window.location.href = response.onboardingUrl;
      } else if (response.status === "complete") {
        setConnectStatus("complete");
        fetchData();
      }
    } catch (err: any) {
      setError(err.message || "Failed to set up payouts");
    } finally {
      setSetupLoading(false);
    }
  };

  const handleWithdraw = async () => {
    if (!confirm("Are you sure you want to withdraw your pending balance?")) return;

    setWithdrawing(true);
    try {
      await api.post("/payouts/withdraw", {});
      fetchData(); // Refresh data
    } catch (err: any) {
      setError(err.message || "Withdrawal failed");
    } finally {
      setWithdrawing(false);
    }
  };

  if (loading) {
    return (
      <div className="flex h-[50vh] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
      </div>
    );
  }

  if (!user?.isProvider) {
    return null; // Redirect handled in useEffect
  }

  const pendingBalance = parseFloat(balance?.pendingBalanceUsd || "0");
  const canWithdraw = pendingBalance >= 10.0 && balance?.payoutEnabled;

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-3xl font-bold tracking-tight">Earnings</h2>
        <p className="text-muted-foreground">
          Track your earnings and manage payouts as a compute provider.
        </p>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-lg bg-destructive/10 p-4 text-destructive">
          <AlertCircle className="h-4 w-4" />
          <p>{error}</p>
          <button onClick={() => setError("")} className="ml-auto text-sm underline">
            Dismiss
          </button>
        </div>
      )}

      {connectStatus === "complete" && (
        <div className="flex items-center gap-2 rounded-lg bg-green-500/10 p-4 text-green-600">
          <CheckCircle className="h-4 w-4" />
          <p>Stripe Connect setup complete! You can now receive payouts.</p>
        </div>
      )}

      {/* Payout Setup Banner */}
      {!balance?.payoutEnabled && (
        <div className="rounded-xl border border-yellow-500/20 bg-yellow-500/5 p-6">
          <div className="flex items-start gap-4">
            <div className="flex h-10 w-10 items-center justify-center rounded-full bg-yellow-500/10">
              <Wallet className="h-5 w-5 text-yellow-600" />
            </div>
            <div className="flex-1">
              <h3 className="font-semibold text-yellow-600">Set up payouts to receive earnings</h3>
              <p className="mt-1 text-sm text-muted-foreground">
                Connect your bank account or debit card via Stripe to receive your earnings.
                This only takes a few minutes.
              </p>
              <button
                onClick={handleSetupPayouts}
                disabled={setupLoading}
                className="mt-4 inline-flex items-center justify-center rounded-md text-sm font-medium transition-colors bg-yellow-600 text-white hover:bg-yellow-700 h-9 py-2 px-4 disabled:opacity-50"
              >
                {setupLoading ? (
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
          </div>
        </div>
      )}

      {/* Stats Cards */}
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-border bg-card p-6">
          <div className="flex items-center gap-2 text-muted-foreground">
            <Wallet className="h-4 w-4" />
            <span className="text-sm font-medium">Pending Balance</span>
          </div>
          <p className="mt-2 text-2xl font-bold">${balance?.pendingBalanceUsd || "0.00"}</p>
          <p className="text-xs text-muted-foreground">
            {canWithdraw ? "Ready to withdraw" : pendingBalance > 0 ? "Min $10 to withdraw" : "No pending earnings"}
          </p>
        </div>

        <div className="rounded-xl border border-border bg-card p-6">
          <div className="flex items-center gap-2 text-muted-foreground">
            <TrendingUp className="h-4 w-4" />
            <span className="text-sm font-medium">Total Earned</span>
          </div>
          <p className="mt-2 text-2xl font-bold">${balance?.totalEarnedUsd || "0.00"}</p>
          <p className="text-xs text-muted-foreground">Lifetime earnings</p>
        </div>

        <div className="rounded-xl border border-border bg-card p-6">
          <div className="flex items-center gap-2 text-muted-foreground">
            <ArrowUpRight className="h-4 w-4" />
            <span className="text-sm font-medium">Total Paid Out</span>
          </div>
          <p className="mt-2 text-2xl font-bold">${balance?.totalPaidOutUsd || "0.00"}</p>
          <p className="text-xs text-muted-foreground">Successfully withdrawn</p>
        </div>

        <div className="rounded-xl border border-border bg-card p-6">
          <div className="flex items-center gap-2 text-muted-foreground">
            <Server className="h-4 w-4" />
            <span className="text-sm font-medium">Active Workers</span>
          </div>
          <p className="mt-2 text-2xl font-bold">
            {workers.filter((w) => w.status === "online" || w.status === "busy").length}
          </p>
          <p className="text-xs text-muted-foreground">
            {workers.length} total workers
          </p>
        </div>
      </div>

      {/* Withdraw Button */}
      {balance?.payoutEnabled && pendingBalance > 0 && (
        <div className="flex items-center justify-between rounded-xl border border-border bg-card p-6">
          <div>
            <h3 className="font-semibold">Ready to withdraw</h3>
            <p className="text-sm text-muted-foreground">
              You have ${balance.pendingBalanceUsd} available for withdrawal.
            </p>
          </div>
          <button
            onClick={handleWithdraw}
            disabled={!canWithdraw || withdrawing}
            className="inline-flex items-center justify-center rounded-md text-sm font-medium transition-colors bg-primary text-primary-foreground hover:bg-primary/90 h-10 py-2 px-6 disabled:opacity-50"
          >
            {withdrawing ? (
              <>
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                Processing...
              </>
            ) : (
              <>
                Withdraw ${balance.pendingBalanceUsd}
              </>
            )}
          </button>
        </div>
      )}

      {/* Workers Earnings */}
      {workers.length > 0 && (
        <div className="rounded-xl border border-border bg-card p-6">
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-semibold">Earnings by Worker</h3>
            <Link href="/workers" className="text-sm text-primary hover:underline">
              Manage workers
            </Link>
          </div>
          <div className="space-y-4">
            {workers.map((worker) => (
              <div
                key={worker.id}
                className="flex items-center justify-between py-3 border-b border-border last:border-0"
              >
                <div className="flex items-center gap-4">
                  <div
                    className={`flex h-10 w-10 items-center justify-center rounded-full ${worker.status === "online"
                      ? "bg-green-500/10 text-green-600"
                      : worker.status === "busy"
                        ? "bg-blue-500/10 text-blue-600"
                        : "bg-secondary text-muted-foreground"
                      }`}
                  >
                    <Server className="h-5 w-5" />
                  </div>
                  <div>
                    <p className="font-medium">{worker.name || worker.id.slice(0, 8)}</p>
                    <p className="text-xs text-muted-foreground capitalize">
                      {worker.backendType} • {worker.status} • {worker.tasksCompleted} tasks
                    </p>
                  </div>
                </div>
                <div className="text-right">
                  <p className="font-semibold">${worker.totalEarnedUsd}</p>
                  <p className="text-xs text-muted-foreground">
                    ${worker.pendingPayoutUsd} pending
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Payout History */}
      <div className="rounded-xl border border-border bg-card p-6">
        <h3 className="font-semibold mb-4">Payout History</h3>
        {payouts.length === 0 ? (
          <div className="text-center py-8 text-muted-foreground">
            <Clock className="mx-auto h-8 w-8 mb-2" />
            <p>No payouts yet</p>
            <p className="text-sm">Complete tasks to start earning!</p>
          </div>
        ) : (
          <div className="space-y-3">
            {payouts.map((payout) => (
              <div
                key={payout.id}
                className="flex items-center justify-between py-3 border-b border-border last:border-0"
              >
                <div>
                  <p className="font-medium">${payout.amountUsd}</p>
                  <p className="text-xs text-muted-foreground">
                    {new Date(payout.periodStart).toLocaleDateString()} -{" "}
                    {new Date(payout.periodEnd).toLocaleDateString()}
                  </p>
                </div>
                <div className="flex items-center gap-4">
                  <span
                    className={`inline-flex items-center rounded-full px-2 py-1 text-xs font-medium ${payout.status === "completed"
                      ? "bg-green-500/10 text-green-600"
                      : payout.status === "processing"
                        ? "bg-blue-500/10 text-blue-600"
                        : payout.status === "failed"
                          ? "bg-red-500/10 text-red-600"
                          : "bg-secondary text-muted-foreground"
                      }`}
                  >
                    {payout.status}
                  </span>
                  {payout.completedAt && (
                    <span className="text-xs text-muted-foreground">
                      {new Date(payout.completedAt).toLocaleDateString()}
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

