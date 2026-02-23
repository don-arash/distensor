"use client";

import { useState, useEffect } from "react";
import { 
  CreditCard, 
  Receipt, 
  Clock, 
  DollarSign, 
  Plus, 
  Trash2,
  ExternalLink,
  Loader2,
  AlertCircle,
  CheckCircle
} from "lucide-react";
import { useAuth } from "@/contexts/AuthContext";
import { api } from "@/lib/api";
import { useSearchParams } from "next/navigation";

interface UsageData {
  periodStart: string;
  periodEnd: string;
  gpuHours: number;
  gpuSeconds: number;
  tasksCompleted: number;
  dataTransferredGb: number;
  totalCostUsd: string;
}

interface Invoice {
  id: string;
  amountUsd: string;
  status: string;
  periodStart: string;
  periodEnd: string;
  dueDate: string | null;
  paidAt: string | null;
  createdAt: string;
}

interface PaymentMethod {
  id: string;
  brand: string;
  last4: string;
  expMonth: number;
  expYear: number;
  isDefault: boolean;
}

interface Balance {
  availableCreditsUsd: string;
  pendingChargesUsd: string;
  unpaidInvoicesUsd: string;
  totalOwedUsd: string;
  lastPaymentDate: string | null;
  lastPaymentAmountUsd: string | null;
  hasPaymentMethod: boolean;
}

export default function BillingPage() {
  const { user } = useAuth();
  const searchParams = useSearchParams();
  const [activeTab, setActiveTab] = useState<"overview" | "invoices" | "payment">("overview");
  const [usage, setUsage] = useState<UsageData | null>(null);
  const [invoices, setInvoices] = useState<Invoice[]>([]);
  const [paymentMethods, setPaymentMethods] = useState<PaymentMethod[]>([]);
  const [balance, setBalance] = useState<Balance | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [setupSuccess, setSetupSuccess] = useState(false);

  useEffect(() => {
    // Check for setup success from Stripe redirect
    if (searchParams.get("setup") === "complete") {
      setSetupSuccess(true);
      setActiveTab("payment");
      // Clear the URL param
      window.history.replaceState({}, "", "/billing");
    }
  }, [searchParams]);

  useEffect(() => {
    fetchData();
  }, []);

  const fetchData = async () => {
    setLoading(true);
    try {
      const [usageRes, invoicesRes, methodsRes, balanceRes] = await Promise.allSettled([
        api.get<UsageData>("/billing/usage"),
        api.get<{ invoices: Invoice[] }>("/billing/invoices"),
        api.get<{ paymentMethods: PaymentMethod[] }>("/billing/payment-methods"),
        api.get<Balance>("/billing/balance"),
      ]);

      if (usageRes.status === "fulfilled") setUsage(usageRes.value);
      if (invoicesRes.status === "fulfilled") setInvoices(invoicesRes.value.invoices);
      if (methodsRes.status === "fulfilled") setPaymentMethods(methodsRes.value.paymentMethods);
      if (balanceRes.status === "fulfilled") setBalance(balanceRes.value);
    } catch (err: any) {
      setError(err.message || "Failed to load billing data");
    } finally {
      setLoading(false);
    }
  };

  const handleAddPaymentMethod = async () => {
    try {
      const response = await api.post<{ url: string }>("/billing/payment-method", {});
      if (response.url) {
        window.location.href = response.url;
      }
    } catch (err: any) {
      setError(err.message || "Failed to set up payment method");
    }
  };

  const handleRemovePaymentMethod = async (id: string) => {
    if (!confirm("Are you sure you want to remove this payment method?")) return;
    try {
      await api.delete(`/billing/payment-methods/${id}`);
      setPaymentMethods(paymentMethods.filter((pm) => pm.id !== id));
    } catch (err: any) {
      setError(err.message || "Failed to remove payment method");
    }
  };

  const handlePayInvoice = async (invoiceId: string) => {
    try {
      await api.post(`/billing/invoices/${invoiceId}/pay`, {});
      // Refresh data
      fetchData();
    } catch (err: any) {
      setError(err.message || "Payment failed");
    }
  };

  if (loading) {
    return (
      <div className="flex h-[50vh] items-center justify-center">
        <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
      </div>
    );
  }

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-3xl font-bold tracking-tight">Billing</h2>
        <p className="text-muted-foreground">
          Manage your billing, payment methods, and invoices.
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

      {setupSuccess && (
        <div className="flex items-center gap-2 rounded-lg bg-green-500/10 p-4 text-green-600">
          <CheckCircle className="h-4 w-4" />
          <p>Payment method added successfully!</p>
          <button onClick={() => setSetupSuccess(false)} className="ml-auto text-sm underline">
            Dismiss
          </button>
        </div>
      )}

      {/* Tabs */}
      <div className="border-b border-border">
        <nav className="-mb-px flex space-x-8">
          {[
            { id: "overview", label: "Overview", icon: DollarSign },
            { id: "invoices", label: "Invoices", icon: Receipt },
            { id: "payment", label: "Payment Methods", icon: CreditCard },
          ].map((tab) => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id as any)}
              className={`flex items-center gap-2 border-b-2 px-1 py-4 text-sm font-medium transition-colors ${
                activeTab === tab.id
                  ? "border-primary text-primary"
                  : "border-transparent text-muted-foreground hover:border-border hover:text-foreground"
              }`}
            >
              <tab.icon className="h-4 w-4" />
              {tab.label}
            </button>
          ))}
        </nav>
      </div>

      {/* Overview Tab */}
      {activeTab === "overview" && (
        <div className="space-y-6">
          {/* Balance Cards */}
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-border bg-card p-6">
              <div className="flex items-center gap-2 text-muted-foreground">
                <Clock className="h-4 w-4" />
                <span className="text-sm font-medium">Current Period</span>
              </div>
              <p className="mt-2 text-2xl font-bold">${usage?.totalCostUsd || "0.00"}</p>
              <p className="text-xs text-muted-foreground">
                {usage?.gpuHours.toFixed(1)} GPU hours used
              </p>
            </div>

            <div className="rounded-xl border border-border bg-card p-6">
              <div className="flex items-center gap-2 text-muted-foreground">
                <Receipt className="h-4 w-4" />
                <span className="text-sm font-medium">Pending Charges</span>
              </div>
              <p className="mt-2 text-2xl font-bold">${balance?.pendingChargesUsd || "0.00"}</p>
              <p className="text-xs text-muted-foreground">Not yet invoiced</p>
            </div>

            <div className="rounded-xl border border-border bg-card p-6">
              <div className="flex items-center gap-2 text-muted-foreground">
                <DollarSign className="h-4 w-4" />
                <span className="text-sm font-medium">Total Owed</span>
              </div>
              <p className="mt-2 text-2xl font-bold">${balance?.totalOwedUsd || "0.00"}</p>
              <p className="text-xs text-muted-foreground">
                {parseFloat(balance?.unpaidInvoicesUsd || "0") > 0
                  ? `$${balance?.unpaidInvoicesUsd} in unpaid invoices`
                  : "No unpaid invoices"}
              </p>
            </div>

            <div className="rounded-xl border border-border bg-card p-6">
              <div className="flex items-center gap-2 text-muted-foreground">
                <CreditCard className="h-4 w-4" />
                <span className="text-sm font-medium">Payment Method</span>
              </div>
              <p className="mt-2 text-2xl font-bold">
                {balance?.hasPaymentMethod ? "Active" : "None"}
              </p>
              {!balance?.hasPaymentMethod && (
                <button
                  onClick={handleAddPaymentMethod}
                  className="mt-2 text-xs text-primary hover:underline"
                >
                  Add payment method
                </button>
              )}
            </div>
          </div>

          {/* Usage Summary */}
          <div className="rounded-xl border border-border bg-card p-6">
            <h3 className="font-semibold mb-4">Current Period Usage</h3>
            <div className="grid gap-6 md:grid-cols-3">
              <div>
                <p className="text-sm text-muted-foreground">GPU Hours</p>
                <p className="text-xl font-semibold">{usage?.gpuHours.toFixed(2) || "0.00"}</p>
              </div>
              <div>
                <p className="text-sm text-muted-foreground">Tasks Completed</p>
                <p className="text-xl font-semibold">{usage?.tasksCompleted || 0}</p>
              </div>
              <div>
                <p className="text-sm text-muted-foreground">Data Transferred</p>
                <p className="text-xl font-semibold">
                  {usage?.dataTransferredGb.toFixed(2) || "0.00"} GB
                </p>
              </div>
            </div>
            <p className="mt-4 text-xs text-muted-foreground">
              Billing period: {usage ? new Date(usage.periodStart).toLocaleDateString() : "—"} -{" "}
              {usage ? new Date(usage.periodEnd).toLocaleDateString() : "—"}
            </p>
          </div>

          {/* Recent Invoices */}
          {invoices.length > 0 && (
            <div className="rounded-xl border border-border bg-card p-6">
              <div className="flex items-center justify-between mb-4">
                <h3 className="font-semibold">Recent Invoices</h3>
                <button
                  onClick={() => setActiveTab("invoices")}
                  className="text-sm text-primary hover:underline"
                >
                  View all
                </button>
              </div>
              <div className="space-y-3">
                {invoices.slice(0, 3).map((invoice) => (
                  <div
                    key={invoice.id}
                    className="flex items-center justify-between py-2 border-b border-border last:border-0"
                  >
                    <div>
                      <p className="text-sm font-medium">
                        {new Date(invoice.periodStart).toLocaleDateString()} -{" "}
                        {new Date(invoice.periodEnd).toLocaleDateString()}
                      </p>
                      <p className="text-xs text-muted-foreground">
                        {new Date(invoice.createdAt).toLocaleDateString()}
                      </p>
                    </div>
                    <div className="flex items-center gap-4">
                      <span className="text-sm font-semibold">${invoice.amountUsd}</span>
                      <span
                        className={`inline-flex items-center rounded-full px-2 py-1 text-xs font-medium ${
                          invoice.status === "paid"
                            ? "bg-green-500/10 text-green-600"
                            : invoice.status === "open"
                            ? "bg-yellow-500/10 text-yellow-600"
                            : "bg-secondary text-muted-foreground"
                        }`}
                      >
                        {invoice.status}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Invoices Tab */}
      {activeTab === "invoices" && (
        <div className="space-y-6">
          {invoices.length === 0 ? (
            <div className="rounded-xl border border-border p-12 text-center">
              <Receipt className="mx-auto h-12 w-12 text-muted-foreground" />
              <h3 className="mt-4 text-lg font-semibold">No invoices yet</h3>
              <p className="mt-2 text-sm text-muted-foreground">
                Invoices will appear here when you start using Distensor.
              </p>
            </div>
          ) : (
            <div className="rounded-xl border border-border overflow-hidden">
              <table className="w-full">
                <thead className="bg-secondary/50">
                  <tr>
                    <th className="px-6 py-3 text-left text-xs font-medium text-muted-foreground uppercase tracking-wider">
                      Period
                    </th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-muted-foreground uppercase tracking-wider">
                      Amount
                    </th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-muted-foreground uppercase tracking-wider">
                      Status
                    </th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-muted-foreground uppercase tracking-wider">
                      Due Date
                    </th>
                    <th className="px-6 py-3 text-right text-xs font-medium text-muted-foreground uppercase tracking-wider">
                      Actions
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {invoices.map((invoice) => (
                    <tr key={invoice.id}>
                      <td className="px-6 py-4 whitespace-nowrap text-sm">
                        {new Date(invoice.periodStart).toLocaleDateString()} -{" "}
                        {new Date(invoice.periodEnd).toLocaleDateString()}
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap text-sm font-medium">
                        ${invoice.amountUsd}
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span
                          className={`inline-flex items-center rounded-full px-2 py-1 text-xs font-medium ${
                            invoice.status === "paid"
                              ? "bg-green-500/10 text-green-600"
                              : invoice.status === "open"
                              ? "bg-yellow-500/10 text-yellow-600"
                              : "bg-secondary text-muted-foreground"
                          }`}
                        >
                          {invoice.status}
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap text-sm text-muted-foreground">
                        {invoice.dueDate
                          ? new Date(invoice.dueDate).toLocaleDateString()
                          : "—"}
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap text-right text-sm">
                        {invoice.status === "open" && (
                          <button
                            onClick={() => handlePayInvoice(invoice.id)}
                            className="text-primary hover:underline"
                          >
                            Pay Now
                          </button>
                        )}
                        {invoice.status === "paid" && invoice.paidAt && (
                          <span className="text-muted-foreground">
                            Paid {new Date(invoice.paidAt).toLocaleDateString()}
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* Payment Methods Tab */}
      {activeTab === "payment" && (
        <div className="space-y-6">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-lg font-medium">Payment Methods</h3>
              <p className="text-sm text-muted-foreground">
                Manage your payment methods for billing.
              </p>
            </div>
            <button
              onClick={handleAddPaymentMethod}
              className="inline-flex items-center justify-center rounded-md text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 bg-primary text-primary-foreground hover:bg-primary/90 h-9 py-2 px-4"
            >
              <Plus className="mr-2 h-4 w-4" />
              Add Payment Method
            </button>
          </div>

          {paymentMethods.length === 0 ? (
            <div className="rounded-xl border border-border p-12 text-center">
              <CreditCard className="mx-auto h-12 w-12 text-muted-foreground" />
              <h3 className="mt-4 text-lg font-semibold">No payment methods</h3>
              <p className="mt-2 text-sm text-muted-foreground">
                Add a payment method to pay for your usage.
              </p>
              <button
                onClick={handleAddPaymentMethod}
                className="mt-4 inline-flex items-center justify-center rounded-md text-sm font-medium transition-colors bg-primary text-primary-foreground hover:bg-primary/90 h-9 py-2 px-4"
              >
                <Plus className="mr-2 h-4 w-4" />
                Add Payment Method
              </button>
            </div>
          ) : (
            <div className="space-y-4">
              {paymentMethods.map((pm) => (
                <div
                  key={pm.id}
                  className="flex items-center justify-between rounded-lg border border-border p-4"
                >
                  <div className="flex items-center gap-4">
                    <div className="flex h-10 w-10 items-center justify-center rounded-md bg-secondary">
                      <CreditCard className="h-5 w-5" />
                    </div>
                    <div>
                      <p className="font-medium capitalize">
                        {pm.brand} •••• {pm.last4}
                      </p>
                      <p className="text-sm text-muted-foreground">
                        Expires {pm.expMonth}/{pm.expYear}
                      </p>
                    </div>
                  </div>
                  <button
                    onClick={() => handleRemovePaymentMethod(pm.id)}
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
    </div>
  );
}

