"use client";

import { Shield } from "lucide-react";

export default function VerificationPage() {
  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-3xl font-bold tracking-tight">Verification</h2>
        <p className="text-muted-foreground">Monitor peer verification status and disputes.</p>
      </div>

      <div className="rounded-lg border border-dashed border-border p-12 text-center">
        <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-secondary">
          <Shield className="h-6 w-6 text-muted-foreground" />
        </div>
        <h3 className="mt-4 text-lg font-semibold">No verification data</h3>
        <p className="mt-2 text-sm text-muted-foreground">
          Verification stats will appear here once you submit jobs or run workers.
        </p>
      </div>
    </div>
  );
}

