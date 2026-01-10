# Production Plan 05: UI Architecture (Monorepo)

## Context: Where This Fits in disTensor

disTensor's value proposition requires accessible interfaces for both trainers and providers. While the core platform is Python-first (SDK, CLI, daemons), **dashboards and apps are essential for marketplace adoption**—especially for non-technical providers who want to earn revenue from their hardware.

### The User Experience Challenge

A compute marketplace has fundamentally different UX requirements than typical developer tools:

| Audience | Technical Level | Primary Needs |
|----------|-----------------|---------------|
| **ML Researchers** | High | CLI/SDK, programmatic control, debuggability |
| **ML Engineers** | Medium-High | Dashboards for monitoring, cost tracking |
| **Compute Providers** | Variable | Simple onboarding, earnings visibility, minimal config |
| **Platform Operators** | High | Admin tools, fraud detection, payout management |

The provider audience is particularly critical: if contributing compute is too complex, the marketplace won't have supply. This drives the need for a polished provider app that works across platforms.

### Why Monorepo

The decision to keep UI in the same repository as the Python backend enables:

1. **Atomic changes**: A single PR can update backend endpoints, proto schemas, and UI flows together
2. **Shared types**: OpenAPI-generated clients ensure frontend/backend type consistency
3. **Design coherence**: One design system (`ui/packages/ui-kit`) across all apps
4. **Simplified versioning**: UI releases can track backend releases

The tradeoff is build complexity—Python and TypeScript/React toolchains must coexist. This plan defines the boundary that keeps them isolated.

### Relationship to Existing Architecture

The UI layer consumes the HTTP API defined in Plan 04, which projects state from:

```
┌──────────────────────────────────────────────────────────────┐
│                         UI Layer                              │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐  │
│  │ Admin Dashboard│  │Trainer Dashboard│  │  Provider App  │  │
│  └───────┬────────┘  └───────┬────────┘  └───────┬────────┘  │
└──────────┼───────────────────┼───────────────────┼───────────┘
           │                   │                   │
           ▼                   ▼                   ▼
┌──────────────────────────────────────────────────────────────┐
│                   HTTP API (Plan 04)                          │
│          REST endpoints + WebSocket for live updates          │
└──────────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────────┐
│                   Cloud Services (Plan 03)                    │
│     Run Service │ Worker Registry │ Allocation │ Accounting  │
└──────────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────────┐
│                   Storage (Postgres/Redis)                    │
└──────────────────────────────────────────────────────────────┘
```

Critically, **dashboards never access workers directly**. All data flows through the cloud API, which enforces access control and aggregates telemetry.

### The Provider App Vision

The provider app has unique requirements compared to web dashboards:

1. **Cross-platform**: macOS (M-series Macs), Windows (gaming GPUs), Linux (cloud instances), eventually iOS/Android
2. **Daemon management**: Start/stop the worker daemon, configure resource limits
3. **Earnings focus**: Real-time earnings, payout history, tax/KYC (later)
4. **Low friction**: Non-technical users should onboard in minutes

React Native (via Expo) is proposed for the "everywhere" base, but iOS workers will require native components for actual compute (Python daemon won't run on iPhone). The app must handle the case where it's purely a monitoring/earnings interface, not a compute provider.

### Why This Matters for Adoption

The ML training market is dominated by cloud providers (AWS, GCP, Azure) and centralized platforms (Lambda Labs, CoreWeave). disTensor's differentiation is:

- **Decentralization**: Anyone can provide compute, not just datacenters
- **Cost efficiency**: Consumer hardware at consumer prices
- **Accessibility**: No infrastructure expertise required to participate

Polished dashboards and apps are essential to delivering on that accessibility promise. A command-line-only platform will only attract technical users, limiting both supply and demand.

---

## Goal
Provide UI for:
- **Cloud admin dashboard** (operations, providers, payouts, fraud/risk)
- **Trainer dashboard** (runs, costs, progress, artifacts)
- **Provider app** (worker onboarding, status, earnings) with “platform-specific app” ambitions

You chose: **monorepo**.

## Design Choice: Keep UI in This Repo Under `ui/`
Proposed layout:
- `ui/apps/admin-dashboard` (React web)
- `ui/apps/trainer-dashboard` (React web)
- `ui/apps/provider-app` (React Native/Expo or similar “everywhere” base)
- `ui/packages/api-client` (generated client from OpenAPI; shared across apps)
- `ui/packages/ui-kit` (shared components/design system)

### Why This Choice
- Single PR can update:
  - cloud backend endpoints
  - schema types
  - UI flows
- Shared components and a single design system early on
- Easier to keep dashboards consistent with backend evolution

### Constraints
- Must keep **Python packaging** isolated from Node/TS dependency trees.
- CI must run Python tests and UI builds independently.
- Access control becomes critical: admin vs trainer vs provider scopes.

## Design Choice: UI Uses HTTP APIs (Not gRPC)
Dashboards should talk to the cloud via HTTP:
- REST/JSON with OpenAPI
- WebSocket or Server-Sent Events for live updates

Constraints:
- Browser networking and auth flows are much simpler with HTTP than gRPC.
- Dashboards must never need direct connectivity to worker gRPC endpoints.

## UI Domain Model (What Users See)
### Trainer dashboard
- Runs list (filterable): status, start time, workers used, region, cost to date
- Run detail:
  - progress: epoch/step, throughput, loss history
  - worker allocation summary
  - artifacts: latest checkpoint pointer(s)
  - cost burn graph and breakdown

### Admin dashboard
- Providers list: status, trust score, payout status
- Workers view: uptime, capabilities, software versions, failures
- Runs overview: anomalies, abuse detection
- Pricing and payouts: rules, ledger, invoices

### Provider app
- Enroll device, manage worker daemon config
- View earnings, payout methods, tax/KYC status (later)

## Realtime Update Strategy
Two streams:
- **Control plane events** (run status changes, allocation changes, worker health) via WebSocket/SSE
- **Telemetry** (metrics/logs) pulled from telemetry store or summarized into control-plane tables

Constraint:
- avoid building dashboards on “tailing logs directly from workers”; everything should be proxied/aggregated by cloud services.

## Monorepo Build/CI Constraints
Recommended discipline:
- `Makefile` remains Python-first.
- UI build lives under `ui/` and uses its own toolchain.
- Separate CI jobs:
  - Python: lint/test
  - UI: typecheck/lint/build
  - (optional) integration: start hub + minimal UI e2e smoke tests

## Platform Constraint: iPhone / Mobile Workers
Important: the existing worker daemon is Python. iOS workers will likely require a native app.

Design choice to keep compatibility:
- mobile worker speaks the same **protocol** (protobuf schema) and reports the same **capabilities**,
  but is not necessarily running the same Python runtime.

This still preserves “one backend contract” while acknowledging platform reality.

