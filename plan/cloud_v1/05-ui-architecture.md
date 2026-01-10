# Production Plan 05: UI Architecture (Monorepo)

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

