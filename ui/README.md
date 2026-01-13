# disTensor Cloud UI

This monorepo contains the web interfaces for disTensor Cloud:

- **Trainer Dashboard** - For ML practitioners to manage training runs
- **Admin Dashboard** - For platform operators to manage providers and runs
- **Provider App** - For compute providers to manage their workers

## Structure

```
ui/
├── apps/
│   ├── trainer-dashboard/    # Trainer-facing dashboard
│   ├── admin-dashboard/      # Admin operations dashboard
│   └── provider-app/         # Provider earnings/worker app
└── packages/
    ├── api-client/           # Generated API client from OpenAPI
    ├── ui-kit/               # Shared component library
    └── shared/               # Shared utilities and types
```

## Getting Started

### Prerequisites

- Node.js >= 18
- pnpm >= 8

### Installation

```bash
cd ui
pnpm install
```

### Development

```bash
# Start all apps
pnpm dev

# Start specific app
pnpm dev:trainer
pnpm dev:admin
pnpm dev:provider
```

### Generate API Client

```bash
# Export OpenAPI spec from backend
python -m distensor.cloud.api.main --export-openapi > openapi.json

# Generate client
pnpm generate-api
```

### Build

```bash
pnpm build
```

## Tech Stack

- **Framework**: React 18 + Vite
- **Language**: TypeScript
- **Styling**: TailwindCSS
- **State Management**: React Query (TanStack Query)
- **Routing**: React Router
- **Components**: Custom UI Kit
