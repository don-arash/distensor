# disTensor Console (web UI)

A single React + TypeScript SPA at `apps/console` that serves three roles:

- **Trainer** (`dt_u_…` API key) — submit and monitor runs, view live loss
- **Provider** (`dt_p_…` API key) — manage Mac/CUDA/MLX workers, view live device metrics, track earnings
- **Admin** (`admin` scope) — global capacity, providers, workers

The view is selected from the API key prefix on sign-in. There is no
separate trainer-only or provider-only build.

## Layout

```
ui/
├── package.json            pnpm workspace root
├── pnpm-workspace.yaml
├── tsconfig.base.json
├── packages/
│   └── api-client/         shared TypeScript client + WS hooks
└── apps/
    └── console/            unified React SPA (Vite)
```

## Dev

```bash
make console-install     # one-time: pnpm install
make console-dev         # vite dev on http://localhost:5173

# In another shell, run the cloud API the console talks to:
make cloud-up            # postgres + redis + minio
make cloud-api           # http://localhost:8000  (vite proxies /api → here)
```

The Vite dev server proxies `/api/*` and `/ws/*` to `http://localhost:8000`
(override with `VITE_API_TARGET`).

## Build

```bash
make console-build
# → ui/apps/console/dist/
```

Serve `dist/` from any reverse proxy that also routes `/api/*` and `/ws/*`
to the FastAPI cloud server.

## Tech stack

- React 18 + TypeScript + Vite
- TanStack Query for server state
- Recharts for live charts (loss curve, memory utilization)
- Native `WebSocket` with exponential-backoff reconnect
- Zustand for auth state (API key persisted to localStorage)
- Plain CSS (no Tailwind/MUI) — see `src/styles.css`
