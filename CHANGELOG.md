## v0.6.0 (2026-05-06)

### Feat

- **hub**: worker-initiated reverse control tunnel (ADR-0006, #34)

## v0.5.0 (2026-05-06)

### Feat

- **cloud**: daily metric/run rollups and rollup-backed usage endpoints (#60)

## v0.4.0 (2026-05-06)

### Feat

- **cloud**: persist per-step run history and expose /runs/{id}/history

## v0.3.4 (2026-04-28)

### Feat

- **console**: admin worker list shows health badge
- **console**: show HealthPanel on worker detail
- **console**: HealthPanel component
- **api-client**: add worker health endpoints + types
- **cloud**: admin worker health endpoint + health_summary on list
- **cloud**: expose GET /workers/{id}/health for providers
- **cloud**: add WorkerHealth schemas
- **hub**: persist worker health snapshots on heartbeat
- **cloud**: store worker health snapshots in Redis
- **node**: include WorkerHealth in heartbeats
- **node**: add worker-side health snapshot module
- **proto**: add WorkerHealth field to HeartbeatNodeRequest

### Fix

- **console**: use card class in HealthPanel for consistent styling

### Refactor

- **tests**: remove unused _FakeProviderAuth in admin health tests
- **node**: drop redundant comment and detail var collision in health module
- **proto**: drop descriptive comments and use Timestamp for captured_at

## v0.3.3 (2026-04-28)

### Fix

- **console**: stabilize empty mesh + add OG share image

## v0.3.2 (2026-04-27)

### Fix

- **cloud/config**: normalize DISTENSOR_ENV aliases
- **cloud,console**: repair email/password registration journey

## v0.3.1 (2026-04-27)

## v0.3.0 (2026-04-25)

### Fix

- **docs**: correct drift in trainer-facing code samples (#72) (#79)
- **tp**: row-parallel g operator + col→row fusion (#68, #69 Phase 1) (#70)

## v0.2.1 (2026-04-24)

### Feat

- **ci**: gRPC sandbox integration gate with multi-step + grad-accum
- **testing**: consolidated numerical-parity harness
- **ui**: compute consumed card on run detail page
- **ui**: replace provider earnings placeholder with compute contribution panel
- **ui**: total_flops type + formatFlops helper
- **training**: flops_per_step helper for CloudProgressCallback
- **cloud**: expose total_flops on /usage/run and /usage/provider
- **cloud**: aggregate total_flops in UsageSummary and ProviderUsage
- **training**: CloudProgressCallback posts per-step progress
- **cloud**: accept loss/grad_norm/flops on /runs/{id}/progress
- **cloud**: emit STEP_COMPLETED ledger events from update_progress
- **cloud**: alembic migration adding ledger_events.flops and nullable worker_id
- **cloud**: add flops column to LedgerEvent, relax worker_id to nullable
- **logging**: bolder palette + FORCE_COLOR in docker compose
- **logging**: colorize console logs via ColorFormatter

### Fix

- **tp**: insert Megatron g operator at col-parallel inputs

## v0.2.0 (2026-04-19)

### Feat

- **provider**: Linux installer, auto-update with versioned venvs

### Fix

- **cloud**: advertise hub endpoint explicitly for split deployments
- **console**: drop unused Logo helper from landing route

## v0.1.4 (2026-04-19)

## v0.1.3 (2026-04-19)

## v0.1.2 (2026-04-19)

## v0.1.1 (2026-04-19)

## v0.1.0 (2026-04-19)

### Feat

- **distribution**: publish distensor, distensor-server, distensor-tui to PyPI
- **tui**: surface accelerator name + MLX vs MPS forward bench
- **docker**: provider image installing from cloud PEP 503 index
- **hub**: wire MeshServiceImpl lease reaper into hub lifecycle (#20)
- **hub**: real per-worker GetDiagnostics via worker fan-out (#12)
- **hub**: background lease reaper on MeshServiceImpl (#20)
- **hub**: Redis-backed MeshLeaseStore for cross-restart durability (#20)
- **topology**: unify rank assignment across cloud/hub/worker (ADR-0007, #14)
- **tls**: end-to-end TLS for hub→worker channel + dev cert tooling
- **network**: fix hub/worker reachability for remote-hub deployments
- **node**: add --tls flag for HTTPS-fronted hubs
- **console**: rebuild landing page hero and computation graph
- **console**: redesign overview with live mesh visualization
- **tui**: rewrite onboarding flow and align colors with design tokens
- **tui**: add arrow key navigation and focus styling to sidebar
- **console**: rename CSS variables in TSX inline styles
- **docs**: migrate custom.css to new teal palette and Inter font
- **console**: migrate styles.css to design token semantics
- **console**: wire design-tokens package import and switch fonts to Inter
- **ui**: add @distensor/design-tokens package with two-tier token system
- **tui**: rewrite app with sidebar + ContentSwitcher layout
- **tui**: add content panels (dashboard, health, logs, settings)
- **tui**: add MetricCard, WorkTable, HealthStrip, LogViewer widgets
- **tui**: add Sidebar widget with logo, nav, and connection status
- **comm**: export discover_public_address
- **sync**: add distributed mode to DPSyncExecutor with P2P AllReduce
- **node**: use P2PConnectionFactory for NAT-aware TP peer connections
- **node**: STUN discovery at startup, include public_endpoint in registration
- **comm**: add P2PConnectionFactory with NAT-aware endpoint resolution
- **hub**: include public_address in topology responses
- **hub**: store and propagate public_endpoint from node registration
- **comm**: add discover_public_address() for STUN discovery at startup
- **proto**: add public_endpoint fields for NAT traversal
- **console**: dual-role accounts with onboarding and settings
- **console**: add Google OAuth sign-in button and callback flow
- **auth**: add Google OAuth 2.0 login with JWT session tokens
- **auth**: accept v2 dt_u_/dt_p_ keys alongside legacy dst_ format
- **sandbox**: sweep grad_correctness across optimizers x dtypes
- **checkpoint**: fix distributed save path and add numerical validation
- **node**: wire FX TP markers in ModelShard.forward
- **training**: drive ShardLoader from StageCompiler
- **graph**: add graph-level TP sharding with marker ops
- **training**: add StageCompiler for FX-based stage compilation
- **cloud**: serve install pages and wheels from /install/ endpoints
- **cloud**: add /install/ page that shows the exact install command
- **node-app**: add distensor[node] extra and update install docs
- **node-app**: wire hub auth to cloud DB, add docs and Makefile targets
- **node-app**: add macOS distribution, install router, and auth/me endpoint
- **node-app**: add distensor-tui provider dashboard package
- **node-app**: add distensor-server supervisor package
- **ui**: redesign console with landing page and terminal aesthetic
- **observability**: add OpenTelemetry OTLP export to Grafana Cloud
- **cloud**: Railway deployment + user-managed object storage
- **packaging**: add macOS installer for Apple Silicon compute providers
- **cloud-api**: wire auth router into app and add dev account seeder
- **telemetry**: worker metrics pipeline end-to-end for live dashboards
- **compute**: add MLX backend for Apple Silicon (opt-in)
- **ui**: add console dashboard (React + Vite + pnpm workspace)
- **cloud-api**: add onboarding service for self-service account creation
- **mesh**: add planner-driven discovery flow
- **sandbox**: Wire cloud mode to HybridNodeRegistry
- **cloud**: Hybrid Redis+Postgres worker registry for production scale
- implement packaging and roles (cloud_v1 plan 01)
- add ZeRO-3 strategy and ring collectives
- add topology neighbors and visualize them
- improve mesh visualization with precise collective ops and legends
- add FX graph visualization and refactor shared utils
- add observability visualization and preflight dry-run for distributed training
- **training**: DP-correct execution + real DP allreduce + sandbox topology logging
- **tp**: implement Megatron-style col→row TP pattern with AllReduce and AllGather
- implement production-ready distributed AllGather
- add AllGather support for column-parallel TP sharding
- **sandbox**: add pre-flight mesh analysis and sync-event observability
- **training**: Add configurable loss system with registry for custom losses
- **node**: add local optimizer on each node for distributed training
- improve node worker logging
- enhance core modules for sandbox integration
- add safetensors and packaging dependencies
- **node**: enhance compute backends per Plan 21
- **node**: add Node compute module for distributed workers
- **hub**: add Hub server module for node coordination
- **auth**: add API key authentication module
- add console script entry points and update exports
- **comm**: add SyncClient, WorkerClient, and P2PClient
- **profiling**: add training profiling module (Plan 13)
- **sandbox**: integrate weight distribution into training harness
- **weights**: add weight distribution module for large model loading
- **sandbox**: integrate results module with TrainingHarness
- export results types from main distensor module
- **comm**: add proto converters for results types
- **results**: add results module with LossResult, Attribution, Timing, Diagnostics
- **sandbox**: Integrate data module with training harness
- **data**: Add data pipeline module for user-side loading and streaming
- **sandbox**: add TrainingHarness for distributed training orchestration
- **sandbox**: add ModelShard and upgrade worker for real computation
- **optim**: add distributed optimizer module
- **sandbox**: Add 4D parallelism sync testing infrastructure
- **proto**: Add sync.proto for topology and P2P communication
- **sync**: Add synchronization module for 4D parallelism
- **primitives**: implement collective communication primitives (Plan 07)
- **nn**: implement Plan 06 - DistributedModel wrapper
- **distensor**: export graph module API from main package
- **graph**: implement Plan 05 graph analysis module
- **core**: add TraceabilityError for FX tracing failures
- export mesh discovery API from distensor package
- **comm**: add mesh type converters
- **mesh**: add mesh discovery module
- **mdc**: enhanced rules
- **sandbox**: add Docker Compose and Swarm configurations
- **sandbox**: add Dockerfiles for coordinator and worker
- **sandbox**: add network shaping utilities
- **sandbox**: add MeshHarness for test orchestration
- **sandbox**: add WorkerService implementation
- **sandbox**: add coordinator gRPC server
- **sandbox**: add CheckpointService with mock storage
- **sandbox**: add TrainingService with mock metrics
- **sandbox**: add JobService with job registry
- **sandbox**: add MeshService with worker registry
- **comm**: update exports with new modules
- **comm**: add P2P manager with NAT traversal
- **comm**: add gRPC client manager and service clients
- **comm**: add transport abstraction layer
- **comm**: add security layer for TLS and credentials
- **comm**: add retry policy with exponential backoff
- **core**: add RetryExhaustedError and SecurityError exceptions

### Fix

- **tui**: make sidebar.update_connection race-safe against compose()
- **hub**: propagate provider_id from auth validator to servicer context
- **docker**: add DISTENSOR_PIP_TRUSTED_HOST for local HTTP index builds
- **hub**: surface registry persistence failures as structured gRPC UNAVAILABLE
- **core**: ParallelConfig rejects sequence_parallel > 1 as not-implemented
- **hub**: auto-select Redis lease store when redis client is available (#20)
- **hub**: MeshService now tracks allocation leases with expiration (#20)
- **hub**: MeshService allocation delegates to decompose_rank (ADR-0007, #20 partial)
- **cloud**: HybridNodeRegistry rolls back Redis when Postgres fails (#18)
- **cloud**: MeteringInterceptor raises loud instead of silently no-op (#19)
- **nn**: enable trace_model on meta-device DistributedModel (B.2 follow-up)
- **optim**: Zero3ShardHandle.optimizer_step raises on uninit (Track B.3)
- **nn**: DistributedModel forward_backward raises on meta device (Track B.2)
- **optim**: DistributedOptimizer fails fast when DP>1 has no dp_context (Track B.1)
- **ci**: unblock develop CI — lint, format, and TUI tests
- **console**: harden profile avatar against referrer blocks
- **sandbox**: compose v5 build context + .env override
- **sandbox**: pass OAuth env to cloud services and pin compose project dir
- **sandbox**: unset host DATABASE_URL/REDIS_URL for sandbox-cloud targets
- **docker**: add design-tokens package.json to console Dockerfile
- **tui**: fix layout — sidebar and content switcher now size correctly
- **docs**: dark theme cards, mobile layout, and install route proxy
- **console**: add explicit rewrite for variable proxy_pass
- **console**: bracket IPv6 resolver address for nginx
- **console**: resolve stale DNS in nginx proxy to API service
- **cloud**: auto-run Alembic migrations before API startup
- **cloud**: use relative URLs in PEP 503 wheel index
- **cloud**: forward original X-Forwarded-Proto through nginx
- **cloud**: respect X-Forwarded-Proto in wheel download URLs
- **cloud**: move FastAPI dep imports out of TYPE_CHECKING guard
- **cloud**: un-ignore wheel assets in .dockerignore
- **training**: partition full FX graph by stage instead of wrapping children
- **node-app**: remove unpublished pip extra, lead docs with curl-pipe
- **docs**: build Sphinx inside Docker and rewrite homepage as a tour
- **console**: wire Sphinx docs into the prod console container
- **docker**: pass CPU index to uv pip install in Dockerfile.cloud
- **packaging**: default to CPU-only PyTorch, saving ~2GB per install
- **console**: unignore ui/src/lib/ so TS modules are tracked
- **cloud-api**: resolve OpenAPI schema generation under PEP 563
- **comm**: P2P socket race, ClientManager shutdown, proto converter error handling
- **training**: fix shard serialization format, scheduler fallback warning, pipeline notimpl
- **sync**: correct ring reduce-scatter chunk index; add TensorBuffer cleanup
- **node**: enforce weights_only=True, fix set_gradients device, thread-safe backward_done
- **core**: raise ConfigurationError on invalid enum values; fix RateLimitError details
- **cloud-db**: align model column types with schema
- **sandbox**: stabilize cloud compose startup
- **cloud**: run DB migrations on hub/api startup
- **cloud**: isolate DB sessions in HybridNodeRegistry
- implement real PP P2P transfers
- remove hardcoded P2P port logic and use registered endpoints
- **sync**: avoid in-place ops on chunk views in ring allreduce
- execute TP ranks in parallel for AllGather synchronization
- use Replicate for sandbox TP spec (column-parallel needs AllGather)
- sandbox TP sharding compatibility
- backward pass shape mismatch in distributed pipeline training
- **sandbox**: properly propagate gradients in pipeline parallelism backward pass
- resolve distributed training bugs in training harness
- serialize model module directly to fix 0 bytes memory reporting

### Refactor

- **checkpoint**: save_local emits single shard, not a PPxTP grid
- **primitives**: remove redundant QuantizationCompressor.reset_state (#22)
- **audit**: remove dead hub service stubs and silent no-ops (Track A)
- **tui**: restyle onboarding, remove old screen files
- **core**: rename production mode to cloud
- **deps**: audit and clean up dependency tree
- **training**: remove leaf-flatten shard distribution path
- add StrEnum validation for algorithm selectors, fix TensorParallelSpec→ShardingSpec naming, remove ui/
- redesign sandbox to use production modules
- **sandbox**: migrate from distensor.proto to distensor.comm
- **sandbox**: integrate with distensor.hub and distensor.node
- **sandbox**: migrate to distensor.comm for gRPC communication
- **nn**: re-export WeightsSource from weights module
- **sandbox**: Consolidate to 8-worker 4D topology
