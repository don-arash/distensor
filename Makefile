.PHONY: help
.PHONY: proto test lint format clean dev
.PHONY: install install-dev install-sandbox install-trainer install-worker install-cloud
.PHONY: cloud-up cloud-down cloud-logs cloud-db-migrate cloud-db-upgrade cloud-db-downgrade cloud-api cloud-hub
.PHONY: ui-install ui-dev ui-build console-install console-dev console-build package-macos install-worker-mlx install-worker-cuda sync-install-assets sync-install-assets-check
.PHONY: install-node-app node-server node-tui
.PHONY: docs-build docs-serve docs-ui
.PHONY: sandbox-up sandbox-down sandbox-logs sandbox-scenario
.PHONY: sandbox-cloud-up sandbox-cloud-down sandbox-cloud-logs sandbox-cloud-scenario sandbox-cloud-migrate sandbox-cloud-seed sandbox-console
.PHONY: tui-providers-build tui-providers-up tui-providers-down tui-providers-logs tui-providers-train tui-providers-cert
.PHONY: bump-patch bump-minor bump-major bump-pre changelog hooks-install

.DEFAULT_GOAL := help

# ============================================================================
# Help
# ============================================================================

# ANSI colors used by `make help`. Override with NO_COLOR=1 to disable.
ifeq ($(NO_COLOR),1)
C_RESET   :=
C_TITLE   :=
C_SECTION :=
C_TAG     :=
C_TARGET  :=
C_DIM     :=
else
C_RESET   := \033[0m
C_TITLE   := \033[1;38;5;213m
C_SECTION := \033[1;38;5;39m
C_TAG     := \033[0;38;5;245m
C_TARGET  := \033[1;38;5;220m
C_DIM     := \033[0;38;5;240m
endif

help:
	@SECTION='$(C_SECTION)%s$(C_RESET)\n$(C_TAG)%s$(C_RESET)\n'; \
	TARGET='  $(C_TARGET)%-26s$(C_RESET) %s\n'; \
	printf '\n$(C_TITLE)disTensor$(C_RESET)  $(C_DIM)— decentralized 4D-parallel training platform$(C_RESET)\n'; \
	printf '$(C_DIM)Run any target with $(C_RESET)$(C_TARGET)make <target>$(C_RESET)$(C_DIM).  Disable colors with $(C_RESET)$(C_TARGET)NO_COLOR=1$(C_RESET)$(C_DIM).$(C_RESET)\n\n'; \
	\
	printf "$$SECTION" "Daily development" "Edit code, regenerate protos, lint, and run the test suite."; \
	printf "$$TARGET" "dev"           "Sync all extras and regenerate protos (one-shot bootstrap)"; \
	printf "$$TARGET" "proto"         "Regenerate Python stubs from distensor/proto/*.proto"; \
	printf "$$TARGET" "test"          "Run the full pytest suite (1561 tests)"; \
	printf "$$TARGET" "lint"          "Check formatting and lint with ruff (no fixes applied)"; \
	printf "$$TARGET" "format"        "Auto-fix lint issues and reformat the codebase"; \
	printf "$$TARGET" "clean"         "Remove generated proto files / caches / build artifacts"; \
	printf '\n'; \
	\
	printf "$$SECTION" "Installation (role-specific pip extras)" "Pick exactly the deps you need — minimal by default."; \
	printf "$$TARGET" "install"            "Editable install of the base package only (no extras)"; \
	printf "$$TARGET" "install-dev"        "+ ruff / pytest / mypy / sphinx  (contributors)"; \
	printf "$$TARGET" "install-sandbox"    "+ docker SDK  (needed for the sandbox targets)"; \
	printf "$$TARGET" "install-trainer"    "+ trainer SDK  (submit jobs from your own process)"; \
	printf "$$TARGET" "install-worker"      "+ psutil  (CPU compute nodes)"; \
	printf "$$TARGET" "install-worker-cuda" "+ psutil + CUDA torch  (NVIDIA GPU compute nodes)"; \
	printf "$$TARGET" "install-worker-mlx"  "+ Apple MLX  (Apple Silicon Macs — BF16 + unified memory)"; \
	printf "$$TARGET" "install-cloud"      "+ FastAPI / SQLAlchemy / asyncpg / redis / prometheus  (hub + API)"; \
	printf '\n'; \
	\
	printf "$$SECTION" "Cloud control plane (backing services)" "Postgres + Redis + MinIO + Prometheus and the hub / API processes."; \
	printf "$$TARGET" "cloud-up"             "Start Postgres + Redis + MinIO + Prometheus via docker compose"; \
	printf "$$TARGET" "cloud-down"           "Stop and remove cloud infrastructure containers"; \
	printf "$$TARGET" "cloud-logs"           "Tail logs from all cloud infrastructure services"; \
	printf "$$TARGET" "cloud-api"            "Run the FastAPI cloud API in dev mode  (auto-reload :8000)"; \
	printf "$$TARGET" "cloud-hub"            "Run the gRPC hub server connected to the cloud DB  (:50051)"; \
	printf "$$TARGET" "cloud-db-migrate"     "Create a new Alembic migration  (MSG='describe change')"; \
	printf "$$TARGET" "cloud-db-upgrade"     "Apply all pending Alembic migrations to the cloud DB"; \
	printf "$$TARGET" "cloud-db-downgrade"   "Roll back the most recently applied migration"; \
	printf '\n'; \
	\
	printf "$$SECTION" "Console (unified web UI)" "Single React SPA — trainer / provider / admin views from one app."; \
	printf "$$TARGET" "console-install" "One-time pnpm install for the ui/ workspace"; \
	printf "$$TARGET" "console-dev"     "Vite dev server on http://localhost:5173  (proxies /api → :8000)"; \
	printf "$$TARGET" "console-build"   "Production bundle to ui/apps/console/dist/"; \
	printf '\n'; \
	\
	printf "$$SECTION" "Sandbox — standalone" "In-memory hub + 8 workers in Docker. Fastest path to a 4D-parallel run."; \
	printf "$$TARGET" "sandbox-up"       "Bring up coordinator + 8 workers via docker compose"; \
	printf "$$TARGET" "sandbox-down"     "Tear down standalone sandbox and remove volumes"; \
	printf "$$TARGET" "sandbox-logs"     "Tail logs from coordinator and all 8 workers"; \
	printf "$$TARGET" "sandbox-scenario" "Run a training scenario  (SCENARIO=dp_only|tp_only|dp_tp_pp)"; \
	printf '\n'; \
	\
	printf "$$SECTION" "Sandbox — with cloud control plane" "Full stack: hub + 8 workers + Postgres + Redis + MinIO + cloud API."; \
	printf "$$TARGET" "sandbox-cloud-up"       "Start hub + workers + cloud API + Postgres/Redis/MinIO"; \
	printf "$$TARGET" "sandbox-cloud-down"     "Tear down the entire stack and remove volumes"; \
	printf "$$TARGET" "sandbox-cloud-logs"     "Tail logs from every sandbox-cloud container"; \
	printf "$$TARGET" "sandbox-cloud-scenario" "Run a scenario inside the runner container  (SCENARIO=...)"; \
	printf "$$TARGET" "sandbox-cloud-migrate"  "Run alembic upgrade head against the sandbox DB"; \
	printf "$$TARGET" "sandbox-cloud-seed"     "Seed dev trainer + provider accounts and print their API keys"; \
	printf "$$TARGET" "sandbox-console"        "Run the console pointed at the sandbox cloud API"; \
	printf '\n'; \
	\
	printf "$$SECTION" "TUI providers — live cloud mesh test" "Two real distensor-server containers + trainer sidecar against the Railway dev hub over TLS."; \
	printf "$$TARGET" "tui-providers-build" "Build distensor wheels + dev hub TLS cert + provider image"; \
	printf "$$TARGET" "tui-providers-up"    "Bring up the two providers + trainer sidecar"; \
	printf "$$TARGET" "tui-providers-train" "Run training scenario from the trainer sidecar  (SCENARIO=...)"; \
	printf "$$TARGET" "tui-providers-logs"  "Tail logs from all TUI provider containers"; \
	printf "$$TARGET" "tui-providers-down"  "Tear down providers + trainer + volumes"; \
	printf '\n'; \
	\
	printf "$$SECTION" "Node App (provider surface)" "Supervisor + TUI for compute providers.  macOS-first, cross-platform by design."; \
	printf "$$TARGET" "install-node-app"  "Install distensor-server + distensor-tui (editable, dev mode)"; \
	printf "$$TARGET" "node-server"       "Run the supervisor  (HUB_ENDPOINT=host:port  API_KEY=dt_p_...)"; \
	printf "$$TARGET" "node-tui"          "Launch the provider terminal dashboard"; \
	printf "$$TARGET" "package-macos"     "Build the macOS .pkg via pkgbuild + productbuild → dist/macos/"; \
	printf "$$TARGET" "docker-provider-build" "Build the provider docker image from the cloud PEP 503 index"; \
	printf "$$TARGET" "docker-provider-run"   "Run the provider image  (DISTENSOR_HUB_ENDPOINT, DISTENSOR_API_KEY required)"; \
	printf '\n'; \
	\
	printf "$$SECTION" "Docs (Sphinx)" "Architecture and reference docs."; \
	printf "$$TARGET" "docs-build" "Build the Sphinx site to docs/_build/html"; \
	printf "$$TARGET" "docs-serve" "Build and serve docs locally at http://localhost:8080"; \
	printf "$$TARGET" "docs-ui"    "Copy built docs into the console app under public/docs"; \
	printf '\n'; \
	\
	printf "$$SECTION" "Versioning (commitizen + conventional commits)" "Bump versions / regenerate the changelog / install the commit-msg hook."; \
	printf "$$TARGET" "bump-patch"    "Bump patch version  (X.Y.Z → X.Y.Z+1)"; \
	printf "$$TARGET" "bump-minor"    "Bump minor version  (X.Y.Z → X.Y+1.0)"; \
	printf "$$TARGET" "bump-major"    "Bump major version  (X.Y.Z → X+1.0.0)"; \
	printf "$$TARGET" "bump-pre"      "Bump pre-release    (X.Y.Z → X.Y.Z+1a0)"; \
	printf "$$TARGET" "changelog"     "Regenerate CHANGELOG.md from commit history"; \
	printf "$$TARGET" "hooks-install" "Install the commit-msg hook  (conventional commit enforcement)"; \
	printf '\n'; \
	\
	printf "$$SECTION" "CI / CD" "Targets used by GitHub Actions and release pipelines."; \
	printf "$$TARGET" "-f Makefile.ci help" "Show all CI/CD targets in Makefile.ci"; \
	printf '\n'

# ============================================================================
# Core Development
# ============================================================================

dev:
	uv sync --all-extras
	$(MAKE) proto

proto:
	uv run python scripts/gen_proto.py

test:
	uv run python -m pytest tests/ --ignore=tests/integration -v --tb=short

test-numerical:
	uv run python -m pytest tests/numerical/ -v --tb=short

# Integration suite — runs the real-gRPC parity scenarios inside the
# sandbox. Requires a running sandbox (see sandbox-up). Excluded from
# `make test` so the default pytest invocation stays Docker-free.
test-integration:
	uv run python -m pytest tests/integration/ -v --tb=short

lint:
	uv run ruff check distensor tests sandbox

format:
	uv run ruff check --fix distensor tests sandbox
	uv run ruff format distensor tests sandbox

clean:
	rm -f distensor/proto/*_pb2.py distensor/proto/*_pb2.pyi
	rm -f distensor/proto/*_pb2_grpc.py distensor/proto/*_pb2_grpc.pyi
	rm -rf .ruff_cache .pytest_cache .mypy_cache
	rm -rf dist *.egg-info
	rm -rf docs/_build
	rm -rf ui/apps/console/public/docs
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

# ============================================================================
# Installation (role-specific extras)
# ============================================================================

install:
	uv pip install -e .

install-dev:
	uv pip install -e ".[dev]"

install-sandbox:
	uv pip install -e ".[dev]"

install-trainer:
	uv pip install -e ".[trainer]"

install-worker:
	uv pip install -e ".[worker]"

install-worker-cuda:
	uv pip install -e ".[worker-cuda]" --index-url https://download.pytorch.org/whl/cu124

install-worker-mlx:
	uv pip install -e ".[worker-mlx]"

# ============================================================================
# Node App (provider surface)
# ============================================================================

HUB_ENDPOINT ?= localhost:50051
API_KEY ?=

install-node-app:
	uv pip install -e distributions/server -e distributions/tui

node-server:
	DISTENSOR_API_KEY=$(API_KEY) distensor-server run --hub $(HUB_ENDPOINT) --device auto

node-tui:
	distensor

package-macos:
	bash distributions/macos/build-pkg.sh

# Copy installer scripts from distributions/ (source of truth) into the
# cloud API's served-assets dir. Run this after editing any installer
# script, plist, or systemd unit. CI can verify no drift via --check.
INSTALL_ASSETS_DST := distensor/cloud/api/assets
sync-install-assets:
	@cp distributions/macos/install.sh.tmpl              $(INSTALL_ASSETS_DST)/install.sh.tmpl
	@cp distributions/macos/com.distensor.server.plist   $(INSTALL_ASSETS_DST)/com.distensor.server.plist
	@cp distributions/macos/com.distensor.updater.plist  $(INSTALL_ASSETS_DST)/com.distensor.updater.plist
	@cp distributions/macos/uninstall.sh                 $(INSTALL_ASSETS_DST)/uninstall.sh
	@cp distributions/linux/install.sh.tmpl              $(INSTALL_ASSETS_DST)/linux-install.sh.tmpl
	@cp distributions/linux/distensor-server.service     $(INSTALL_ASSETS_DST)/distensor-server.service
	@cp distributions/linux/distensor-server-update.service $(INSTALL_ASSETS_DST)/distensor-server-update.service
	@cp distributions/linux/distensor-server-update.timer   $(INSTALL_ASSETS_DST)/distensor-server-update.timer
	@cp distributions/linux/uninstall.sh                 $(INSTALL_ASSETS_DST)/linux-uninstall.sh
	@echo "✓ Installer assets synced to $(INSTALL_ASSETS_DST)/"

sync-install-assets-check:
	@diff -q distributions/macos/install.sh.tmpl              $(INSTALL_ASSETS_DST)/install.sh.tmpl
	@diff -q distributions/macos/com.distensor.server.plist   $(INSTALL_ASSETS_DST)/com.distensor.server.plist
	@diff -q distributions/macos/com.distensor.updater.plist  $(INSTALL_ASSETS_DST)/com.distensor.updater.plist
	@diff -q distributions/macos/uninstall.sh                 $(INSTALL_ASSETS_DST)/uninstall.sh
	@diff -q distributions/linux/install.sh.tmpl              $(INSTALL_ASSETS_DST)/linux-install.sh.tmpl
	@diff -q distributions/linux/distensor-server.service     $(INSTALL_ASSETS_DST)/distensor-server.service
	@diff -q distributions/linux/distensor-server-update.service $(INSTALL_ASSETS_DST)/distensor-server-update.service
	@diff -q distributions/linux/distensor-server-update.timer   $(INSTALL_ASSETS_DST)/distensor-server-update.timer
	@diff -q distributions/linux/uninstall.sh                 $(INSTALL_ASSETS_DST)/linux-uninstall.sh
	@echo "✓ Installer assets are in sync"

install-cloud:
	uv pip install -e ".[cloud]"

# ============================================================================
# Cloud Control Plane
# ============================================================================

-include .env
export

MSG ?= auto

cloud-up:
	docker compose -f docker/docker-compose.infra.yml up -d postgres redis prometheus
	@echo "Waiting for services to be healthy..."
	@sleep 3
	@echo "Cloud infrastructure is up!"
	@echo "  Postgres:   localhost:5432"
	@echo "  Redis:      localhost:6379"
	@echo "  Prometheus: localhost:9090"

cloud-down:
	docker compose -f docker/docker-compose.infra.yml down -v --remove-orphans

cloud-logs:
	docker compose -f docker/docker-compose.infra.yml logs -f

cloud-db-migrate:
	cd distensor/cloud/db && alembic revision --autogenerate -m "$(MSG)"

cloud-db-upgrade:
	cd distensor/cloud/db && alembic upgrade head

cloud-db-downgrade:
	cd distensor/cloud/db && alembic downgrade -1

cloud-api:
	uv run python -m distensor.cloud.api.main --reload

cloud-hub:
	uv run python -m distensor.hub

# ============================================================================
# Console (unified React web UI: trainer + provider + admin views)
# ============================================================================

console-install:
	cd ui && pnpm install

console-dev: console-install
	cd ui && pnpm --filter console dev

console-build: console-install
	cd ui && pnpm --filter console build

# Backwards-compatible aliases
ui-install: console-install
ui-dev: console-dev
ui-build: console-build

# ============================================================================
# Docs (Sphinx)
# ============================================================================

docs-build:
	@echo "Syncing design tokens into docs CSS..."
	@python3 scripts/sync_design_tokens.py
	uv run python -m sphinx -b html docs docs/_build/html

docs-serve: docs-build
	@echo "Serving docs at http://localhost:8080"
	cd docs/_build/html && python -m http.server 8080

docs-ui: docs-build
	rm -rf ui/apps/console/public/docs
	mkdir -p ui/apps/console/public/docs
	cp -R docs/_build/html/. ui/apps/console/public/docs

# ============================================================================
# Sandbox (standalone local cluster)
# ============================================================================

SCENARIO ?= dp_only

sandbox-up:
	docker compose -p distensor -f sandbox/docker-compose.yml up -d --build

sandbox-down:
	docker compose -p distensor -f sandbox/docker-compose.yml down -v --remove-orphans

sandbox-logs:
	docker compose -p distensor -f sandbox/docker-compose.yml logs -f

sandbox-scenario:
	docker compose -p distensor -f sandbox/docker-compose.yml exec runner python -m sandbox.runner --scenario $(SCENARIO)

# ============================================================================
# Sandbox with Cloud Control Plane
# ============================================================================

# Force container-network URLs so that compose substitution ignores any
# host-local values in .env (which uses `localhost` for dev processes running
# outside Docker). Shell env takes precedence over the auto-loaded .env file.
#
# Note: intentionally NOT passing --project-directory. In compose v2+ the
# project directory defaults to the directory of the compose file (docker/),
# so `build.context: ..` resolves to the repo root. Passing `--project-directory .`
# would break context resolution under compose v5.
SANDBOX_CLOUD_COMPOSE = env \
	DATABASE_URL=postgresql://distensor:distensor@postgres:5432/distensor \
	REDIS_URL=redis://redis:6379/0 \
	docker compose -p distensor-cloud -f docker/docker-compose.yml

sandbox-cloud-up:
	$(SANDBOX_CLOUD_COMPOSE) up -d --build
	@echo "Waiting for services to be healthy..."
	@sleep 5
	@echo ""
	@echo "Sandbox with Cloud is up!"
	@echo "  Hub (gRPC):    localhost:50051"
	@echo "  API (HTTP):    localhost:8000"
	@echo "  Postgres:      localhost:5432"
	@echo "  Redis:         localhost:6379"
	@echo "  MinIO:         localhost:9000 (console: localhost:9001)"
	@echo ""
	@echo "Run scenarios with: make sandbox-cloud-scenario SCENARIO=dp_only"

sandbox-cloud-down:
	$(SANDBOX_CLOUD_COMPOSE) down -v --remove-orphans

sandbox-cloud-logs:
	$(SANDBOX_CLOUD_COMPOSE) logs -f

sandbox-cloud-scenario:
	$(SANDBOX_CLOUD_COMPOSE) exec runner python -m sandbox.runner --scenario $(SCENARIO)

sandbox-cloud-migrate:
	$(SANDBOX_CLOUD_COMPOSE) exec api sh -c "cd /app/distensor/cloud/db && alembic upgrade head"

# Seed dev trainer + provider accounts inside the sandbox cloud DB and
# print API keys you can paste into the console.
sandbox-cloud-seed:
	$(SANDBOX_CLOUD_COMPOSE) exec api python /app/scripts/seed_dev_accounts.py

# Run the console dev server pointed at the sandbox cloud API on
# localhost:8000. Open http://localhost:5173 and sign in with one of the
# keys from `make sandbox-cloud-seed`.
sandbox-console: console-install
	cd ui && VITE_API_TARGET=http://localhost:8000 pnpm --filter console dev

# ============================================================================
# TUI providers — two real distensor-server containers pointed at the
# Railway development hub via the TCP proxy, used to validate live cloud
# mesh registration, training, and TLS end-to-end.
#
# Workflow:
#   make tui-providers-build   # build wheels + cert (if missing) + image
#   make tui-providers-up      # start providers + trainer sidecar
#   make tui-providers-train   # run dp_only against the Railway hub
#   make tui-providers-logs    # tail container logs
#   make tui-providers-down    # stop and clean up
# ============================================================================

TUI_PROVIDERS_COMPOSE = docker compose -f sandbox/tui_providers/docker-compose.yml
TUI_PROVIDERS_CERT = secrets/hub/hub.crt

tui-providers-cert:
	@if [ ! -f $(TUI_PROVIDERS_CERT) ]; then \
		echo "Generating dev hub TLS cert..."; \
		bash scripts/gen_dev_hub_cert.sh; \
	else \
		echo "Dev hub TLS cert already present at $(TUI_PROVIDERS_CERT) — skipping."; \
		echo "Run 'rm -rf secrets/hub && make tui-providers-cert' to regenerate."; \
	fi

tui-providers-build: tui-providers-cert
	@echo "Building distensor wheels (so the providers install our local code)..."
	uv build --wheel
	uv build --wheel --directory distributions/server
	uv build --wheel --directory distributions/tui
	@echo "Building TUI provider image..."
	$(TUI_PROVIDERS_COMPOSE) build

tui-providers-up: tui-providers-build
	$(TUI_PROVIDERS_COMPOSE) up -d
	@echo ""
	@echo "TUI providers are up against yamabiko.proxy.rlwy.net:33131 (Railway dev hub, TLS)."
	@echo "  TUI A status: http://localhost:50154/status"
	@echo "  TUI B status: http://localhost:50155/status"
	@echo ""
	@echo "Drive each TUI in its own terminal:"
	@echo "  docker exec -it distensor_tui_provider_a distensor"
	@echo "  docker exec -it distensor_tui_provider_b distensor"
	@echo ""
	@echo "Run a training scenario from the trainer sidecar:"
	@echo "  make tui-providers-train"

tui-providers-down:
	$(TUI_PROVIDERS_COMPOSE) down -v --remove-orphans

tui-providers-logs:
	$(TUI_PROVIDERS_COMPOSE) logs -f

tui-providers-train:
	$(TUI_PROVIDERS_COMPOSE) exec trainer python -m sandbox.runner \
		--scenario $(SCENARIO) \
		--hub yamabiko.proxy.rlwy.net:33131 \
		--checkpoint-dir /tmp/ckpt

# ============================================================================
# Provider docker image — production-aligned container that installs
# from PyPI. Counterpart to the sandbox/tui_providers/ dev image above.
# ============================================================================

DISTENSOR_VERSION ?= 0.1.0
DOCKER_PROVIDER_IMAGE ?= distensor-provider:local

docker-provider-build:
	docker build \
		--build-arg DISTENSOR_VERSION=$(DISTENSOR_VERSION) \
		-t $(DOCKER_PROVIDER_IMAGE) \
		distributions/docker/

docker-provider-run:
	@if [ -z "$$DISTENSOR_HUB_ENDPOINT" ] || [ -z "$$DISTENSOR_API_KEY" ]; then \
		echo "DISTENSOR_HUB_ENDPOINT and DISTENSOR_API_KEY must be set." >&2; \
		exit 1; \
	fi
	docker run --rm -it \
		-e DISTENSOR_HUB_ENDPOINT \
		-e DISTENSOR_API_KEY \
		-e DISTENSOR_HUB_CA_URL \
		-e DISTENSOR_HUB_TLS \
		-e DISTENSOR_ADVERTISE_HOST \
		$(DOCKER_PROVIDER_IMAGE)

.PHONY: docker-provider-build docker-provider-run

# ============================================================================
# Versioning (commitizen)
# ============================================================================

bump-patch:
	uv run cz bump --yes --increment PATCH

bump-minor:
	uv run cz bump --yes --increment MINOR

bump-major:
	uv run cz bump --yes --increment MAJOR

bump-pre:
	uv run cz bump --yes --prerelease alpha

changelog:
	uv run cz changelog

hooks-install:
	uv run pre-commit install --hook-type commit-msg
