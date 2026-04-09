"""MeshHarness - Python API for test orchestration of sandbox mesh."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import docker

if TYPE_CHECKING:
    from docker.models.containers import Container

CLOUD_COMPOSE_FILE = Path(__file__).parent.parent / "docker" / "docker-compose.yml"
API_PORT = 8000
LOCAL_COORDINATOR_PORT = 50051
COORDINATOR_PORT = 50051

LOCALHOST_COORDINATOR_URL = f"localhost:{LOCAL_COORDINATOR_PORT}"
LOCALHOST_API_URL = f"http://localhost:{API_PORT}"
CLOUD_COORDINATOR_URL = f"hub.distensor.com:{COORDINATOR_PORT}"
CLOUD_API_URL = f"https://api.distensor.com:{API_PORT}"

@dataclass
class HarnessConfig:
    """Configuration for MeshHarness.

    Attributes:
        compose_file: Path to docker-compose.yml.
        project_name: Docker Compose project name.
        coordinator_port: Port for the coordinator/hub.
        api_port: Port for the Cloud API (cloud mode only).
        default_workers: Default number of workers to start.
        startup_timeout: Maximum time to wait for containers to start.
        health_check_interval: Interval between health checks.
        use_existing: Use existing containers if already running.
        use_scale: Use --scale flag for workers.
        cloud_mode: Use cloud infrastructure (Redis, Postgres, MinIO).
        auth_enabled: Enable API key authentication (default: False for open-source).
        api_key: API key to use when auth is enabled.
    """

    compose_file: Path = field(default_factory=lambda: Path(__file__).parent / "docker-compose.yml")
    project_name: str = "distensor_sandbox"
    coordinator_port: int = 50051
    api_port: int = 8000
    default_workers: int = 2
    startup_timeout: float = 30.0
    health_check_interval: float = 0.5
    use_existing: bool = True  # Use existing containers if already running
    use_scale: bool = True  # Use --scale flag (False for explicit worker services)
    cloud_mode: bool = False  # Use HybridNodeRegistry with Redis + Postgres
    auth_enabled: bool = False  # Disabled by default for open-source use
    api_key: str | None = None  # API key for testing with auth

    def __post_init__(self) -> None:
        """Auto-configure compose file for cloud mode."""
        if self.cloud_mode and "cloud" not in str(self.compose_file):
            self.compose_file = CLOUD_COMPOSE_FILE


class MeshHarness:
    def __init__(self, config: HarnessConfig | None = None) -> None:
        self._config = config or HarnessConfig()
        self._client: docker.DockerClient | None = None
        self._running = False
        self._started_by_us = False  # Track if we started containers

    def _get_client(self) -> docker.DockerClient:
        if self._client is None:
            self._client = docker.from_env()
        return self._client

    def _containers_running(self) -> bool:
        """Check if containers are already running."""
        try:
            containers = self._get_containers()
            return len(containers) > 0 and all(c.status == "running" for c in containers)
        except Exception:
            return False

    def up(self, workers: int | None = None) -> None:
        """Start the sandbox containers.

        Args:
            workers: Number of workers to start. Uses default if not specified.
        """
        # Check if containers already running
        if self._config.use_existing and self._containers_running():
            self._running = True
            self._started_by_us = False
            return

        workers = workers or self._config.default_workers
        compose_file = str(self._config.compose_file)

        cmd = [
            "docker",
            "compose",
            "-f",
            compose_file,
            "-p",
            self._config.project_name,
            "up",
            "-d",
            "--build",
        ]
        # Only add --scale for compose files that use it
        if self._config.use_scale:
            cmd.extend(["--scale", f"worker={workers}"])

        # Set up environment
        import os

        env = os.environ.copy()
        if self._config.auth_enabled:
            env["DISTENSOR_AUTH_ENABLED"] = "1"
            if self._config.api_key:
                env["DISTENSOR_API_KEY"] = self._config.api_key
        else:
            env["DISTENSOR_AUTH_ENABLED"] = "0"

        # Cloud mode uses HybridNodeRegistry with external storage
        if self._config.cloud_mode:
            env["DISTENSOR_ENV"] = "dev"
            # DATABASE_URL and REDIS_URL are set in docker/docker-compose.yml

        subprocess.run(cmd, check=True, capture_output=True, env=env)
        self._running = True
        self._started_by_us = True

    def down(self) -> None:
        # Only stop containers if we started them
        if self._config.use_existing and not self._started_by_us:
            self._running = False
            return

        compose_file = str(self._config.compose_file)
        cmd = [
            "docker",
            "compose",
            "-f",
            compose_file,
            "-p",
            self._config.project_name,
            "down",
            "-v",
            "--remove-orphans",
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        self._running = False

    def coordinator_endpoint(self) -> str:
        """Get the Hub gRPC endpoint."""
        return f"localhost:{self._config.coordinator_port}"

    def api_endpoint(self) -> str:
        """Get the Cloud API HTTP endpoint (cloud mode only)."""
        return CLOUD_API_URL if self._config.cloud_mode else LOCALHOST_API_URL

    def wait_ready(self, timeout: float | None = None) -> bool:
        timeout = timeout or self._config.startup_timeout
        deadline = time.time() + timeout

        while time.time() < deadline:
            try:
                containers = self._get_containers()
                if not containers:
                    time.sleep(self._config.health_check_interval)
                    continue

                all_healthy = all(c.status == "running" for c in containers)
                if all_healthy:
                    time.sleep(0.5)
                    return True
            except Exception:
                pass
            time.sleep(self._config.health_check_interval)

        return False

    def _get_containers(
        self, name_filter: str | None = None, all_states: bool = False
    ) -> list[Container]:
        client = self._get_client()
        filters = {"label": f"com.docker.compose.project={self._config.project_name}"}
        if name_filter:
            filters["name"] = name_filter
        return client.containers.list(filters=filters, all=all_states)

    def get_worker_containers(self) -> list[Container]:
        return [c for c in self._get_containers() if "worker" in c.name]

    def get_coordinator_container(self) -> Container | None:
        containers = [c for c in self._get_containers() if "coordinator" in c.name]
        return containers[0] if containers else None

    def _get_all_containers(self) -> list[Container]:
        return self._get_containers(all_states=True)

    def kill_worker(self, worker_id: str | int) -> None:
        workers = self.get_worker_containers()
        if isinstance(worker_id, int):
            if worker_id < len(workers):
                workers[worker_id].kill()
        else:
            for w in workers:
                if worker_id in w.name or worker_id == w.id[:12]:
                    w.kill()
                    return

    def restart_worker(self, worker_id: str | int) -> None:
        workers = [c for c in self._get_all_containers() if "worker" in c.name]
        if isinstance(worker_id, int):
            if worker_id < len(workers):
                workers[worker_id].restart()
        else:
            for w in workers:
                if worker_id in w.name or worker_id == w.id[:12]:
                    w.restart()
                    return

    def kill_coordinator(self) -> None:
        coord = self.get_coordinator_container()
        if coord:
            coord.kill()

    def restart_coordinator(self) -> None:
        containers = [c for c in self._get_all_containers() if "coordinator" in c.name]
        if containers:
            containers[0].restart()

    def add_latency(self, target: str, latency_ms: int) -> None:
        containers = self._get_containers()
        for c in containers:
            if target in c.name or target == c.id[:12]:
                c.exec_run(
                    f"tc qdisc add dev eth0 root netem delay {latency_ms}ms",
                    privileged=True,
                )
                return

    def remove_latency(self, target: str) -> None:
        containers = self._get_containers()
        for c in containers:
            if target in c.name or target == c.id[:12]:
                c.exec_run("tc qdisc del dev eth0 root", privileged=True)
                return

    def add_packet_loss(self, target: str, loss_percent: float) -> None:
        containers = self._get_containers()
        for c in containers:
            if target in c.name or target == c.id[:12]:
                c.exec_run(
                    f"tc qdisc add dev eth0 root netem loss {loss_percent}%",
                    privileged=True,
                )
                return

    def partition_network(self, groups: list[list[str]]) -> None:
        """Partition network so containers in different groups cannot communicate."""
        for group in groups:
            for container_name in group:
                other_groups = [g for g in groups if container_name not in g]
                for other_group in other_groups:
                    for other_container in other_group:
                        self._block_traffic(container_name, other_container)

    def _block_traffic(self, from_container: str, to_container: str) -> None:
        containers = self._get_containers()
        from_c = None
        to_ip = None

        for c in containers:
            if from_container in c.name:
                from_c = c
            if to_container in c.name:
                networks = c.attrs.get("NetworkSettings", {}).get("Networks", {})
                for net in networks.values():
                    to_ip = net.get("IPAddress")
                    break

        if from_c and to_ip:
            from_c.exec_run(
                f"iptables -A OUTPUT -d {to_ip} -j DROP",
                privileged=True,
            )

    def heal_network(self) -> None:
        """Remove all network partitions and shaping."""
        for c in self._get_containers():
            c.exec_run("tc qdisc del dev eth0 root 2>/dev/null || true", privileged=True)
            c.exec_run("iptables -F OUTPUT 2>/dev/null || true", privileged=True)

    def logs(self, container_name: str | None = None, tail: int = 100) -> str:
        if container_name:
            containers = [c for c in self._get_containers() if container_name in c.name]
        else:
            containers = self._get_containers()

        all_logs = []
        for c in containers:
            logs = c.logs(tail=tail).decode("utf-8")
            all_logs.append(f"=== {c.name} ===\n{logs}")
        return "\n".join(all_logs)

    def is_running(self) -> bool:
        if not self._running:
            return False
        containers = self._get_containers()
        return len(containers) > 0 and all(c.status == "running" for c in containers)

    def worker_count(self) -> int:
        return len(self.get_worker_containers())

    def is_cloud_mode(self) -> bool:
        """Check if running in cloud mode with HybridNodeRegistry."""
        return self._config.cloud_mode

    def wait_cloud_ready(self, timeout: float | None = None) -> bool:
        """Wait for cloud infrastructure (Postgres, Redis) to be healthy.

        Only applicable in cloud mode. Returns True immediately in standalone mode.

        Args:
            timeout: Maximum time to wait in seconds.

        Returns:
            True if cloud infrastructure is ready, False on timeout.
        """
        if not self._config.cloud_mode:
            return True

        timeout = timeout or self._config.startup_timeout
        deadline = time.time() + timeout

        while time.time() < deadline:
            try:
                # Check for postgres and redis containers
                containers = self._get_containers()
                infra_containers = [
                    c for c in containers
                    if any(name in c.name for name in ["postgres", "redis"])
                ]

                if len(infra_containers) >= 2:
                    all_healthy = all(c.status == "running" for c in infra_containers)
                    if all_healthy:
                        # Give services a moment to initialize
                        time.sleep(1.0)
                        return True
            except Exception:
                pass
            time.sleep(self._config.health_check_interval)

        return False

    def __enter__(self) -> MeshHarness:
        self.up()
        if self._config.cloud_mode:
            self.wait_cloud_ready()
        self.wait_ready()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.down()
