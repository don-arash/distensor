"""Network shaping utilities using tc (traffic control)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import docker  # type: ignore[import-not-found]

if TYPE_CHECKING:
    from docker.models.containers import Container


@dataclass
class NetworkConfig:
    latency_ms: int = 0
    bandwidth_kbps: int = 0
    packet_loss_percent: float = 0.0
    jitter_ms: int = 0


def apply_netem(container: Container, config: NetworkConfig) -> None:
    """Apply netem (network emulation) rules to a container."""
    _clear_qdisc(container)

    if not any([config.latency_ms, config.bandwidth_kbps, config.packet_loss_percent]):
        return

    netem_opts = []
    if config.latency_ms > 0:
        netem_opts.append(f"delay {config.latency_ms}ms")
        if config.jitter_ms > 0:
            netem_opts[-1] += f" {config.jitter_ms}ms"
    if config.packet_loss_percent > 0:
        netem_opts.append(f"loss {config.packet_loss_percent}%")

    if netem_opts:
        netem_cmd = f"tc qdisc add dev eth0 root netem {' '.join(netem_opts)}"
        container.exec_run(netem_cmd, privileged=True)

    if config.bandwidth_kbps > 0:
        rate_cmd = f"tc qdisc add dev eth0 parent 1:1 handle 10: tbf rate {config.bandwidth_kbps}kbit burst 32kbit latency 400ms"
        container.exec_run(rate_cmd, privileged=True)


def add_latency(container: Container, latency_ms: int, jitter_ms: int = 0) -> None:
    """Add network latency to a container."""
    _clear_qdisc(container)
    cmd = f"tc qdisc add dev eth0 root netem delay {latency_ms}ms"
    if jitter_ms > 0:
        cmd += f" {jitter_ms}ms"
    container.exec_run(cmd, privileged=True)


def add_packet_loss(container: Container, loss_percent: float) -> None:
    """Add packet loss to a container."""
    _clear_qdisc(container)
    container.exec_run(
        f"tc qdisc add dev eth0 root netem loss {loss_percent}%",
        privileged=True,
    )


def limit_bandwidth(container: Container, rate_kbps: int) -> None:
    """Limit bandwidth on a container."""
    _clear_qdisc(container)
    container.exec_run(
        f"tc qdisc add dev eth0 root tbf rate {rate_kbps}kbit burst 32kbit latency 400ms",
        privileged=True,
    )


def clear_shaping(container: Container) -> None:
    """Remove all network shaping from a container."""
    _clear_qdisc(container)


def _clear_qdisc(container: Container) -> None:
    """Clear existing qdisc rules."""
    container.exec_run("tc qdisc del dev eth0 root 2>/dev/null || true", privileged=True)


def block_traffic(from_container: Container, to_ip: str) -> None:
    """Block outgoing traffic from a container to a specific IP."""
    from_container.exec_run(f"iptables -A OUTPUT -d {to_ip} -j DROP", privileged=True)


def unblock_traffic(from_container: Container, to_ip: str) -> None:
    """Unblock outgoing traffic from a container to a specific IP."""
    from_container.exec_run(f"iptables -D OUTPUT -d {to_ip} -j DROP", privileged=True)


def clear_iptables(container: Container) -> None:
    """Clear all iptables rules on a container."""
    container.exec_run("iptables -F OUTPUT 2>/dev/null || true", privileged=True)


def get_container_ip(container: Container, network_name: str | None = None) -> str | None:
    """Get the IP address of a container."""
    networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
    if network_name:
        net = networks.get(network_name, {})
        return net.get("IPAddress")
    for net in networks.values():
        ip = net.get("IPAddress")
        if ip:
            return ip
    return None


class NetworkController:
    """High-level network control for sandbox mesh."""

    def __init__(self, client: docker.DockerClient | None = None) -> None:
        self._client = client or docker.from_env()

    def add_cross_region_latency(
        self, containers: list[Container], region_a: list[str], region_b: list[str], latency_ms: int
    ) -> None:
        """Add latency between two groups of containers (simulating cross-region)."""
        for c in containers:
            name = c.name
            if any(r in name for r in region_a):
                add_latency(c, latency_ms)
                for target_name in region_b:
                    target_c = next((x for x in containers if target_name in x.name), None)
                    if target_c:
                        target_ip = get_container_ip(target_c)
                        if target_ip:
                            c.exec_run(
                                f"tc filter add dev eth0 protocol ip parent 1:0 prio 1 u32 match ip dst {target_ip} flowid 1:1",
                                privileged=True,
                            )

    def simulate_partition(self, containers: list[Container], partition: list[list[str]]) -> None:
        """Simulate network partition between container groups."""
        for i, group_a in enumerate(partition):
            for j, group_b in enumerate(partition):
                if i >= j:
                    continue
                for name_a in group_a:
                    for name_b in group_b:
                        c_a = next((c for c in containers if name_a in c.name), None)
                        c_b = next((c for c in containers if name_b in c.name), None)
                        if c_a and c_b:
                            ip_b = get_container_ip(c_b)
                            ip_a = get_container_ip(c_a)
                            if ip_b:
                                block_traffic(c_a, ip_b)
                            if ip_a:
                                block_traffic(c_b, ip_a)

    def heal_all(self, containers: list[Container]) -> None:
        """Remove all network shaping and partitions."""
        for c in containers:
            clear_shaping(c)
            clear_iptables(c)

