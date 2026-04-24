"""Entry point for running a compute node as a module."""

import argparse
import logging
import os
from pathlib import Path

from distensor.comm import TLSConfig
from distensor.node.config import NodeConfig
from distensor.node.server import Node


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="disTensor Compute Node")
    parser.add_argument("--hub", type=str, default="localhost:50051", help="Hub endpoint")
    parser.add_argument("--port", type=int, default=50052, help="gRPC port")
    parser.add_argument("--p2p-port", type=int, default=50053, help="P2P port")
    parser.add_argument("--node-id", type=str, default=None, help="Node ID")
    parser.add_argument(
        "--device",
        type=str,
        default=os.environ.get("DISTENSOR_DEVICE", "auto"),
        choices=["auto", "cuda", "rocm", "mlx", "mps", "cpu"],
        help="Compute device: auto-detect or specify (default: auto)",
    )
    parser.add_argument(
        "--gpu-type",
        type=str,
        default=os.environ.get("GPU_TYPE", "auto"),
        help="GPU type: 'auto' to detect, or specify (e.g., 'A100', 'MI300X', 'M2')",
    )
    parser.add_argument(
        "--gpu-memory-gb",
        type=float,
        default=float(os.environ.get("GPU_MEMORY_GB", "-1")),
        help="GPU memory in GB: -1 to auto-detect (default: -1)",
    )
    parser.add_argument("--api-key", type=str, default=None, help="API key for auth")
    parser.add_argument(
        "--tls",
        action="store_true",
        default=_env_truthy("DISTENSOR_HUB_TLS"),
        help="Connect to the hub over TLS using the system trust store. "
        "Required for HTTPS-fronted hubs (e.g. Railway, Cloudflare).",
    )
    parser.add_argument(
        "--tls-ca",
        type=str,
        default=os.environ.get("DISTENSOR_HUB_TLS_CA"),
        help="Path to a custom CA bundle (PEM) for verifying the hub. Implies --tls.",
    )
    parser.add_argument(
        "--advertise-host",
        type=str,
        default=os.environ.get("DISTENSOR_ADVERTISE_HOST"),
        help="Hostname/IP to advertise to the hub. Use when the local hostname "
        "is not reachable from the hub or peer workers (NAT, container bridge, "
        "port-mapped). Defaults to DISTENSOR_NODE_HOST/HOSTNAME.",
    )
    parser.add_argument(
        "--advertise-port",
        type=int,
        default=_env_int("DISTENSOR_ADVERTISE_PORT"),
        help="External compute port to advertise (use when --port is remapped "
        "by the container runtime). Defaults to --port.",
    )
    parser.add_argument(
        "--advertise-p2p-port",
        type=int,
        default=_env_int("DISTENSOR_ADVERTISE_P2P_PORT"),
        help="External P2P port to advertise. Defaults to --p2p-port.",
    )
    return parser


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    return int(raw)


def _build_tls_config(args: argparse.Namespace) -> TLSConfig | None:
    if not args.tls and not args.tls_ca:
        return None
    return TLSConfig(root_certs_path=Path(args.tls_ca) if args.tls_ca else None)


def main() -> None:
    """Run the compute node server."""
    parser = _build_parser()
    args = parser.parse_args()

    from distensor.core.logging import configure_logging

    configure_logging(fmt="%(asctime)s [%(levelname)s] %(message)s")

    logger = logging.getLogger(__name__)

    # Auto-detect device info if needed
    gpu_type = args.gpu_type
    gpu_memory_gb = args.gpu_memory_gb
    device = args.device

    if gpu_type == "auto" or gpu_type == "unknown" or gpu_memory_gb < 0:
        from distensor.node.compute import detect_device_info

        logger.info("Auto-detecting compute device...")
        info = detect_device_info()
        logger.info(
            f"Detected: {info.gpu_type} ({info.gpu_memory_gb:.1f} GB, {info.compute_backend})"
        )

        if gpu_type == "auto" or gpu_type == "unknown":
            gpu_type = info.gpu_type
        if gpu_memory_gb < 0:
            gpu_memory_gb = info.gpu_memory_gb
        if device == "auto":
            device = info.compute_backend

    config = NodeConfig(
        hub_endpoint=args.hub,
        port=args.port,
        p2p_port=args.p2p_port,
        node_id=args.node_id,
        device=device,
        gpu_type=gpu_type,
        gpu_memory_gb=gpu_memory_gb,
        api_key=args.api_key,
        tls_config=_build_tls_config(args),
        advertise_host=args.advertise_host,
        advertise_port=args.advertise_port,
        advertise_p2p_port=args.advertise_p2p_port,
    )

    node = Node(config)
    node.start()

    logging.info(f"Node {args.node_id or 'auto'} started on port {args.port}")
    node.wait_for_termination()


if __name__ == "__main__":
    main()
