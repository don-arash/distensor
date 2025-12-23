"""gRPC services for compute nodes."""

from distensor.node.services.compute import ComputeServiceImpl
from distensor.node.services.p2p import P2PServiceImpl

__all__ = [
    "ComputeServiceImpl",
    "P2PServiceImpl",
]
