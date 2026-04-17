"""ZeRO-3 parameter sharding for distributed training.

Provides Zero3ShardHandle for full parameter/gradient/state sharding across
DP ranks. Key operations:

- materialize(): DP AllGather to restore full params before forward/backward
- reduce_scatter_grads(): DP ReduceScatter to partition gradients after backward
- optimizer_step(): Update only local param shard (state is local by construction)
- release(): Free transient full params to reclaim memory

Supported optimizers: Adam, AdamW (fails fast for others).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.optim as optim

from distensor.core.exceptions import ConfigurationError, InvalidStateError
from distensor.primitives import ReduceOp

if TYPE_CHECKING:
    from distensor.node.config import DPSyncConfig

logger = logging.getLogger(__name__)

# Callback types for P2P collectives (same as ring_allreduce)
SendChunkFn = Callable[[int, str, bytes, int], None]
RecvChunkFn = Callable[[str, float], bytes | None]


@dataclass
class ParamShardSpec:
    """Specification for a parameter shard.

    Attributes:
        name: Parameter name.
        flat_start: Start index in the flattened buffer.
        flat_end: End index in the flattened buffer.
        shape: Original parameter shape.
        dtype: Parameter dtype.
    """

    name: str
    flat_start: int
    flat_end: int
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass
class Zero3ShardHandle:
    """Handle for ZeRO-3 parameter sharding.

    Manages the lifecycle of sharded parameters:
    - Initially holds only the local shard of all parameters
    - Materializes full parameters via DP AllGather before forward/backward
    - Reduce-scatters gradients after backward to get local gradient shard
    - Optimizer operates only on local shard

    This is a per-shard (per-pipeline-stage) handle.

    Attributes:
        module: The nn.Module whose params are sharded.
        dp_rank: This worker's DP rank.
        dp_degree: Total DP replicas.
        param_specs: Ordered list of param shard specifications.
        local_flat_params: Flat buffer holding local param shard.
        local_flat_grads: Flat buffer for local gradient shard (after reduce-scatter).
        optimizer: Local optimizer for the shard.
    """

    module: nn.Module
    dp_rank: int
    dp_degree: int
    param_specs: list[ParamShardSpec] = field(default_factory=list)
    local_flat_params: torch.Tensor | None = None
    local_flat_grads: torch.Tensor | None = None
    optimizer: optim.Optimizer | None = None

    # Internal state
    _full_flat_params: torch.Tensor | None = field(default=None, init=False)
    _materialized: bool = field(default=False, init=False)
    _total_numel: int = field(default=0, init=False)
    _shard_size: int = field(default=0, init=False)
    _device: torch.device = field(default_factory=lambda: torch.device("cpu"), init=False)
    _dtype: torch.dtype = field(default=torch.float32, init=False)

    def __post_init__(self) -> None:
        """Initialize the shard handle by flattening and partitioning parameters."""
        if self.dp_degree <= 1:
            raise ConfigurationError(
                "ZeRO-3 requires dp_degree > 1",
                {"dp_degree": self.dp_degree},
            )

        # Flatten all parameters in a stable order (sorted by name)
        params_list: list[tuple[str, torch.Tensor]] = sorted(
            self.module.named_parameters(), key=lambda x: x[0]
        )

        if not params_list:
            logger.warning("Zero3ShardHandle: module has no parameters")
            return

        # Determine dtype and device from first param
        self._dtype = params_list[0][1].dtype
        self._device = params_list[0][1].device

        # Build flat buffer and param specs
        flat_tensors = []
        offset = 0
        for name, param in params_list:
            flat = param.detach().flatten()
            self.param_specs.append(
                ParamShardSpec(
                    name=name,
                    flat_start=offset,
                    flat_end=offset + flat.numel(),
                    shape=tuple(param.shape),
                    dtype=param.dtype,
                )
            )
            flat_tensors.append(flat)
            offset += flat.numel()

        self._total_numel = offset
        self._full_flat_params = torch.cat(flat_tensors)

        # Compute shard boundaries
        self._shard_size = (self._total_numel + self.dp_degree - 1) // self.dp_degree
        padded_numel = self._shard_size * self.dp_degree

        # Pad if needed
        if padded_numel > self._total_numel:
            padding = torch.zeros(
                padded_numel - self._total_numel,
                dtype=self._dtype,
                device=self._device,
            )
            self._full_flat_params = torch.cat([self._full_flat_params, padding])

        # Extract local shard
        shard_start = self.dp_rank * self._shard_size
        shard_end = shard_start + self._shard_size
        self.local_flat_params = self._full_flat_params[shard_start:shard_end].clone()
        self.local_flat_grads = torch.zeros_like(self.local_flat_params)

        # Free full params - we only keep local shard
        self._full_flat_params = None
        self._materialized = False

        logger.info(
            f"Zero3ShardHandle initialized: total_params={self._total_numel}, "
            f"shard_size={self._shard_size}, dp_rank={self.dp_rank}/{self.dp_degree}"
        )

    def create_optimizer(
        self,
        optimizer_type: str,
        lr: float,
        weight_decay: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        """Create optimizer for local param shard.

        Only Adam and AdamW are supported for ZeRO-3.

        Args:
            optimizer_type: "adam" or "adamw".
            lr: Learning rate.
            weight_decay: Weight decay.
            betas: Adam betas.
            eps: Adam epsilon.

        Raises:
            ConfigurationError: If optimizer type is not supported.
        """
        if self.local_flat_params is None:
            raise ConfigurationError(
                "Cannot create optimizer: local_flat_params not initialized",
                {},
            )

        opt_type_lower = optimizer_type.lower()
        if opt_type_lower not in ("adam", "adamw"):
            raise ConfigurationError(
                f"ZeRO-3 only supports Adam and AdamW optimizers, got {optimizer_type!r}",
                {"optimizer_type": optimizer_type, "supported": ["adam", "adamw"]},
            )

        # Create a view parameter for the optimizer
        self.local_flat_params.requires_grad_(True)

        if opt_type_lower == "adam":
            self.optimizer = optim.Adam(
                [self.local_flat_params],
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
            )
        else:  # adamw
            self.optimizer = optim.AdamW(
                [self.local_flat_params],
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
            )

        logger.debug(f"Created {optimizer_type} optimizer for ZeRO-3 shard")

    def materialize(
        self,
        send_chunk: SendChunkFn,
        recv_chunk: RecvChunkFn,
        sync_id: str,
        timeout_seconds: float = 30.0,
    ) -> None:
        """Materialize full parameters via DP AllGather.

        After this call, the module's parameters contain the full values
        (all shards gathered). Call release() after forward/backward to
        free the transient full buffer.

        Args:
            send_chunk: Callback to send bytes to target rank.
            recv_chunk: Callback to receive bytes.
            sync_id: Unique sync ID for this allgather.
            timeout_seconds: Timeout per chunk.
        """
        if self._materialized:
            return  # Already materialized

        if self.local_flat_params is None:
            return

        from distensor.sync.ring_allgather import ring_allgather

        # AllGather local shards to reconstruct full params
        self._full_flat_params = ring_allgather(
            self.local_flat_params,
            group_size=self.dp_degree,
            my_rank=self.dp_rank,
            send_chunk=send_chunk,
            recv_chunk=recv_chunk,
            sync_id=f"{sync_id}_mat",
            timeout_seconds=timeout_seconds,
        )

        # Write gathered values back to module parameters
        self._write_to_params(self._full_flat_params)
        self._materialized = True

        logger.debug(f"Materialized full params via AllGather: sync_id={sync_id}")

    def reduce_scatter_grads(
        self,
        send_chunk: SendChunkFn,
        recv_chunk: RecvChunkFn,
        sync_id: str,
        timeout_seconds: float = 30.0,
    ) -> None:
        """Reduce-scatter gradients to get local gradient shard.

        Must be called after backward(). Collects gradients from all params,
        flattens them, and reduce-scatters so each rank gets 1/n of the
        reduced gradient.

        Args:
            send_chunk: Callback to send bytes to target rank.
            recv_chunk: Callback to receive bytes.
            sync_id: Unique sync ID for this reduce-scatter.
            timeout_seconds: Timeout per chunk.
        """
        if self.local_flat_grads is None:
            return

        from distensor.sync.ring_reducescatter import ring_reducescatter

        # Collect gradients from module parameters
        full_grads = self._collect_grads()
        if full_grads is None:
            logger.warning("reduce_scatter_grads: no gradients to scatter")
            return

        # ReduceScatter to get local gradient shard
        self.local_flat_grads = ring_reducescatter(
            full_grads,
            group_size=self.dp_degree,
            my_rank=self.dp_rank,
            send_chunk=send_chunk,
            recv_chunk=recv_chunk,
            reduce_op=ReduceOp.SUM,  # Average will be handled during optimizer step
            sync_id=f"{sync_id}_rs",
            timeout_seconds=timeout_seconds,
        )

        # Scale by dp_degree for averaging
        self.local_flat_grads = self.local_flat_grads / self.dp_degree

        logger.debug(f"Reduce-scattered grads: sync_id={sync_id}")

    def optimizer_step(self) -> float:
        """Execute optimizer step on local shard.

        Returns:
            Gradient norm before clipping.

        Raises:
            InvalidStateError: If create_optimizer has not been called or the
                shard was built from a module with no parameters.
        """
        if self.optimizer is None or self.local_flat_params is None:
            raise InvalidStateError(
                "Zero3ShardHandle.optimizer_step called before create_optimizer(); "
                "the local optimizer and/or local_flat_params are not initialized. "
                "Call handle.create_optimizer(...) before stepping.",
                {
                    "optimizer_initialized": self.optimizer is not None,
                    "local_flat_params_initialized": self.local_flat_params is not None,
                },
            )

        # Set gradient on the shard param
        self.local_flat_params.grad = self.local_flat_grads

        # Compute grad norm
        grad_norm = 0.0
        if self.local_flat_grads is not None:
            grad_norm = self.local_flat_grads.norm().item()

        # Optimizer step
        self.optimizer.step()

        # Zero grads
        self.optimizer.zero_grad()
        if self.local_flat_grads is not None:
            self.local_flat_grads.zero_()

        logger.debug(f"Zero3 optimizer step: grad_norm={grad_norm:.4f}")
        return grad_norm

    def release(self) -> None:
        """Release transient full parameters to reclaim memory.

        Call after forward/backward when full params are no longer needed.
        The module parameters will be zeroed/invalid until next materialize().
        """
        if self._full_flat_params is not None:
            self._full_flat_params = None
        self._materialized = False

        # Zero module params to make memory reclaimable
        # (in practice, PyTorch may not immediately free the storage)
        for _, param in self.module.named_parameters():
            param.data.zero_()

        logger.debug("Released transient full params")

    def _write_to_params(self, flat_buffer: torch.Tensor) -> None:
        """Write flat buffer values back to module parameters."""
        for spec in self.param_specs:
            param = dict(self.module.named_parameters()).get(spec.name)
            if param is not None:
                values = flat_buffer[spec.flat_start : spec.flat_end]
                param.data.copy_(values.view(spec.shape))

    def _collect_grads(self) -> torch.Tensor | None:
        """Collect gradients from module parameters into flat buffer."""
        grads = []
        for spec in self.param_specs:
            param = dict(self.module.named_parameters()).get(spec.name)
            if param is not None and param.grad is not None:
                grads.append(param.grad.detach().flatten())
            else:
                # No grad - use zeros
                grads.append(
                    torch.zeros(
                        spec.flat_end - spec.flat_start,
                        dtype=self._dtype,
                        device=self._device,
                    )
                )

        if not grads:
            return None

        full_grads = torch.cat(grads)

        # Pad to match shard alignment
        padded_numel = self._shard_size * self.dp_degree
        if full_grads.numel() < padded_numel:
            padding = torch.zeros(
                padded_numel - full_grads.numel(),
                dtype=self._dtype,
                device=self._device,
            )
            full_grads = torch.cat([full_grads, padding])

        return full_grads


def create_zero3_handle(
    module: nn.Module,
    dp_config: DPSyncConfig,
) -> Zero3ShardHandle | None:
    """Create a Zero3ShardHandle for a module.

    Args:
        module: The nn.Module to shard.
        dp_config: DP sync configuration with rank and degree.

    Returns:
        Zero3ShardHandle if ZeRO-3 is enabled, None otherwise.
    """
    if dp_config.optimizer_strategy != "zero3":
        return None

    if dp_config.dp_degree <= 1:
        logger.warning("ZeRO-3 requires dp_degree > 1, skipping")
        return None

    return Zero3ShardHandle(
        module=module,
        dp_rank=dp_config.dp_rank,
        dp_degree=dp_config.dp_degree,
    )
