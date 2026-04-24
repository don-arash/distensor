"""Lightweight orchestrator using production modules.

This orchestrator uses the real Trainer, DistributedModel, DataLoader, and
DistributedCheckpointer to run training scenarios in the Docker sandbox.
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

import distensor as ds
from distensor.comm.grpc_client import ClientConfig, ClientManager, client_config_for_hub
from distensor.data import DataLoader, SyntheticSource
from distensor.hub.planner import ModelSpecs, PlannerResult, format_planner_result, plan_parallelism
from distensor.nn import DistributedModel
from distensor.optim import DistributedOptimizer
from distensor.proto import GetSyncEventsRequest
from distensor.training import Trainer, TrainingResult
from distensor.training.hooks import TrainingCallback
from sandbox.models import ToyTransformer, build_stage_mapping, build_tp_spec

if TYPE_CHECKING:
    from distensor.checkpoint import CheckpointManifest
    from distensor.core.config import ParallelConfig

logger = logging.getLogger(__name__)


def run_preflight(
    model: nn.Module,
    parallel_config: ParallelConfig,
    total_samples: int,
    global_batch_size: int,
    epochs: int,
) -> None:
    """Run pre-flight mesh analysis and cost estimation.

    Queries the mesh for available resources and estimates training cost.
    Logs a preflight report and warns on failure without stopping execution.

    Args:
        model: PyTorch model to profile.
        parallel_config: Parallelism configuration.
        total_samples: Total samples in the dataset.
        global_batch_size: Global batch size per step.
        epochs: Number of training epochs.
    """
    logger.info("=" * 50)
    logger.info("PRE-FLIGHT MESH ANALYSIS")
    logger.info("=" * 50)

    # Ensure session is initialized
    if not ds.is_initialized():
        try:
            ds.init(mode="sandbox", api_key="dst_sandbox_preflight")
        except Exception as e:
            logger.warning(f"[PREFLIGHT] Failed to initialize session: {e}")
            return

    # Query mesh
    try:
        mesh = ds.query_mesh(force_refresh=True)
        logger.info(f"[PREFLIGHT] Mesh workers: {mesh.available_workers}/{mesh.total_workers}")
        logger.info(f"[PREFLIGHT] GPU breakdown: {mesh.gpu_breakdown}")
        logger.info(f"[PREFLIGHT] Region breakdown: {mesh.region_breakdown}")
    except Exception as e:
        logger.warning(f"[PREFLIGHT] Failed to query mesh: {e}")
        mesh = None

    # Estimate cost
    try:
        steps_per_epoch = math.ceil(total_samples / global_batch_size)
        num_steps = epochs * steps_per_epoch

        estimate = ds.estimate_cost(
            model=model,
            parallel_config=parallel_config,
            num_steps=num_steps,
            global_batch_size=global_batch_size,
        )

        logger.info(f"[PREFLIGHT] Estimated duration: {estimate.duration}")
        logger.info(f"[PREFLIGHT] Estimated cost: ${estimate.total_cost:.4f} {estimate.currency}")
        logger.info("[PREFLIGHT] Cost breakdown:")
        logger.info(f"           Compute:  ${estimate.breakdown.compute_cost:.4f}")
        logger.info(f"           Network:  ${estimate.breakdown.network_cost:.4f}")
        logger.info(f"           Storage:  ${estimate.breakdown.storage_cost:.4f}")
        logger.info(f"           Overhead: ${estimate.breakdown.overhead_cost:.4f}")
        logger.info(f"[PREFLIGHT] Confidence: {estimate.confidence:.0%}")
        if estimate.assumptions:
            logger.info("[PREFLIGHT] Assumptions:")
            for assumption in estimate.assumptions:
                logger.info(f"           - {assumption}")
    except Exception as e:
        logger.warning(f"[PREFLIGHT] Failed to estimate cost: {e}")

    logger.info("=" * 50)


def write_sync_events_trace(
    hub_endpoint: str,
    checkpoint_dir: Path,
    scenario_name: str,
    limit: int = 5000,
    since: float | None = None,
) -> None:
    """Fetch sync events directly from each worker and write a trace file.

    Lists registered workers from the hub, then opens a direct gRPC channel
    to each worker and aggregates ``WorkerService.GetSyncEvents`` responses
    locally. This avoids the hub-side fan-out path
    (``SyncService.GetSyncEvents``), which is unreliable when workers are
    not directly reachable from the hub (NAT, container bridge, etc.) but
    are reachable from the trainer process — the common case for any
    deployment where the hub is hosted remotely while workers run on
    private infrastructure.

    Each worker is queried with its own try/except so a single unreachable
    worker degrades gracefully into a warning rather than killing the trace.

    Args:
        hub_endpoint: Hub gRPC endpoint (e.g., "coordinator:50051").
        checkpoint_dir: Base directory for checkpoints.
        scenario_name: Name of the scenario for subdirectory.
        limit: Maximum number of events per worker to fetch.
        since: Only fetch events after this Unix timestamp (filters stale events).
    """
    logger.info("=" * 50)
    logger.info("SYNC EVENT TRACE")
    logger.info("=" * 50)

    try:
        from distensor.proto import ListNodesRequest, Timestamp

        hub_manager = ClientManager(config=client_config_for_hub(hub_endpoint))

        try:
            list_resp = hub_manager.mesh.list_nodes(ListNodesRequest())
            worker_nodes = list(list_resp.nodes)
        finally:
            hub_manager.close()

        if not worker_nodes:
            logger.info("[TRACE] Hub reports no registered workers — nothing to trace")
            return

        logger.info("[TRACE] Querying %d worker(s) directly for sync events", len(worker_nodes))

        events: list[Any] = []
        unreachable: list[str] = []

        for node in worker_nodes:
            worker_endpoint = node.endpoint
            if not worker_endpoint:
                logger.warning("[TRACE] Worker %s has no endpoint — skipping", node.node_id)
                continue

            request = GetSyncEventsRequest(limit=limit)
            if since is not None:
                request.since.CopyFrom(Timestamp(seconds=int(since), nanos=int((since % 1) * 1e9)))

            worker_config = ClientConfig(endpoint=worker_endpoint, insecure=True)
            worker_manager = ClientManager(config=worker_config)
            try:
                worker_resp = worker_manager.worker.get_sync_events(request)
                worker_events = list(worker_resp.events)
                events.extend(worker_events)
                logger.info("[TRACE] %s: %d events", node.node_id, len(worker_events))
            except Exception as worker_err:
                unreachable.append(node.node_id)
                logger.warning(
                    "[TRACE] Failed to fetch sync events from %s (%s): %s",
                    node.node_id,
                    worker_endpoint,
                    worker_err,
                )
            finally:
                worker_manager.close()

        if unreachable:
            logger.warning(
                "[TRACE] %d worker(s) unreachable: %s",
                len(unreachable),
                ", ".join(unreachable),
            )

        if not events:
            logger.info("[TRACE] No sync events recorded")
            return

        # Convert events to JSON-serializable format
        event_dicts: list[dict[str, Any]] = []
        durations_ms: list[float] = []
        total_bytes = 0
        event_type_counts: Counter[str] = Counter()

        for event in events:
            # Get event type name from enum
            from distensor.proto import SyncEventType

            try:
                event_type_name = SyncEventType.Name(event.event_type)
            except (ValueError, TypeError):
                event_type_name = f"type_{event.event_type}"
            event_type_counts[event_type_name] += 1

            # Calculate duration from Duration proto (seconds + nanos)
            duration_ms = 0.0
            if event.duration.seconds > 0 or event.duration.nanos > 0:
                duration_ms = event.duration.seconds * 1000 + event.duration.nanos / 1e6
                durations_ms.append(duration_ms)

            # Track bytes transferred
            total_bytes += event.tensor_size_bytes

            timestamp = event.timestamp.seconds + event.timestamp.nanos / 1e9

            event_dict = {
                "timestamp": timestamp,
                "event_type": event_type_name,
                "worker_id": event.worker_id,
                "source_worker": event.source_worker,
                "target_worker": event.target_worker,
                "bytes": event.tensor_size_bytes,
                "duration_ms": duration_ms,
                "sync_id": event.sync_id,
                "participants": list(event.participants),
            }

            event_dicts.append(event_dict)

        # Compute summary statistics
        summary: dict[str, Any] = {
            "total_events": len(events),
            "event_type_counts": dict(event_type_counts),
            "total_bytes_transferred": total_bytes,
        }

        if durations_ms:
            sorted_durations = sorted(durations_ms)
            p50_idx = int(len(sorted_durations) * 0.50)
            p95_idx = int(len(sorted_durations) * 0.95)
            summary["duration_stats_ms"] = {
                "min": min(durations_ms),
                "max": max(durations_ms),
                "mean": statistics.mean(durations_ms),
                "p50": sorted_durations[min(p50_idx, len(sorted_durations) - 1)],
                "p95": sorted_durations[min(p95_idx, len(sorted_durations) - 1)],
            }

        # Build trace output
        trace_output = {
            "summary": summary,
            "events": event_dicts,
        }

        # Write trace file
        trace_dir = checkpoint_dir / scenario_name
        trace_dir.mkdir(parents=True, exist_ok=True)
        trace_path = trace_dir / "sync_events.json"

        with trace_path.open("w") as f:
            json.dump(trace_output, f, indent=2)

        logger.info(f"[TRACE] Wrote {len(events)} events to {trace_path}")
        logger.info(f"[TRACE] Summary: {summary}")

    except Exception as e:
        logger.warning(f"[TRACE] Failed to write sync events trace: {e}")

    logger.info("=" * 50)


class SandboxOrchestrator:
    """Lightweight orchestrator for sandbox training scenarios.

    Uses production modules (Trainer, DistributedModel, etc.) to run
    distributed training against Docker worker containers.

    Args:
        hub_endpoint: Hub gRPC endpoint (e.g., "coordinator:50051").
        checkpoint_dir: Directory for checkpoint storage.

    Example:
        >>> orch = SandboxOrchestrator("coordinator:50051", "/checkpoints")
        >>> config = ParallelConfig(data_parallel=2, tensor_parallel=1, pipeline_parallel=1)
        >>> result = orch.run_training(config, epochs=2)
        >>> print(f"Final loss: {result.final_loss}")
    """

    def __init__(
        self,
        hub_endpoint: str,
        checkpoint_dir: str,
        *,
        vocab_size: int = 128,
        hidden_size: int = 64,
        num_layers: int = 2,
    ) -> None:
        self.hub_endpoint = hub_endpoint
        self.checkpoint_dir = Path(checkpoint_dir)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Ensure checkpoint directory exists
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def run_training(
        self,
        parallel_config: ParallelConfig,
        *,
        epochs: int = 1,
        global_batch_size: int = 32,
        micro_batch_size: int = 8,
        total_samples: int = 256,
        learning_rate: float = 1e-3,
        checkpoint_every: int = 0,
        scenario_name: str = "default",
    ) -> TrainingResult:
        """Run a training scenario with the given parallelism configuration.

        Args:
            parallel_config: DP/TP/PP configuration.
            epochs: Number of training epochs.
            global_batch_size: Total samples per optimization step.
            micro_batch_size: Samples per forward pass.
            total_samples: Total samples in synthetic dataset.
            learning_rate: Optimizer learning rate.
            checkpoint_every: Save checkpoint every N epochs (0 to disable).
            scenario_name: Name for checkpoint subdirectory.

        Returns:
            TrainingResult with loss history and metrics.
        """
        logger.info(
            f"Starting {scenario_name} scenario: "
            f"DP={parallel_config.data_parallel}, "
            f"TP={parallel_config.tensor_parallel}, "
            f"PP={parallel_config.pipeline_parallel}"
        )

        # 1. Build toy model
        model = ToyTransformer(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
        )

        # 1b. Run pre-flight mesh analysis and cost estimation
        run_preflight(
            model=model,
            parallel_config=parallel_config,
            total_samples=total_samples,
            global_batch_size=global_batch_size,
            epochs=epochs,
        )

        # 2. Build stage mapping for pipeline parallelism
        stage_mapping = build_stage_mapping(model, parallel_config.pipeline_parallel)

        # 3. Build tensor parallel spec if needed
        tp_spec = None
        if parallel_config.tensor_parallel > 1:
            tp_spec = build_tp_spec(model, parallel_config.tensor_parallel)
            logger.info("[TP_SPEC] ShardingSpec (coordinator view):")
            for pattern, spec in tp_spec.specs.items():
                logger.info("  - %s -> %s", pattern, spec)

        # 4. Create DistributedModel
        dist_model = DistributedModel(
            model=model,
            parallel_config=parallel_config,
            stage_mapping=stage_mapping,
            tensor_parallel_spec=tp_spec,
        )

        # 5. Create optimizer. DistributedOptimizer requires a dp_context
        # when data_parallel > 1 (driver-side fail-fast invariant); the
        # actual DP AllReduce runs on workers via DPSyncExecutor, so the
        # driver-side context is a topology stub over DP ranks.
        base_optimizer = torch.optim.AdamW(dist_model.parameters(), lr=learning_rate)
        from distensor.primitives import CollectiveContext, Participant

        dp_degree = parallel_config.data_parallel
        dp_context = (
            CollectiveContext(
                participants=[
                    Participant(worker_id=f"dp_{r}", rank=r) for r in range(dp_degree)
                ]
            )
            if dp_degree > 1
            else None
        )
        optimizer = DistributedOptimizer(
            base_optimizer=base_optimizer,
            model=dist_model,
            grad_clip=1.0,
            dp_context=dp_context,
        )

        # 6. Create data loader with synthetic source
        source = SyntheticSource(
            total_samples=total_samples,
            seq_len=16,
            vocab_size=self.vocab_size,
            seed=42,
        )
        loader = DataLoader(
            source=source,
            global_batch_size=global_batch_size,
            micro_batch_size=micro_batch_size,
            dp_degree=parallel_config.data_parallel,
            shuffle=False,
            prefetch_batches=0,
            num_workers=0,
        )

        # 7. Create trainer — register a distributed-save callback if
        # checkpointing is requested. The save MUST happen inside
        # Trainer.run's finally block (via ``on_train_end``) because
        # Trainer._teardown_workers clears ``_client_managers`` there,
        # and Trainer.save_checkpoint needs live workers to route
        # through DistributedCheckpointer.save_distributed. Saving
        # *after* run() returns would silently fall through to the
        # legacy driver-side-snapshot path.
        save_callback: _DistributedSaveOnTrainEnd | None = None
        callbacks: list[TrainingCallback] = []
        if checkpoint_every > 0:
            ckpt_path = self.checkpoint_dir / scenario_name
            save_callback = _DistributedSaveOnTrainEnd(path=ckpt_path)
            callbacks.append(save_callback)

        trainer = Trainer(
            model=dist_model,
            optimizer=optimizer,
            hub_endpoint=self.hub_endpoint,
            micro_batch_size=micro_batch_size,
            gradient_accumulation_steps=1,
            callbacks=callbacks or None,
        )

        # 8. Run training - record start time for event filtering
        import time

        training_start_time = time.time()
        result = trainer.run(loader, epochs=epochs)

        logger.info(
            f"Training complete: final_loss={result.final_loss:.4f}, "
            f"steps={result.total_steps}, elapsed={result.elapsed_seconds:.1f}s"
        )

        # 9. Report checkpoint outcome (already captured by the callback)
        if save_callback is not None:
            if save_callback.manifest is None:
                logger.error(
                    "Checkpoint callback did not fire — training may have "
                    "failed before on_train_end."
                )
            else:
                num_shards = len(save_callback.manifest.shard_files)
                logger.info(
                    "Saved distributed checkpoint to %s: %d shards",
                    save_callback.path,
                    num_shards,
                )

        # 10. Write sync events trace for observability (only events from this run)
        write_sync_events_trace(
            hub_endpoint=self.hub_endpoint,
            checkpoint_dir=self.checkpoint_dir,
            scenario_name=scenario_name,
            since=training_start_time,
        )

        return result

    def plan_from_mesh(
        self,
        *,
        target_global_batch: int | None = None,
        optimizer_strategy: str = "dp",
    ) -> PlannerResult:
        """Plan parallelism configuration from available mesh workers.

        Queries the hub for registered workers and uses the planner to derive
        an optimal DP/TP/PP configuration based on worker capabilities.

        Args:
            target_global_batch: Optional target global batch size.
            optimizer_strategy: Optimizer strategy (dp, zero1, zero2, zero3).

        Returns:
            PlannerResult with derived configuration and recommendations.

        Example:
            >>> orch = SandboxOrchestrator("coordinator:50051", "/checkpoints")
            >>> result = orch.plan_from_mesh(target_global_batch=64)
            >>> print(f"Derived config: DP={result.parallel_config.data_parallel}")
        """
        logger.info("=" * 50)
        logger.info("MESH PLANNER")
        logger.info("=" * 50)

        # Query hub for registered workers
        from distensor.hub.config import NodeInfo

        manager = ClientManager(config=client_config_for_hub(self.hub_endpoint))

        try:
            from distensor.proto import ListNodesRequest

            response = manager.mesh.list_nodes(ListNodesRequest())
            nodes: list[NodeInfo] = []

            for node in response.nodes:
                nodes.append(
                    NodeInfo(
                        node_id=node.node_id,
                        endpoint=node.endpoint,
                        p2p_endpoint=getattr(node, "p2p_endpoint", ""),
                        gpu_type=node.gpu_type or "unknown",
                        gpu_memory_gb=float(node.gpu_memory_gb or 16.0),
                        compute_backend=node.compute_backend or "cuda",
                    )
                )

            logger.info(f"[PLANNER] Found {len(nodes)} registered workers")
            for n in nodes:
                logger.info(
                    f"  - {n.node_id}: {n.gpu_type} {n.gpu_memory_gb:.0f}GB ({n.compute_backend})"
                )

        finally:
            manager.close()

        if not nodes:
            raise ValueError("No workers registered with hub")

        # Build model specs from toy model parameters
        model_specs = ModelSpecs(
            num_params=self._estimate_model_params(),
            dtype="bf16",
            optimizer_strategy=optimizer_strategy,
            activation_checkpointing=False,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            sequence_length=16,  # ToyTransformer uses seq_len=16
        )

        # Run planner
        planner_result = plan_parallelism(
            nodes=nodes,
            model_specs=model_specs,
            target_global_batch=target_global_batch,
        )

        logger.info(format_planner_result(planner_result))
        logger.info("=" * 50)

        return planner_result

    def run_training_with_planner(
        self,
        *,
        target_global_batch: int | None = None,
        optimizer_strategy: str = "dp",
        epochs: int = 1,
        micro_batch_size: int = 8,
        total_samples: int = 256,
        learning_rate: float = 1e-3,
        checkpoint_every: int = 0,
        scenario_name: str = "planner_auto",
    ) -> TrainingResult:
        """Run training with planner-derived parallelism configuration.

        Automatically derives DP/TP/PP from available mesh workers using
        the planner, then runs training with the derived configuration.

        Args:
            target_global_batch: Optional target global batch size.
            optimizer_strategy: Optimizer strategy (dp, zero1, zero2, zero3).
            epochs: Number of training epochs.
            micro_batch_size: Samples per forward pass.
            total_samples: Total samples in synthetic dataset.
            learning_rate: Optimizer learning rate.
            checkpoint_every: Save checkpoint every N epochs (0 to disable).
            scenario_name: Name for checkpoint subdirectory.

        Returns:
            TrainingResult with loss history and metrics.

        Example:
            >>> orch = SandboxOrchestrator("coordinator:50051", "/checkpoints")
            >>> result = orch.run_training_with_planner(target_global_batch=64)
            >>> print(f"Final loss: {result.final_loss}")
        """
        # Run planner to get configuration
        planner_result = self.plan_from_mesh(
            target_global_batch=target_global_batch,
            optimizer_strategy=optimizer_strategy,
        )

        if not planner_result.feasible:
            raise ValueError(f"No feasible configuration: {planner_result.issues}")

        # Use planner's batch recommendation if no target specified
        batch_rec = planner_result.batch_recommendation
        global_batch_size = batch_rec.global_batch_size
        effective_micro_batch = min(micro_batch_size, batch_rec.max_micro_batch)

        logger.info(
            f"[PLANNER] Using: global_batch={global_batch_size}, "
            f"micro_batch={effective_micro_batch}, "
            f"grad_accum={batch_rec.grad_accum_steps}"
        )

        # Run training with planner-derived config
        return self.run_training(
            planner_result.parallel_config,
            epochs=epochs,
            global_batch_size=global_batch_size,
            micro_batch_size=effective_micro_batch,
            total_samples=total_samples,
            learning_rate=learning_rate,
            checkpoint_every=checkpoint_every,
            scenario_name=scenario_name,
        )

    def _estimate_model_params(self) -> int:
        """Estimate number of parameters in ToyTransformer."""
        # ToyTransformer: embedding + num_layers * (attn + ffn) + output projection
        # Rough estimate:
        # - Embedding: vocab_size * hidden_size
        # - Per layer: 4 * hidden_size^2 (attn) + 8 * hidden_size^2 (ffn)
        # - Output: hidden_size * vocab_size
        embedding_params = self.vocab_size * self.hidden_size
        per_layer_params = 12 * self.hidden_size * self.hidden_size
        output_params = self.hidden_size * self.vocab_size

        return embedding_params + (self.num_layers * per_layer_params) + output_params

    def verify_checkpoint(self, scenario_name: str) -> bool:
        """Verify a distributed checkpoint is well-formed on disk.

        After the orchestrator swung over to ``trainer.save_checkpoint``
        (which routes through ``DistributedCheckpointer.save_distributed``
        for live-worker runs), the on-disk layout is one ``.pt`` file per
        ``(dp, tp, pp)`` coordinate plus a ``manifest.json``. That format
        is intentionally **not** round-trippable into a single-process
        model via ``load_local``'s merge-and-load logic — TP/PP shards
        use sanitized keys (``layers__0.weight``) that don't match a
        source model's ``named_parameters()``.

        So verification checks what's actually meaningful: the manifest
        parses, every referenced shard file exists, and every file is
        ``torch.load``-able with a non-empty state dict.

        Args:
            scenario_name: Name of checkpoint subdirectory.

        Returns:
            True if the checkpoint layout is healthy.
        """
        ckpt_path = self.checkpoint_dir / scenario_name
        if not ckpt_path.exists():
            logger.error(f"Checkpoint not found: {ckpt_path}")
            return False

        from distensor.checkpoint.manifest import (
            MANIFEST_FILENAME,
            CheckpointManifest,
        )

        manifest_path = ckpt_path / MANIFEST_FILENAME
        if not manifest_path.exists():
            logger.error(f"Checkpoint manifest missing: {manifest_path}")
            return False

        try:
            manifest = CheckpointManifest.from_json(manifest_path.read_text())
        except Exception as e:
            logger.error(f"Checkpoint manifest failed to parse: {e}")
            return False

        if not manifest.shard_files:
            logger.error(f"Checkpoint manifest has zero model shards: {manifest_path}")
            return False

        import hashlib

        seen_rank_triples: set[tuple[int, int, int]] = set()

        for shard in manifest.shard_files:
            shard_file = ckpt_path / shard.filename
            if not shard_file.exists():
                logger.error(
                    "Checkpoint manifest references missing shard file: %s",
                    shard_file,
                )
                return False
            try:
                state = torch.load(shard_file, weights_only=False)
            except Exception as e:
                logger.error(f"Checkpoint shard {shard_file} failed to load: {e}")
                return False
            if not state:
                logger.error(
                    "Checkpoint shard %s is empty — save_distributed probably "
                    "wrote a placeholder instead of real post-step state.",
                    shard_file,
                )
                return False

            # Shard checksum must match the file it points at. Audit item #11
            # landed a real SHA-256 on the worker save path; this catches any
            # future drift where the manifest and disk disagree (bit rot,
            # partial writes, or a regressed stub that fabricates a digest).
            if shard.checksum:
                actual = "sha256:" + hashlib.sha256(shard_file.read_bytes()).hexdigest()
                if actual != shard.checksum:
                    logger.error(
                        "Checkpoint shard %s checksum mismatch: manifest=%s actual=%s",
                        shard_file,
                        shard.checksum,
                        actual,
                    )
                    return False

            # Rank coordinates must be unique across the manifest. Audit item
            # #14 landed a unified rank decomposition; this catches any case
            # where two shards claim the same (dp, tp, pp) coordinate — the
            # signature of a regressed AllocationService or duplicated save.
            triple = (shard.dp_rank, shard.tp_rank, shard.stage_id)
            if triple in seen_rank_triples:
                logger.error(
                    "Checkpoint manifest has duplicate rank triple %s "
                    "(at least two shards claim the same position)",
                    triple,
                )
                return False
            seen_rank_triples.add(triple)

        # Triple *coverage* — every expected (dp, tp, pp) coordinate must
        # be present. Uniqueness alone doesn't catch a partial save where,
        # say, 5 of 8 expected shards made it to disk and the other 3 were
        # silently dropped. Audit items #14 and #20 both rely on a
        # complete grid — any gap means a worker's state is unrecoverable.
        dp = manifest.model_info.data_parallel
        tp = manifest.model_info.tensor_parallel
        pp = manifest.model_info.pipeline_parallel
        expected_triples = {(d, t, p) for d in range(dp) for t in range(tp) for p in range(pp)}
        missing = expected_triples - seen_rank_triples
        if missing:
            logger.error(
                "Checkpoint manifest is missing %d of %d expected rank "
                "triples: %s (DP=%d TP=%d PP=%d). A partial save like this "
                "is unrecoverable — at least one worker's state never "
                "reached disk.",
                len(missing),
                len(expected_triples),
                sorted(missing),
                dp,
                tp,
                pp,
            )
            return False

        logger.info(
            "Checkpoint verification passed: %s (%d shards, DP=%d TP=%d PP=%d)",
            ckpt_path,
            len(manifest.shard_files),
            dp,
            tp,
            pp,
        )
        return True


class _DistributedSaveOnTrainEnd(TrainingCallback):
    """Fire ``trainer.save_checkpoint(path)`` from the ``on_train_end`` hook.

    ``Trainer.run`` tears down workers in its ``finally`` block by
    clearing ``_client_managers``; saving *after* that point silently
    falls through to the legacy driver-snapshot path. ``on_train_end``
    fires just before teardown, with workers still live, so the save
    routes through ``DistributedCheckpointer.save_distributed`` as
    intended.
    """

    def __init__(self, *, path: Path) -> None:
        self.path = path
        self.manifest: CheckpointManifest | None = None

    def on_train_end(self, trainer: Trainer, state: object) -> None:
        del state
        self.path.mkdir(parents=True, exist_ok=True)
        self.manifest = trainer.save_checkpoint(str(self.path))
