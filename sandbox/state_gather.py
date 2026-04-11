"""Driver-side reconstruction of post-step model state from sandbox workers.

After a training step runs on the real distributed stack (Docker workers,
gRPC control plane, real TP/PP/DP sync executors), every participating
worker holds a local :class:`~distensor.node.shard.ModelShard` whose
``state_dict()`` contains a slice of the full model:

- TP-sharded params live as ``tp_degree`` slices along a sharding dim
  that the user's :class:`~distensor.nn.sharding.ShardingSpec` declares.
- Replicated (non-TP-sharded) params are duplicated across every TP rank.
- DP replicas should hold *identical* post-step params (DP AllReduce at
  step end) — a divergence here is a DP-sync correctness bug.
- PP stages each own a disjoint subset of the source parameter names.

This module drives the public checkpoint API
(:meth:`distensor.training.Trainer.save_checkpoint`) to dump every worker's
post-step shard to the shared ``/checkpoints`` volume, walks the resulting
:class:`~distensor.checkpoint.manifest.CheckpointManifest`, loads each
shard file, and merges the pieces into one flat ``{source_param_name:
Tensor}`` dict that can be compared directly against a single-process
reference model's ``state_dict()``.

The merge logic is factored out of I/O into :func:`reconstruct_state_dict`
so it can be unit-tested with synthetic state dicts — the
:mod:`~sandbox.scenarios.grad_correctness` scenario uses the full helper,
while ``tests/sandbox/test_state_gather.py`` covers the math.

Why the indirection through :meth:`Trainer.save_checkpoint`?
-----------------------------------------------------------
The fixed public API *is* the distributed checkpoint path. Going through
it means grad_correctness validates the sandbox's real checkpoint
machinery rather than a test-only side channel. If
``trainer.save_checkpoint`` silently regressed back to the legacy
``save_local`` path (which snapshots stale driver-side weights), this
helper and the grad_correctness scenario would fail immediately.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from distensor.core.exceptions import ConfigurationError

if TYPE_CHECKING:
    from distensor.checkpoint.manifest import CheckpointManifest
    from distensor.hub.registry.topology import TopologyAssignment
    from distensor.nn.sharding import ShardingSpec
    from distensor.training.trainer import Trainer

logger = logging.getLogger(__name__)

# (dp_rank, tp_rank, pp_stage) -> flat param-name -> tensor
WorkerStateMap = dict[tuple[int, int, int], dict[str, torch.Tensor]]


def gather_post_step_state(
    trainer: Trainer,
    *,
    source_model: nn.Module,
    tp_spec: ShardingSpec | None,
    checkpoint_dir: str | Path,
) -> dict[str, torch.Tensor]:
    """Reconstruct the full source-named state dict from every worker.

    Drives :meth:`trainer.save_checkpoint` to trigger a real distributed
    save, walks the resulting manifest, loads each shard file from the
    shared volume, and hands the map to :func:`reconstruct_state_dict`.

    Args:
        trainer: A :class:`distensor.training.Trainer` that has completed
            at least one ``train_step``. The trainer's ``_topology`` and
            ``_client_managers`` must be populated — they are as soon as
            ``trainer.run()`` (or ``train_step()``) has set up workers.
        source_model: The reference ``nn.Module`` whose parameter names
            define the target state-dict layout. Typically a fresh copy of
            the same model the trainer was built from.
        tp_spec: Same sharding spec passed into ``DistributedModel``. Used
            to decide which dim to concat along per param. May be ``None``
            when ``tp_degree == 1``.
        checkpoint_dir: Directory on the shared ``/checkpoints`` volume
            under which a fresh UUID-suffixed checkpoint subdir will be
            created. Left behind post-run for post-mortem inspection.

    Returns:
        ``{source_param_name: Tensor}`` where every key is drawn from
        ``source_model.named_parameters()``.

    Raises:
        ConfigurationError: If the trainer has no topology, no workers,
            or the distributed save or manifest walk fails.
    """
    topology = _require_topology(trainer)
    _require_client_managers(trainer)

    ckpt_root = Path(checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_root / f"gather_{uuid.uuid4().hex[:8]}"
    logger.info("gather_post_step_state: saving distributed checkpoint to %s", ckpt_path)

    manifest = trainer.save_checkpoint(str(ckpt_path))
    logger.info(
        "gather_post_step_state: manifest has %d model shard(s), "
        "%d optimizer shard(s); model_info DP=%d TP=%d PP=%d",
        len(manifest.shard_files),
        len(manifest.optimizer_state_files),
        manifest.model_info.data_parallel,
        manifest.model_info.tensor_parallel,
        manifest.model_info.pipeline_parallel,
    )

    worker_states = _load_manifest_shards(
        manifest=manifest,
        checkpoint_dir=ckpt_path,
        topology=topology,
    )

    return reconstruct_state_dict(
        worker_states=worker_states,
        source_model=source_model,
        tp_spec=tp_spec,
        dp_degree=topology.dp_degree,
        tp_degree=topology.tp_degree,
        pp_degree=topology.pp_degree,
    )


def _require_topology(trainer: Trainer) -> TopologyAssignment:
    topology = getattr(trainer, "_topology", None)
    if topology is None:
        raise ConfigurationError(
            "gather_post_step_state: trainer has no topology assignment — "
            "call trainer.run()/train_step() first so it fetches the "
            "topology from the hub."
        )
    if not topology.positions:
        raise ConfigurationError(
            "gather_post_step_state: topology has zero worker positions."
        )
    return topology


def _require_client_managers(trainer: Trainer) -> dict[str, object]:
    managers = getattr(trainer, "_client_managers", None)
    if not managers:
        raise ConfigurationError(
            "gather_post_step_state: trainer has no worker client managers "
            "— has train_step/run been called?"
        )
    return managers


def _load_manifest_shards(
    *,
    manifest: CheckpointManifest,
    checkpoint_dir: Path,
    topology: TopologyAssignment,
) -> WorkerStateMap:
    """Walk manifest.shard_files and load each shard into a coord-keyed map.

    The manifest's ``ShardFileInfo.filename`` is stored relative to
    ``checkpoint_dir`` (see :meth:`DistributedCheckpointer.save_distributed`),
    so we prepend ``checkpoint_dir`` to recover the absolute path on the
    shared volume.
    """
    if not manifest.shard_files:
        raise ConfigurationError(
            "gather_post_step_state: manifest has no model shards. Did "
            "trainer.save_checkpoint fall through to the save_local path?"
        )

    expected_coords = {
        (p.dp_rank, p.tp_rank, p.pp_stage) for p in topology.positions
    }
    seen_coords: set[tuple[int, int, int]] = set()

    worker_states: WorkerStateMap = {}
    for shard in manifest.shard_files:
        coord = (shard.dp_rank, shard.tp_rank, shard.stage_id)
        if coord in seen_coords:
            raise ConfigurationError(
                f"gather_post_step_state: duplicate manifest coord {coord}"
            )
        seen_coords.add(coord)

        shard_path = checkpoint_dir / shard.filename
        if not shard_path.exists():
            raise ConfigurationError(
                f"gather_post_step_state: manifest references {shard_path} "
                "but file is not visible on the driver. Is the "
                "/checkpoints volume shared across containers?"
            )
        state = torch.load(shard_path, weights_only=False)
        worker_states[coord] = state
        logger.debug(
            "gather_post_step_state: loaded %d params from %s for coord %s",
            len(state),
            shard_path,
            coord,
        )

    missing = expected_coords - seen_coords
    if missing:
        raise ConfigurationError(
            f"gather_post_step_state: manifest missing {len(missing)} "
            f"topology coord(s): {sorted(missing)}. Either save_distributed "
            "dropped a worker or the manifest tagging is broken."
        )

    return worker_states


def reconstruct_state_dict(
    *,
    worker_states: WorkerStateMap,
    source_model: nn.Module,
    tp_spec: ShardingSpec | None,
    dp_degree: int,
    tp_degree: int,
    pp_degree: int,
) -> dict[str, torch.Tensor]:
    """Merge sharded worker states into a flat source-named state dict.

    Pure function; no I/O. Used both by :func:`gather_post_step_state` and
    by the unit tests, which synthesize worker_states directly.

    Rules:
    - For each ``(source_name, _)`` in ``source_model.named_parameters()``:
      1. Find the owning PP stage by scanning ``(0, 0, pp)`` shards for a
         key whose unsanitized form matches ``source_name``.
      2. Gather the ``tp_degree`` slices from ``(0, tp, stage)`` shards.
      3. TP-merge: concat along the sharding dim if
         ``tp_spec.get_spec_for_param(source_name)`` is a
         :class:`~distensor.nn.sharding.Shard`, otherwise assert every rank
         holds the same tensor and pick rank 0.
      4. For every ``dp_rank > 0``, repeat steps 2-3 and assert the
         reconstructed tensor is bit-identical to the ``dp_rank == 0``
         version. A divergence here is a DP AllReduce correctness bug and
         raises :class:`ConfigurationError`.

    Returns:
        ``{source_name: Tensor}`` covering every parameter in
        ``source_model.named_parameters()``.
    """
    from distensor.nn.sharding import Shard

    result: dict[str, torch.Tensor] = {}

    for source_name, _ in source_model.named_parameters():
        sanitized = _sanitize(source_name)
        owning_stage = _find_owning_stage(
            worker_states, sanitized, pp_degree=pp_degree
        )
        if owning_stage is None:
            raise ConfigurationError(
                f"reconstruct_state_dict: source param {source_name!r} "
                f"(sanitized={sanitized!r}) not found in any PP stage's "
                f"shard state. Scanned coords (dp=0, tp=0, pp=0..{pp_degree - 1})."
            )

        shard_dim: int | None = None
        if tp_spec is not None:
            spec = tp_spec.get_spec_for_param(source_name)
            if isinstance(spec, Shard):
                shard_dim = spec.dim

        dp0_tensor = _gather_and_merge_tp(
            worker_states,
            sanitized=sanitized,
            source_name=source_name,
            dp_rank=0,
            owning_stage=owning_stage,
            tp_degree=tp_degree,
            shard_dim=shard_dim,
        )

        for dp in range(1, dp_degree):
            dp_tensor = _gather_and_merge_tp(
                worker_states,
                sanitized=sanitized,
                source_name=source_name,
                dp_rank=dp,
                owning_stage=owning_stage,
                tp_degree=tp_degree,
                shard_dim=shard_dim,
            )
            if not torch.equal(dp0_tensor, dp_tensor):
                max_diff = float((dp0_tensor - dp_tensor).abs().max().item())
                raise ConfigurationError(
                    f"reconstruct_state_dict: DP replicas disagree on "
                    f"{source_name!r} — dp_rank=0 vs dp_rank={dp} differ "
                    f"(max|Δ|={max_diff:.3e}). DP AllReduce is not producing "
                    "bit-identical replicas."
                )

        result[source_name] = dp0_tensor

    return result


def _sanitize(name: str) -> str:
    """Map a source ``named_parameters()`` key to its flat-stage key.

    :func:`distensor.training.stage_compiler._sanitize` only runs on
    module paths (``call_module`` / ``get_attr`` targets). The resulting
    flat GraphModule's ``state_dict`` then concatenates ``<flat_module>``
    with PyTorch's own ``.<param_leaf>`` suffix, which stays dotted.

    So for source name ``layers.0.weight``:
      1. Split at the last dot → module path ``layers.0``, leaf ``weight``.
      2. Sanitize the module path: ``layers.0`` → ``layers__0``.
      3. Rejoin with a dot: ``layers__0.weight``.

    Top-level params like ``embed.weight`` stay ``embed.weight`` because
    the module path (``embed``) contains no dots to collapse.
    """
    if "." not in name:
        return name
    module_path, _, leaf = name.rpartition(".")
    return f"{module_path.replace('.', '__')}.{leaf}"


def _find_owning_stage(
    worker_states: WorkerStateMap,
    sanitized: str,
    *,
    pp_degree: int,
) -> int | None:
    for pp in range(pp_degree):
        state = worker_states.get((0, 0, pp))
        if state is not None and sanitized in state:
            return pp
    return None


def _gather_and_merge_tp(
    worker_states: WorkerStateMap,
    *,
    sanitized: str,
    source_name: str,
    dp_rank: int,
    owning_stage: int,
    tp_degree: int,
    shard_dim: int | None,
) -> torch.Tensor:
    """Collect TP slices for one (dp_rank, owning_stage) and merge them."""
    tensors: list[torch.Tensor] = []
    for tp in range(tp_degree):
        state = worker_states.get((dp_rank, tp, owning_stage))
        if state is None:
            raise ConfigurationError(
                f"reconstruct_state_dict: missing worker state for "
                f"(dp={dp_rank}, tp={tp}, pp={owning_stage}) while gathering "
                f"{source_name!r}."
            )
        if sanitized not in state:
            raise ConfigurationError(
                f"reconstruct_state_dict: param {source_name!r} "
                f"(sanitized={sanitized!r}) missing from worker state at "
                f"(dp={dp_rank}, tp={tp}, pp={owning_stage}). Keys present: "
                f"{sorted(state.keys())[:5]}..."
            )
        tensors.append(state[sanitized])

    if shard_dim is not None:
        return torch.cat(tensors, dim=shard_dim)

    for tp, t in enumerate(tensors[1:], start=1):
        if not torch.equal(tensors[0], t):
            max_diff = float((tensors[0] - t).abs().max().item())
            raise ConfigurationError(
                f"reconstruct_state_dict: replicated param {source_name!r} "
                f"differs between tp_rank=0 and tp_rank={tp} at "
                f"dp_rank={dp_rank} (max|Δ|={max_diff:.3e}). "
                "TP replicate broadcast is not producing identical copies."
            )
    return tensors[0]
