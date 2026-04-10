"""Graph-level tensor-parallel sharding transform.

Replaces the legacy ``shard_linear_module`` module-replacement path. Instead
of swapping ``nn.Linear`` instances, the transform mutates the FX
GraphModule directly:

1. Walk every ``call_module`` node.
2. Translate the node's target back to a user-facing parameter name and
   look it up in the user's :class:`ShardingSpec`.
3. If a :class:`Shard` matches, slice the underlying module's weight (and
   bias) in-place for ``tp_rank``.
4. Insert a marker ``call_function`` node (``tp_allreduce`` or
   ``tp_allgather`` from :mod:`distensor.graph.tp_ops`) immediately after
   the call so peers can synchronize at runtime.

The TP convention follows :mod:`distensor.sync.tp_sync`:

* ``Shard(dim=0)`` — column-parallel: weight ``[out, in]`` is split along
  the output dim. Bias is split along its only dim. Workers run the call
  on their local shard, then ``tp_allgather`` concatenates feature shards.
* ``Shard(dim=1)`` — row-parallel: weight ``[out, in]`` is split along the
  input dim. Bias is divided by ``tp_degree`` so the post-AllReduce sum
  reproduces the original bias exactly once. ``tp_allreduce`` sums partial
  outputs.

The transform mutates the GraphModule in place; callers MUST deepcopy
beforehand to avoid sharing parameters with the source model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch.fx as fx
import torch.nn as nn

from distensor.core.exceptions import ConfigurationError
from distensor.graph.tp_ops import tp_allgather, tp_allreduce
from distensor.nn.sharding.apply import shard_tensor_for_tp_rank
from distensor.nn.sharding.spec import Replicate, Shard

if TYPE_CHECKING:
    from collections.abc import Callable

    from distensor.nn.sharding.spec import ShardingSpec


def apply_tp_sharding(
    gm: fx.GraphModule,
    spec: ShardingSpec,
    tp_rank: int,
    tp_degree: int,
    *,
    target_to_param_name: Callable[[str], str],
) -> None:
    """Apply TP sharding to ``gm`` in place.

    Args:
        gm: Traced GraphModule to mutate. Must be a deepcopy if the source
            model's parameters should not be touched.
        spec: User TP sharding spec, written in source-model parameter names.
        tp_rank: Rank of this worker within the TP group.
        tp_degree: Size of the TP group.
        target_to_param_name: Maps an FX ``call_module`` target back to a
            user-facing module path (without trailing ``.weight``). For
            example ``"stage_children.0.attn.q_proj"`` →
            ``"blocks.0.attn.q_proj"``.

    Raises:
        ConfigurationError: If a matched module cannot be sharded (unsupported
            type) or the requested shard dim is invalid.
    """
    if tp_degree <= 1:
        return
    if tp_rank < 0 or tp_rank >= tp_degree:
        raise ConfigurationError(
            f"tp_rank {tp_rank} out of range for tp_degree {tp_degree}",
            {"tp_rank": tp_rank, "tp_degree": tp_degree},
        )

    matches: list[tuple[fx.Node, Shard]] = []
    for node in gm.graph.nodes:
        if node.op != "call_module":
            continue
        param_name = target_to_param_name(str(node.target)) + ".weight"
        shard_spec = spec.get_spec_for_param(param_name)
        if shard_spec is None or isinstance(shard_spec, Replicate):
            continue
        if not isinstance(shard_spec, Shard):
            raise ConfigurationError(
                f"Unsupported sharding spec type for {param_name}: "
                f"{type(shard_spec).__name__}",
                {"param": param_name, "spec_type": type(shard_spec).__name__},
            )
        matches.append((node, shard_spec))

    sharded_modules: set[int] = set()
    for node, shard in matches:
        mod = gm.get_submodule(str(node.target))
        if id(mod) not in sharded_modules:
            _shard_module_inplace(mod, shard.dim, tp_rank, tp_degree, target=str(node.target))
            sharded_modules.add(id(mod))

        marker = tp_allreduce if shard.dim == 1 else tp_allgather
        with gm.graph.inserting_after(node):
            sync_node = gm.graph.call_function(marker, args=(node,))
        node.replace_all_uses_with(sync_node)
        sync_node.args = (node,)

    gm.graph.lint()
    gm.recompile()


def _shard_module_inplace(
    module: nn.Module,
    dim: int,
    tp_rank: int,
    tp_degree: int,
    *,
    target: str,
) -> None:
    """Shard a single module's weight (and bias) in place for ``tp_rank``."""
    if not isinstance(module, nn.Linear):
        raise ConfigurationError(
            f"TP graph sharding currently supports nn.Linear only; "
            f"got {type(module).__name__} at target {target!r}",
            {"target": target, "module_type": type(module).__name__},
        )
    if dim not in (0, 1):
        raise ConfigurationError(
            f"Linear weight shard dim must be 0 or 1, got {dim}",
            {"target": target, "dim": dim},
        )

    weight = module.weight.data
    sharded_weight = shard_tensor_for_tp_rank(
        weight, shard_dim=dim, tp_rank=tp_rank, tp_degree=tp_degree
    )
    new_out_features, new_in_features = sharded_weight.shape
    module.weight = nn.Parameter(sharded_weight, requires_grad=module.weight.requires_grad)
    module.out_features = new_out_features
    module.in_features = new_in_features

    if module.bias is not None:
        if dim == 0:
            sharded_bias = shard_tensor_for_tp_rank(
                module.bias.data, shard_dim=0, tp_rank=tp_rank, tp_degree=tp_degree
            )
            module.bias = nn.Parameter(
                sharded_bias, requires_grad=module.bias.requires_grad
            )
        else:
            # Row-parallel: each rank holds bias / tp_degree so the
            # post-AllReduce sum equals the original bias exactly once.
            module.bias = nn.Parameter(
                module.bias.data / tp_degree,
                requires_grad=module.bias.requires_grad,
            )


def make_stage_target_to_param_name(
    module_names: tuple[str, ...] | list[str],
    *,
    wrapper_attr: str = "stage_children",
) -> Callable[[str], str]:
    """Return a translator from ``_StageModule`` targets to user paths.

    The :class:`distensor.training.stage_compiler._StageModule` exposes its
    children via ``self.stage_children: nn.ModuleList``. After tracing, FX
    targets look like ``stage_children.{i}.X.Y``. This translator rewrites
    them back to ``{module_names[i]}.X.Y`` so :class:`ShardingSpec` patterns
    written against the source model's parameter names match.
    """
    prefix = f"{wrapper_attr}."

    def translate(target: str) -> str:
        if not target.startswith(prefix):
            return target
        rest = target[len(prefix):]
        head, _, tail = rest.partition(".")
        try:
            idx = int(head)
        except ValueError:
            return target
        if idx < 0 or idx >= len(module_names):
            return target
        original = module_names[idx]
        return f"{original}.{tail}" if tail else original

    return translate


# Re-exports so callers can ``from distensor.graph.tp_transform import …``
__all__ = [
    "apply_tp_sharding",
    "make_stage_target_to_param_name",
    "tp_allgather",
    "tp_allreduce",
]


