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

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from distensor.core.exceptions import ConfigurationError
from distensor.graph.tp_ops import tp_allgather, tp_allreduce, tp_grad_allreduce
from distensor.nn.sharding.apply import shard_tensor_for_tp_rank
from distensor.nn.sharding.spec import Replicate, Shard

if TYPE_CHECKING:
    from collections.abc import Callable

    from distensor.nn.sharding.spec import ShardingSpec


# Feature-dim-preserving ops allowed between a column-parallel layer and
# its fused row-parallel consumer. Elementwise functions of a single
# tensor are always safe; scalar-second-arg add/mul are safe because the
# scalar broadcasts across every dim including the sharded feature dim.
#
# Deliberately excluded: residual adds (full tensor second arg — not
# pointwise), dropout (per-rank RNG divergence), LayerNorm / RMSNorm
# (reductions across the sharded dim), reshape / transpose / matmul
# (partition-propagation territory — Phase 2).
_FUSION_WHITELIST_FN = frozenset(
    {
        F.relu,
        F.gelu,
        F.silu,
        F.tanh,
        torch.relu,
        torch.tanh,
    }
)
_FUSION_WHITELIST_METHOD = frozenset({"contiguous", "to"})
_FUSION_WHITELIST_MOD = (nn.ReLU, nn.GELU, nn.SiLU, nn.Tanh)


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
                f"Unsupported sharding spec type for {param_name}: {type(shard_spec).__name__}",
                {"param": param_name, "spec_type": type(shard_spec).__name__},
            )
        matches.append((node, shard_spec))

    # Decide up-front which column-parallel nodes feed directly into a
    # row-parallel consumer through the pointwise-preserving whitelist
    # (Megatron-style MLP fusion). For those, skip the intermediate
    # ``tp_allgather`` entirely — the col-parallel layer produces a
    # feature-sharded tensor, whitelist ops preserve the sharding, and
    # the row-parallel layer is cut to consume exactly that sharded
    # input. The ``f`` operator at the col-parallel input and the
    # ``tp_allreduce`` at the row-parallel output are unchanged by
    # fusion. See ADR-0012.
    spec_by_node: dict[fx.Node, Shard] = dict(matches)
    fused_col_nodes: set[fx.Node] = {
        n
        for n, s in matches
        if s.dim == 0 and _walk_to_fusable_row(n, gm, spec_by_node) is not None
    }

    sharded_modules: set[int] = set()
    for node, shard in matches:
        mod = gm.get_submodule(str(node.target))
        if id(mod) not in sharded_modules:
            _shard_module_inplace(mod, shard.dim, tp_rank, tp_degree, target=str(node.target))
            sharded_modules.add(id(mod))

        # Post-op marker: AllReduce (row-parallel) or AllGather (col-parallel).
        # Skip AllGather for fused col→row pairs.
        if shard.dim == 0 and node in fused_col_nodes:
            pass
        else:
            marker = tp_allreduce if shard.dim == 1 else tp_allgather
            with gm.graph.inserting_after(node):
                sync_node = gm.graph.call_function(marker, args=(node,))
            node.replace_all_uses_with(sync_node)
            sync_node.args = (node,)

        # Pre-op marker for column-parallel layers: identity forward,
        # AllReduce-SUM backward. This is the Megatron-LM ``g`` operator.
        # Each rank's backward through a col-parallel layer produces a
        # *partial* gradient w.r.t. its (full, replicated) input; summing
        # those partials across the TP group before the upstream
        # allgather's split-backward is what keeps chained col-parallel
        # and any Replicate() upstream params numerically identical to
        # the single-device reference. Row-parallel layers don't need
        # this — their input is already sharded so the backward is
        # rank-local and correct without summing.
        if shard.dim == 0:
            (layer_input,) = node.args
            with gm.graph.inserting_before(node):
                g_node = gm.graph.call_function(tp_grad_allreduce, args=(layer_input,))
            # Swap only the layer's own input reference to the new g_node.
            node.args = (g_node,)

    gm.graph.lint()
    gm.recompile()


def _walk_to_fusable_row(
    start: fx.Node,
    gm: fx.GraphModule,
    spec_by_node: dict[fx.Node, Shard],
) -> fx.Node | None:
    """Walk forward from a col-parallel node through the pointwise whitelist.

    Returns the row-parallel ``call_module`` at the end of the chain, or
    ``None`` if the chain branches, hits an unsupported op, or doesn't
    terminate at a row-parallel layer. Caller uses this to decide
    whether to elide the intermediate ``tp_allgather``.

    Single-user only: if a col-parallel activation fans out to more than
    one consumer, the non-row branch may need the gather, so fusion is
    skipped conservatively.
    """
    node = start
    while True:
        users = list(node.users)
        if len(users) != 1:
            return None
        nxt = users[0]
        if nxt.op == "call_function":
            if nxt.target in _FUSION_WHITELIST_FN:
                node = nxt
                continue
            return None
        if nxt.op == "call_method" and nxt.target in _FUSION_WHITELIST_METHOD:
            node = nxt
            continue
        if nxt.op == "call_module":
            submod = gm.get_submodule(str(nxt.target))
            if isinstance(submod, _FUSION_WHITELIST_MOD):
                node = nxt
                continue
            # Terminal: fusable only if the terminus is row-parallel.
            shard = spec_by_node.get(nxt)
            if shard is not None and shard.dim == 1:
                return nxt
            return None
        return None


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
            module.bias = nn.Parameter(sharded_bias, requires_grad=module.bias.requires_grad)
        else:
            # Row-parallel: each rank holds bias / tp_degree so the
            # post-AllReduce sum equals the original bias exactly once.
            module.bias = nn.Parameter(
                module.bias.data / tp_degree,
                requires_grad=module.bias.requires_grad,
            )


# Re-exports so callers can ``from distensor.graph.tp_transform import …``
__all__ = [
    "apply_tp_sharding",
    "tp_allgather",
    "tp_allreduce",
]
