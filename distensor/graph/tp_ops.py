"""Tensor-parallel marker functions and worker-side wiring.

The TP graph transform in :mod:`distensor.graph.tp_transform` inserts
``call_function`` nodes whose targets are :func:`tp_allreduce` and
:func:`tp_allgather`. These are **markers**, not real implementations:

* On the trainer side they are no-ops, so the compiled graph is still
  runnable end-to-end (handy for tests and meta-execution).
* On the worker side, :func:`wire_tp_executor` walks the deserialized graph
  and replaces every marker target with a closure bound to a real
  :class:`distensor.sync.tp_sync.TPSyncExecutor`. This is the contract Step 4
  consumes — the producer (Step 2) and consumer (Step 4) share one source of
  truth here.

The markers are registered in the ``fx_serde`` allowlist so they survive a
``torch.save(weights_only=True)`` round-trip.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    import torch.fx as fx

    from distensor.sync.tp_sync import TPSyncExecutor


def tp_allreduce(tensor: torch.Tensor) -> torch.Tensor:
    """TP AllReduce marker (Megatron-LM ``g`` operator site).

    No-op on the trainer side. Replaced at runtime by ``wire_tp_executor``
    with a closure that calls ``_TPAllReduceFn``, a custom autograd
    Function whose forward invokes ``TPSyncExecutor.allreduce`` and whose
    backward is identity — correct because the row-parallel output is
    identical on every rank after AllReduce, so every rank's downstream
    ``grad_output`` is already the full ``dL/dy`` and no cross-rank sync
    is needed in backward.
    """
    return tensor


def tp_allgather(tensor: torch.Tensor) -> torch.Tensor:
    """TP AllGather marker.

    No-op on the trainer side. Replaced at runtime by ``wire_tp_executor``
    with a closure that calls ``TPSyncExecutor.allgather`` along the last
    feature dimension.
    """
    return tensor


def tp_grad_allreduce(tensor: torch.Tensor) -> torch.Tensor:
    """TP gradient-AllReduce marker (Megatron-LM ``g`` operator).

    Identity in forward, AllReduce-SUM across TP in backward. Inserted
    at the **input** of a column-parallel layer so that the partial
    input gradient the layer produces on each rank is summed across TP
    before flowing further upstream — the upstream AllGather's split
    backward then receives a consistent full grad and slices correctly.

    No-op on the trainer side. Replaced at runtime by ``wire_tp_executor``
    with a closure that calls ``_TPGradAllReduceFn``, a custom autograd
    Function whose backward invokes ``TPSyncExecutor.allreduce`` with
    SUM.
    """
    return tensor


def _qname(fn: object) -> str:
    mod = getattr(fn, "__module__", "") or ""
    qual = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", "")
    return f"{mod}.{qual}"


def wire_tp_executor(
    gm: fx.GraphModule,
    tp_executor: TPSyncExecutor,
    micro_batch_id: int,
    *,
    allgather_dim: int = -1,
) -> None:
    """Replace TP marker functions in ``gm`` with bound executor calls.

    Walks the graph and swaps every ``tp_allreduce`` / ``tp_allgather``
    ``call_function`` target for a closure bound to ``tp_executor`` and the
    current ``micro_batch_id``, then recompiles. The sync IDs are stable
    within one wiring pass and unique across markers, so peers correlate
    their chunks correctly.

    Intended to run once per micro-batch from ``ModelShard.forward()``
    (Step 4 of the rework).

    Args:
        gm: Deserialized FX GraphModule containing TP markers.
        tp_executor: Live executor wired to peer P2P managers.
        micro_batch_id: Current micro-batch index, used to namespace sync IDs.
        allgather_dim: Feature dimension to gather along (default ``-1``).
    """
    sync_counter = 0
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        qname = _qname(node.target)
        if qname.endswith(".tp_allreduce"):
            sid = f"tp_mb{micro_batch_id}_ar{sync_counter}"
            node.target = _make_allreduce_handler(tp_executor, sid)
            sync_counter += 1
        elif qname.endswith(".tp_allgather"):
            sid = f"tp_mb{micro_batch_id}_ag{sync_counter}"
            node.target = _make_allgather_handler(tp_executor, sid, allgather_dim)
            sync_counter += 1
        elif qname.endswith(".tp_grad_allreduce"):
            sid = f"tp_mb{micro_batch_id}_gar{sync_counter}"
            node.target = _make_grad_allreduce_handler(tp_executor, sid)
            sync_counter += 1
    gm.recompile()


def _make_allreduce_handler(executor: TPSyncExecutor, sync_id: str):
    # Lockstep's RankExecutor.allreduce is ``slot[0] + slot[1] + ...``
    # over shared per-rank tensors; its natural autograd distributes
    # grad_output across every rank's input, which is what makes the
    # in-process tests' single-thread backward propagate through to
    # every rank's parameters. Wrapping that in ``_TPAllReduceFn``
    # suppresses the inner tape (``Function.forward`` runs in no_grad)
    # and replaces it with an identity-to-this-rank-only backward,
    # severing the cross-rank gradient flow lockstep relies on. Apply
    # the Function only when the backend is the distributed
    # ``TPSyncExecutor`` whose P2P-bytes path produces a tape-less
    # forward — that is the only place the Function is needed.
    from distensor.sync.tp_sync import TPSyncExecutor, _TPAllReduceFn

    use_fn = isinstance(executor, TPSyncExecutor) and executor.p2p_managers is not None

    if use_fn:

        def handler(t: torch.Tensor) -> torch.Tensor:
            return _TPAllReduceFn.apply(t, executor, sync_id)

    else:

        def handler(t: torch.Tensor) -> torch.Tensor:
            return executor.allreduce(t, sync_id=sync_id)

    handler.__name__ = f"tp_allreduce_{sync_id}"
    return handler


def _make_allgather_handler(executor: TPSyncExecutor, sync_id: str, gather_dim: int):
    def handler(t: torch.Tensor) -> torch.Tensor:
        return executor.allgather(t, gather_dim=gather_dim, sync_id=sync_id)

    handler.__name__ = f"tp_allgather_{sync_id}"
    return handler


def _make_grad_allreduce_handler(executor: TPSyncExecutor, sync_id: str):
    from distensor.sync.tp_sync import _TPGradAllReduceFn

    def handler(t: torch.Tensor) -> torch.Tensor:
        return _TPGradAllReduceFn.apply(t, executor, sync_id)

    handler.__name__ = f"tp_grad_allreduce_{sync_id}"
    return handler
