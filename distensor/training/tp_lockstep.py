"""In-process lockstep stand-in for :class:`TPSyncExecutor`.

Used by tests, scripts, and :mod:`distensor.training.compile_preflight` to
validate that a dissected (FX-compiled) model — including its inserted
``tp_allreduce`` / ``tp_allgather`` marker nodes — numerically matches the
source model, all without any network transport.

Each TP rank runs its forward on its own thread. When every rank has
submitted its tensor for a given ``sync_id``, the simulator releases all
ranks simultaneously with the gathered (concat) or reduced (sum) result.
The wiring is performed by :func:`distensor.graph.tp_ops.wire_tp_executor`,
which consumes any object exposing ``allgather(tensor, *, gather_dim,
sync_id)`` and ``allreduce(tensor, *, sync_id)`` — so the rank executors
here are duck-typed against that contract rather than inheriting from
:class:`TPSyncExecutor`.

The simulator deliberately does **not** participate in autograd beyond the
ops it performs locally (``torch.cat``, elementwise sum). Both are
differentiable, so a backward pass initiated after all forward threads
have joined traverses naturally across rank boundaries.
"""

from __future__ import annotations

import threading

import torch
import torch.nn as nn

from distensor.graph.tp_ops import wire_tp_executor


class LockstepTPSimulator:
    """Thread-synchronized stand-in for a distributed TP sync executor.

    Attributes:
        num_ranks: Number of TP ranks participating in the lockstep.
    """

    def __init__(self, num_ranks: int, timeout_seconds: float = 30.0) -> None:
        if num_ranks < 1:
            raise ValueError(f"num_ranks must be >= 1, got {num_ranks}")
        self.num_ranks = num_ranks
        self._timeout = timeout_seconds
        self._cond = threading.Condition()
        self._buffers: dict[str, dict[int, torch.Tensor]] = {}

    def _submit(
        self, sync_id: str, rank: int, tensor: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        """Deposit ``tensor`` for ``rank`` at ``sync_id``; block until every
        rank has arrived and return the complete slot."""
        with self._cond:
            slot = self._buffers.setdefault(sync_id, {})
            slot[rank] = tensor
            self._cond.notify_all()
            if not self._cond.wait_for(
                lambda: len(slot) >= self.num_ranks, timeout=self._timeout
            ):
                raise TimeoutError(
                    f"LockstepTPSimulator: timed out waiting for all ranks at "
                    f"sync_id={sync_id!r} (have {sorted(slot)}, need {self.num_ranks})"
                )
            return slot

    def make_executor(self, rank: int) -> RankExecutor:
        """Return a :class:`RankExecutor` bound to this simulator and ``rank``."""
        if not 0 <= rank < self.num_ranks:
            raise ValueError(f"rank {rank} out of range [0, {self.num_ranks})")
        return RankExecutor(self, rank)


class RankExecutor:
    """Single-rank view of a :class:`LockstepTPSimulator`.

    Matches the duck-typed contract ``wire_tp_executor`` expects: exposes
    ``allgather`` and ``allreduce`` with keyword-only ``sync_id`` (and
    ``gather_dim`` for allgather).
    """

    def __init__(self, sim: LockstepTPSimulator, rank: int) -> None:
        self._sim = sim
        self._rank = rank

    def allgather(
        self,
        tensor: torch.Tensor,
        *,
        gather_dim: int = -1,
        sync_id: str,
    ) -> torch.Tensor:
        slot = self._sim._submit(sync_id, self._rank, tensor)
        ordered = [slot[r] for r in range(self._sim.num_ranks)]
        return torch.cat(ordered, dim=gather_dim)

    def allreduce(self, tensor: torch.Tensor, *, sync_id: str) -> torch.Tensor:
        slot = self._sim._submit(sync_id, self._rank, tensor)
        out = slot[0].clone()
        for r in range(1, self._sim.num_ranks):
            out = out + slot[r]
        return out


def run_lockstep(
    stages_per_rank: list[nn.Module],
    inputs: torch.Tensor,
    *,
    micro_batch_id: int = 0,
) -> list[torch.Tensor]:
    """Run one forward pass for every TP rank under a shared lockstep simulator.

    Each rank's GraphModule is wired to a :class:`RankExecutor` bound to a
    freshly constructed :class:`LockstepTPSimulator`, then all ranks run
    their forward concurrently on separate threads. The function returns
    only after every thread has joined; any exception raised inside a
    worker thread is re-raised on the driver.

    Args:
        stages_per_rank: One deserialized FX GraphModule per TP rank.
        inputs: Input tensor fed to every rank's forward.
        micro_batch_id: Micro-batch index passed to ``wire_tp_executor``.

    Returns:
        ``[rank_0_output, rank_1_output, ...]`` in rank order.
    """
    num_ranks = len(stages_per_rank)
    if num_ranks == 0:
        raise ValueError("stages_per_rank must contain at least one stage")

    sim = LockstepTPSimulator(num_ranks=num_ranks)
    outputs: list[torch.Tensor | None] = [None] * num_ranks
    errors: list[BaseException | None] = [None] * num_ranks

    def run(rank: int) -> None:
        try:
            gm = stages_per_rank[rank]
            wire_tp_executor(gm, sim.make_executor(rank), micro_batch_id=micro_batch_id)
            outputs[rank] = gm(inputs)
        except BaseException as exc:
            errors[rank] = exc

    threads = [threading.Thread(target=run, args=(r,)) for r in range(num_ranks)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for rank, err in enumerate(errors):
        if err is not None:
            raise RuntimeError(f"LockstepTPSimulator rank {rank} raised") from err

    assert all(o is not None for o in outputs)
    return outputs  # type: ignore[return-value]
