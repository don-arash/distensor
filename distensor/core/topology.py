"""Canonical rank decomposition for 4D parallelism.

Implements the formula declared in ADR-0007 (unified worker-to-position rank
assignment). Given a worker index ``i`` and the parallelism degrees
``(dp, tp, pp, sp)``, ``decompose_rank`` returns the tuple
``(dp_rank, pp_rank, tp_rank, sp_rank)`` with **SP varying fastest, then TP,
then PP, then DP**:

    sp_rank = i                               % sp
    tp_rank = (i //  sp)                      % tp
    pp_rank = (i // (sp * tp))                % pp
    dp_rank =  i // (sp * tp * pp)

For the common ``sp=1`` case this reduces to the classic
``tp_rank = i % tp; pp_rank = (i//tp) % pp; dp_rank = i // (tp*pp)``.

The principle is **locality for the highest-bandwidth collective**: TP
AllReduce sits on the training critical path (sub-ms budget), so workers
in the same TP group occupy adjacent indices and, under any reasonable
placement sort, adjacent physical placement.

This helper is the single source of truth. ``WorkerTopology.from_worker_ids``
(trainer / worker side), ``TopologyRegistry.assign`` (hub side), and
``AllocationService.request_allocation`` (cloud side) all delegate here.
Do not open-code the decomposition anywhere else.
"""

from __future__ import annotations

from distensor.core.exceptions import InvalidTopologyError


def decompose_rank(
    index: int,
    *,
    dp: int,
    tp: int,
    pp: int,
    sp: int = 1,
) -> tuple[int, int, int, int]:
    """Decompose a worker index into ``(dp_rank, pp_rank, tp_rank, sp_rank)``.

    Args:
        index: Worker index in the sorted worker list, in ``[0, dp*tp*pp*sp)``.
        dp: Data-parallel degree.
        tp: Tensor-parallel degree.
        pp: Pipeline-parallel degree.
        sp: Sequence-parallel degree (defaults to 1).

    Returns:
        A tuple ``(dp_rank, pp_rank, tp_rank, sp_rank)``.

    Raises:
        InvalidTopologyError: If any degree is non-positive or ``index`` is
            outside ``[0, dp*tp*pp*sp)``.
    """
    _validate_degrees(dp=dp, tp=tp, pp=pp, sp=sp)
    total = dp * tp * pp * sp
    if index < 0 or index >= total:
        raise InvalidTopologyError(
            f"index {index} out of range [0, {total}) for dp={dp} tp={tp} pp={pp} sp={sp}",
            {"index": index, "dp": dp, "tp": tp, "pp": pp, "sp": sp},
        )

    sp_rank = index % sp
    tp_rank = (index // sp) % tp
    pp_rank = (index // (sp * tp)) % pp
    dp_rank = index // (sp * tp * pp)
    return (dp_rank, pp_rank, tp_rank, sp_rank)


def compose_rank(
    *,
    dp_rank: int,
    pp_rank: int,
    tp_rank: int,
    sp_rank: int = 0,
    dp: int,
    tp: int,
    pp: int,
    sp: int = 1,
) -> int:
    """Inverse of ``decompose_rank``: turn a position back into an index.

    Args:
        dp_rank: Data-parallel rank in ``[0, dp)``.
        pp_rank: Pipeline-parallel rank in ``[0, pp)``.
        tp_rank: Tensor-parallel rank in ``[0, tp)``.
        sp_rank: Sequence-parallel rank in ``[0, sp)``.
        dp / tp / pp / sp: Parallelism degrees.

    Returns:
        The worker index ``i`` such that
        ``decompose_rank(i, dp=dp, tp=tp, pp=pp, sp=sp) == (dp_rank, pp_rank,
        tp_rank, sp_rank)``.

    Raises:
        InvalidTopologyError: If any rank is out of range or any degree is
            non-positive.
    """
    _validate_degrees(dp=dp, tp=tp, pp=pp, sp=sp)
    ranges = {
        "dp_rank": (dp_rank, dp),
        "pp_rank": (pp_rank, pp),
        "tp_rank": (tp_rank, tp),
        "sp_rank": (sp_rank, sp),
    }
    for name, (value, bound) in ranges.items():
        if value < 0 or value >= bound:
            raise InvalidTopologyError(
                f"{name}={value} out of range [0, {bound})",
                {name: value, "bound": bound},
            )
    return ((dp_rank * pp + pp_rank) * tp + tp_rank) * sp + sp_rank


def _validate_degrees(*, dp: int, tp: int, pp: int, sp: int) -> None:
    for name, value in (("dp", dp), ("tp", tp), ("pp", pp), ("sp", sp)):
        if value <= 0:
            raise InvalidTopologyError(
                f"parallelism degree {name}={value} must be positive",
                {name: value},
            )
