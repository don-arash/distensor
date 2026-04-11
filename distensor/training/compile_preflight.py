"""Driver-side numerical correctness preflight on a scaled-down model.

Designed to run on a **toy** version of the user's production model — same
module names, same ``forward`` shape, smaller dims, fits on a consumer GPU.
Runs the toy through the full producer contract in-process:

    StageCompiler.compile_stage()
        -> torch.save(fx_payload)
        -> ModelShard.load_from_bytes()
        -> chained forward across all PP stages
            (TP ranks run in lockstep via LockstepTPSimulator)
        -> loss.sum().backward()  [tp=dp=1 only]

and compares forward outputs (plus per-parameter gradients on the tp=dp=1
path) against the source model at dtype-appropriate tolerances. Any
divergence raises :class:`ConfigurationError` — fail fast, no fallback.

The preflight validates the full DP x PP x TP matrix for **forward**
correctness by replaying every TP rank under an in-process lockstep TP
executor and every DP slice as an independent replica. The backward path
is exercised only at ``tp_degree=1, dp_degree=1`` where a single-chain
autograd traversal yields a direct apples-to-apples grad comparison;
backward correctness for tp/dp sharding is covered by the dedicated
sync-executor and TP-transform unit tests.

This module is distinct from :mod:`distensor.training.preflight`, which
handles cluster-capacity dry-runs. The two share the "preflight" name only.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from distensor.core.exceptions import ConfigurationError
from distensor.node.config import ShardMetadata
from distensor.node.shard import ModelShard
from distensor.training.stage_compiler import StageCompiler
from distensor.training.tp_lockstep import run_lockstep

if TYPE_CHECKING:
    from distensor.nn.sharding import ShardingSpec
    from distensor.nn.sharding.stage_mapping import StageMapping

logger = logging.getLogger(__name__)

_PREFLIGHT_JOB_ID = "compile-preflight"


@dataclass(frozen=True)
class CompilePreflightReport:
    """Result of :func:`validate_compilation`.

    Attributes:
        stages_validated: Number of PP stages exercised.
        tp_degree: Tensor-parallel degree used for the preflight.
        dp_degree: Data-parallel degree used for the preflight.
        backward_validated: True when the backward pass was exercised
            (``tp_degree == dp_degree == 1``). False for multi-rank runs,
            where only forward correctness is checked.
        dtype: Parameter dtype inferred from the source model.
        atol: Absolute tolerance used for comparisons.
        rtol: Relative tolerance used for comparisons.
        forward_max_abs_diff: Worst ``max|pipe_out - ref_out|`` across every
            (dp_slice, tp_rank) combination.
        forward_max_rel_diff: Worst forward rel diff across replicas.
        grad_max_abs_diff: Worst per-parameter gradient abs diff (0.0 when
            ``backward_validated`` is False).
        grad_max_rel_diff: Worst per-parameter gradient rel diff (0.0 when
            ``backward_validated`` is False).
        param_grad_diffs: ``{source_param_name: (abs_diff, rel_diff)}`` for
            every stage parameter that received a gradient. Empty dict when
            ``backward_validated`` is False.
    """

    stages_validated: int
    tp_degree: int
    dp_degree: int
    backward_validated: bool
    dtype: torch.dtype
    atol: float
    rtol: float
    forward_max_abs_diff: float
    forward_max_rel_diff: float
    grad_max_abs_diff: float
    grad_max_rel_diff: float
    param_grad_diffs: dict[str, tuple[float, float]] = field(default_factory=dict)


def validate_compilation(
    model: nn.Module,
    stage_mapping: StageMapping,
    sample_input: torch.Tensor | dict[str, torch.Tensor],
    *,
    tp_spec: ShardingSpec | None = None,
    tp_degree: int = 1,
    dp_degree: int = 1,
    atol: float | None = None,
    rtol: float | None = None,
    device: str = "cpu",
) -> CompilePreflightReport:
    """Compile ``model`` end-to-end and verify it matches the source numerically.

    The user is expected to pass a **scaled-down** copy of their production
    model (same module names, same ``forward``, smaller dims). The preflight
    runs one forward (and at tp=dp=1 one backward) on ``sample_input``
    through both the source model and the chained compiled stages, then
    fails fast on any divergence beyond the dtype-appropriate tolerance.

    Args:
        model: Toy source model. Must be FX-traceable by
            :func:`distensor.graph.tracer.trace_model`.
        stage_mapping: Same pipeline stage assignment intended for production.
        sample_input: Single batch passed to ``model(sample_input)``. If a
            dict, it is unpacked into the first stage via ``**sample_input``.
            When ``dp_degree > 1`` the leading batch dimension is split into
            ``dp_degree`` disjoint slices.
        tp_spec: Optional TP sharding spec. Required when ``tp_degree > 1``.
        tp_degree: Tensor-parallel degree. Multi-rank runs execute through
            :class:`distensor.training.tp_lockstep.LockstepTPSimulator`.
        dp_degree: Data-parallel degree. Each replica is a fresh deserialized
            artifact run on its own batch slice.
        atol: Absolute tolerance override. Defaults to a dtype-aware value.
        rtol: Relative tolerance override. Defaults to a dtype-aware value.
        device: Device to run the preflight on. Defaults to ``"cpu"``.

    Returns:
        A :class:`CompilePreflightReport` populated with the observed
        max diffs on success.

    Raises:
        ConfigurationError: On invalid degrees, forward divergence, gradient
            divergence, shape mismatch, or unmatched stage parameters.
    """
    if tp_degree < 1:
        raise ConfigurationError(f"tp_degree must be >= 1, got {tp_degree}")
    if dp_degree < 1:
        raise ConfigurationError(f"dp_degree must be >= 1, got {dp_degree}")
    if tp_degree > 1 and tp_spec is None:
        raise ConfigurationError(
            "compile_preflight: tp_spec is required when tp_degree > 1."
        )

    dtype = _infer_param_dtype(model)
    resolved_atol, resolved_rtol = _resolve_tolerances(dtype, atol, rtol)
    do_backward = tp_degree == 1 and dp_degree == 1

    # Reference path: deep-copied source model carries the ground-truth
    # forward and (optionally) gradients. Compiling the *original*
    # afterwards keeps the FX trace untouched by any backward state on the
    # reference.
    ref_model = copy.deepcopy(model).to(device)
    ref_model.train()
    ref_sample = _move_to_device(sample_input, device)

    ref_out = _call_model(ref_model, ref_sample)
    if not isinstance(ref_out, torch.Tensor):
        raise ConfigurationError(
            "compile_preflight expects the model's forward to return a single "
            f"Tensor; got {type(ref_out).__name__}."
        )
    ref_grads: dict[str, torch.Tensor] | None = None
    if do_backward:
        ref_out.sum().backward()
        ref_grads = {
            name: p.grad.detach().clone()
            for name, p in ref_model.named_parameters()
            if p.grad is not None
        }
    ref_out_detached = ref_out.detach()

    # Compile every (stage, tp_rank) blob once; deserialize per replica.
    compiler = StageCompiler(
        model=model,
        stage_mapping=stage_mapping,
        tp_spec=tp_spec,
        tp_degree=tp_degree,
    )
    stage_ids = sorted(stage_mapping.stages.keys())
    if not stage_ids:
        raise ConfigurationError("compile_preflight: stage_mapping is empty.")
    compiled_blobs: dict[int, dict[int, bytes]] = {}
    for sid in stage_ids:
        rank_map = compiler.compile_stage(sid)
        compiled_blobs[sid] = {rank: cs.blob for rank, cs in rank_map.items()}

    if do_backward:
        return _run_backward_preflight(
            ref_out=ref_out_detached,
            ref_grads=ref_grads or {},
            compiled_blobs=compiled_blobs,
            stage_ids=stage_ids,
            sample=ref_sample,
            dtype=dtype,
            atol=resolved_atol,
            rtol=resolved_rtol,
            device=device,
        )

    return _run_forward_only_preflight(
        ref_out=ref_out_detached,
        compiled_blobs=compiled_blobs,
        stage_ids=stage_ids,
        sample=ref_sample,
        tp_degree=tp_degree,
        dp_degree=dp_degree,
        dtype=dtype,
        atol=resolved_atol,
        rtol=resolved_rtol,
        device=device,
    )


# ---------------------------------------------------------------------------
# Backward-validating path (tp_degree == dp_degree == 1)
# ---------------------------------------------------------------------------


def _run_backward_preflight(
    *,
    ref_out: torch.Tensor,
    ref_grads: dict[str, torch.Tensor],
    compiled_blobs: dict[int, dict[int, bytes]],
    stage_ids: list[int],
    sample: torch.Tensor | dict[str, torch.Tensor],
    dtype: torch.dtype,
    atol: float,
    rtol: float,
    device: str,
) -> CompilePreflightReport:
    """Chain stages in one autograd graph and compare forward + grads."""
    loaded = [
        _load_stage(compiled_blobs[sid][0], sid, stage_ids, device)
        for sid in stage_ids
    ]

    h: torch.Tensor | dict[str, torch.Tensor] = sample
    for idx, mod in enumerate(loaded):
        mod.train()
        h = _call_module(mod, h, is_first=(idx == 0))
    if not isinstance(h, torch.Tensor):
        raise ConfigurationError(
            "compile_preflight: final stage returned a non-Tensor output "
            f"of type {type(h).__name__}."
        )
    pipe_out = h

    fwd_abs, fwd_rel = _tensor_diffs(pipe_out, ref_out)
    if not torch.allclose(pipe_out, ref_out, atol=atol, rtol=rtol):
        raise ConfigurationError(
            "compile_preflight: forward output diverged from the source "
            f"model. max|Δ|={fwd_abs:.3e} rel={fwd_rel:.3e} "
            f"atol={atol} rtol={rtol} dtype={dtype}. "
            "This means StageCompiler + FX serde + ModelShard.load_from_bytes "
            "do not reproduce your toy model's forward on this stage_mapping."
        )

    for mod in loaded:
        for p in mod.parameters():
            p.grad = None
    pipe_out.sum().backward()

    grad_max_abs = 0.0
    grad_max_rel = 0.0
    per_param: dict[str, tuple[float, float]] = {}
    mismatches: list[str] = []
    for mod in loaded:
        for sanitized, p in mod.named_parameters():
            if p.grad is None:
                continue
            source_name = _unsanitize(sanitized)
            ref_g = ref_grads.get(source_name)
            if ref_g is None:
                raise ConfigurationError(
                    f"compile_preflight: stage parameter {sanitized!r} "
                    f"(unsanitized={source_name!r}) has no counterpart in the "
                    "source model's named_parameters(). Check StageCompiler "
                    "flatten/sanitize logic."
                )
            if p.grad.shape != ref_g.shape:
                raise ConfigurationError(
                    f"compile_preflight: grad shape mismatch for "
                    f"{source_name!r}: stage={tuple(p.grad.shape)} "
                    f"source={tuple(ref_g.shape)}"
                )
            abs_diff, rel_diff = _tensor_diffs(p.grad, ref_g)
            per_param[source_name] = (abs_diff, rel_diff)
            grad_max_abs = max(grad_max_abs, abs_diff)
            grad_max_rel = max(grad_max_rel, rel_diff)
            if not torch.allclose(p.grad, ref_g, atol=atol, rtol=rtol):
                mismatches.append(f"{source_name}: max|Δ|={abs_diff:.3e} rel={rel_diff:.3e}")

    if mismatches:
        preview = "\n  ".join(mismatches[:10])
        suffix = "" if len(mismatches) <= 10 else f"\n  ... {len(mismatches) - 10} more"
        raise ConfigurationError(
            f"compile_preflight: gradients diverged on {len(mismatches)} "
            f"parameter(s) (atol={atol} rtol={rtol} "
            f"dtype={dtype}).\n  First mismatches:\n  {preview}{suffix}"
        )

    logger.info(
        "compile_preflight passed (tp=1 dp=1): %d stages, dtype=%s, "
        "fwd max|Δ|=%.2e, grad max|Δ|=%.2e (atol=%s rtol=%s)",
        len(stage_ids),
        dtype,
        fwd_abs,
        grad_max_abs,
        atol,
        rtol,
    )
    return CompilePreflightReport(
        stages_validated=len(stage_ids),
        tp_degree=1,
        dp_degree=1,
        backward_validated=True,
        dtype=dtype,
        atol=atol,
        rtol=rtol,
        forward_max_abs_diff=fwd_abs,
        forward_max_rel_diff=fwd_rel,
        grad_max_abs_diff=grad_max_abs,
        grad_max_rel_diff=grad_max_rel,
        param_grad_diffs=per_param,
    )


# ---------------------------------------------------------------------------
# Forward-only path (tp_degree > 1 or dp_degree > 1)
# ---------------------------------------------------------------------------


def _run_forward_only_preflight(
    *,
    ref_out: torch.Tensor,
    compiled_blobs: dict[int, dict[int, bytes]],
    stage_ids: list[int],
    sample: torch.Tensor | dict[str, torch.Tensor],
    tp_degree: int,
    dp_degree: int,
    dtype: torch.dtype,
    atol: float,
    rtol: float,
    device: str,
) -> CompilePreflightReport:
    """Run every (dp_slice, tp_rank) combination and verify forward outputs."""
    if isinstance(sample, dict):
        raise ConfigurationError(
            "compile_preflight: dict sample_input is only supported at "
            "tp_degree=dp_degree=1. Provide a single Tensor for multi-rank "
            "preflights."
        )

    slices = _split_dp_slices(sample, ref_out, dp_degree=dp_degree)
    worst_abs = 0.0
    worst_rel = 0.0
    with torch.no_grad():
        for dp_rank, (xi, ei) in enumerate(slices):
            h = xi
            for idx, sid in enumerate(stage_ids):
                # Fresh modules per (dp_rank, stage) so replicas cannot share
                # state and so the lockstep simulator starts clean at every
                # PP boundary.
                rank_modules = [
                    _load_stage(compiled_blobs[sid][r], sid, stage_ids, device)
                    for r in range(tp_degree)
                ]
                if tp_degree == 1:
                    h = rank_modules[0](h)
                else:
                    rank_outs = run_lockstep(rank_modules, h)
                    # Every TP rank must agree with the reference on its own
                    # slice. At interior PP stages the gathered activation is
                    # identical across ranks by construction; at the final
                    # stage we compare every rank against ``ei``.
                    if idx == len(stage_ids) - 1:
                        for tp_rank, ro in enumerate(rank_outs):
                            abs_d, rel_d = _tensor_diffs(ro, ei)
                            worst_abs = max(worst_abs, abs_d)
                            worst_rel = max(worst_rel, rel_d)
                            if not torch.allclose(ro, ei, atol=atol, rtol=rtol):
                                raise ConfigurationError(
                                    "compile_preflight: forward output "
                                    f"diverged at dp_rank={dp_rank} "
                                    f"tp_rank={tp_rank}. max|Δ|={abs_d:.3e} "
                                    f"rel={rel_d:.3e} atol={atol} rtol={rtol} "
                                    f"dtype={dtype}."
                                )
                    h = rank_outs[0]
                    continue  # rank_outs[0] already advanced h for tp>1
            if tp_degree == 1:
                # Compare final-stage output for the DP replica.
                abs_d, rel_d = _tensor_diffs(h, ei)
                worst_abs = max(worst_abs, abs_d)
                worst_rel = max(worst_rel, rel_d)
                if not torch.allclose(h, ei, atol=atol, rtol=rtol):
                    raise ConfigurationError(
                        "compile_preflight: forward output diverged at "
                        f"dp_rank={dp_rank}. max|Δ|={abs_d:.3e} rel={rel_d:.3e} "
                        f"atol={atol} rtol={rtol} dtype={dtype}."
                    )

    logger.info(
        "compile_preflight passed (tp=%d dp=%d, forward only): %d stages, "
        "dtype=%s, fwd max|Δ|=%.2e (atol=%s rtol=%s)",
        tp_degree,
        dp_degree,
        len(stage_ids),
        dtype,
        worst_abs,
        atol,
        rtol,
    )
    return CompilePreflightReport(
        stages_validated=len(stage_ids),
        tp_degree=tp_degree,
        dp_degree=dp_degree,
        backward_validated=False,
        dtype=dtype,
        atol=atol,
        rtol=rtol,
        forward_max_abs_diff=worst_abs,
        forward_max_rel_diff=worst_rel,
        grad_max_abs_diff=0.0,
        grad_max_rel_diff=0.0,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_stage(
    blob: bytes,
    stage_id: int,
    stage_ids: list[int],
    device: str,
) -> nn.Module:
    shard = ModelShard(
        metadata=ShardMetadata(
            job_id=_PREFLIGHT_JOB_ID,
            stage_id=stage_id,
            is_first_stage=(stage_id == stage_ids[0]),
            is_last_stage=(stage_id == stage_ids[-1]),
        ),
        device=device,
    )
    shard.load_from_bytes(blob)
    assert shard._module is not None
    return shard._module


def _split_dp_slices(
    sample: torch.Tensor,
    ref_out: torch.Tensor,
    *,
    dp_degree: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if dp_degree == 1:
        return [(sample, ref_out)]
    if sample.shape[0] % dp_degree != 0:
        raise ConfigurationError(
            f"compile_preflight: sample batch size {sample.shape[0]} is not "
            f"divisible into {dp_degree} DP slices."
        )
    xs = list(sample.chunk(dp_degree, dim=0))
    es = list(ref_out.chunk(dp_degree, dim=0))
    return list(zip(xs, es, strict=True))


def _infer_param_dtype(model: nn.Module) -> torch.dtype:
    for p in model.parameters():
        return p.dtype
    return torch.float32


def _resolve_tolerances(
    dtype: torch.dtype,
    atol: float | None,
    rtol: float | None,
) -> tuple[float, float]:
    """Return (atol, rtol), filling in dtype-appropriate defaults."""
    defaults = {
        torch.float64: (1e-7, 1e-7),
        torch.float32: (1e-5, 1e-5),
        torch.bfloat16: (2e-2, 2e-2),
        torch.float16: (1e-3, 1e-3),
    }
    d_atol, d_rtol = defaults.get(dtype, (1e-4, 1e-4))
    return (d_atol if atol is None else atol, d_rtol if rtol is None else rtol)


def _unsanitize(name: str) -> str:
    """Invert the ``.`` -> ``__`` sanitization applied by StageCompiler.

    Stage GraphModules flatten ``block_0.norm1.weight`` to
    ``block_0__norm1__weight``. ``_sanitize`` only collapses ``.``, so the
    inverse is a simple replace. LLM-style parameter names never contain
    ``__`` natively, so the inverse is unambiguous in practice.
    """
    return name.replace("__", ".")


def _move_to_device(
    x: torch.Tensor | dict[str, torch.Tensor],
    device: str,
) -> torch.Tensor | dict[str, torch.Tensor]:
    if isinstance(x, dict):
        return {k: v.to(device) for k, v in x.items()}
    return x.to(device)


def _call_model(
    model: nn.Module,
    sample: torch.Tensor | dict[str, torch.Tensor],
) -> torch.Tensor:
    if isinstance(sample, dict):
        return model(**sample)
    return model(sample)


def _call_module(
    mod: nn.Module,
    h: torch.Tensor | dict[str, torch.Tensor],
    *,
    is_first: bool,
) -> torch.Tensor:
    if is_first and isinstance(h, dict):
        return mod(**h)
    if isinstance(h, dict):
        raise ConfigurationError(
            "compile_preflight: dict inputs are only supported for the first "
            "stage; downstream stages must receive a single Tensor."
        )
    return mod(h)


def _tensor_diffs(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    diff = (a - b).abs()
    abs_diff = float(diff.max().item())
    scale = float(b.abs().max().item())
    rel_diff = abs_diff / (scale + 1e-12)
    return abs_diff, rel_diff
