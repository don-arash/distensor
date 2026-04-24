"""Gradient correctness scenario — distributed training step vs. torch reference.

Runs **one** seeded training step through the real distensor distributed
stack (Docker workers, gRPC control plane, real TP/PP/DP sync executors,
real :class:`~distensor.training.Trainer`, real
:class:`~distensor.optim.DistributedOptimizer`) and asserts that the
post-step parameters match what a single-process torch SGD step would
produce on the same seeded init and the same batch.

This is the sandbox's defense against silent numerical bugs in the
collective stack (ring AllReduce accumulation order, DP sync scaling, TP
gather/reduce placement, optimizer state handling). Bounded to **one**
step so per-step numerical drift cannot mask a real bug.

Optimizer choice
----------------
First iteration: **SGD lr=1e-2, no momentum, no weight decay**. Keeps the
optimizer stateless so the comparison is ``W_1 = W_0 - lr * grad`` on both
paths — no per-param state to reconstruct across ZeRO shards.

The ``_make_optimizers`` helper is parameterized on ``optimizer_kind`` so
we can add Adam / ZeRO-3 follow-ups by teaching the helper one new branch
each; the rest of the scenario stays unchanged.

Run it via::

    make sandbox-up
    make sandbox-scenario SCENARIO=grad_correctness
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from distensor.core.config import ParallelConfig
from distensor.core.exceptions import ConfigurationError
from distensor.data import DataLoader, SyntheticSource
from distensor.nn import DistributedModel
from distensor.optim import DistributedOptimizer
from distensor.testing import TOLERANCES as _SHARED_TOLERANCES
from distensor.training import Trainer
from distensor.training.hooks import TrainingCallback
from sandbox.models import ToyTransformer, build_stage_mapping, build_tp_spec
from sandbox.state_gather import gather_post_step_state

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tuning knobs — kept conservative so the scenario runs on minimal resources.
# ---------------------------------------------------------------------------

_SEED = 42
_VOCAB_SIZE = 64
_HIDDEN_SIZE = 32
_NUM_LAYERS = 2
_SEQ_LEN = 8
_GLOBAL_BATCH = 8  # must be divisible by dp_degree

# Hyperparameters pinned to the exact same values on both paths so the
# comparison is apples-to-apples. Changing any of these here must be
# mirrored in both _make_reference_optimizer and _make_distributed_base_optimizer.
_LEARNING_RATE = 1e-2
_ADAM_BETAS = (0.9, 0.999)
_ADAM_EPS = 1e-8

# Supported optimizer kinds for the scenario's run() sweep. Each entry
# must have a branch in _make_reference_optimizer and
# _make_distributed_base_optimizer. Order matters only for the order in
# which run() reports results.
_SUPPORTED_OPTIMIZERS: tuple[str, ...] = ("sgd", "adam", "adamw")

# Dtype-aware tolerances live in distensor.testing.numerical.TOLERANCES
# so the sandbox scenario and the in-process tests/numerical/ suite
# speak the same dialect. The shared table is calibrated to absorb
# ring-AllReduce reduction-order noise and Adam/AdamW's div+sqrt
# rounding at each precision.
_DTYPE_TOLERANCES: dict[torch.dtype, tuple[float, float]] = _SHARED_TOLERANCES

# Dtype names the scenario's run() sweep covers. Each must resolve via
# ``getattr(torch, name)`` and must have an entry in _DTYPE_TOLERANCES.
_SUPPORTED_DTYPES: tuple[str, ...] = ("float32", "bfloat16")


@dataclass(frozen=True)
class GradCorrectnessConfig:
    """Parameterization for the scenario.

    Attributes:
        parallel: DP x TP x PP to exercise.
        optimizer_kind: Which optimizer to run — one of
            :data:`_SUPPORTED_OPTIMIZERS`.
        dtype: Model parameter dtype. The source ``ToyTransformer`` is
            cast to this dtype before both paths start, so the reference
            and distributed runs operate at the same precision.
        steps: Number of optimizer steps to take. Multi-step catches
            per-step numerical drift that a 1-step run cannot see
            (Adam moment staleness, AllReduce reordering compounding).
        grad_accum_steps: Number of micro-batches per optimizer step.
            Exercises the grad-accumulation path on both sides; the
            reference mirrors the distributed accumulation exactly.
        atol: Absolute tolerance override. If ``None``, resolves from
            :data:`_DTYPE_TOLERANCES` using ``dtype``.
        rtol: Relative tolerance override. Same default as ``atol``.
    """

    parallel: ParallelConfig
    optimizer_kind: str = "sgd"
    dtype: torch.dtype = torch.float32
    steps: int = 1
    grad_accum_steps: int = 1
    atol: float | None = None
    rtol: float | None = None


def _resolve_tolerances(
    dtype: torch.dtype,
    atol: float | None,
    rtol: float | None,
) -> tuple[float, float]:
    """Return (atol, rtol), filling in dtype-appropriate defaults."""
    d_atol, d_rtol = _DTYPE_TOLERANCES.get(dtype, (1e-4, 1e-4))
    return (d_atol if atol is None else atol, d_rtol if rtol is None else rtol)


def run(hub_endpoint: str, checkpoint_dir: str) -> None:
    """Default entry point — DP=2 TP=1 PP=1, sweep every optimizer x dtype.

    Runs :func:`run_config` once per ``(optimizer_kind, dtype)`` cross
    product, currently ``{sgd, adam, adamw} x {float32, bfloat16}`` = 6
    sweeps. Each sweep gets a fresh ``Trainer`` and a fresh seeded
    source model cast to the target dtype, so state from earlier
    sweeps cannot leak forward and the FX serde dtype round-trip is
    actually exercised at bf16 (not silently upcast to fp32). Fails
    fast on the first sweep that diverges.

    Non-fp32 dtypes are gated behind a runtime probe: some Linux/ARM64
    PyTorch wheels (notably the one used in the Docker sandbox on
    Apple Silicon hosts) SIGILL on ``nn.Linear`` bf16/fp16 forward.
    ``SIGILL`` can't be caught with try/except, so we run a tiny
    forward in a subprocess before committing the main scenario
    process to that dtype. If the probe dies, we skip the sweeps for
    that dtype with a warning; the fp32 sweeps still run.

    Users who want the full DP x TP x PP matrix or a specific optimizer
    can call :func:`run_config` directly with a richer
    ``GradCorrectnessConfig``.
    """
    logger.info("=== Gradient Correctness Scenario ===")
    parallel = ParallelConfig(data_parallel=2, tensor_parallel=1, pipeline_parallel=1)

    usable_dtypes: list[str] = []
    for dtype_name in _SUPPORTED_DTYPES:
        if dtype_name == "float32":
            usable_dtypes.append(dtype_name)
            continue
        if _probe_dtype_supported(dtype_name):
            usable_dtypes.append(dtype_name)
        else:
            logger.warning(
                "grad_correctness: skipping dtype=%s — Linear forward probe "
                "crashed on this platform (likely SIGILL in the PyTorch wheel's "
                "linear kernel). The dtype wiring is still tested at fp32; "
                "re-run on a host whose PyTorch build supports %s to exercise "
                "the round-trip end-to-end.",
                dtype_name,
                dtype_name,
            )

    total = 0
    for dtype_name in usable_dtypes:
        dtype = getattr(torch, dtype_name)
        for optimizer_kind in _SUPPORTED_OPTIMIZERS:
            logger.info("--- Sweep: optimizer=%s dtype=%s ---", optimizer_kind, dtype_name)
            run_config(
                hub_endpoint=hub_endpoint,
                checkpoint_dir=checkpoint_dir,
                config=GradCorrectnessConfig(
                    parallel=parallel,
                    optimizer_kind=optimizer_kind,
                    dtype=dtype,
                ),
            )
            total += 1
    logger.info(
        "All %d optimizer x dtype sweeps passed (dtypes: %s)",
        total,
        usable_dtypes,
    )


def run_3d(hub_endpoint: str, checkpoint_dir: str) -> None:
    """DP=2 x TP=2 x PP=2, SGD, fp32, 1 step — proves the full wire path.

    The in-process numerical harness (tests/numerical/) already covers
    the math for all three axes combined; this scenario proves the real
    gRPC control plane + P2P data plane agree with the reference under
    the full topology. Kept to SGD + fp32 + 1 step so divergences point
    at collective wiring bugs, not optimizer or dtype noise.
    """
    logger.info("=== Gradient Correctness Scenario (3D) ===")
    run_config(
        hub_endpoint=hub_endpoint,
        checkpoint_dir=checkpoint_dir,
        config=GradCorrectnessConfig(
            parallel=ParallelConfig(data_parallel=2, tensor_parallel=2, pipeline_parallel=2),
            optimizer_kind="sgd",
            dtype=torch.float32,
        ),
    )


def run_tp_only(hub_endpoint: str, checkpoint_dir: str) -> None:
    """DP=1 x TP=2 x PP=1, SGD, fp32, 1 step — isolates TP-only wire path."""
    logger.info("=== Gradient Correctness Scenario (TP only) ===")
    run_config(
        hub_endpoint=hub_endpoint,
        checkpoint_dir=checkpoint_dir,
        config=GradCorrectnessConfig(
            parallel=ParallelConfig(data_parallel=1, tensor_parallel=2, pipeline_parallel=1),
            optimizer_kind="sgd",
            dtype=torch.float32,
        ),
    )


def run_pp_only(hub_endpoint: str, checkpoint_dir: str) -> None:
    """DP=1 x TP=1 x PP=2, SGD, fp32, 1 step — isolates PP-only wire path."""
    logger.info("=== Gradient Correctness Scenario (PP only) ===")
    run_config(
        hub_endpoint=hub_endpoint,
        checkpoint_dir=checkpoint_dir,
        config=GradCorrectnessConfig(
            parallel=ParallelConfig(data_parallel=1, tensor_parallel=1, pipeline_parallel=2),
            optimizer_kind="sgd",
            dtype=torch.float32,
        ),
    )


def run_multistep(hub_endpoint: str, checkpoint_dir: str) -> None:
    """DP=2, Adam, fp32, 3 steps — catches per-step numerical drift.

    Single-step scenarios cannot see Adam's moment staleness or drift
    from AllReduce reduction-order noise compounding across steps.
    Three steps is the smallest N where drift becomes observable if
    present; Adam amplifies any per-step divergence the fastest.
    """
    logger.info("=== Gradient Correctness Scenario (multi-step) ===")
    run_config(
        hub_endpoint=hub_endpoint,
        checkpoint_dir=checkpoint_dir,
        config=GradCorrectnessConfig(
            parallel=ParallelConfig(data_parallel=2, tensor_parallel=1, pipeline_parallel=1),
            optimizer_kind="adam",
            dtype=torch.float32,
            steps=3,
        ),
    )


def run_gradaccum(hub_endpoint: str, checkpoint_dir: str) -> None:
    """DP=2, Adam, fp32, 1 step x 4 micro-batches — grad accumulation parity.

    Validates that accumulating K backwards before one step is
    numerically equivalent between the real Trainer's
    ``gradient_accumulation_steps=K`` loop and a reference that
    backwards K times then steps. Uses Adam so any bucket-level or
    scaling bug shows up in the moments.
    """
    logger.info("=== Gradient Correctness Scenario (grad-accum) ===")
    run_config(
        hub_endpoint=hub_endpoint,
        checkpoint_dir=checkpoint_dir,
        config=GradCorrectnessConfig(
            parallel=ParallelConfig(data_parallel=2, tensor_parallel=1, pipeline_parallel=1),
            optimizer_kind="adam",
            dtype=torch.float32,
            grad_accum_steps=4,
        ),
    )


def _probe_dtype_supported(dtype_name: str) -> bool:
    """Return True if ``torch.nn.Linear`` forward works for this dtype.

    Runs the probe in a fresh subprocess so a ``SIGILL`` in the native
    kernel does not kill the main scenario process. The probe
    constructs a tiny Linear at the given dtype and runs one forward
    pass — the same op path that crashes on incompatible platforms.
    """
    import subprocess
    import sys

    code = (
        "import torch, torch.nn as nn; "
        f"m = nn.Linear(8, 8).to(torch.{dtype_name}); "
        "x = torch.zeros(2, 8).to(m.weight.dtype); "
        "y = m(x); "
        f"assert y.dtype == torch.{dtype_name}"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            timeout=30,
            check=False,
        )
    except Exception as exc:
        logger.warning(
            "grad_correctness: dtype probe for %s failed to launch: %s",
            dtype_name,
            exc,
        )
        return False
    if result.returncode != 0:
        logger.info(
            "grad_correctness: dtype probe for %s returned %d (stderr: %s)",
            dtype_name,
            result.returncode,
            result.stderr.decode("utf-8", errors="replace")[:200],
        )
        return False
    return True


def run_config(
    *,
    hub_endpoint: str,
    checkpoint_dir: str,
    config: GradCorrectnessConfig,
) -> None:
    """Execute the scenario under an explicit parallel + optimizer config."""
    if config.optimizer_kind not in _SUPPORTED_OPTIMIZERS:
        raise ConfigurationError(
            f"grad_correctness: optimizer_kind {config.optimizer_kind!r} is "
            f"not yet supported. Supported: {_SUPPORTED_OPTIMIZERS}. "
            "Add a new branch to _make_reference_optimizer and "
            "_make_distributed_base_optimizer to extend this."
        )
    if _GLOBAL_BATCH % config.parallel.data_parallel != 0:
        raise ConfigurationError(
            f"grad_correctness: global batch {_GLOBAL_BATCH} is not "
            f"divisible into dp_degree={config.parallel.data_parallel}."
        )
    if config.steps < 1 or config.grad_accum_steps < 1:
        raise ConfigurationError(
            f"grad_correctness: steps={config.steps}, grad_accum_steps="
            f"{config.grad_accum_steps} must both be >= 1."
        )

    atol, rtol = _resolve_tolerances(config.dtype, config.atol, config.rtol)

    logger.info(
        "Config: DP=%d TP=%d PP=%d optimizer=%s dtype=%s steps=%d "
        "grad_accum=%d atol=%.1e rtol=%.1e",
        config.parallel.data_parallel,
        config.parallel.tensor_parallel,
        config.parallel.pipeline_parallel,
        config.optimizer_kind,
        config.dtype,
        config.steps,
        config.grad_accum_steps,
        atol,
        rtol,
    )

    # ---- 1. Seeded model + fixed batch (shared by both paths) ------------
    # Cast the source model to the target dtype *before* snapshotting
    # init weights so both paths start from bit-identical bf16/fp16/fp32
    # state. The FX serde module_registry records per-layer dtype in the
    # spec and casts on worker reconstruction, so the distributed path
    # honors ``config.dtype`` end-to-end.
    torch.manual_seed(_SEED)
    source_model = ToyTransformer(
        vocab_size=_VOCAB_SIZE,
        hidden_size=_HIDDEN_SIZE,
        num_layers=_NUM_LAYERS,
    ).to(dtype=config.dtype)
    init_state = {k: v.detach().clone() for k, v in source_model.state_dict().items()}

    total_micro_batches = config.steps * config.grad_accum_steps
    batch_inputs, batch_labels = _draw_fixed_batches(total_micro_batches)
    logger.info(
        "Reference batches: %d micro-batches (steps=%d x accum=%d) shape=%s dtype=%s",
        total_micro_batches,
        config.steps,
        config.grad_accum_steps,
        tuple(batch_inputs.shape),
        next(source_model.parameters()).dtype,
    )

    # ---- 2. Reference torch training loop --------------------------------
    ref_state = _run_reference_steps(
        init_state=init_state,
        all_inputs=batch_inputs,
        all_labels=batch_labels,
        optimizer_kind=config.optimizer_kind,
        dtype=config.dtype,
        steps=config.steps,
        grad_accum_steps=config.grad_accum_steps,
    )
    logger.info(
        "Reference run complete (%d steps x %d accum): %d params captured",
        config.steps,
        config.grad_accum_steps,
        len(ref_state),
    )

    # ---- 3. Distributed training step via the real stack -----------------
    # Trainer.run() tears down workers (and clears _client_managers) in its
    # finally block, so we have to capture the gathered state from the
    # on_train_end hook — which fires *before* teardown and still sees
    # live worker clients.
    tp_spec = None
    if config.parallel.tensor_parallel > 1:
        tp_spec = build_tp_spec(source_model, config.parallel.tensor_parallel)

    capture = _GatherOnTrainEnd(
        source_model=source_model,
        tp_spec=tp_spec,
        checkpoint_dir=Path(checkpoint_dir) / "grad_correctness",
    )
    dist_trainer = _build_distributed_trainer(
        source_model=source_model,
        hub_endpoint=hub_endpoint,
        parallel=config.parallel,
        optimizer_kind=config.optimizer_kind,
        callbacks=[capture],
        grad_accum_steps=config.grad_accum_steps,
    )
    loader = _build_multi_batch_loader(
        dp_degree=config.parallel.data_parallel,
        total_micro_batches=total_micro_batches,
    )
    dist_trainer.run(loader, epochs=1)
    logger.info("Distributed step complete")

    if capture.reconstructed is None:
        raise AssertionError(
            "grad_correctness: on_train_end callback never ran; did "
            "Trainer.run() skip the teardown path?"
        )
    reconstructed = capture.reconstructed
    logger.info("Reconstructed %d params", len(reconstructed))

    # ---- 5. Compare and fail-fast on any divergence ----------------------
    _assert_states_close(
        reconstructed=reconstructed,
        reference=ref_state,
        atol=atol,
        rtol=rtol,
    )
    logger.info(
        "Gradient correctness PASSED: %d parameters match reference within atol=%.1e rtol=%.1e",
        len(ref_state),
        atol,
        rtol,
    )


# ---------------------------------------------------------------------------
# Reference path
# ---------------------------------------------------------------------------


def _run_reference_steps(
    *,
    init_state: dict[str, torch.Tensor],
    all_inputs: torch.Tensor,
    all_labels: torch.Tensor,
    optimizer_kind: str,
    dtype: torch.dtype,
    steps: int,
    grad_accum_steps: int,
) -> dict[str, torch.Tensor]:
    """Run ``steps`` optimizer steps with ``grad_accum_steps`` micro-batches each.

    ``all_inputs`` / ``all_labels`` have shape ``(steps * grad_accum_steps,
    _GLOBAL_BATCH, _SEQ_LEN)`` and are split 1-to-1 with the distributed
    path's data loader so each micro-batch on the distributed side has
    the exact same samples the reference consumes in the same order.

    For ``grad_accum_steps=K``: backward K times (accumulating grads),
    then one ``optimizer.step()``. This mirrors Trainer's
    ``gradient_accumulation_steps=K`` semantics — trainer calls
    ``optimizer.step()`` every K micro-batches. The reference does not
    scale its per-microbatch loss by 1/K because the distributed side
    doesn't either (both sums the K CE-mean losses' gradients).
    """
    torch.manual_seed(_SEED)
    model = ToyTransformer(
        vocab_size=_VOCAB_SIZE,
        hidden_size=_HIDDEN_SIZE,
        num_layers=_NUM_LAYERS,
    ).to(dtype=dtype)
    model.load_state_dict(init_state)
    model.train()

    optimizer = _make_reference_optimizer(model, optimizer_kind)

    mb = 0
    for _ in range(steps):
        optimizer.zero_grad()
        for _ in range(grad_accum_steps):
            inputs = all_inputs[mb]
            labels = all_labels[mb]
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, _VOCAB_SIZE),
                labels.reshape(-1),
                reduction="mean",
            )
            loss.backward()
            mb += 1
        optimizer.step()

    return {name: p.detach().clone() for name, p in model.state_dict().items()}


def _make_reference_optimizer(model: nn.Module, optimizer_kind: str) -> torch.optim.Optimizer:
    """Build the reference-path optimizer.

    Hyperparameters are pinned to the module-level constants so the
    distributed path can mirror them exactly — see
    :func:`_make_distributed_base_optimizer`.
    """
    if optimizer_kind == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=_LEARNING_RATE,
            momentum=0.0,
            weight_decay=0.0,
        )
    if optimizer_kind == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=_LEARNING_RATE,
            betas=_ADAM_BETAS,
            eps=_ADAM_EPS,
            weight_decay=0.0,
        )
    if optimizer_kind == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=_LEARNING_RATE,
            betas=_ADAM_BETAS,
            eps=_ADAM_EPS,
            weight_decay=0.0,
        )
    raise ConfigurationError(f"grad_correctness: unsupported optimizer_kind {optimizer_kind!r}")


# ---------------------------------------------------------------------------
# Distributed path
# ---------------------------------------------------------------------------


class _GatherOnTrainEnd(TrainingCallback):
    """Capture ``gather_post_step_state`` before ``_teardown_workers`` runs.

    ``Trainer.run()`` clears ``_client_managers`` in its ``finally`` block,
    so we cannot gather post-step state *after* ``run()`` returns. The
    ``on_train_end`` hook fires while workers are still live, so we do
    the save/reconstruct there and stash the result for the scenario
    body to consume.
    """

    def __init__(
        self,
        *,
        source_model: ToyTransformer,
        tp_spec: object,
        checkpoint_dir: Path,
    ) -> None:
        self._source_model = source_model
        self._tp_spec = tp_spec
        self._checkpoint_dir = checkpoint_dir
        self.reconstructed: dict[str, torch.Tensor] | None = None

    def on_train_end(self, trainer: Trainer, state: object) -> None:
        del state
        self.reconstructed = gather_post_step_state(
            trainer,
            source_model=self._source_model,
            tp_spec=self._tp_spec,  # type: ignore[arg-type]
            checkpoint_dir=self._checkpoint_dir,
        )


def _build_distributed_trainer(
    *,
    source_model: ToyTransformer,
    hub_endpoint: str,
    parallel: ParallelConfig,
    optimizer_kind: str,
    callbacks: list[TrainingCallback] | None = None,
    grad_accum_steps: int = 1,
) -> Trainer:
    """Build a real Trainer around the seeded source model.

    The orchestrator's ``run_training`` hardcodes AdamW, so we bypass it
    and construct the ``Trainer`` directly — keeps the optimizer choice
    under the scenario's control.
    """
    dist_model = DistributedModel(
        model=source_model,
        parallel_config=parallel,
        stage_mapping=build_stage_mapping(source_model, parallel.pipeline_parallel),
        tensor_parallel_spec=(
            build_tp_spec(source_model, parallel.tensor_parallel)
            if parallel.tensor_parallel > 1
            else None
        ),
    )
    base_optimizer = _make_distributed_base_optimizer(dist_model, optimizer_kind)
    # DistributedOptimizer requires dp_context when dp>1 (driver-side
    # invariant from commit 0056161). Worker-side DP sync happens in
    # DPSyncExecutor; this is a topology stub so the driver optimizer
    # is constructable.
    from distensor.primitives import CollectiveContext, Participant

    dp_degree = parallel.data_parallel
    dp_context = (
        CollectiveContext(
            participants=[Participant(worker_id=f"dp_{r}", rank=r) for r in range(dp_degree)]
        )
        if dp_degree > 1
        else None
    )
    optimizer = DistributedOptimizer(
        base_optimizer=base_optimizer,
        model=dist_model,
        grad_clip=0.0,  # disable clipping so the comparison is apples-to-apples
        dp_context=dp_context,
    )
    return Trainer(
        model=dist_model,
        optimizer=optimizer,
        hub_endpoint=hub_endpoint,
        micro_batch_size=_GLOBAL_BATCH // parallel.data_parallel,
        gradient_accumulation_steps=grad_accum_steps,
        callbacks=callbacks,
    )


def _make_distributed_base_optimizer(
    dist_model: DistributedModel, optimizer_kind: str
) -> torch.optim.Optimizer:
    """Build the distributed-path base optimizer.

    Must use the **same** hyperparameters as
    :func:`_make_reference_optimizer`. The distensor trainer inspects
    ``base_optimizer.param_groups[0]`` to detect the optimizer class and
    its hyperparameters, then ships a matching
    :class:`~distensor.node.config.OptimizerSpec` to every worker — so
    the values here are the single source of truth that end up on each
    ``ModelShard``.
    """
    if optimizer_kind == "sgd":
        return torch.optim.SGD(
            dist_model.parameters(),
            lr=_LEARNING_RATE,
            momentum=0.0,
            weight_decay=0.0,
        )
    if optimizer_kind == "adam":
        return torch.optim.Adam(
            dist_model.parameters(),
            lr=_LEARNING_RATE,
            betas=_ADAM_BETAS,
            eps=_ADAM_EPS,
            weight_decay=0.0,
        )
    if optimizer_kind == "adamw":
        return torch.optim.AdamW(
            dist_model.parameters(),
            lr=_LEARNING_RATE,
            betas=_ADAM_BETAS,
            eps=_ADAM_EPS,
            weight_decay=0.0,
        )
    raise ConfigurationError(f"grad_correctness: unsupported optimizer_kind {optimizer_kind!r}")


def _build_multi_batch_loader(*, dp_degree: int, total_micro_batches: int) -> DataLoader:
    """Data loader yielding ``total_micro_batches`` distinct global batches.

    Used for multi-step and gradient-accumulation runs. Seeded identically
    to the reference path's ``_draw_fixed_batches`` so the same samples
    land in the same order on both sides.
    """
    source = SyntheticSource(
        total_samples=total_micro_batches * _GLOBAL_BATCH,
        seq_len=_SEQ_LEN,
        vocab_size=_VOCAB_SIZE,
        seed=_SEED,
    )
    return DataLoader(
        source=source,
        global_batch_size=_GLOBAL_BATCH,
        micro_batch_size=_GLOBAL_BATCH // dp_degree,
        dp_degree=dp_degree,
        shuffle=False,
        prefetch_batches=0,
        num_workers=0,
    )


def _draw_fixed_batches(
    total_micro_batches: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drain the same SyntheticSource the distributed path consumes.

    Returns tensors shaped ``(total_micro_batches, _GLOBAL_BATCH, _SEQ_LEN)``
    so the reference path can replay the exact micro-batch sequence the
    distributed path will see — independent of batching logic.
    """
    source = SyntheticSource(
        total_samples=total_micro_batches * _GLOBAL_BATCH,
        seq_len=_SEQ_LEN,
        vocab_size=_VOCAB_SIZE,
        seed=_SEED,
    )
    samples = list(source)
    inputs = torch.stack([s["input_ids"] for s in samples])
    labels = torch.stack([s["labels"] for s in samples])
    # Group into (num_micro_batches, _GLOBAL_BATCH, _SEQ_LEN).
    inputs = inputs.reshape(total_micro_batches, _GLOBAL_BATCH, _SEQ_LEN)
    labels = labels.reshape(total_micro_batches, _GLOBAL_BATCH, _SEQ_LEN)
    return inputs, labels


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def _assert_states_close(
    *,
    reconstructed: dict[str, torch.Tensor],
    reference: dict[str, torch.Tensor],
    atol: float,
    rtol: float,
) -> None:
    """Fail with the first ten divergent params on mismatch."""
    missing = set(reference) - set(reconstructed)
    extra = set(reconstructed) - set(reference)
    if missing or extra:
        raise AssertionError(
            f"grad_correctness: param-name mismatch between reference and "
            f"reconstructed. missing={sorted(missing)[:5]} "
            f"extra={sorted(extra)[:5]}"
        )

    mismatches: list[str] = []
    worst_abs = 0.0
    for name, ref_tensor in reference.items():
        rec_tensor = reconstructed[name]
        if rec_tensor.shape != ref_tensor.shape:
            raise AssertionError(
                f"grad_correctness: shape mismatch on {name!r}: "
                f"reference={tuple(ref_tensor.shape)} "
                f"reconstructed={tuple(rec_tensor.shape)}"
            )
        abs_diff = float((rec_tensor - ref_tensor).abs().max().item())
        worst_abs = max(worst_abs, abs_diff)
        if not torch.allclose(rec_tensor, ref_tensor, atol=atol, rtol=rtol):
            mismatches.append(f"{name}: max|Δ|={abs_diff:.3e}")

    logger.info("Post-step worst max|Δ|=%.3e (atol=%.1e)", worst_abs, atol)

    if mismatches:
        preview = "\n  ".join(mismatches[:10])
        suffix = "" if len(mismatches) <= 10 else f"\n  ... {len(mismatches) - 10} more"
        raise AssertionError(
            f"grad_correctness: distributed step diverged from torch "
            f"reference on {len(mismatches)} parameter(s) "
            f"(atol={atol} rtol={rtol}).\n  First mismatches:\n  "
            f"{preview}{suffix}"
        )
