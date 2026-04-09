# Add backward pass support to MLX compute backend

**Priority:** Low
**Component:** `distensor/node/compute/mlx_backend.py`
**Labels:** `feature`, `compute`, `apple-silicon`

## Problem

The MLX backend (`node/compute/mlx_backend.py`) supports forward execution only. The module docstring (lines 25-28) states:

> "Forward only. Backward passes need `mlx.core.grad` (a different API from PyTorch autograd) and are not implemented."

This means Apple Silicon workers using the MLX backend can serve inference but **cannot participate in training**. They fall through to PyTorch MPS for backward passes, negating the MLX performance benefits (native BF16, unified memory zero-copy).

## Context

MLX uses a functional differentiation API (`mlx.core.grad`, `mlx.core.value_and_grad`) rather than PyTorch's imperative autograd (`loss.backward()`). Bridging this requires:

1. Converting the forward function to an MLX-native callable
2. Using `mx.value_and_grad(fn)` to compute loss + gradients in one call
3. Converting MLX gradients back to PyTorch tensors for the optimizer

The conversion boundary is already defined for forward:
```
Entry:  torch.Tensor → .detach().cpu().numpy() → mx.array(np_arr)
Exit:   mx.array → np.array(mlx_arr) → torch.from_numpy(...).clone()
```

The same boundary applies to gradients flowing back.

## Requirements

- `MLXBackend.execute()` supports `backward=True` mode
- Forward+backward computed together via `mx.value_and_grad()`
- Gradients converted back to PyTorch tensors and assigned to `.grad` on parameters
- Loss value returned as a PyTorch scalar
- Fallback to PyTorch MPS if MLX execution fails (existing behavior preserved)

## Challenges

- MLX `value_and_grad` requires a pure function — need to wrap the module's forward as a function of parameters
- Parameter mapping between PyTorch module and MLX parameter dict
- Memory management: MLX arrays and PyTorch tensors sharing unified memory but with different lifecycles
- Not all PyTorch ops have MLX equivalents — need a compatibility layer or graceful fallback

## Acceptance criteria

- [ ] `MLXBackend.execute(backward=True)` computes gradients via MLX
- [ ] Gradients appear on PyTorch parameter `.grad` attributes
- [ ] Unit test: forward+backward on a simple linear model matches PyTorch MPS within tolerance
- [ ] Fallback: non-MLX-compatible modules still work (fall through to PyTorch)
- [ ] Memory: no leaked MLX arrays after backward pass
- [ ] Benchmark: MLX backward faster than MPS backward for supported ops

## Files to touch

- `distensor/node/compute/mlx_backend.py` — backward pass implementation
- `distensor/node/compute/base.py` — ensure backend interface supports backward flag
- `tests/node/compute/test_mlx_backend.py` — new or extend

## References

- MLX docs: `mlx.core.grad`, `mlx.core.value_and_grad`
- Current MLX forward: `distensor/node/compute/mlx_backend.py`
- PyTorch MPS backend: `distensor/node/compute/mps.py` (reference for backward support)
