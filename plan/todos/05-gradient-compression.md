# Implement gradient compression in GradientSynchronizer

**Priority:** Medium
**Component:** `distensor/optim/grad_sync.py`
**Labels:** `feature`, `optimizer`, `performance`

## Problem

CLAUDE.md describes `GradientSynchronizer` as supporting "bucketing and compression." `optim/grad_sync.py` implements bucketing (flat parameter concatenation for efficient AllReduce) but **no compression**. The only mention of compression is a hypothetical `SparsificationFilter` class docstring in `optim/README.md:393` that has no backing code.

For a platform targeting consumer hardware over the internet, gradient compression is critical — DP AllReduce bandwidth is often the bottleneck, and compression can reduce communication volume by 10-100x.

## Requirements

### Compression strategies (implement at least one)

1. **Top-K sparsification**: Only communicate the K largest gradient elements. Accumulate residuals locally (error feedback). Standard approach, well-understood convergence properties.

2. **Random-K sparsification**: Randomly sample K elements. Cheaper selection than Top-K, slightly worse convergence.

3. **Quantization (1-bit or low-bit)**: Reduce each gradient element to 1-4 bits. Lower compression ratio than sparsification but no residual accumulation needed.

### Integration points

- `GradientSynchronizer` gains a `compression` parameter (strategy name or None)
- Compression applied **before** AllReduce, decompression **after**
- Error feedback (residual accumulation) maintained per-parameter across steps
- Bucketing must work with compressed gradients (compress the bucket, not individual params)

### Config surface

```python
ParallelConfig(
    grad_compression="topk",       # or "randomk", "quantize", None
    grad_compression_ratio=0.01,   # top 1% of gradients
)
```

## Acceptance criteria

- [ ] At least one compression strategy implemented end-to-end
- [ ] `GradientSynchronizer` accepts compression config and applies it
- [ ] Error feedback (residual accumulation) for sparsification
- [ ] Unit test: compressed AllReduce produces correct result within tolerance
- [ ] Unit test: error feedback accumulates residuals correctly
- [ ] Benchmark: measure bandwidth reduction on a sandbox scenario
- [ ] Convergence: training loss still decreases (may need more steps)

## Files to touch

- `distensor/optim/compression.py` — new: compression strategies
- `distensor/optim/grad_sync.py` — integrate compression into sync pipeline
- `distensor/optim/__init__.py` — export
- `distensor/core/config.py` — add compression fields to `ParallelConfig`
- `tests/optim/test_compression.py` — new
- `sandbox/scenarios/` — scenario with compression enabled

## References

- Lin et al., "Deep Gradient Compression" (2018) — Top-K with momentum correction
- Alistarh et al., "QSGD: Communication-Efficient SGD via Gradient Quantization" (2017)
- Existing bucketed sync: `distensor/optim/grad_sync.py:200`
- Existing AllReduce infra: `distensor/sync/ring_allreduce.py`
