# Plan 16: Documentation - API Docs & Guides

## Overview

Create comprehensive documentation for the disTensor Python library, including API reference, tutorials, architecture explanations, and contribution guides. Good documentation is essential for open source adoption.

---

## Objectives

1. Generate API reference from docstrings
2. Write conceptual guides for distributed training
3. Create tutorials for common use cases
4. Document architecture for contributors
5. Set up documentation website

---

## Deliverables

### D16.1: Documentation Structure

```
docs/
├── index.md                   # Landing page
├── getting-started/
│   ├── installation.md
│   ├── quickstart.md
│   └── concepts.md
├── guides/
│   ├── parallelism.md         # 4D parallelism explained
│   ├── sharding-levels.md     # Level 0-3 guide
│   ├── large-models.md        # 70B+ model handling
│   ├── data-loading.md        # Data pipeline guide
│   ├── checkpointing.md       # Save/resume guide
│   └── debugging.md           # Attribution and diagnostics
├── tutorials/
│   ├── train-gpt2.md
│   ├── finetune-llama.md
│   └── custom-collective.md
├── api/
│   ├── distensor.md           # Main module
│   ├── distensor.nn.md
│   ├── distensor.optim.md
│   ├── distensor.data.md
│   ├── distensor.mesh.md
│   └── ...
├── architecture/
│   ├── overview.md
│   ├── communication.md
│   └── partitioning.md
└── contributing/
    ├── development.md
    ├── sandbox.md             # Docker sandbox mesh emulator workflow (compose → swarm)
    ├── testing.md
    └── style-guide.md
```

### D16.2: API Reference

**Generated from Docstrings:**
- Use mkdocs with mkdocstrings
- All public APIs documented
- Examples in docstrings

**Docstring Style:**
```python
def forward_backward(self, batch: Dict[str, Tensor]) -> LossResult:
    """Execute distributed forward and backward pass.
    
    Orchestrates the pipeline schedule across all workers, computing
    gradients for the given batch. Gradients are accumulated in
    parameter tensors; call optimizer.step() to synchronize.
    
    Args:
        batch: Dictionary of input tensors. Must contain keys expected
            by the model's forward method.
    
    Returns:
        LossResult containing aggregated loss, gradient norm, timing,
        and attribution information.
    
    Raises:
        TrainingError: If any worker fails during execution.
        ValidationError: If batch format is invalid.
    
    Example:
        >>> result = model.forward_backward({"input_ids": tokens})
        >>> print(f"Loss: {result.loss:.4f}")
        Loss: 2.3456
    """
```

### D16.3: Conceptual Guides

**4D Parallelism Guide:**
- What each dimension means
- When to use each type
- How they combine
- Trade-offs and considerations

**Sharding Levels Guide:**
- Level 0: When to use auto
- Level 1: Providing hints
- Level 2: Explicit stage mapping
- Level 3: Full tensor specs
- How to choose your level

**Large Models Guide:**
- Why local instantiation fails
- Meta device pattern
- WeightsSource options
- Pre-sharded cache benefits

### D16.4: Tutorials

**Train GPT-2:**
- Complete walkthrough
- Local mode development
- Scaling to distributed

**Fine-tune Llama:**
- LoRA setup
- Large model handling
- Production deployment

**Custom Collective:**
- When you'd need one
- Implementation steps
- Testing and deployment

### D16.5: Architecture Documentation

**For Contributors:**
- Module responsibilities
- Data flow diagrams
- Protocol overview
- Extension points

### D16.6: Documentation Website

**Technology:**
- MkDocs with Material theme
- Hosted on GitHub Pages
- Auto-deploy on release

**Features:**
- Search functionality
- Version selector
- Dark mode
- Code highlighting

---

## Dependencies

- **External:** mkdocs, mkdocs-material, mkdocstrings
- **Internal:** All modules (for API docs)

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Documentation should include a contributor guide for running tests against the Docker sandbox mesh:

- How to start/stop the compose sandbox
- How to run the sandbox-backed integration tests locally
- When (and how) to use the swarm harness for scale/chaos realism

---

## Success Criteria

1. All public APIs documented
2. Tutorials are runnable
3. Guides explain concepts clearly
4. Site is searchable and navigable
5. Contribution process is documented

