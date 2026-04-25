Architecture Decision Records
=============================

ADRs capture **non-obvious design decisions** and the reasoning behind them,
so future contributors don't re-litigate settled questions. Each ADR is
immutable once accepted: new context produces a new ADR that supersedes the
old one, with a link back.

When to write one:

- A decision has multiple defensible options and we picked one deliberately.
- The answer would surprise a reader who hasn't watched the project evolve.
- Reversing the choice would be expensive (cross-cutting, API-visible,
  wire-format, or operational).

When **not** to write one:

- Style, naming, or code-organization choices (use the coding guidelines).
- Small local refactors.
- Decisions fully derivable from an existing ADR or the public API.

Format: copy :doc:`template` and number sequentially. Keep the body under
two pages — longer ADRs rot faster.

.. toctree::
   :maxdepth: 1
   :caption: Accepted

   0001-driver-mediated-execution
   0002-explicit-sharding
   0003-hub-cloud-split
   0004-hybrid-node-registry
   0005-immutable-execution-plans
   0007-unified-rank-assignment
   0008-mlx-deferred-mps-primary
   0009-trainer-to-cloud-progress-http
   0010-tp-grad-allreduce-operator
   0011-tp-row-parallel-g-operator
   0012-tp-col-row-fusion
   0013-zero3-sharding-and-reducescatter-dp-path
   0014-fx-as-stage-ir-and-weights-only-allowlist
   0015-1f1b-default-pipeline-schedule
   0016-fail-stop-failure-model

.. toctree::
   :maxdepth: 1
   :caption: Proposed

   0006-hub-to-worker-reverse-tunnel

.. toctree::
   :hidden:

   template
