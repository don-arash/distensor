Synchronization Patterns
========================

Communication patterns for 4D parallel training.

.. seealso::

   Module reference: :doc:`/modules/sync`

Overview
--------

.. list-table::
   :header-rows: 1

   * - Pattern
     - When
     - Latency Target
     - Communication
   * - TP AllReduce
     - During forward/backward
     - <1ms
     - Ring within TP group
   * - PP Transfer
     - Between pipeline stages
     - 1-10ms
     - P2P adjacent stages
   * - DP AllReduce
     - At optimizer.step()
     - 10-100ms
     - Ring within DP group

Tensor Parallel Sync
--------------------

TP AllReduce synchronizes partial outputs across tensor-parallel workers.

**When**: After row-parallel layers (sharded on input dimension)

**Algorithm**: Ring AllReduce

.. mermaid::

   flowchart TB
       subgraph Before["Partial Outputs"]
           R0["TP Rank 0<br/>partial_out_0"]
           R1["TP Rank 1<br/>partial_out_1"]
           R2["TP Rank 2<br/>partial_out_2"]
           R3["TP Rank 3<br/>partial_out_3"]
       end
       
       AR["Ring AllReduce (SUM)"]
       
       subgraph After["Full Outputs"]
           F0["full_output"]
           F1["full_output"]
           F2["full_output"]
           F3["full_output"]
       end
       
       R0 --> AR
       R1 --> AR
       R2 --> AR
       R3 --> AR
       AR --> F0
       AR --> F1
       AR --> F2
       AR --> F3
       
       style Before fill:#ffebee
       style After fill:#e8f5e9

**Sync Points**: Detected from ``TensorParallelSpec``:

- Row-parallel layers (``Shard(dim=1)``) require AllReduce (forward).
- Column-parallel layers (``Shard(dim=0)``) require AllGather (forward)
  and an AllReduce-SUM on the *input* gradient (backward, the Megatron
  ``g`` operator — see :doc:`/architecture/decisions/0010-tp-grad-allreduce-operator`).
  Without the backward AllReduce, chained column-parallel layers and
  ``Replicate()`` upstream parameters receive partial gradients that
  drop cross-rank contributions.

Pipeline Parallel Transfer
--------------------------

PP transfers activations and gradients between adjacent stages.

**Forward**:

.. mermaid::

   sequenceDiagram
       participant S0 as Stage 0
       participant S1 as Stage 1
       participant S2 as Stage 2
       
       S0->>S0: forward(input)
       S0->>S1: activation
       S1->>S1: forward(activation)
       S1->>S2: activation
       S2->>S2: forward(activation)
       S2->>S2: compute_loss()

**Backward**:

.. mermaid::

   sequenceDiagram
       participant S0 as Stage 0
       participant S1 as Stage 1
       participant S2 as Stage 2
       
       S2->>S2: backward()
       S2->>S1: gradient
       S1->>S1: backward()
       S1->>S0: gradient
       S0->>S0: backward()

**TP-Aware Routing**: When TP > 1, each ``tp_rank`` routes independently:

.. mermaid::

   flowchart LR
       S0T0["Stage 0, tp=0"] -->|activation| S1T0["Stage 1, tp=0"]
       S0T1["Stage 0, tp=1"] -->|activation| S1T1["Stage 1, tp=1"]

Data Parallel Sync
------------------

DP AllReduce averages gradients across data-parallel replicas.

**When**: After backward pass, before optimizer.step()

.. mermaid::

   flowchart TB
       subgraph Local["Local Gradients"]
           D0["DP Replica 0<br/>grad_local_0"]
           D1["DP Replica 1<br/>grad_local_1"]
           D2["DP Replica 2<br/>grad_local_2"]
       end
       
       AR["Ring AllReduce (SUM)"]
       
       subgraph Scaled["Scaled Gradients"]
           S0["grad_sum / dp_degree"]
           S1["grad_sum / dp_degree"]
           S2["grad_sum / dp_degree"]
       end
       
       subgraph Opt["Optimizer Step"]
           O0["optimizer.step()"]
           O1["optimizer.step()"]
           O2["optimizer.step()"]
       end
       
       D0 --> AR
       D1 --> AR
       D2 --> AR
       AR --> S0
       AR --> S1
       AR --> S2
       S0 --> O0
       S1 --> O1
       S2 --> O2
       
       style Local fill:#ffebee
       style Scaled fill:#fff3e0
       style Opt fill:#e8f5e9

Ring AllReduce Algorithm
------------------------

Both TP and DP sync use Ring AllReduce:

**Phase 1: Reduce-Scatter** (n-1 iterations)

- Each rank sends a chunk to the next rank in the ring
- Received chunks are reduced (summed) with local data
- After n-1 iterations, each rank has the reduced result for one chunk

**Phase 2: AllGather** (n-1 iterations)

- Each rank sends its reduced chunk to the next rank
- After n-1 iterations, all ranks have all reduced chunks

**Bandwidth**: 2(n-1)/n × data_size ≈ 2 × data_size for large n

Worker Topology
---------------

Workers are organized in a 3D grid: ``(dp_rank, tp_rank, pp_stage)``

.. mermaid::

   flowchart TB
       subgraph DP0["DP Rank 0"]
           subgraph PP0_0["PP Stage 0"]
               W0["w0<br/>tp=0"]
               W1["w1<br/>tp=1"]
           end
           subgraph PP1_0["PP Stage 1"]
               W4["w4<br/>tp=0"]
               W5["w5<br/>tp=1"]
           end
           W0 <-.->|TP sync| W1
           W4 <-.->|TP sync| W5
           PP0_0 -->|activations| PP1_0
       end
       
       subgraph DP1["DP Rank 1"]
           subgraph PP0_1["PP Stage 0"]
               W2["w2<br/>tp=0"]
               W3["w3<br/>tp=1"]
           end
           subgraph PP1_1["PP Stage 1"]
               W6["w6<br/>tp=0"]
               W7["w7<br/>tp=1"]
           end
           W2 <-.->|TP sync| W3
           W6 <-.->|TP sync| W7
           PP0_1 -->|activations| PP1_1
       end
       
       W0 <-.->|DP sync| W2
       W1 <-.->|DP sync| W3
       W4 <-.->|DP sync| W6
       W5 <-.->|DP sync| W7
       
       style DP0 fill:#bbdefb
       style DP1 fill:#c8e6c9

Group Definitions
-----------------

**TPGroup**: Workers with same ``(dp_rank, pp_stage)``, varying ``tp_rank``

**DPGroup**: Workers with same ``(tp_rank, pp_stage)``, varying ``dp_rank``

**PPStage**: Workers with same ``pp_stage``, all ``dp_rank`` and ``tp_rank``

See Also
--------

- :doc:`communication` - Transport layer
- :doc:`primitives` - Low-level collectives
- :doc:`/architecture/training-stack/training-module` - Training orchestration
