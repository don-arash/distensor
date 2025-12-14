# Plan 11: Weight Distribution - Sources & Sharding

## Overview

Implement the weight distribution system that enables large models (70B+) to be loaded efficiently across distributed workers. Workers download only their specific tensor shards, not full model files. This module handles weight sources, sharding logic, and integration with the disTensor model cache.

---

## Objectives

1. Define WeightsSource abstraction for multiple backends
2. Implement tensor sharding logic for TP distribution
3. Create cache manifest format
4. Handle credential passing to workers
5. Support user model uploads

---

## Deliverables

### D11.1: Weights Module Structure

```
distensor/
└── weights/
    ├── __init__.py           # Public exports: WeightsSource
    ├── sources.py            # Source implementations
    ├── sharding.py           # Tensor sharding logic
    ├── loader.py             # Weight loading coordination
    ├── manifest.py           # Shard manifest format
    ├── cache.py              # Cache management
    └── upload.py             # User model uploads
```

### D11.2: WeightsSource Abstraction (`sources.py`)

**Abstract Base: `WeightsSource`**

```
WeightsSource:
    @abstractmethod
    get_config() -> Dict                    # Model config (architecture)
    
    @abstractmethod
    get_shard_url(pp_rank, tp_rank, config) -> str  # URL for specific shard
    
    @abstractmethod
    supports_pre_sharding() -> bool         # Has pre-computed shards?
    
    @abstractmethod
    get_credentials() -> Optional[Dict]     # For worker authentication
```

**HuggingFace Source:**
```
WeightsSource.huggingface(
    model_id: str,
    revision: str = "main",
    token: Optional[str] = None,
) -> HuggingFaceSource
```

**S3/GCS Sources:**
```
WeightsSource.s3(
    path: str,
    aws_profile: Optional[str] = None,
) -> S3Source

WeightsSource.gcs(
    path: str,
) -> GCSSource
```

**disTensor Cache Source:**
```
WeightsSource.distensor(
    model_id: str,
) -> DisTensorSource
```

### D11.3: Tensor Sharding (`sharding.py`)

**Sharding Logic:**

```
compute_tp_shards(
    tensor: Tensor,
    dim: int,
    tp_degree: int,
) -> List[Tensor]
```

**Shard Dimension Rules:**
- Column-parallel (dim=0): q_proj, k_proj, v_proj, gate_proj, up_proj
- Row-parallel (dim=1): o_proj, down_proj
- Replicated: LayerNorm, embeddings (usually)

**Model-Specific Rules:**
```
get_shard_spec(
    model_type: str,        # "llama", "mistral", "gpt2", etc.
    layer_name: str,
) -> ShardSpec
```

### D11.4: Shard Manifest (`manifest.py`)

**ShardManifest:**
```
{
    "model_id": "meta-llama/Llama-3-70B",
    "config": {"tp": 4, "pp": 4},
    "shards": [
        {
            "file": "pp0_tp0.safetensors",
            "pp_rank": 0,
            "tp_rank": 0,
            "layers": ["embed", "layers.0:20"],
            "size_bytes": 9395240960,
            "checksum": "sha256:..."
        },
        ...
    ],
    "tp_sharding_spec": {...},
    "replicated_weights": [...]
}
```

### D11.5: Cache Management (`cache.py`)

**Public API:**
```
ds.models.upload(source, destination, pre_shard=[...])
ds.models.list() -> List[ModelInfo]
ds.models.delete(model_id)
ds.models.get_info(model_id) -> ModelInfo
```

**Cache Structure:**
- Popular models pre-sharded for common configs
- User uploads in separate namespace
- LRU eviction for uncommon configs

### D11.6: Credential Handling

**Design Choice:**
- Credentials passed securely to workers
- Never stored permanently on workers
- Encrypted in transit
- Short-lived tokens preferred

---

## Design Philosophy Alignment

| Principle | How This Plan Addresses It |
|-----------|---------------------------|
| **Technical User Assumption** | Multiple source backends, explicit sharding |
| **Layered Control** | Auto-sharding with manual override |

---

## Dependencies

- **External:** safetensors, huggingface_hub, boto3 (optional)
- **Internal:**
  - Plan 02 (proto for manifest format)
  - Plan 06 (nn for model structure)

---

## Success Criteria

1. 70B models load without local memory overflow
2. Workers download only their shards
3. Pre-sharded cache provides fast loading
4. User uploads work correctly

---

## Sandbox Mesh Emulator Integration (Plan 03.5)

Add integration coverage that runs against the Docker sandbox (compose by default; swarm optional):

1. Validate that sandbox workers request/download only their assigned shards (pp_rank/tp_rank) and never fetch full weights.
2. Add a “slow network” shaping scenario and validate retries/backoff behave correctly without corrupting shard downloads.
3. Fault scenario: stop a worker during shard download and validate cleanup + restart behavior (full recovery semantics land with Plan 17).

