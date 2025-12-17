"""Weights distribution module for efficient large model loading.

This module provides utilities for loading large model weights (70B+)
efficiently across distributed workers. Each worker downloads only its
specific tensor shards based on PP/TP rank.

Key components:
- WeightsSource: Abstract base for weight sources (HuggingFace, S3, GCS, local)
- ShardManifest: Describes how weights are partitioned across files
- LocalCache: LRU cache for downloaded shards
- WeightLoader: Coordinates loading shards into model parameters
"""

from distensor.weights.cache import (
    CacheEntry,
    LocalCache,
    ModelInfo,
    ModelsAPI,
    get_cache,
    get_models_api,
)
from distensor.weights.credentials import (
    CredentialBundle,
    CredentialStore,
    create_credential_bundle_for_source,
    decrypt_credentials,
    encrypt_credentials,
    generate_key_pair,
    mask_credentials,
)
from distensor.weights.loader import (
    LoadResult,
    WeightLoader,
    create_shard_files,
    load_sharded_model,
)
from distensor.weights.manifest import (
    ShardConfig,
    ShardInfo,
    ShardManifest,
    compute_file_checksum,
    create_manifest_for_config,
    create_shard_filename,
)
from distensor.weights.sharding import (
    MODEL_SHARD_RULES,
    ShardDim,
    ShardSpec,
    compute_shard_size,
    compute_tp_shards,
    filter_layers_for_rank,
    get_layer_pp_assignment,
    get_layers_for_stage,
    get_shard_for_rank,
    get_shard_spec,
    validate_shardable,
)
from distensor.weights.sources import (
    DisTensorSource,
    GCSSource,
    HuggingFaceSource,
    LocalSource,
    S3Source,
    WeightsSource,
    distensor,
    gcs,
    huggingface,
    local,
    s3,
)

__all__ = [
    "MODEL_SHARD_RULES",
    "CacheEntry",
    "CredentialBundle",
    "CredentialStore",
    "DisTensorSource",
    "GCSSource",
    "HuggingFaceSource",
    "LoadResult",
    "LocalCache",
    "LocalSource",
    "ModelInfo",
    "ModelsAPI",
    "S3Source",
    "ShardConfig",
    "ShardDim",
    "ShardInfo",
    "ShardManifest",
    "ShardSpec",
    "WeightLoader",
    "WeightsSource",
    "compute_file_checksum",
    "compute_shard_size",
    "compute_tp_shards",
    "create_credential_bundle_for_source",
    "create_manifest_for_config",
    "create_shard_filename",
    "create_shard_files",
    "decrypt_credentials",
    "distensor",
    "encrypt_credentials",
    "filter_layers_for_rank",
    "gcs",
    "generate_key_pair",
    "get_cache",
    "get_layer_pp_assignment",
    "get_layers_for_stage",
    "get_models_api",
    "get_shard_for_rank",
    "get_shard_spec",
    "huggingface",
    "load_sharded_model",
    "local",
    "mask_credentials",
    "s3",
    "validate_shardable",
]

